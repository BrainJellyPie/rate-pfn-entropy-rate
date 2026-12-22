"""Fit Rate-PFN, the error-size model and the variants of Rate-PFN to the simulated training sequences of the eight families.
Usage: python train_models.py SIMDIR MODELDIR CAPACITYJSON"""
import os, sys, glob, json, pickle, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ratelib as R
from multiprocessing import Pool

LGB = dict(n_estimators=2000, learning_rate=0.02, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=20, verbose=-1, n_jobs=1)
E_GROUP = {i: "block entropies" for i in range(9)}; E_GROUP.update({9: "code lengths", 16: "code lengths"}); E_GROUP.update({i: "LZ / match / compressors" for i in range(10, 16)})

# group of each core quantity whose values on the first quarter and first half form the learning-curve features
LC_GROUP = {**{"plug-in h%d" % k: "block entropies" for k in range(5)}, "BIC-CWJ": "block entropies", "CWJ h3": "block entropies", "KT mixture": "code lengths",
            "PPMd3": "code lengths", "PPMd5": "code lengths", "LZ78": "LZ / match / compressors", "zlib": "LZ / match / compressors"}

def load(simdir, pattern):
    F, E, H, metas = [], [], [], []
    for f in sorted(glob.glob(os.path.join(simdir, pattern))):
        d = np.load(f, allow_pickle=True); F.append(d["F"]); E.append(d["E"]); H.append(d["H"])
        seed = int(os.path.basename(f).rsplit("_", 1)[1].split(".")[0])
        m = {k[5:]: d[k] for k in d.files if k.startswith("meta_")}; m["chunk"] = np.full(len(d["H"]), seed); metas.append(m)
    keys = sorted({k for m in metas for k in m}); M = {}
    for k in keys:
        parts = []
        for m, h in zip(metas, H):
            if k in m: parts.append(m[k].astype(object) if k == "kind" else m[k].astype(float))
            else: parts.append(np.full(len(h), "" if k == "kind" else np.nan, dtype=object if k == "kind" else float))
        M[k] = np.concatenate(parts)
    M["kind"] = M["kind"].astype(str)
    return np.vstack(F), np.vstack(E), np.concatenate(H), M

def center_idx(E, H, allowed=None):
    rm = np.sqrt(np.nanmean((E - H[:, None]) ** 2, 0)); allowed = range(E.shape[1]) if allowed is None else allowed
    order = [i for i in np.argsort(rm) if i in set(allowed)]; return order[:3], rm

def design(F, E, cen, fcols=None, ecols=None):
    m = np.median(E[:, cen], axis=1); Fs = F if fcols is None else F[:, fcols]; Es = E if ecols is None else E[:, ecols]
    Es = np.where(np.isfinite(Es), Es, m[:, None]); return np.c_[Fs, Es - m[:, None], m], m

def fit_job(spec):
    from lightgbm import LGBMRegressor
    name, X, y, kind, seed, params = spec
    if kind == "lgb":
        mdl = LGBMRegressor(random_state=seed, **params).fit(X, y)
    elif kind == "lgb_l1":
        p = dict(params); p.update(n_estimators=800, learning_rate=0.03); mdl = LGBMRegressor(objective="l1", random_state=seed, **p).fit(X, y)
    elif kind == "ridge":
        from sklearn.linear_model import RidgeCV; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
        mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 3, 15))).fit(np.nan_to_num(X), y)
    elif kind == "mlp":
        from sklearn.neural_network import MLPRegressor; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
        mdl = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-3, learning_rate_init=1e-3, max_iter=300, early_stopping=True, n_iter_no_change=15, random_state=seed)).fit(np.nan_to_num(X), y)
    return name, mdl

if __name__ == "__main__":
    simdir, mdir, capacity = sys.argv[1:4]; os.makedirs(mdir, exist_ok=True)
    from capacity import CONFIGS, SELECTED
    LGB.update(CONFIGS[SELECTED]); LGB["n_estimators"] = int(1.1 * json.load(open(capacity))["results"][SELECTED]["best_iter"])
    F, E, H, M = load(simdir, "train_*.npz")
    keep = ~(np.nan_to_num(M.get("se", np.zeros(len(H))), nan=0.0) > 0.02)       # hidden Markov models with a standard error of the target above 0.02 are left out
    keep &= M["kind"] != "compositional"
    F, E, H = F[keep], E[keep], H[keep]; M = {k: v[keep] for k, v in M.items()}
    kind = M["kind"]; grp = (M["chunk"] - 1000) % 3
    names = R.feature_names(); gidx = R.group_index(names)
    cen, rm = center_idx(E, H)
    specs, info = [], {}
    def add(name, rows, fcols=None, ecols=None, kind_="lgb", target="resid", cen_=None, seed=0):
        c = cen if cen_ is None else cen_
        X, m = design(F[rows], E[rows], c, fcols, ecols)
        if target == "direct": X = np.c_[F[rows] if fcols is None else F[rows][:, fcols], np.nan_to_num(E[rows])]; y = H[rows]
        else: y = H[rows] - m
        specs.append((name, X, y, kind_, seed, LGB)); info[name] = dict(rows=int(len(rows)), fcols=fcols, ecols=ecols, cen=list(map(int, c)), target=target, kind=kind_)
    allr = np.arange(len(H)); rng = np.random.default_rng(0)
    add("main", allr)
    for g in range(3): add("replicate_%d" % g, allr[grp != g], seed=g + 1)
    for N in (1000, 3000, 9000): add("scale_%d" % N, np.sort(rng.choice(allr, N, replace=False)))
    for g, cols in gidx.items():
        if g != "learning curve": cols = cols + [i for i, nm in enumerate(names) if LC_GROUP.get(nm.split(": ")[-1]) == g and nm.startswith(("change", "n/4:"))]
        keepF = [i for i in range(F.shape[1]) if i not in set(cols)]; keepE = [i for i in range(E.shape[1]) if E_GROUP.get(i) != g]
        c2, _ = center_idx(E[:, keepE], H); c2 = [keepE[i] for i in c2]
        add("drop_" + g, allr, fcols=keepF, ecols=keepE, cen_=c2)
    add("direct", allr, target="direct")
    add("stack_ridge", allr, fcols=[0, 1], kind_="ridge", target="direct")     # stacked regression on the classical estimates, log n and log A
    for k in np.unique(kind): add("without_" + k, allr[kind != k])
    add("mlp", allr, kind_="mlp")
    folds = rng.integers(0, 3, len(H))
    for f in range(3): add("crossfit_%d" % f, allr[folds != f], seed=10 + f)
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool:
        models = dict(pool.imap_unordered(fit_job, specs))
    # model of the error size, fitted to the absolute errors of the three-fold cross-validation
    X, m = design(F, E, cen); crossfit = np.zeros(len(H))
    for f in range(3): crossfit[folds == f] = m[folds == f] + models["crossfit_%d" % f].predict(X[folds == f])
    crossfit = np.clip(crossfit, 0, np.log(M["A"].astype(float)))
    _, models["sigma"] = fit_job(("sigma", X, np.abs(H - crossfit), "lgb_l1", 0, LGB))
    pickle.dump(dict(models=models, info=info, cen=list(map(int, cen)), base=R.BASE, names=names, gidx=gidx, train_rmse=rm, lgb=LGB, n_train=int(len(H)),
                     kinds=dict(zip(*np.unique(kind, return_counts=True)))), open(os.path.join(mdir, "ratepfn_models.pkl"), "wb"))
