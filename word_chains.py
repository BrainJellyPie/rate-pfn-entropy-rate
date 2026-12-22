"""Chains of real words: Rate-PFN and a corrector whose training prior also contains the compositional family.
Usage: python word_chains.py WORKDIR CAPACITYJSON OUTFILE

Words are drawn independently (order 0) or from the word bigrams (order 1) of six corpora and written letter by letter with
a separator after each word. The entropy rate per symbol is the entropy rate of the word chain divided by the mean word length."""
import os, sys, json, pickle, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ratelib as R, sources as SRC, train_models as TM, reference_estimators as XB
from ratepfn import RatePFN
from multiprocessing import Pool

CORPORA = (("English (King James Bible)", lambda: (SRC.letters27(SRC.gutenberg("bible-kjv")), 0)), ("English (Edgeworth)", lambda: (SRC.letters27(SRC.gutenberg("edgeworth-parents")), 0)),
           ("English (Whitman)", lambda: (SRC.letters27(SRC.gutenberg("whitman-leaves")), 0)), ("French", lambda: SRC.alpha_text(SRC.europarl("french"), mark=32)),
           ("German", lambda: SRC.alpha_text(SRC.europarl("german"), mark=32)), ("Finnish", lambda: SRC.alpha_text(SRC.europarl("finnish"), mark=32)))
LENS = (300, 1000, 3000, 10000, 30000)


def word_source(s, sep):
    """Word sequence, spelled vocabulary, positions sorted by word and the entropy rates per symbol of orders 0 and 1."""
    u, s = np.unique(s, return_inverse=True); sep = int(np.searchsorted(u, sep)); cut = np.flatnonzero(s == sep); voc = {}; ids = []; a = 0
    for i in cut:
        if i > a: ids.append(voc.setdefault(tuple(s[a:i].tolist()), len(voc)))
        a = i + 1
    ids = np.array(ids); N = len(ids); V = len(voc); spell = [np.array(w + (sep,)) for w in voc]; L = np.array([len(w) for w in spell])[ids].mean()
    c1 = np.bincount(ids); c2 = np.unique(ids * V + np.r_[ids[1:], ids[0]], return_counts=True)[1]
    H1 = -(c1 / N * np.log(c1 / N)).sum(); H2 = -(c2 / N * np.log(c2 / N)).sum()
    return dict(ids=ids, spell=spell, order=np.argsort(ids, kind="stable"), start=np.r_[0, np.cumsum(c1)], L=L, h=(H1 / L, (H2 - H1) / L))


def sample(S, order, n, rng):
    ids, N = S["ids"], len(S["ids"]); m = int(2 * n / S["L"]) + 200
    if order == 0: w = ids[rng.integers(0, N, m)]
    else:
        w = np.empty(m, int); c = ids[rng.integers(N)]
        for t in range(m): w[t] = c; c = ids[(S["order"][rng.integers(S["start"][c], S["start"][c + 1])] + 1) % N]
    x = np.concatenate([S["spell"][j] for j in w]); a = int(rng.integers(0, len(x) - n)); return np.unique(x[a:a + n], return_inverse=True)[1]


def work(job):
    nm, S, order, n, rep, k = job; rng = np.random.default_rng([97, k, order, n, rep]); x = sample(S, order, n, rng); F, E = R.analyse(x, rng)
    return dict(source=nm, order=order, n=n, rep=rep, h=S["h"][order], A=len(np.unique(x)), F=F, E=E, **{"CTW": R.ctw_best(x), "Markov-BIC + JVHW": R.markov_jvhw(x)}, **XB.extra(x))


def fit_compositional(simdir, capjson, out):
    from lightgbm import LGBMRegressor
    from capacity import CONFIGS, SELECTED
    t = json.load(open(capjson)); best = SELECTED
    p = dict(TM.LGB); p.update(CONFIGS[best]); p["n_estimators"] = int(1.1 * t["results"][best]["best_iter"]); p["n_jobs"] = int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))
    F, E, H, M = TM.load(simdir, "train_*.npz"); keep = ~(np.nan_to_num(M["se"], nan=0.0) > 0.02); cen, _ = TM.center_idx(E[keep], H[keep]); X, m = TM.design(F[keep], E[keep], cen)
    d = dict(model=LGBMRegressor(random_state=0, **p).fit(X, H[keep] - m), cen=cen); pickle.dump(d, open(out, "wb")); return d


if __name__ == "__main__":
    workdir, cap, out = sys.argv[1:4]; f = os.path.join(workdir, "models", "compositional_prior.pkl")
    nine = pickle.load(open(f, "rb")) if os.path.exists(f) else fit_compositional(os.path.join(workdir, "simulated"), cap, f)
    jobs = [(nm, word_source(*get()), o, n, r, k) for k, (nm, get) in enumerate(CORPORA) for o in (0, 1) for n in LENS for r in range(3)]
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool: recs = list(pool.imap_unordered(work, jobs, chunksize=1))
    F, E = (np.array([r.pop(k) for r in recs]) for k in "FE"); A = np.array([r["A"] for r in recs], float); model = RatePFN(os.path.join(workdir, "models"))
    h, lo, hi = model.interval(F, E, A, 0.1); X, m = TM.design(F, E, nine["cen"]); h9 = np.clip(m + nine["model"].predict(X), 0, np.log(A))
    for i, r in enumerate(recs): r.update({"Rate-PFN": h[i], "lo": lo[i], "hi": hi[i], "compositional prior": h9[i], **{b: E[i, j] for j, b in enumerate(R.BASE)}})
    pickle.dump(recs, open(out, "wb"))
