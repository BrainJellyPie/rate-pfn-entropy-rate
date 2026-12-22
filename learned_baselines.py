"""Learned baselines trained on the same simulated sequences as Rate-PFN.
A selector predicts which of the 17 classical estimates lies closest to h, and a regression corrects CWJ k=3 from
ln n, ln A and the CWJ k=3 estimate. Both are evaluated on the test, development and held-out simulated sequences.
Usage: python learned_baselines.py SIMDIR MODELDIR EVALDIR RESULTSDIR"""
import os, sys, json, pickle, numpy as np, pandas as pd
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lightgbm as lgb
from train_models import load, design

CWJ3 = 7          # column of CWJ k=3 among the 17 classical estimates

if __name__ == "__main__":
    SIMDIR, MDIR, EVD, RD = sys.argv[1:5]
    F, E, H, M = load(SIMDIR, "train_*.npz")
    keep = ~(np.nan_to_num(M.get("se", np.zeros(len(H))), nan=0.0) > 0.02) & (M["kind"] != "compositional")
    F, E, H = F[keep], E[keep], H[keep]
    cen = pickle.load(open(os.path.join(MDIR, "ratepfn_models.pkl"), "rb"))["cen"]
    X, _ = design(F, E, cen)
    y = np.abs(np.where(np.isfinite(E), E, 1e9) - H[:, None]).argmin(1)
    va = np.random.default_rng(0).random(len(H)) < 0.1
    sel = lgb.LGBMClassifier(objective="multiclass", n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=40,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=1)
    sel.fit(X[~va], y[~va], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
    Z = np.c_[F[:, 0], F[:, 1], E[:, CWJ3]]
    cor = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=40, verbose=-1, n_jobs=1)
    cor.fit(Z[~va], (H - E[:, CWJ3])[~va], eval_set=[(Z[va], (H - E[:, CWJ3])[va])], callbacks=[lgb.early_stopping(100, verbose=False)])

    def apply(F_, E_, A_):
        X_, _ = design(F_, E_, cen); c = sel.predict(X_)
        Es = np.where(np.isfinite(E_), E_, np.nanmedian(E_[:, cen], axis=1)[:, None])
        s = Es[np.arange(len(c)), c]; k = E_[:, CWJ3] + cor.predict(np.c_[F_[:, 0], F_[:, 1], E_[:, CWJ3]])
        return np.clip(s, 0, np.log(A_)), np.clip(k, 0, np.log(A_))

    rmse = lambda p, h: float(np.sqrt(np.mean((p - h) ** 2))); res = {}
    for which in ("test", "dev"):
        recs = [r for r in pickle.load(open(os.path.join(EVD, which + ".pkl"), "rb"))["recs"] if not r["skipped"]]
        F_ = np.array([r["F"] for r in recs]); E_ = np.array([r["E"] for r in recs]); A_ = np.array([r["A"] for r in recs], float); h_ = np.array([r["h"] for r in recs])
        s, k = apply(F_, E_, A_); res[which] = dict(selector=rmse(s, h_), cwj3_corrected=rmse(k, h_))
        pd.DataFrame(dict(source=[r["source"] for r in recs], n=[r["n"] for r in recs], rep=[r["rep"] for r in recs], h=h_, selector=s, cwj3_corrected=k)
                     ).to_csv(os.path.join(RD, "predictions_%s_learned_baselines.csv" % which), index=False)
    Fh, Eh, Hh, Mh = load(SIMDIR, "heldout_5*.npz")
    s, k = apply(Fh, Eh, Mh["A"].astype(float)); res["heldout_all"] = dict(selector=rmse(s, Hh), cwj3_corrected=rmse(k, Hh), n=len(Hh))
    json.dump(res, open(os.path.join(RD, "learned_baselines.json"), "w"), indent=1)
