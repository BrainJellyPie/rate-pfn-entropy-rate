"""Prior with eight process families against a prior with compositional processes as a ninth family, on the development set and on
held-out simulated sequences.
Usage: python compare_priors.py SIMDIR EVALDIR CAPACITYJSON OUTJSON"""
import os, sys, json, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_models as TM, metrics as AN
from capacity import CONFIGS, SELECTED
from multiprocessing import Pool

def fit(args):
    from lightgbm import LGBMRegressor
    name, X, y, p = args; return name, LGBMRegressor(random_state=0, **p).fit(X, y)

if __name__ == "__main__":
    simdir, evd, tj, out = sys.argv[1:5]; t = json.load(open(tj)); best = SELECTED
    p = dict(TM.LGB); p.update(CONFIGS[best]); p["n_estimators"] = int(1.1 * t["results"][best]["best_iter"])
    F, E, H, M = TM.load(simdir, "train_*.npz"); keep = ~(np.nan_to_num(M["se"], nan=0.0) > 0.02); compositional = M["kind"] == "compositional"
    cen, _ = TM.center_idx(E[keep], H[keep]); jobs = []
    for nm, rows in (("nine families", keep), ("eight families", keep & ~compositional)):
        X, m = TM.design(F[rows], E[rows], cen); jobs.append((nm, X, H[rows] - m, p))
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool: models = dict(pool.map(fit, jobs))
    class Corrector:                                                             # the interface of RatePFN for one fitted model
        def __init__(s, mdl): s.m = mdl; s.cen = cen
        def predict(s, F, E, A, name="main"):
            if name == "center": return np.median(np.atleast_2d(E)[:, cen], axis=1)
            X, m = TM.design(np.atleast_2d(F), np.atleast_2d(E), cen); return np.clip(m + s.m.predict(X), 0, np.log(np.atleast_1d(A).astype(float)))
        def sigma(s, F, E): return np.ones(len(np.atleast_2d(F)))
    res = {"config": best, "params": p}
    Fh, Eh, Hh, Mh = TM.load(simdir, "heldout_*.npz"); eight = Mh["kind"] != "compositional"
    for nm, mdl in models.items():
        df, meta, _, _ = AN.prediction_table(os.path.join(evd, "dev.pkl"), Corrector(mdl))
        ph = Corrector(mdl).predict(Fh, Eh, Mh["A"])
        res[nm] = dict(dev_rmse=AN.rmse(df["Rate-PFN"] - df.h), dev_by_group=AN.summary(df, ["Rate-PFN"], "group")["Rate-PFN"].to_dict(),
                       dev_by_n=AN.summary(df, ["Rate-PFN"], "n")["Rate-PFN"].to_dict(), heldout_eight_families=AN.rmse(ph[eight] - Hh[eight]), heldout_compositional=AN.rmse(ph[~eight] - Hh[~eight]))
    json.dump(res, open(out, "w"), indent=1, default=float)
