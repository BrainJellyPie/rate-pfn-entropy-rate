"""Compare the eight-family prior with a prior that adds compositional (lexicon) processes, on the development suite
and on held-out simulated sequences. The test suite is not used.
Usage: python compare_priors.py BANKDIR EVALDIR CAPACITYJSON OUTJSON"""
import os, sys, json, pickle, numpy as np, pandas as pd
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_models as TM, analysis as AN
from capacity import CONFIGS
from multiprocessing import Pool

def fit(args):
    from lightgbm import LGBMRegressor
    name, X, y, p = args; return name, LGBMRegressor(random_state=0, **p).fit(X, y)

if __name__ == "__main__":
    bank, evd, tj, out = sys.argv[1:5]; t = json.load(open(tj)); best = os.environ.get("RATEPFN_CONFIG") or min(t["results"], key=lambda k: t["results"][k]["rmse"])
    p = dict(TM.LGB); p.update(CONFIGS[best]); p["n_estimators"] = int(1.1 * t["results"][best]["best_iter"])
    F, E, H, M = TM.load(bank, "train_*.npz"); keep = ~(np.nan_to_num(M["se"], nan=0.0) > 0.02); lex = M["kind"] == "lexicon"
    cen, _ = TM.centre_idx(E[keep], H[keep]); jobs = []
    for nm, rows in (("with lexicon", keep), ("without lexicon", keep & ~lex)):
        X, m = TM.design(F[rows], E[rows], cen); jobs.append((nm, X, H[rows] - m, p))
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool: models = dict(pool.map(fit, jobs))
    class Pz:
        def __init__(s, mdl): s.m = mdl; s.cen = cen
        def predict(s, F, E, A, name="main"):
            if name == "centre": return np.median(np.atleast_2d(E)[:, cen], axis=1)
            X, m = TM.design(np.atleast_2d(F), np.atleast_2d(E), cen); return np.clip(m + s.m.predict(X), 0, np.log(np.atleast_1d(A).astype(float)))
        def sigma(s, F, E): return np.ones(len(np.atleast_2d(F)))
    res = {"config": best, "params": p}
    Fh, Eh, Hh, Mh = TM.load(bank, "heldout_*.npz"); nl = Mh["kind"] != "lexicon"
    for nm, mdl in models.items():
        df, meta, _, _ = AN.prediction_table(os.path.join(evd, "dev.pkl"), Pz(mdl))
        ph = Pz(mdl).predict(Fh, Eh, Mh["A"])
        res[nm] = dict(dev_rmse=AN.rmse(df["Rate-PFN"] - df.h), dev_by_group=AN.summary(df, ["Rate-PFN"], "group")["Rate-PFN"].to_dict(),
                       dev_by_n=AN.summary(df, ["Rate-PFN"], "n")["Rate-PFN"].to_dict(), heldout_nonlex=AN.rmse(ph[nl] - Hh[nl]), heldout_lex=AN.rmse(ph[~nl] - Hh[~nl]))
        print(nm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[nm].items() if not isinstance(v, dict)}), flush=True)
        print("   by group:", {k: round(v, 3) for k, v in res[nm]["dev_by_group"].items()}, flush=True)
    json.dump(res, open(out, "w"), indent=1, default=float)
