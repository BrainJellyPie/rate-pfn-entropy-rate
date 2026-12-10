"""Choose the capacity of the corrector on a validation split of the simulated training sequences (no evaluation source is used).
Usage: python capacity.py BANKDIR OUTJSON"""
import os, sys, json, time, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from train_models import load, centre_idx, design
from multiprocessing import Pool

CONFIGS = {"L31": dict(num_leaves=31, min_child_samples=20, colsample_bytree=0.7),
           "L63": dict(num_leaves=63, min_child_samples=20, colsample_bytree=0.7),
           "L127": dict(num_leaves=127, min_child_samples=40, colsample_bytree=0.7)}

def run(args):
    import lightgbm as lgb
    name, Xtr, ytr, Xva, yva = args; t = time.time(); p = dict(n_estimators=6000, learning_rate=0.02, subsample=0.8, subsample_freq=1, verbose=-1, n_jobs=1, random_state=0, **CONFIGS[name])
    m = lgb.LGBMRegressor(**p).fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="l2", callbacks=[lgb.early_stopping(150, verbose=False)])
    pr = m.predict(Xva, num_iteration=m.best_iteration_); return name, dict(best_iter=int(m.best_iteration_), rmse=float(np.sqrt(np.mean((pr - yva) ** 2))), sec=time.time() - t)

if __name__ == "__main__":
    bank, out = sys.argv[1:3]; F, E, H, M = load(bank, "train_*.npz"); ch = M["chunk"]
    va = np.isin(ch, [1050, 1051, 1052, 1053, 3008]); cen, _ = centre_idx(E[~va], H[~va])
    Xtr, mtr = design(F[~va], E[~va], cen); Xva, mva = design(F[va], E[va], cen)
    jobs = [(k, Xtr, H[~va] - mtr, Xva, H[va] - mva) for k in CONFIGS]; res = {}
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool:
        for k, r in pool.imap_unordered(run, jobs): res[k] = r; print(k, r, flush=True)
    json.dump(dict(results=res, n_train=int((~va).sum()), n_val=int(va.sum())), open(out, "w"), indent=1)
