"""Draw the evaluation sequences of a suite and compute every estimator input that does not need a trained model.
Usage: python eval_suite.py {dev|test} OUTFILE REPS
Per sequence: invariant features and classical estimates (ratelib.analyse), CTW (best of three
leaf priors), Markov-BIC + per-context JVHW. The sequences are stored for the language-model baselines."""
import os, sys, time, pickle, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ratelib as R, sources as SRC
from multiprocessing import Pool
LENS = (300, 1000, 3000, 10000, 30000)

def work(item):
    which, i, name, spec, h, n, rep = item; rng = np.random.default_rng([7 if which == "dev" else 11, i, n, rep])
    x = SRC.draw(spec, n, rng)
    if len(np.unique(x)) < 2: return dict(source=name, n=n, rep=rep, skipped=True)
    t = time.time(); F, E = R.analyse(x, rng); t3 = time.time() - t
    out = dict(source=name, n=n, rep=rep, h=h, A=int(len(np.unique(x))), F=F, E=E, sec_features=t3, skipped=False)
    t = time.time(); out["CTW"] = R.ctw_best(x); out["sec_ctw"] = time.time() - t
    out["Markov-BIC + JVHW"] = R.markov_jvhw(x)
    out["x"] = x.astype(np.int16)
    return out

if __name__ == "__main__":
    which, outfile, reps = sys.argv[1], sys.argv[2], int(sys.argv[3]); t0 = time.time()
    cache = outfile.replace(".pkl", "") + "_suite.pkl"
    if os.path.exists(cache): suite = pickle.load(open(cache, "rb"))
    else: suite = SRC.build_suite(which); pickle.dump(suite, open(cache, "wb"))
    print("suite %s: %d sources ready in %.0fs" % (which, len(suite), time.time() - t0), flush=True)
    meta = {nm: dict(h=v[1], group=v[2], info=v[3]) for nm, v in suite.items()}
    items = [(which, i, nm, v[0], v[1], n, r) for i, (nm, v) in enumerate(suite.items()) for n in LENS for r in range(reps)]
    items.sort(key=lambda it: -it[5])     # long sequences first for load balance
    recs = []
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool:
        for k, rec in enumerate(pool.imap_unordered(work, items, chunksize=1)):
            recs.append(rec)
            if (k + 1) % 25 == 0: print("  %d/%d  %.0fs" % (k + 1, len(items), time.time() - t0), flush=True)
    pickle.dump(dict(meta=meta, recs=recs), open(outfile, "wb")); print("saved %s (%d records) %.0fs" % (outfile, len(recs), time.time() - t0))
