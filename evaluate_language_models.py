"""Language-model baselines on the first replicate of the test sequences.
Usage: python evaluate_language_models.py EVALPKL OUTPREFIX   (writes OUTPREFIX_gru.pkl and OUTPREFIX_tf.pkl)"""
import os, sys, pickle, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool


def work(item):
    import language_models as LM
    kind, key, x = item; return kind, key, LM.lm_rate(x.astype(np.int64), kind, seed=0)


if __name__ == "__main__":
    source, prefix = sys.argv[1:3]; recs = [r for r in pickle.load(open(source, "rb"))["recs"] if not r["skipped"] and r["rep"] == 0]; out = {"gru": {}, "tf": {}}
    items = [(kind, (r["source"], r["n"], r["rep"]), r["x"]) for kind in out for r in sorted(recs, key=lambda r: (r["n"], r["source"]))]
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool:
        for kind, key, res in pool.imap_unordered(work, items, chunksize=1): out[kind][key] = res
    for kind in out: pickle.dump(out[kind], open("%s_%s.pkl" % (prefix, kind), "wb"))
