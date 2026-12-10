"""Per-sequence neural language-model baselines on one replicate of an evaluation suite.
Usage: python run_lms.py EVALPKL OUTPKL {gru|tf} REP"""
import os, sys, time, pickle, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lmbase as LM

if __name__ == "__main__":
    src, out, kind, rep = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    recs = [r for r in pickle.load(open(src, "rb"))["recs"] if not r["skipped"] and r["rep"] == rep]
    done = pickle.load(open(out, "rb")) if os.path.exists(out) else {}
    t0 = time.time()
    for k, r in enumerate(sorted(recs, key=lambda r: (r["n"], r["source"]))):
        key = (r["source"], r["n"], r["rep"])
        if key in done: continue
        res = LM.lm_rate(r["x"].astype(np.int64), kind, seed=0); done[key] = res
        if (k + 1) % 10 == 0:
            pickle.dump(done, open(out, "wb")); print("%s %d/%d  %.0fs" % (kind, k + 1, len(recs), time.time() - t0), flush=True)
    pickle.dump(done, open(out, "wb")); print("%s done %d  %.0fs" % (kind, len(done), time.time() - t0))
