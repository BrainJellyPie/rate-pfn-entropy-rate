"""Generate the compositional (lexicon) sequences used in the comparison of training priors.
Usage: python gen_compositional.py OUTDIR"""
import os, sys, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_bank import job
from multiprocessing import Pool
if __name__ == "__main__":
    out = sys.argv[1]; jobs = [("train_lex", 3000 + i, 500, "lexicon", None, None, out) for i in range(9)] + [("heldout_lex", 6000, 500, "lexicon", None, None, out)]
    jobs += [("gridfam_lexicon", 7900 + j, 40, "lexicon", n, None, out) for j, n in enumerate((300, 1000, 3000, 10000, 30000))]
    t0 = time.time()
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool:
        for path, sec in pool.imap_unordered(job, jobs): print("%-40s %.0fs (elapsed %.0fs)" % (os.path.basename(path), sec, time.time() - t0), flush=True)
