"""Simulated sequences of the compositional family for the comparison of training priors.
Usage: python simulate_compositional.py OUTDIR"""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulate_sequences import job
from multiprocessing import Pool
if __name__ == "__main__":
    out = sys.argv[1]; jobs = [("train_compositional", 3000 + i, 500, "compositional", None, None, out) for i in range(9)] + [("heldout_compositional", 6000, 500, "compositional", None, None, out)]
    jobs += [("gridfam_compositional", 7900 + j, 40, "compositional", n, None, out) for j, n in enumerate((300, 1000, 3000, 10000, 30000))]
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool: pool.map(job, jobs, chunksize=1)
