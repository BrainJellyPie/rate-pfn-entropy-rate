"""Simulated sequences for training, held-out simulated sequences and Markov chains by memory order and length.
Usage: python simulate_sequences.py OUTDIR"""
import os, sys, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ratelib as R
from multiprocessing import Pool

def save(path, F, E, H, M):
    keys = sorted({k for m in M for k in m})
    meta = {k: np.array([m.get(k, np.nan) if k != "kind" else m.get(k, "") for m in M]) for k in keys}
    np.savez_compressed(path, F=F, E=E, H=H, **{"meta_" + k: v for k, v in meta.items()})

def job(args):
    tag, seed, m, kind, n, order, out = args
    path = "%s/%s_%d.npz" % (out, tag, seed)
    if os.path.exists(path): return
    if order is None:
        F, E, H, M = R.make_batch(seed, m, kind, n)
    else:   # chains of a given memory order and length
        rng = np.random.default_rng(seed); Fs, Es, Hs, Ms = [], [], [], []
        while len(Hs) < m:
            if order <= 3:
                nxt, P, h, A = R.sample_source(rng, ["iid", "markov1", "markov2", "markov3"][order]); x = R._run(nxt, P, n, rng)
            else:
                ch, pi, h, A, k = R.sample_emp(rng)
                while k != order: ch, pi, h, A, k = R.sample_emp(rng)
                x = R.chain_sample(ch, pi, n, rng)
            if len(np.unique(x)) < 2: continue
            F, E = R.analyse(x, rng); Fs.append(F); Es.append(E); Hs.append(h); Ms.append(dict(kind="order%d" % order, n=n, order=order, A=len(np.unique(x))))
        F, E, H, M = np.array(Fs), np.array(Es), np.array(Hs), Ms
    save(path, F, E, H, M)

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); jobs = []
    for i in range(54): jobs.append(("train", 1000 + i, 500, None, None, None, out))          # 27,000 sequences for training
    for i in range(6): jobs.append(("heldout", 5000 + i, 500, None, None, None, out))         # 3,000 held-out sequences
    s = 7000
    for order in range(7):
        for n in (300, 1000, 3000, 10000, 30000):
            jobs.append(("grid", s, 40, None, n, order, out)); s += 1                          # 40 chains for each order and length
    for kind in ("uhmm", "nuhmm", "periodic"):
        for n in (300, 1000, 3000, 10000, 30000):
            jobs.append(("gridfam_" + kind, s, 40, kind, n, None, out)); s += 1               # 40 sequences for each family and length
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool: pool.map(job, jobs, chunksize=1)
