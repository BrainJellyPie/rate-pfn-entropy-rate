"""Generate the synthetic task bank (training chunks, held-out prior tasks, and the order x length phase grid).
Usage: python gen_bank.py OUTDIR  (writes one .npz per chunk; existing chunks are skipped)"""
import os, sys, time, numpy as np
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
    if os.path.exists(path): return path, 0.0
    t = time.time()
    if order is None:
        F, E, H, M = R.make_batch(seed, m, kind, n)
    else:   # phase grid: a fixed memory order k and length n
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
    save(path, F, E, H, M); return path, time.time() - t

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); jobs = []
    for i in range(54): jobs.append(("train", 1000 + i, 500, None, None, None, out))          # 27,000 training tasks
    for i in range(6): jobs.append(("heldout", 5000 + i, 500, None, None, None, out))         # 3,000 held-out prior tasks
    s = 7000
    for order in range(7):
        for n in (300, 1000, 3000, 10000, 30000):
            jobs.append(("grid", s, 40, None, n, order, out)); s += 1                          # 1,400 phase-grid tasks
    for kind in ("uhmm", "nuhmm", "periodic"):
        for n in (300, 1000, 3000, 10000, 30000):
            jobs.append(("gridfam_" + kind, s, 40, kind, n, None, out)); s += 1               # 600 family-grid tasks
    t0 = time.time(); done = 0
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool:
        for path, sec in pool.imap_unordered(job, jobs):
            done += 1; print("%3d/%d %-40s %.0fs  (elapsed %.0fs)" % (done, len(jobs), os.path.basename(path), sec, time.time() - t0), flush=True)
