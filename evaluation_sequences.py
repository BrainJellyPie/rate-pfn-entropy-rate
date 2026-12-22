"""Sequences of the development or test sources with their features and classical estimates.
Usage: python evaluation_sequences.py {dev|test} OUTFILE REPLICATES"""
import os, sys, pickle, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ratelib as R, sources as SRC
from multiprocessing import Pool
LENS = (300, 1000, 3000, 10000, 30000)

def work(item):
    which, i, name, spec, h, n, rep = item; rng = np.random.default_rng([7 if which == "dev" else 11, i, n, rep])
    x = SRC.draw(spec, n, rng)
    if len(np.unique(x)) < 2: return dict(source=name, n=n, rep=rep, skipped=True)
    F, E = R.analyse(x, rng)
    out = dict(source=name, n=n, rep=rep, h=h, A=int(len(np.unique(x))), F=F, E=E, skipped=False)
    out["CTW"] = R.ctw_best(x)
    out["Markov-BIC + JVHW"] = R.markov_jvhw(x)
    out["x"] = x.astype(np.int16)
    return out

if __name__ == "__main__":
    which, outfile, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    sourcefile = outfile.replace(".pkl", "") + "_sources.pkl"
    if os.path.exists(sourcefile): sources = pickle.load(open(sourcefile, "rb"))
    else: sources = SRC.build_sources(which); pickle.dump(sources, open(sourcefile, "wb"))
    meta = {nm: dict(h=v[1], group=v[2], info=v[3]) for nm, v in sources.items()}
    items = [(which, i, nm, v[0], v[1], n, r) for i, (nm, v) in enumerate(sources.items()) for n in LENS for r in range(reps)]
    items.sort(key=lambda it: -it[5])
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool: recs = list(pool.imap_unordered(work, items, chunksize=1))
    pickle.dump(dict(meta=meta, recs=recs), open(outfile, "wb"))
