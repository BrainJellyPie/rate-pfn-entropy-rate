"""GRU language model and Rate-PFN on records of up to 300,000 symbols from three test sources.
Usage: python long_records.py WORKDIR OUTFILE"""
import os, sys, pickle, zlib, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sources as SRC, language_models as LM, ratelib as R
from ratepfn import RatePFN
from multiprocessing import Pool

SOURCES = ("English Edgeworth chars, order 3", "Korean jamo, order 4", "scikit-learn code, order 4")


PFN = None


def _init(mdir):
    global PFN; PFN = RatePFN(mdir)


def work(job):
    nm, spec, h, n, rep = job; x = SRC.draw(spec, n, np.random.default_rng([95, zlib.crc32(nm.encode()), n, rep])); r = LM.lm_rate(x, "gru", seed=rep, eval_every=100, warmup=2000)
    F, E = R.analyse(np.unique(x, return_inverse=True)[1], np.random.default_rng([96, rep, n])); est = PFN.interval(F, E, len(np.unique(x)), 0.1)
    return dict(source=nm, h=h, n=n, rep=rep, **{"Rate-PFN": float(est[0][0]), "lo": float(est[1][0]), "hi": float(est[2][0])}, **r)


if __name__ == "__main__":
    workdir, out = sys.argv[1:3]; S = pickle.load(open(os.path.join(workdir, "evaluation", "test_sources.pkl"), "rb"))
    jobs = [(nm, S[nm][0], S[nm][1], n, rep) for n in (300_000, 100_000, 30_000) for rep in range(2) for nm in SOURCES]
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1)), initializer=_init, initargs=(os.path.join(workdir, "models"),)) as pool:
        recs = list(pool.imap_unordered(work, jobs, chunksize=1))
    pickle.dump(recs, open(out, "wb"))
