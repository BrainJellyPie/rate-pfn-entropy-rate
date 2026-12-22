"""Estimates for the logistic map, a change of source, sequences of up to 100,000 symbols and raw corpora.
Usage: python applications.py {bifurcation|source_change|convergence|raw_excerpts} MODELDIR SOURCESPKL OUTFILE"""
import os, sys, pickle, zlib, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ratelib as R, sources as SRC
from ratepfn import RatePFN
from multiprocessing import Pool

PFN = None
def _init(mdir):
    global PFN; PFN = RatePFN(mdir)

def estimate_all(x, rng):
    F, E = R.analyse(x, rng); A = len(np.unique(x)); h, lo, hi = PFN.interval(F, E, A, 0.1)
    out = dict(pfn=float(h[0]), lo=float(lo[0]), hi=float(hi[0]), A=A, n=len(x))
    for i, b in enumerate(R.BASE): out[b] = float(E[i])
    out["CTW"] = R.ctw_best(x); out["Markov-BIC + JVHW"] = R.markov_jvhw(x)
    return out

# ---------------------------------------------------------------- bifurcation diagram of the logistic map
def _map_job(args):
    r, n, seed = args; rng = np.random.default_rng(seed); x = SRC.draw(("logistic", r), n, rng)
    if len(np.unique(x)) < 2: return dict(r=r, n=n, skipped=True)
    o = estimate_all(x, rng); o.update(r=r, skipped=False); return o

def bifurcation(mdir, out):
    rs = np.round(np.linspace(3.5, 4.0, 201), 6); xs = np.full(len(rs), 0.4); lam = np.zeros(len(rs))
    for _ in range(3000): xs = rs * xs * (1 - xs)
    att = np.zeros((len(rs), 300)); steps = 600_000
    for t in range(steps):
        lam += np.log(np.abs(rs * (1 - 2 * xs)) + 1e-300); xs = rs * xs * (1 - xs)
        if t < 300: att[:, t] = xs
    lam /= steps
    jobs = [(float(r), n, 100 + i + 1000 * j) for j, n in enumerate((1000, 10000)) for i, r in enumerate(rs)]
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1)), initializer=_init, initargs=(mdir,)) as pool: recs = pool.map(_map_job, jobs, chunksize=4)
    pickle.dump(dict(r=rs, lyap=lam, attractor=att, recs=recs), open(out, "wb"))

# ---------------------------------------------------------------- five sources at lengths from 300 to 100,000 symbols
CONV_SOURCES = ["English Edgeworth chars, order 3", "Korean jamo, order 4", "large HMM 3 (21 states, 8 symbols)", "semi-Markov, 2 symbols, zeta(2.3) runs", "logistic map r=3.900"]
CONV_N = (300, 600, 1000, 2000, 3000, 6000, 10000, 20000, 30000, 60000, 100000)
def _length_job(args):
    name, spec, h, n, rep = args; rng = np.random.default_rng([31, zlib.crc32(name.encode()), n, rep]); x = SRC.draw(spec, n, rng)
    if len(np.unique(x)) < 2: return dict(source=name, n=n, rep=rep, skipped=True)
    o = estimate_all(x, rng); o.update(source=name, h=h, rep=rep, skipped=False); return o

def convergence(mdir, sourcefile, out, reps=8):
    S = pickle.load(open(sourcefile, "rb")); jobs = [(nm, S[nm][0], S[nm][1], n, r) for nm in CONV_SOURCES for n in CONV_N for r in range(reps)]
    jobs.sort(key=lambda j: -j[3])
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1)), initializer=_init, initargs=(mdir,)) as pool: recs = pool.map(_length_job, jobs, chunksize=1)
    pickle.dump(dict(recs=recs, sources=CONV_SOURCES, n=CONV_N), open(out, "wb"))

# ---------------------------------------------------------------- raw corpora, whose entropy rates are unknown
def real_corpora():
    C = {}
    C["English (Edgeworth)"] = SRC.letters27(SRC.gutenberg("edgeworth-parents"))
    C["English (KJV Bible)"] = SRC.letters27(SRC.gutenberg("bible-kjv"))
    for lang in ("french", "german", "finnish", "greek", "spanish", "italian"): C[lang.capitalize()] = SRC.alpha_text(SRC.europarl(lang))
    C["Korean (jamo)"] = SRC.korean_jamo()
    C["E. coli DNA"] = SRC.dna("ecoli_NC_000913.fa"); C["B. subtilis DNA"] = SRC.dna("bsub_NC_000964.fa")
    C["E. coli proteome"] = SRC.protein("ecoli_proteins.faa")
    C["Python code (pandas)"] = SRC.code_chars("pandas"); C["Python code (matplotlib)"] = SRC.code_chars("matplotlib")
    C["Bach soprano intervals"] = SRC.jsb(0, intervals=True)
    return C

def excerpt_starts(N, n=30000, m=3):
    """Start positions of m excerpts of length n at equal distances in the second half of a corpus of N symbols."""
    return [int(N / 2 + (e + 0.5) * (N / 2 - n) / m) for e in range(m)]

def _excerpt_job(args):
    import language_models as LM
    name, x, ex, n_full_ppmd = args; rng = np.random.default_rng([41, ex, len(x)])
    o = estimate_all(x, rng); o.update(source=name, excerpt=ex)
    if ex == 0: o["GRU LM"] = LM.lm_rate(x, "gru", seed=0)["rate"]; o["Transformer LM"] = LM.lm_rate(x, "tf", seed=0)["rate"]     # language models on the first excerpt
    else: o["GRU LM"] = o["Transformer LM"] = np.nan
    o["PPMd full corpus"] = n_full_ppmd; return o

def raw_excerpts(mdir, out, n=30000, excerpts=3):
    C = real_corpora(); jobs = []
    for nm, seq in C.items():
        _, s = np.unique(seq, return_inverse=True); data = R.to_bytes(R.canon(s))
        full = min(R.ppmd_rates(data, len(s), (4, 6, 8, 12, 16)))            # PPMd code length of the whole corpus
        for ex, off in enumerate(excerpt_starts(len(s), n, excerpts)): jobs.append((nm, s[off:off + n].astype(np.int64), ex, full))
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1)), initializer=_init, initargs=(mdir,)) as pool: recs = pool.map(_excerpt_job, jobs, chunksize=1)
    pickle.dump(dict(recs=recs, sizes={k: len(v) for k, v in C.items()}), open(out, "wb"))

# ---------------------------------------------------------------- change of source, estimated in sliding windows
SOURCE_CHANGE = ["Bach soprano intervals, order 1", "English Edgeworth chars, order 3", "logistic map r=3.650", "E. coli proteome, order 1", "semi-Markov, 3 symbols, Poisson(4) runs"]
def _window_job(args):
    seq, a, w = args; rng = np.random.default_rng([51, a]); x = seq[a:a + w]; o = estimate_all(x, rng); o.update(start=a); return o

def source_change(mdir, sourcefile, out, seg=6000, w=2000, step=200):
    S = pickle.load(open(sourcefile, "rb")); rng = np.random.default_rng(61); parts, true_rate, off = [], [], 0
    for nm in SOURCE_CHANGE:
        x = SRC.draw(S[nm][0], seg, rng); parts.append(x + off); off += int(x.max()) + 1; true_rate.append(S[nm][1])
    seq = np.concatenate(parts); jobs = [(seq, a, w) for a in range(0, len(seq) - w + 1, step)]
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1)), initializer=_init, initargs=(mdir,)) as pool: recs = pool.map(_window_job, jobs, chunksize=2)
    pickle.dump(dict(recs=recs, names=SOURCE_CHANGE, true_rate=true_rate, seg=seg, w=w), open(out, "wb"))

if __name__ == "__main__":
    what, mdir, sources, out = sys.argv[1:5]
    if what == "bifurcation": bifurcation(mdir, out)
    elif what == "convergence": convergence(mdir, sources, out)
    elif what == "raw_excerpts": raw_excerpts(mdir, out)
    elif what == "source_change": source_change(mdir, sources, out)
