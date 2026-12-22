"""Raw corpora against a reference code length, and the test sources at 100,000 and 300,000 symbols.
Usage: python raw_corpora.py {reference|tightness|halves|learning|languages|prefixes|long|longest} WORKDIR OUTFILE

reference   code length of each corpus excerpt under a context-mixing compressor that has first coded all preceding text of the corpus
tightness   the same compressor on 1,030,000 symbols from six test sources, code length of the last 30,000 symbols
halves      code length of the second half of each European language corpus after the compressor has processed the first half
learning    code length of the same 150,000 symbols of each European language after the compressor has processed texts of increasing length
languages   60 non-overlapping excerpts of 30,000 symbols from each of the six European languages
prefixes    estimates on the first 300 to 30,000 symbols of the excerpts of the first item
long        all 50 test sources at 100,000 symbols, three sequences for each source
longest     all 50 test sources at 300,000 symbols, one sequence for each source"""
import os, sys, pickle, subprocess, tempfile, zlib, numpy as np
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ratelib as R, sources as SRC, applications, reference_estimators as XB
from ratepfn import RatePFN
from multiprocessing import Pool

LANGUAGES = ("French", "German", "Finnish", "Greek", "Spanish", "Italian")
PFN = None


def _init(mdir):
    global PFN; PFN = RatePFN(mdir)


def build(folder):
    """Compile the two compressors into the given folder."""
    for f in ("context_mixing", "context_mixing_dna"):
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-o", os.path.join(folder, f), os.path.join(HERE, f + ".c"), "-lm"], check=True)


def code_length(x, first, folder, dna=False, space=None):
    """Mean code length in nats per symbol from position first to the end of x. The word models use the symbol space as the end of a word."""
    space = int(np.argmax(np.bincount(x))) if space is None else space
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f: np.asarray(x, np.uint8).tofile(f)
    args = [os.path.join(folder, "context_mixing_dna"), f.name, str(first)] if dna else \
           [os.path.join(folder, "context_mixing"), f.name, str(int(max(x)) + 1), str(space), str(first)]
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout.split(); os.remove(f.name); return float(out[2])


def corpora():
    return {nm: np.unique(np.asarray(x), return_inverse=True)[1] for nm, x in applications.real_corpora().items()}


def spaces():
    """Symbol of the blank in each corpus with words."""
    S = {nm: SRC.alpha_text(SRC.europarl(nm.lower()), mark=32) for nm in LANGUAGES}; S["Korean (jamo)"] = SRC.korean_jamo(mark=32)
    for p in ("pandas", "matplotlib"): S["Python code (%s)" % p] = SRC.code_chars(p, mark=32)
    return {"English (Edgeworth)": 0, "English (KJV Bible)": 0, **{nm: int(np.searchsorted(np.unique(x), c)) for nm, (x, c) in S.items()}}


def estimates(x, rng):
    F, E = R.analyse(x.astype(np.int64), rng); h, lo, hi = PFN.interval(F, E, len(np.unique(x)), 0.1)
    return {"Rate-PFN": float(h[0]), "lo": float(lo[0]), "hi": float(hi[0]), "NSB k=3": float(XB.block_ests(x, 4)[1][3]), **{b: float(E[i]) for i, b in enumerate(R.BASE)}}


def _reference(job):
    nm, s, ex, off, n, folder, space = job; return dict(source=nm, excerpt=ex, offset=off, reference=code_length(s[:off + n], off, folder, "DNA" in nm, space))


def reference(n=30000):
    folder = tempfile.mkdtemp(); build(folder); W = spaces(); jobs = [(nm, s, ex, off, n, folder, W.get(nm)) for nm, s in corpora().items() for ex, off in enumerate(applications.excerpt_starts(len(s), n))]
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool: return pool.map(_reference, jobs, chunksize=1)


def tightness(workdir):
    folder = tempfile.mkdtemp(); build(folder); S = pickle.load(open(os.path.join(workdir, "evaluation", "test_sources.pkl"), "rb")); out = []
    for nm in ("English Edgeworth chars, order 3", "Korean jamo, order 4", "English Austen (Persuasion) chars, order 1", "E. coli proteome, order 1", "large HMM 3 (21 states, 8 symbols)", "E. coli DNA, order 6"):
        x = SRC.draw(S[nm][0], 1_030_000, np.random.default_rng([94, zlib.crc32(nm.encode())])); x = np.unique(x, return_inverse=True)[1]
        out.append(dict(source=nm, h=S[nm][1], reference=code_length(x, 1_000_000, folder, dna="DNA" in nm)))
    return out


def halves():
    folder = tempfile.mkdtemp(); build(folder); C = corpora(); W = spaces(); return [dict(source=nm, reference=code_length(C[nm], len(C[nm]) // 2, folder, space=W[nm])) for nm in LANGUAGES]


def learning(n=150_000):
    folder = tempfile.mkdtemp(); build(folder); C = corpora(); W = spaces(); out = []
    for nm in LANGUAGES:
        s = C[nm]; h = len(s) // 2
        for part in (32, 16, 8, 4, 2, 1): m = h // part; out.append(dict(source=nm, learned=m, part=part, reference=code_length(s[h - m:h + n], m, folder, space=W[nm])))
    return out


def _segment(job):
    nm, x, tag, seed = job; return dict(source=nm, n=len(x), **tag, **estimates(x, np.random.default_rng(seed)))


def _sample(job):
    nm, spec, h, group, n, rep = job; rng = np.random.default_rng([91, zlib.crc32(nm.encode()), n, rep]); x = SRC.draw(spec, n, rng)
    if len(np.unique(x)) < 2: return None
    x = np.unique(x, return_inverse=True)[1]; e = estimates(x, rng); more = XB.extra(x)
    return dict(source=nm, h=h, group=group, n=n, rep=rep, **e, **{"CTW": R.ctw_best(x), "Markov-BIC + JVHW": R.markov_jvhw(x), "Grassberger k=2": float(more["Grassberger k=2"]), "Hilberg extrapolation": more["Hilberg extrapolation"]})


def run(what, workdir):
    if what == "reference": return reference()
    if what == "tightness": return tightness(workdir)
    if what == "halves": return halves()
    if what == "learning": return learning()
    if what in ("long", "longest"):
        S = pickle.load(open(os.path.join(workdir, "evaluation", "test_sources.pkl"), "rb")); fn = _sample
        n, reps = (100_000, 3) if what == "long" else (300_000, 1); jobs = [(nm, v[0], v[1], v[2], n, rep) for nm, v in S.items() for rep in range(reps)]
    else:
        C = corpora(); fn = _segment; jobs = []
        if what == "languages":
            for nm in LANGUAGES:
                s = C[nm]; jobs += [(nm, s[int((e + 0.5) * len(s) / 60) - 15_000:][:30_000], dict(excerpt=e), [92, e]) for e in range(60)]
        else:
            for nm, s in C.items():
                for e, a in enumerate(applications.excerpt_starts(len(s))):
                    for n in (300, 1000, 3000, 10_000, 30_000): jobs.append((nm, np.unique(s[a:a + n], return_inverse=True)[1], dict(excerpt=e), [41, e, n]))
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1)), initializer=_init, initargs=(os.path.join(workdir, "models"),)) as pool:
        return [r for r in pool.imap_unordered(fn, jobs, chunksize=1) if r is not None]


if __name__ == "__main__":
    what, workdir, out = sys.argv[1:4]; recs = run(what, workdir)
    pickle.dump(recs, open(out, "wb"))
