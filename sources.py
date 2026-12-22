"""Evaluation sources with known entropy rates.

Markov chains fitted to public corpora (texts, Korean jamo, DNA, proteins, source code and Bach chorales), non-unifilar hidden
Markov models, semi-Markov and renewal processes, logistic and sine maps recorded through a generating partition, whose rate is the
positive Lyapunov exponent, and deterministic sequences with zero entropy rate.
"""
import numpy as np, re, zipfile, json, os, math, unicodedata, glob, importlib
from scipy.special import zeta
import ratelib as R

PD = os.environ.get("RATEPFN_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))

# ------------------------------------------------------------------ corpora as symbol sequences
def letters27(text):
    t = re.sub(r"[^a-z]+", " ", text.lower()); a = np.frombuffer(t.encode("ascii"), np.uint8).astype(np.int64); return np.where(a == 32, 0, a - 96)

def top_symbols(arr, top, mark=None):
    """Keep the top-1 most frequent values as their own symbols, map the rest to one 'other' symbol. With mark, also return the symbol of that value."""
    arr = np.asarray(arr); u, c = np.unique(arr, return_counts=True); keep = u[np.argsort(-c)[: top - 1]]
    lut = {v: i + 1 for i, v in enumerate(keep)}; out = np.array([lut.get(v, 0) for v in arr.tolist()], np.int64); return out if mark is None else (out, lut[mark])

def alpha_text(text, top=40, mark=None):
    t = "".join(ch if ch.isalpha() else " " for ch in text.lower()); t = re.sub(r" +", " ", t)
    return top_symbols(np.frombuffer(t.encode("utf-32-le"), np.uint32).astype(np.int64), top, mark)

def gutenberg(name):
    z = zipfile.ZipFile(PD + "/gutenberg.zip"); return z.read("gutenberg/%s.txt" % name).decode("latin-1")

def europarl(lang, maxchars=3_000_000):
    z = zipfile.ZipFile(PD + "/europarl_raw.zip"); out = []; tot = 0
    for nm in sorted(n for n in z.namelist() if n.startswith("europarl_raw/%s/" % lang) and not n.endswith("/")):
        s = z.read(nm).decode("utf-8", errors="ignore"); s = re.sub(r"<[^>]*>", " ", s); out.append(s); tot += len(s)
        if tot > maxchars: break
    return "".join(out)

def korean_jamo(top=50, mark=None):
    lines = open(PD + "/nsmc_ratings_test.txt", encoding="utf-8").read().split("\n")[1:]
    txt = " ".join(l.split("\t")[1] for l in lines if l.count("\t") == 2)
    d = unicodedata.normalize("NFD", txt); d = "".join(ch if 0x1100 <= ord(ch) <= 0x11FF else " " for ch in d); d = re.sub(r" +", " ", d)
    return top_symbols(np.frombuffer(d.encode("utf-32-le"), np.uint32).astype(np.int64), top, mark)

def korean_syllables_text():
    lines = open(PD + "/nsmc_ratings_test.txt", encoding="utf-8").read().split("\n")[1:]
    return " ".join(l.split("\t")[1] for l in lines if l.count("\t") == 2)

def fasta(fn):
    seqs, cur = [], []
    for line in open(PD + "/" + fn):
        if line.startswith(">"):
            if cur: seqs.append("".join(cur)); cur = []
        else: cur.append(line.strip())
    if cur: seqs.append("".join(cur))
    return seqs

def dna(fn):
    s = "".join(fasta(fn)).upper(); a = np.frombuffer(s.encode("ascii"), np.uint8); keep = np.isin(a, np.frombuffer(b"ACGT", np.uint8))
    return np.searchsorted(np.frombuffer(b"ACGT", np.uint8), a[keep]).astype(np.int64)

def protein(fn):
    s = "*".join(fasta(fn)); return top_symbols(np.frombuffer(s.encode("ascii"), np.uint8).astype(np.int64), 21)

def code_chars(pkg, top=60, maxbytes=4_000_000, mark=None):
    mod = importlib.import_module(pkg); root = os.path.dirname(mod.__file__); txt = []; tot = 0
    for f in sorted(glob.glob(root + "/**/*.py", recursive=True)):
        s = open(f, encoding="utf8", errors="ignore").read(); txt.append(s); tot += len(s)
        if tot > maxbytes: break
    b = np.frombuffer("\n".join(txt).encode("utf8", errors="ignore"), np.uint8).astype(np.int64); return top_symbols(b, top, mark)

def jsb(voice, intervals=False):
    J = json.load(open(PD + "/jsb16.json")); v = []
    for split in ("train", "valid", "test"):
        for pc in J[split]:
            a = np.array([r[voice] if len(r) > voice else np.nan for r in pc], dtype=float)
            a = np.where(np.isfinite(a), a, np.nan)
            if intervals:
                d = np.diff(a); d = np.where(np.isfinite(d), np.clip(d, -12, 12), 99); v += d.astype(int).tolist() + [100]
            else:
                v += np.where(np.isfinite(a), a, 0).astype(int).tolist() + [-1]
    return np.array(v, np.int64)

def chain_src(sym, k):
    _, s = np.unique(sym, return_inverse=True); A = int(s.max()) + 1; ch = R.emp_chain(s, k, A); pi = R.chain_stationary(ch)
    return ("chain", ch, pi), R.chain_rate(ch, pi)

# ------------------------------------------------------------------ processes from classes absent from the training families
def zeta_entropy(g, dmax=10 ** 7):
    """H(D) and E[D] for D ~ zeta(g) on {1,2,...} (numpy's Generator.zipf distribution)."""
    Z = zeta(g); H = 0.0
    for a in range(1, dmax, 10 ** 6):
        d = np.arange(a, min(a + 10 ** 6, dmax), dtype=float); p = d ** (-g) / Z; H -= (p * np.log(p)).sum()
    return float(H), float(zeta(g - 1) / Z)

def pois_entropy(lam):
    from scipy.stats import poisson
    k = np.arange(0, int(lam * 10 + 60)); p = poisson.pmf(k, lam); p = p[p > 0]; return float(-(p * np.log(p)).sum()), 1.0 + lam

def semimarkov(rng, A, dur):
    """Runs of symbols; next symbol from an embedded chain without self-loops, run length from `dur`.
    dur = ('zeta', g) or ('pois', lam). Rate = (H_embedded + H(D)) / E[D] (renewal-reward)."""
    if A == 2: J = np.array([[0.0, 1.0], [1.0, 0.0]])
    else:
        J = rng.dirichlet(np.full(A - 1, 0.7), size=A); J = np.array([np.insert(J[i], i, 0.0) for i in range(A)])
    w, V = np.linalg.eig(J.T); piJ = np.abs(np.real(V[:, np.argmin(np.abs(w - 1))])); piJ /= piJ.sum()
    HJ = float(sum(piJ[i] * -(J[i][J[i] > 0] * np.log(J[i][J[i] > 0])).sum() for i in range(A)))
    HD, ED = zeta_entropy(dur[1]) if dur[0] == "zeta" else pois_entropy(dur[1])
    return ("semimarkov", J, dur), (HJ + HD) / ED

def renewal(g):
    HD, ED = zeta_entropy(g); return ("renewal", g), HD / ED

def _durations(dur, m, rng):
    return rng.zipf(dur[1], m) if dur[0] == "zeta" else 1 + rng.poisson(dur[1], m)

def logistic_lyapunov(r, n=2_000_000, seed=0, burn=2000):
    x = np.random.default_rng(seed).uniform(0.2, 0.8); s = 0.0
    for _ in range(burn): x = r * x * (1 - x)
    for _ in range(n): s += math.log(abs(r * (1 - 2 * x)) + 1e-300); x = r * x * (1 - x)
    return s / n

def sine_lyapunov(r, n=2_000_000, seed=0, burn=2000):
    z = np.random.default_rng(seed).uniform(0.1, 0.9); s = 0.0; c = r * math.pi
    for _ in range(burn): z = r * math.sin(math.pi * z)
    for _ in range(n): s += math.log(abs(c * math.cos(math.pi * z)) + 1e-300); z = r * math.sin(math.pi * z)
    return s / n

def map_src(kind, r, n=2_000_000):
    lam = logistic_lyapunov(r, n) if kind == "logistic" else sine_lyapunov(r, n)
    return (kind, r), max(lam, 0.0)

SUBSTITUTIONS = {"tetranacci word": ("a", dict(a="ab", b="ac", c="ad", d="a")), "Pell word": ("a", dict(a="aab", b="a")),
                 "Chacon word": ("a", dict(a="aaba", b="b")), "Mephisto waltz": ("a", dict(a="aab", b="bba")), "Cantor sequence": ("b", dict(a="aaa", b="bab"))}

def automatic(name, length):
    if name in SUBSTITUTIONS:
        w, sub = SUBSTITUTIONS[name]
        while len(w) < length: w = "".join(sub[c] for c in w)
        return np.frombuffer(w[:length].encode("ascii"), np.uint8).astype(np.int64) - 97
    k = np.arange(length, dtype=np.int64)
    if name == "Thue-Morse": return np.array([bin(i).count("1") & 1 for i in k.tolist()], np.int64)
    if name == "Rudin-Shapiro": return np.array([bin(i & (i >> 1)).count("1") & 1 for i in k.tolist()], np.int64)
    if name == "period-doubling": return np.array([(((i + 1) & -(i + 1)).bit_length() - 1) & 1 for i in k.tolist()], np.int64)
    if name == "paperfolding":
        out = []
        for i in (k + 1).tolist():
            while i % 2 == 0: i //= 2
            out.append(1 if i % 4 == 1 else 0)
        return np.array(out, np.int64)
    if name == "Baum-Sweet":
        out = []
        for i in k.tolist():
            runs = re.findall(r"0+", bin(i)[2:]) if i > 0 else ["0"]
            out.append(0 if any(len(z) % 2 == 1 for z in runs) else 1)
        return np.array(out, np.int64)
    if name == "Fibonacci word":
        phi = (1 + 5 ** 0.5) / 2; return (2 + np.floor((k + 1) * phi) - np.floor((k + 2) * phi)).astype(np.int64)
    if name == "Tribonacci word":
        w = "a"
        while len(w) < length: w = "".join({"a": "ab", "b": "ac", "c": "a"}[c] for c in w)
        return np.frombuffer(w[:length].encode("ascii"), np.uint8).astype(np.int64) - 97
    raise ValueError(name)

# ------------------------------------------------------------------ drawing a sequence of length n from a source spec
def draw(spec, n, rng):
    kind = spec[0]
    if kind == "chain": return R.chain_sample(spec[1], spec[2], n, rng)
    if kind == "hmm": return R.hmm_sample(spec[1], spec[2], n, rng)
    if kind in ("logistic", "sine"):
        r = spec[1]; x = rng.uniform(0.2, 0.8); out = np.empty(n, np.int64)
        for _ in range(1000): x = r * x * (1 - x) if kind == "logistic" else r * math.sin(math.pi * x)
        for t in range(n):
            out[t] = 1 if x > 0.5 else 0; x = r * x * (1 - x) if kind == "logistic" else r * math.sin(math.pi * x)
        return out
    if kind == "semimarkov":
        J, dur = spec[1], spec[2]; A = J.shape[0]; total = 0; syms, lens = [], []; s = int(rng.integers(A)); cJ = np.cumsum(J, 1)
        target = 3 * n + 1000
        while total < target:
            d = _durations(dur, 256, rng)
            for dd in d.tolist():
                syms.append(s); lens.append(min(dd, 10 * target)); total += lens[-1]; s = int(np.searchsorted(cJ[s], rng.random()))
                s = min(s, A - 1)
                if total >= target: break
        x = np.repeat(np.array(syms, np.int64), np.array(lens, np.int64)); off = int(rng.integers(n, len(x) - n)); return x[off:off + n]
    if kind == "renewal":
        total = 0; gaps = []
        while total < 3 * n + 1000:
            d = np.minimum(rng.zipf(spec[1], 256), 10 * (3 * n + 1000)).tolist(); gaps += d; total += sum(d)
        x = np.zeros(total, np.int64); x[np.cumsum(gaps) - 1] = 1; off = int(rng.integers(n, total - n)); return x[off:off + n]
    if kind == "automatic":
        off = int(rng.integers(0, 50_000)); return automatic(spec[1], off + n)[off:]
    raise ValueError(kind)

# ------------------------------------------------------------------ development, test and further sources
def hmm_spec(rng, S, A, conc_T=(0.2, 1.5), conc_B=(0.2, 1.0), bounds=(1024, 1000, 4000)):
    T = rng.dirichlet(np.full(S, rng.uniform(*conc_T)), size=S); B = rng.dirichlet(np.full(A, rng.uniform(*conc_B)), size=S)
    T = 0.999 * T + 0.001 / S; B = 0.999 * B + 0.001 / A
    h, gap, se = R.hmm_rate(T, B, np.random.default_rng(int(rng.integers(1 << 31))), *bounds)
    return ("hmm", T, B), h, dict(gap=gap, se=se)

def build_sources(which):
    """Dictionary of the sources, name: (definition, entropy rate, group, bounds)."""
    S = {}
    def add(name, spec_h, group, info=None): S[name] = (spec_h[0], spec_h[1], group, info or {})
    if which == "dev":
        sh = letters27(open(PD + "/tinyshakespeare.txt").read())
        for k in (1, 2, 3, 4): add("Shakespeare chars, order %d" % k, chain_src(sh, k), "text (development)")
        mb = letters27(gutenberg("melville-moby_dick"))
        for k in (1, 3, 5): add("Moby Dick chars, order %d" % k, chain_src(mb, k), "text (development)")
        ch = letters27(gutenberg("chesterton-ball") + gutenberg("chesterton-brown") + gutenberg("chesterton-thursday"))
        for k in (2, 4): add("Chesterton chars, order %d" % k, chain_src(ch, k), "text (development)")
        npc = code_chars("numpy")
        for k in (1, 3): add("numpy code, order %d" % k, chain_src(npc, k), "code (development)")
        add("scipy code, order 2", chain_src(code_chars("scipy"), 2), "code (development)")
        add("Bach soprano pitches, order 1", chain_src(jsb(0), 1), "music (development)")
        add("Bach alto pitches, order 2", chain_src(jsb(1), 2), "music (development)")
        add("Bach tenor pitches, order 1", chain_src(jsb(2), 1), "music (development)")
        rng = np.random.default_rng(909)
        for i in range(3):
            s, a = int(rng.integers(3, 7)), int(rng.integers(2, 7)); sp, h, info = hmm_spec(rng, s, a); add("HMM %d (%d states, %d symbols)" % (i + 1, s, a), (sp, h), "non-unifilar HMM", info)
        rng = np.random.default_rng(910)
        for i in range(2):
            s, a = int(rng.integers(15, 31)), int(rng.integers(3, 9)); sp, h, info = hmm_spec(rng, s, a, (0.03, 0.15), (0.05, 0.3)); add("large HMM %d (%d states, %d symbols)" % (i + 1, s, a), (sp, h), "large HMM", info)
        rng = np.random.default_rng(911)
        add("semi-Markov, 2 symbols, zeta(2.4) runs", semimarkov(rng, 2, ("zeta", 2.4)), "semi-Markov / renewal")
        add("semi-Markov, 4 symbols, zeta(2.8) runs", semimarkov(rng, 4, ("zeta", 2.8)), "semi-Markov / renewal")
        add("renewal, zeta(2.7) gaps", renewal(2.7), "semi-Markov / renewal")
        for r in (3.60, 3.70, 3.90, 4.00): add("logistic map r=%.2f" % r, map_src("logistic", r), "chaotic map")
        for r in (0.90, 0.95, 1.00): add("sine map r=%.2f" % r, map_src("sine", r), "chaotic map")
        for nm in ("Thue-Morse", "Fibonacci word"): add(nm, (("automatic", nm), 0.0), "automatic (zero entropy)")
    elif which == "further":
        for nm, book, k in (("Austen (Emma)", "austen-emma", 4), ("Milton", "milton-paradise", 3), ("Bryant", "bryant-stories", 2), ("Burgess", "burgess-busterbrown", 1)):
            add("English %s chars, order %d" % (nm, k), chain_src(letters27(gutenberg(book)), k), "English text")
        add("English Europarl chars, order 5", chain_src(alpha_text(europarl("english")), 5), "English text")
        for lang, k in (("danish", 3), ("dutch", 4), ("portuguese", 2), ("swedish", 5)):
            add("%s chars, order %d" % (lang.capitalize(), k), chain_src(alpha_text(europarl(lang)), k), "European languages")
        kj = korean_jamo()
        for k in (1, 3): add("Korean jamo, order %d" % k, chain_src(kj, k), "Korean jamo")
        add("E. coli DNA, order 5", chain_src(dna("ecoli_NC_000913.fa"), 5), "DNA / protein")
        add("B. subtilis DNA, order 2", chain_src(dna("bsub_NC_000964.fa"), 2), "DNA / protein")
        for pkg, k in (("sympy", 2), ("mpmath", 3), ("torch", 4)): add("%s code, order %d" % (pkg, k), chain_src(code_chars(pkg), k), "source code")
        bi = jsb(3, intervals=True)
        for k in (1, 2): add("Bach bass intervals, order %d" % k, chain_src(bi, k), "music")
        rng = np.random.default_rng(3041)
        for i in range(4):
            s, a = int(rng.integers(3, 9)), int(rng.integers(2, 13)); sp, h, info = hmm_spec(rng, s, a); add("HMM %d (%d states, %d symbols)" % (i + 1, s, a), (sp, h), "non-unifilar HMM", info)
        for i in range(3):
            s, a = int(rng.integers(15, 31)), int(rng.integers(3, 9)); sp, h, info = hmm_spec(rng, s, a, (0.03, 0.15), (0.05, 0.3)); add("large HMM %d (%d states, %d symbols)" % (i + 1, s, a), (sp, h), "large HMM", info)
        add("semi-Markov, 2 symbols, zeta(2.5) runs", semimarkov(rng, 2, ("zeta", 2.5)), "semi-Markov / renewal")
        add("semi-Markov, 3 symbols, zeta(2.8) runs", semimarkov(rng, 3, ("zeta", 2.8)), "semi-Markov / renewal")
        add("semi-Markov, 5 symbols, zeta(2.7) runs", semimarkov(rng, 5, ("zeta", 2.7)), "semi-Markov / renewal")
        add("semi-Markov, 4 symbols, Poisson(6) runs", semimarkov(rng, 4, ("pois", 6.0)), "semi-Markov / renewal")
        add("renewal, zeta(2.6) gaps", renewal(2.6), "semi-Markov / renewal")
        for r in (3.62, 3.68, 3.75, 3.85, 3.93, 3.99): add("logistic map r=%.2f" % r, map_src("logistic", r), "chaotic map")
        for r in (0.89, 0.93, 0.98): add("sine map r=%.2f" % r, map_src("sine", r), "chaotic map")
        for nm in SUBSTITUTIONS: add(nm, (("automatic", nm), 0.0), "automatic (zero entropy)")
    else:
        kjv = letters27(gutenberg("bible-kjv")); add("English KJV Bible chars, order 5", chain_src(kjv, 5), "English text")
        add("English Edgeworth chars, order 3", chain_src(letters27(gutenberg("edgeworth-parents")), 3), "English text")
        add("English Austen (Sense) chars, order 4", chain_src(letters27(gutenberg("austen-sense")), 4), "English text")
        add("English Whitman chars, order 2", chain_src(letters27(gutenberg("whitman-leaves")), 2), "English text")
        add("English Austen (Persuasion) chars, order 1", chain_src(letters27(gutenberg("austen-persuasion")), 1), "English text")
        add("English Carroll (Alice) chars, order 2", chain_src(letters27(gutenberg("carroll-alice")), 2), "English text")
        for lang, k in (("french", 3), ("german", 4), ("finnish", 2), ("greek", 3), ("spanish", 5), ("italian", 1)):
            add("%s chars, order %d" % (lang.capitalize(), k), chain_src(alpha_text(europarl(lang)), k), "European languages")
        kj = korean_jamo()
        for k in (2, 4): add("Korean jamo, order %d" % k, chain_src(kj, k), "Korean jamo")
        ec = dna("ecoli_NC_000913.fa"); bs = dna("bsub_NC_000964.fa")
        add("E. coli DNA, order 3", chain_src(ec, 3), "DNA / protein"); add("E. coli DNA, order 6", chain_src(ec, 6), "DNA / protein")
        add("B. subtilis DNA, order 4", chain_src(bs, 4), "DNA / protein")
        pr = protein("ecoli_proteins.faa")
        for k in (1, 2): add("E. coli proteome, order %d" % k, chain_src(pr, k), "DNA / protein")
        add("pandas code, order 2", chain_src(code_chars("pandas"), 2), "source code")
        add("matplotlib code, order 3", chain_src(code_chars("matplotlib"), 3), "source code")
        add("scikit-learn code, order 4", chain_src(code_chars("sklearn"), 4), "source code")
        si = jsb(0, intervals=True)
        for k in (1, 2): add("Bach soprano intervals, order %d" % k, chain_src(si, k), "music")
        rng = np.random.default_rng(2027)
        for i in range(4):
            s, a = int(rng.integers(3, 9)), int(rng.integers(2, 13)); sp, h, info = hmm_spec(rng, s, a); add("HMM %d (%d states, %d symbols)" % (i + 1, s, a), (sp, h), "non-unifilar HMM", info)
        for i in range(3):
            s, a = int(rng.integers(15, 31)), int(rng.integers(3, 9)); sp, h, info = hmm_spec(rng, s, a, (0.03, 0.15), (0.05, 0.3)); add("large HMM %d (%d states, %d symbols)" % (i + 1, s, a), (sp, h), "large HMM", info)
        add("semi-Markov, 2 symbols, zeta(2.3) runs", semimarkov(rng, 2, ("zeta", 2.3)), "semi-Markov / renewal")
        add("semi-Markov, 3 symbols, zeta(2.6) runs", semimarkov(rng, 3, ("zeta", 2.6)), "semi-Markov / renewal")
        add("semi-Markov, 4 symbols, zeta(3.0) runs", semimarkov(rng, 4, ("zeta", 3.0)), "semi-Markov / renewal")
        add("semi-Markov, 3 symbols, Poisson(4) runs", semimarkov(rng, 3, ("pois", 4.0)), "semi-Markov / renewal")
        add("renewal, zeta(2.5) gaps", renewal(2.5), "semi-Markov / renewal")
        for r in (3.65, 3.72, 3.80, 3.835, 3.90, 3.97): add("logistic map r=%.3f" % r, map_src("logistic", r), "chaotic map")
        for r in (0.87, 0.91, 0.96): add("sine map r=%.2f" % r, map_src("sine", r), "chaotic map")
        for nm in ("Rudin-Shapiro", "period-doubling", "paperfolding", "Tribonacci word", "Baum-Sweet"): add(nm, (("automatic", nm), 0.0), "automatic (zero entropy)")
    return S
