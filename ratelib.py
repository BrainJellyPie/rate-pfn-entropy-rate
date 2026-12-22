"""Features, classical estimators and simulated processes for the entropy rate of a symbol sequence (nats per symbol).

canon             relabels the symbols by decreasing frequency
analyse           features F and the 17 classical estimates E of a sequence
ctw_best          context-tree weighting
markov_jvhw       Markov estimator with BIC order and JVHW entropies
sample_process    a process of one of the eight training families, a sequence sampled from it and its entropy rate
"""
import numpy as np, math, bisect, zlib, bz2, lzma, os
from scipy.special import gammaln, logsumexp, digamma
import pyppmd

K = 7                                   # largest block length (conditional orders 0..6)
_ZH = (len(zlib.compress(b"", 9)), len(bz2.compress(b"", 9)), len(lzma.compress(b"")))
_PH = len(pyppmd.compress(b"", max_order=4))
LN2 = math.log(2.0)

# ------------------------------------------------------------------ word counts and block entropies
def canon(x):
    """Relabel symbols 0..A-1 by decreasing frequency (ties: first occurrence)."""
    x = np.asarray(x)
    u, first, inv, cnt = np.unique(x, return_index=True, return_inverse=True, return_counts=True)
    order = np.lexsort((first, -cnt)); rank = np.empty(len(u), np.int64); rank[order] = np.arange(len(u))
    return rank[inv.ravel()].astype(np.int64)

def fingerprint(c):
    """Distinct positive counts and the number of words with each count."""
    c = c[c > 0]; v, m = np.unique(c, return_counts=True); return v.astype(np.int64), m.astype(np.float64)

def h_ml(v, m, n):
    """Plug-in entropy from a fingerprint."""
    p = v / n; return float(-(m * p * np.log(p)).sum())

def h_cwj(v, m, n):
    """Chao, Wang & Jost (2013) entropy estimator from a fingerprint."""
    f1 = m[v == 1].sum(); f2 = m[v == 2].sum(); ok = v <= n - 1; vv = v[ok].astype(float)
    part1 = (m[ok] * vv / n * (digamma(n) - digamma(vv))).sum()
    if f2 > 0: A = 2 * f2 / ((n - 1) * f1 + 2 * f2)
    elif f1 > 0: A = 2 / ((n - 1) * (f1 - 1) + 2)
    else: A = 1.0
    part2 = 0.0
    if f1 > 0 and A < 1:
        if -(n - 1) * np.log1p(-A) < 20:
            r = np.arange(1, n); part2 = f1 / n * (1 - A) ** (-(n - 1)) * (-np.log(A) - ((1 - A) ** r / r).sum())
        else:
            J = int(np.ceil(40 / A)); jj = np.arange(1, J + 1); part2 = f1 / n * ((1 - A) ** jj / (jj + n - 1)).sum()
    return float(part1 + max(part2, 0.0))

def kgram_counts(x, k, A):
    n = len(x); c = np.zeros(n - k + 1, dtype=np.int64)
    for j in range(k): c = c * A + x[j:n - k + 1 + j]
    return np.unique(c, return_counts=True)

def to_bytes(x):
    return bytes(np.asarray(x, np.uint8)) if int(np.max(x)) < 256 else np.asarray(x, np.uint16).tobytes()

# ------------------------------------------------------------------ LZ-type and compression estimators
def lz78_rate(x):
    d = {}; node = 0; c = 0; nxt = 1
    for s in x.tolist():
        key = (node, s); t = d.get(key)
        if t is None: d[key] = nxt; nxt += 1; c += 1; node = 0
        else: node = t
    if node != 0: c += 1
    return c * np.log(max(c, 2)) / len(x)

def _longest_match(data, i, cap):
    """Largest L <= cap such that data[i:i+L] occurs starting before position i (overlap allowed)."""
    ok = lambda L: data.find(data[i:i + L], 0, i + L - 1) != -1
    lo, L = 0, 1
    while L <= cap and ok(L): lo = L; L *= 2
    hi = min(L, cap + 1)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid): lo = mid
        else: hi = mid
    return lo

def match_rate(data, rng, m=400):
    """Kontoyiannis et al. (1998) increasing-window match-length estimator on m sampled positions."""
    n = len(data); lo = max(20, n // 10); pos = np.sort(rng.integers(lo, n - 2, size=min(m, n - 2 - lo))); s = 0.0
    for i in pos.tolist(): s += (_longest_match(data, i, min(n - i, 2000)) + 1) / np.log(i + 1.0)
    return len(pos) / s

def lz76_rate(data):
    """Lempel-Ziv (1976) exhaustive-history phrase count c, rate c ln n / n (Kaspar and Schuster 1987)."""
    n = len(data); i = 0; c = 0
    while i < n:
        L = _longest_match(data, i, n - i) if i > 0 else 0
        i += L + 1; c += 1
    return c * np.log(n) / n

def comp_rates(data, n):
    return [max(len(zlib.compress(data, 9)) - _ZH[0], 1) * 8 * LN2 / n,
            max(len(bz2.compress(data, 9)) - _ZH[1], 1) * 8 * LN2 / n,
            max(len(lzma.compress(data)) - _ZH[2], 1) * 8 * LN2 / n]

PPM_ORDERS = (2, 3, 4, 5, 6, 7, 8)
def ppmd_rates(data, n, orders=PPM_ORDERS):
    return [max(len(pyppmd.compress(data, max_order=o)) - _PH, 1) * 8 * LN2 / n for o in orders]

# ------------------------------------------------------------------ features and the 17 classical estimates
BASE = ["Plug-in order 1", "Plug-in order 2", "Plug-in order 3", "Plug-in order 4", "Plug-in order 5",
        "Markov-BIC plug-in", "Markov-BIC + CWJ", "CWJ order 3", "CWJ order 5", "KT mixture codelength",
        "LZ78", "LZ76", "Match length", "zlib", "bz2", "lzma", "PPMd"]

def _blocks(x, A, n, Kmax):
    Hp = np.zeros(Kmax + 1); Hc = np.zeros(Kmax + 1); H2 = np.zeros(Kmax + 1); dist = np.zeros(Kmax); sing = np.zeros(Kmax); kt = np.zeros(Kmax)
    for k in range(1, Kmax + 1):
        codes, cnt = kgram_counts(x, k, A); nk = n - k + 1
        v, m = fingerprint(cnt); Hp[k] = h_ml(v, m, nk); Hc[k] = h_cwj(v, m, nk)
        coll = (cnt * (cnt - 1.0)).sum() / max(nk * (nk - 1.0), 1.0); H2[k] = -np.log(max(coll, 1.0 / (nk * nk)))
        dist[k - 1] = np.log(len(cnt) / nk); sing[k - 1] = (cnt == 1).sum() / len(cnt)
        ctx = codes // A; _, inv = np.unique(ctx, return_inverse=True); nctx = np.bincount(inv, weights=cnt)
        kt[k - 1] = (gammaln(A / 2) - gammaln(nctx + A / 2)).sum() + (gammaln(cnt + 0.5) - gammaln(0.5)).sum()   # order k-1 KT marginal
    hp = np.diff(Hp); hc = np.maximum(np.diff(Hc), 0.0); h2 = np.maximum(np.diff(H2), 0.0)
    nctxs = np.r_[1.0, np.exp(dist[:-1]) * (n - np.arange(1, Kmax) + 1)]
    bic = 2 * n * hp + nctxs * (A - 1) * np.log(n); ko = int(np.argmin(bic))
    ktrate = -kt / n; ktmix = -(logsumexp(kt) - np.log(Kmax)) / n
    return hp, hc, h2, dist, sing, ktrate, ktmix, ko

def _core(x, rng):
    """The 12 quantities that are followed over parts of the sequence in the learning-curve features."""
    n = len(x); A = int(x.max()) + 1
    hp, hc, h2, dist, sing, ktrate, ktmix, ko = _blocks(x, A, n, 6)
    data = to_bytes(x); pp = ppmd_rates(data, n, (3, 5))
    return np.r_[hp[:5], hc[ko], hc[3], ktmix, lz78_rate(x), comp_rates(data, n)[0], pp]

def analyse(x, rng, prefix=True):
    """Features F and classical estimates E (nats per symbol) of the one-dimensional integer array x."""
    x = canon(x); n = len(x); A = int(x.max()) + 1
    hp, hc, h2, dist, sing, ktrate, ktmix, ko = _blocks(x, A, n, K)
    data = to_bytes(x); comp = comp_rates(data, n); pp = ppmd_rates(data, n)
    lz = lz78_rate(x); l76 = lz76_rate(data) if A < 256 else np.nan; ml = match_rate(data, rng) if A < 256 else np.nan
    E = np.array([hp[1], hp[2], hp[3], hp[4], hp[5], hp[ko], hc[ko], hc[3], hc[5], ktmix, lz, l76, ml, comp[0], comp[1], comp[2], min(pp)])
    F = np.r_[np.log(n), np.log(A), hp, hc, h2, dist, sing, ktrate, ktmix, ko, lz, l76, ml, comp, pp]
    if prefix:
        c2 = _core(x[: n // 2], rng); c4 = _core(x[: n // 4], rng); c1 = _core(x, rng)
        F = np.r_[F, c1 - c2, c2 - c4, c4]
    return F, E

def feature_names():
    nm = ["log n", "log A"] + ["plug-in h%d" % k for k in range(K)] + ["CWJ h%d" % k for k in range(K)] + ["collision h%d" % k for k in range(K)] + \
         ["log distinct %d-blocks" % (k + 1) for k in range(K)] + ["singleton share %d-blocks" % (k + 1) for k in range(K)] + \
         ["KT order %d" % k for k in range(K)] + ["KT mixture", "BIC order", "LZ78", "LZ76", "match length", "zlib", "bz2", "lzma"] + \
         ["PPMd order %d" % o for o in PPM_ORDERS]
    core = ["plug-in h%d" % k for k in range(5)] + ["BIC-CWJ", "CWJ h3", "KT mixture", "LZ78", "zlib", "PPMd3", "PPMd5"]
    return nm + ["change n/2 to n: " + c for c in core] + ["change n/4 to n/2: " + c for c in core] + ["n/4: " + c for c in core]

GROUPS = {   # feature groups, by the beginning of the feature names
    "block entropies": ("plug-in h", "CWJ h", "collision h", "log distinct", "singleton share"),
    "code lengths": ("KT ", "BIC order", "PPMd order"),
    "LZ / match / compressors": ("LZ78", "LZ76", "match length", "zlib", "bz2", "lzma"),
    "learning curve": ("change", "n/4:"),
}
def group_index(names):
    out = {}
    for g, keys in GROUPS.items():
        out[g] = [i for i, nm in enumerate(names) if any(nm.startswith(k) for k in keys) and not (g != "learning curve" and (nm.startswith("change") or nm.startswith("n/4:")))]
    return out

# ------------------------------------------------------------------ CTW and JVHW
def ctw_rate(x, D=6, alpha=0.5):
    """Context-tree weighting of depth D with Dirichlet(alpha) leaf estimators (nats per symbol)."""
    x = canon(x).tolist(); A = max(x) + 1; n = len(x); hA = A * alpha
    nodes = [dict() for _ in range(D + 1)]
    for t in range(D, n):
        a = x[t]; code = 0; path = []
        for d in range(D + 1):
            if d > 0: code = code * A + x[t - d]
            nd = nodes[d].get(code)
            if nd is None: nd = [dict(), 0, 0.0, 0.0, 0.0]; nodes[d][code] = nd
            path.append(nd)
        delta = 0.0
        for d in range(D, -1, -1):
            nd = path[d]; c = nd[0].get(a, 0); nd[2] += math.log((c + alpha) / (nd[1] + hA)); nd[0][a] = c + 1; nd[1] += 1
            old = nd[3]
            if d == D: nd[3] = nd[2]
            else:
                nd[4] += delta; u, v = nd[2], nd[4]; mx = u if u > v else v
                nd[3] = mx + math.log(math.exp(u - mx) + math.exp(v - mx)) - LN2
            delta = nd[3] - old
    return -nodes[0][0][3] / (n - D)

def ctw_best(x, D=6, alphas=(0.5, 1 / 16, 1 / 128)):
    return min(ctw_rate(x, D, a) for a in alphas)

_JV = None
def _jvhw_coeff(order):
    global _JV
    if _JV is None:
        import scipy.io as sio
        _JV = sio.loadmat(os.path.join(os.path.dirname(os.path.abspath(__file__)), "jvhw_poly_coeff_entro.mat"))["poly_entro"]
    return _JV[order - 1, 0][0]

def jvhw_from_counts(cnt):
    """Entropy estimate (nats) of Jiao, Venkat, Han and Weissman (2015) from a vector of counts, after the authors' public
    implementation (https://github.com/EEthinker/JVHW_Entropy_Estimators)."""
    cnt = np.asarray(cnt); cnt = cnt[cnt > 0]; n = float(cnt.sum())
    order = min(4 + int(np.ceil(1.2 * np.log(n))), 22); coeff = _jvhw_coeff(order)
    v, m = fingerprint(cnt); f1 = m[v == 1].sum(); c_1 = 0.0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if n >= order and f1 > 0:
            r = np.log(n / f1)
            c_1 = np.polyval([0.3303, 0.4679], r) if (n < 200 or r > 1.5) else np.polyval([-0.530556484842359, 1.09787328176926, 0.184831781602259], r)
            c_1 = max(c_1, 1 / (1.9 * np.log(n)))
        X = v / n; Kp = len(coeff) - 1; T = 4 * c_1 * np.log(n) / n
        ratio = np.minimum(np.maximum(2 * X / T - 1, 0), 1) if T > 0 else np.ones_like(X)
        q = np.arange(Kp)
        MLE = -X * np.log(X) + 1 / (2 * n)
        if T > 0:
            terms = np.concatenate([np.full((len(X), 1), T), ((n * X)[:, None] - q[None, :]) / (T * (n - q[None, :]))], axis=1)
            polyApp = (np.cumprod(terms, axis=1) * coeff[None, :]).sum(1) - X * np.log(T)
            bad = ~np.isfinite(polyApp); polyApp[bad] = MLE[bad]
        else:
            polyApp = MLE
        out = np.maximum(ratio * MLE + (1 - ratio) * polyApp, 0)
    return float((m * out).sum())

def markov_jvhw(x, order=None):
    """Conditional entropy with a JVHW estimate in every context, as in Han et al. (2018). BIC chooses the order when it is not given."""
    x = canon(x); n = len(x); A = int(x.max()) + 1
    if order is None:
        hp, hc, h2, dist, sing, ktrate, ktmix, ko = _blocks(x, A, n, 6); order = ko
    if order == 0: return jvhw_from_counts(np.bincount(x))
    codes, cnt = kgram_counts(x, order + 1, A); ctx = codes // A
    uc, inv = np.unique(ctx, return_inverse=True); tot = np.bincount(inv, weights=cnt); N = tot.sum(); h = 0.0
    starts = np.r_[0, np.cumsum(np.bincount(inv))]
    srt = np.argsort(inv, kind="stable"); cs = cnt[srt]
    for j in range(len(uc)):
        h += tot[j] / N * jvhw_from_counts(cs[starts[j]:starts[j + 1]])
    return h

# ------------------------------------------------------------------ simulated processes
def _rows(rng, S, A):
    conc = np.exp(rng.uniform(np.log(0.03), np.log(5))); P = rng.gamma(conc, size=(S, A)) + 1e-12
    if rng.random() < 0.5:
        keep = rng.random((S, A)) < rng.uniform(0.1, 0.9); keep[np.arange(S), rng.integers(0, A, S)] = True; P = P * keep
    P /= P.sum(1, keepdims=True); d = np.exp(rng.uniform(np.log(1e-3), np.log(0.2)))
    return (1 - d) * P + d / A

def _stat(nxt, P, iters=2000):
    S = P.shape[0]; pi = np.full(S, 1.0 / S)
    for _ in range(iters):
        new = 0.5 * pi + 0.5 * np.bincount(nxt.ravel(), weights=(pi[:, None] * P).ravel(), minlength=S)
        if np.abs(new - pi).sum() < 1e-12: pi = new; break
        pi = new
    return pi / pi.sum()

def _run(nxt, P, n, rng, burn=500):
    cum = np.cumsum(P, axis=1); cum[:, -1] = 1.0; cl = cum.tolist(); nl = nxt.tolist(); u = rng.random(n + burn).tolist(); s = int(rng.integers(P.shape[0])); out = [0] * (n + burn)
    for t in range(n + burn):
        a = bisect.bisect_left(cl[s], u[t]); out[t] = a; s = nl[s][a]
    return np.array(out[burn:], dtype=np.int64)

def sample_source(rng, kind):
    """Independent symbols, Markov chains or a unifilar hidden Markov model. Returns the next-state table, the emission probabilities, the entropy rate and A."""
    if kind == "uhmm":
        A = int(np.exp(rng.uniform(np.log(2), np.log(31)))); S = int(np.exp(rng.uniform(np.log(2), np.log(41)))); P = _rows(rng, S, A); nxt = rng.integers(0, S, size=(S, A))
    else:
        k = {"iid": 0, "markov1": 1, "markov2": 2, "markov3": 3}[kind]; amax = {0: 60, 1: 60, 2: 40, 3: 12}[k]
        A = int(np.exp(rng.uniform(np.log(2), np.log(amax + 1)))); S = A ** k; P = _rows(rng, S, A)
        nxt = (np.arange(S)[:, None] % max(A ** (k - 1), 1)) * A + np.arange(A)[None, :] if k > 0 else np.zeros((1, A), dtype=np.int64)
    pi = _stat(nxt, P); h = float(-(pi[:, None] * P * np.log(P)).sum())
    return nxt, P, h, A

def sample_periodic(rng, n):
    A = int(np.exp(rng.uniform(np.log(2), np.log(31)))); L = int(np.exp(rng.uniform(np.log(2), np.log(61))))
    w = rng.integers(0, A, L); eps = 0.0 if rng.random() < 0.4 else float(np.exp(rng.uniform(np.log(1e-3), np.log(0.3))))
    x = np.tile(w, n // L + 2)[int(rng.integers(L)):][:n].copy(); flip = rng.random(n) < eps; x[flip] = rng.integers(0, A, int(flip.sum()))
    if eps > 0: pm = 1 - eps + eps / A; po = eps / A; h = float(-(pm * np.log(pm) + (A - 1) * po * np.log(po)))
    else: h = 0.0
    return x, h

def emp_chain(x, k, A, beta=0.0):
    """Chain of order k fitted to the circular sequence x, with the observed contexts as states and the observed continuations as transitions."""
    x = np.asarray(x, np.int64); L = len(x); xx = np.r_[x, x[:k]]; ctx = np.zeros(L, np.int64)
    for j in range(k): ctx = ctx * A + xx[j:j + L]
    pair = ctx * A + xx[k:k + L]; up, pc = np.unique(pair, return_counts=True); src = up // A; sym = up % A
    states, sidx = np.unique(src, return_inverse=True); dst = np.searchsorted(states, (src % (A ** (k - 1))) * A + sym)
    w = pc + beta; p = w / np.bincount(sidx, weights=w)[sidx]
    return dict(k=k, A=A, S=len(states), sidx=sidx, didx=dst, sym=sym, p=p)

def chain_stationary(ch, iters=20000, tol=1e-13):
    S = ch["S"]; pi = np.full(S, 1.0 / S); w = ch["p"]; s = ch["sidx"]; d = ch["didx"]
    for _ in range(iters):
        new = 0.5 * pi + 0.5 * np.bincount(d, weights=pi[s] * w, minlength=S)
        if np.abs(new - pi).sum() < tol: pi = new; break
        pi = new
    return pi / pi.sum()

def chain_rate(ch, pi):
    p = ch["p"]; hs = np.bincount(ch["sidx"], weights=-p * np.log(p), minlength=ch["S"]); return float((pi * hs).sum())

def chain_sample(ch, pi, n, rng, burn=300):
    S = ch["S"]; starts = np.searchsorted(ch["sidx"], np.arange(S + 1)); cum = np.cumsum(ch["p"]); cl, sl, dl = [], [], []
    symL = ch["sym"].tolist(); dstL = ch["didx"].tolist(); cumL = cum.tolist()
    for i in range(S):
        a, b = starts[i], starts[i + 1]; base = cumL[a - 1] if a > 0 else 0.0
        c = [v - base for v in cumL[a:b]]; c[-1] = 1.0; cl.append(c); sl.append(symL[a:b]); dl.append(dstL[a:b])
    s = int(rng.choice(S, p=pi)); u = rng.random(n + burn).tolist(); out = [0] * (n + burn)
    for t in range(n + burn):
        j = bisect.bisect_left(cl[s], u[t]); out[t] = sl[s][j]; s = dl[s][j]
    return np.array(out[burn:], dtype=np.int64)

def sample_emp(rng):
    """Sparse chain of order k fitted to a simulated base sequence with at least four occurrences of each context on average."""
    nxt, P, _, A = sample_source(rng, ["markov1", "markov2", "uhmm", "uhmm"][int(rng.integers(4))])
    L = int(np.exp(rng.uniform(np.log(3000), np.log(1e5)))); xb = _run(nxt, P, L, rng); _, xb = np.unique(xb, return_inverse=True); A = int(xb.max()) + 1
    k = int(rng.choice([2, 3, 4, 5, 6], p=[.15, .25, .25, .2, .15])); beta = 0.0 if rng.random() < 0.5 else float(np.exp(rng.uniform(np.log(0.05), np.log(1.0))))
    while True:
        ch = emp_chain(xb, k, A, beta)
        if ch["S"] <= L / 4 or k == 1: break
        k -= 1
    pi = chain_stationary(ch); return ch, pi, chain_rate(ch, pi), A, k

# ------------------------------------------------------------------ non-unifilar hidden Markov models
def nuhmm_source(rng, smax=10, amax=30, S=None, A=None):
    S = S or int(np.exp(rng.uniform(np.log(2), np.log(smax + 1)))); A = A or int(np.exp(rng.uniform(np.log(2), np.log(amax + 1))))
    aT = np.exp(rng.uniform(np.log(0.05), np.log(2.0))); aB = np.exp(rng.uniform(np.log(0.05), np.log(2.0)))
    T = rng.gamma(aT, size=(S, S)) + 1e-12
    if rng.random() < 0.3: T = T + np.eye(S) * rng.uniform(0.5, 20.0) * T.sum(1, keepdims=True) / S
    T /= T.sum(1, keepdims=True); B = rng.gamma(aB, size=(S, A)) + 1e-12; B /= B.sum(1, keepdims=True)
    dT, dB = np.exp(rng.uniform(np.log(1e-4), np.log(0.05), 2)); T = (1 - dT) * T + dT / S; B = (1 - dB) * B + dB / A
    return T, B

def hmm_stationary(T):
    w, V = np.linalg.eig(T.T); pi = np.abs(np.real(V[:, np.argmin(np.abs(w - 1))])); return pi / pi.sum()

def hmm_sample(T, B, n, rng, burn=200):
    S, A = B.shape; s = int(rng.choice(S, p=hmm_stationary(T))); cT = np.cumsum(T, 1); cT[:, -1] = 1; cB = np.cumsum(B, 1); cB[:, -1] = 1
    cT = cT.tolist(); cB = cB.tolist(); u = rng.random((n + burn, 2)).tolist(); out = [0] * (n + burn)
    for t in range(n + burn):
        out[t] = bisect.bisect_left(cB[s], u[t][0]); s = bisect.bisect_left(cT[s], u[t][1])
    return np.array(out[burn:], dtype=np.int64)

def hmm_rate(T, B, rng, M=128, t0=300, t1=1300):
    """Upper and lower bounds of the entropy rate from M stationary chains (Cover and Thomas 2006, Theorem 4.5.1),
    H(X_t | X_<t, S_0) <= h <= H(X_t | X_<t), averaged over t in [t0, t1). Returns the midpoint, half the gap and the standard error."""
    S, A = B.shape; pi = hmm_stationary(T); cT = np.cumsum(T, 1); cT[:, -1] = 1; cB = np.cumsum(B, 1); cB[:, -1] = 1
    s = rng.choice(S, size=M, p=pi); up = np.tile(pi, (M, 1)); lo = np.zeros((M, S)); lo[np.arange(M), s] = 1.0
    lu = np.zeros((t1 - t0, M)); ll = np.zeros((t1 - t0, M))
    for t in range(t1):
        x = (rng.random(M)[:, None] > cB[s]).sum(1); x = np.minimum(x, A - 1); Bx = B[:, x].T
        pu = (up * Bx).sum(1); pl = (lo * Bx).sum(1)
        if t >= t0: lu[t - t0] = -np.log(pu); ll[t - t0] = -np.log(pl)
        up = ((up * Bx) / pu[:, None]) @ T; lo = ((lo * Bx) / pl[:, None]) @ T
        s = np.minimum((rng.random(M)[:, None] > cT[s]).sum(1), S - 1)
    U = lu.mean(); L = ll.mean(); se = lu.mean(0).std(ddof=1) / np.sqrt(M)
    return 0.5 * (U + L), 0.5 * (U - L), float(se)

# ------------------------------------------------------------------ compositional processes (the ninth family in the comparison of training priors)
def compositional_source(rng):
    """Words of a random vocabulary, separated by the symbol 0. A sparse chain of letters spells the words, and their frequencies
    follow a power law. The words are independent or form a Markov chain of order one. The entropy rate per symbol is
    h = H(W_t | W_{t-1}) / E[|W| + 1]."""
    A = int(np.exp(rng.uniform(np.log(3), np.log(60)))); V = int(np.exp(rng.uniform(np.log(8), np.log(3000))))
    P = _rows(rng, A, A); start = rng.dirichlet(np.full(A, 0.5)); mlen = rng.uniform(1.0, 7.0)
    cs = np.cumsum(start); cP = np.cumsum(P, 1); words, seen = [], set()
    for _ in range(20):                                   # spell words until the vocabulary has V distinct ones
        m = 2 * (V - len(words)) + 8; L = 1 + rng.poisson(mlen, m); Lmax = int(L.max()); Wd = np.zeros((m, Lmax), np.int64)
        Wd[:, 0] = np.minimum(np.searchsorted(cs, rng.random(m) * cs[-1]), A - 1)
        for j in range(1, Lmax):
            prev = Wd[:, j - 1]; Wd[:, j] = np.minimum((rng.random(m)[:, None] * cP[prev, -1:] > cP[prev]).sum(1), A - 1)
        for i in range(m):
            t = tuple(Wd[i, :L[i]].tolist())
            if t not in seen and len(words) < V: seen.add(t); words.append(np.array(t, np.int64) + 1)
        if len(words) >= V: break
    V = len(words); lens = np.array([len(w) for w in words], float)
    f = np.arange(1, V + 1, dtype=float) ** (-rng.uniform(0.7, 1.5)); f = f[rng.permutation(V)]; f /= f.sum()
    if rng.random() < 0.5 or V < 3:
        T = None; pi = f; Hc = float(-(f * np.log(f)).sum())
    else:
        lam = rng.uniform(0.2, 0.9); K = int(rng.integers(1, min(20, V - 1) + 1))
        succ = np.array([rng.choice(V, K, replace=False) for _ in range(V)]); q = rng.dirichlet(np.full(K, 0.5), size=V)
        T = (succ, q, lam)
        pi = f.copy()
        for _ in range(500):
            new = (1 - lam) * f + lam * np.bincount(succ.ravel(), weights=(pi[:, None] * q).ravel(), minlength=V)
            if np.abs(new - pi).sum() < 1e-12: pi = new; break
            pi = new
        Hc = 0.0
        for a in range(0, V, 256):
            rows = np.tile((1 - lam) * f, (min(256, V - a), 1)); ii = np.arange(rows.shape[0])[:, None]
            np.add.at(rows, (np.broadcast_to(ii, succ[a:a + 256].shape), succ[a:a + 256]), lam * q[a:a + 256])
            Hc += float((pi[a:a + 256] * -(rows * np.log(rows)).sum(1)).sum())
    h = Hc / float((pi * (lens + 1)).sum())
    return dict(words=words, f=f, T=T, A=A + 1), h

def compositional_sample(src, n, rng):
    words, f, T = src["words"], src["f"], src["T"]; V = len(words); mlen = np.mean([len(w) for w in words]) + 1
    m = int(3 * n / mlen) + 50; idx = np.empty(m, np.int64)
    if T is None: idx[:] = rng.choice(V, m, p=f)
    else:
        succ, q, lam = T; cf = np.cumsum(f); cq = np.cumsum(q, 1); w = int(rng.choice(V, p=f)); u = rng.random((m, 2))
        for t in range(m):
            w = int(np.searchsorted(cf, u[t, 1] * cf[-1])) if u[t, 0] > lam else int(succ[w, min(np.searchsorted(cq[w], u[t, 1] * cq[w, -1]), succ.shape[1] - 1)])
            idx[t] = min(w, V - 1)
    x = np.concatenate([np.r_[words[i], 0] for i in idx]); off = int(rng.integers(0, max(1, len(x) - n)))
    return x[off:off + n]

KINDS = ["iid", "markov1", "markov2", "markov3", "uhmm", "emp", "periodic", "nuhmm"]
PK = np.array([.04, .12, .09, .06, .17, .24, .08, .20])

def sample_process(rng, kind=None, n=None):
    """Features, classical estimates, entropy rate and description of one simulated sequence."""
    kind = kind or KINDS[rng.choice(len(KINDS), p=PK)]; n = n or int(np.exp(rng.uniform(np.log(300), np.log(30000)))); meta = {}
    if kind == "periodic":
        x, h = sample_periodic(rng, n); A = len(np.unique(x))
    elif kind == "compositional":
        src, h = compositional_source(rng); x = compositional_sample(src, n, rng); meta["V"] = len(src["words"]); meta["bigram"] = int(src["T"] is not None)
    elif kind == "emp":
        ch, pi, h, A, k = sample_emp(rng); x = chain_sample(ch, pi, n, rng); meta["order"] = k
    elif kind == "nuhmm":
        T, B = nuhmm_source(rng); h, gap, se = hmm_rate(T, B, rng); meta.update(gap=gap, se=se, S=T.shape[0])
        if gap > 0.02: return None
        x = hmm_sample(T, B, n, rng); A = B.shape[1]
    else:
        nxt, P, h, A = sample_source(rng, kind); x = _run(nxt, P, n, rng)
        meta["order"] = {"iid": 0, "markov1": 1, "markov2": 2, "markov3": 3}.get(kind, -1)
    if len(np.unique(x)) < 2: return None
    F, E = analyse(x, rng); return F, E, h, dict(kind=kind, A=int(len(np.unique(x))), n=n, **meta)

def make_batch(seed, m, kind=None, n=None):
    """Features, classical estimates, entropy rates and descriptions of m simulated sequences."""
    rng = np.random.default_rng(seed); Fs, Es, Hs, Ms = [], [], [], []
    while len(Hs) < m:
        r = sample_process(rng, kind, n)
        if r is None: continue
        Fs.append(r[0]); Es.append(r[1]); Hs.append(r[2]); Ms.append(r[3])
    return np.array(Fs), np.array(Es), np.array(Hs), Ms
