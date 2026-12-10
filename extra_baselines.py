"""Reference estimators NSB, Grassberger and Hilberg extrapolation on the test sequences and on the application sequences.
Usage: python extra_baselines.py CACHEDIR RESULTSDIR
Writes RESULTSDIR/predictions_test_extra_baselines.csv (orders k = 0..5 for NSB and Grassberger) and
CACHEDIR/apps/extra_baselines.pkl (NSB k=3, Grassberger k=2 and Hilberg extrapolation on the application sequences)."""
import os, sys, time, zlib, pickle, numpy as np, pandas as pd
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scipy.special import gammaln, digamma, polygamma
from scipy.optimize import least_squares
import ratelib as RL, sources as SRC


def H_grass(v, m):
    """Grassberger (2003) block entropy from a fingerprint (v = counts, m = number of words with that count)."""
    N = float((v * m).sum()); G = digamma(v) + 0.5 * (-1.0) ** v * (digamma((v + 1) / 2) - digamma(v / 2))
    return float(np.log(N) - (m * v * G).sum() / N)


def H_nsb(v, m, K):
    """NSB (Nemenman, Shafee and Bialek) posterior mean entropy for K possible words, by quadrature over beta."""
    v = v.astype(float); N = float((v * m).sum()); K1 = float(m.sum()); K = max(float(K), K1)
    lb = np.linspace(np.log(1e-4 / K), np.log(1e4), 2500); b = np.exp(lb); Kb = K * b
    le = gammaln(Kb) - gammaln(N + Kb) + (m[None, :] * (gammaln(v[None, :] + b[:, None]) - gammaln(b)[:, None])).sum(1)
    dxi = K * polygamma(1, Kb + 1) - polygamma(1, b + 1); dxi = np.maximum(dxi, 1e-300)
    lw = le + np.log(dxi) + lb; w = np.exp(lw - lw.max()); w /= w.sum()
    EH = (digamma(N + Kb + 1) - (m[None, :] * (v[None, :] + b[:, None]) * digamma(v[None, :] + b[:, None] + 1)).sum(1) / (N + Kb)
          - (K - K1) * b / (N + Kb) * digamma(b + 1))
    return float((w * EH).sum())


def block_ests(x, kmax=6):
    """Conditional entropies (differences of block entropies) of orders 0..kmax-1 for Grassberger and NSB."""
    x = RL.canon(x); A = int(x.max()) + 1
    Hg = np.zeros(kmax + 1); Hn = np.zeros(kmax + 1)
    for k in range(1, kmax + 1):
        _, cnt = RL.kgram_counts(x, k, A); v, m = RL.fingerprint(cnt)
        Hg[k] = H_grass(v, m); Hn[k] = H_nsb(v, m, float(A) ** k)
    return np.diff(Hg), np.diff(Hn), A, x


def hilberg(x, A):
    """Fit r(m) = h + a m^(beta - 1) to the PPMd code lengths of prefixes and return h."""
    n = len(x); pp = RL.ppmd_rates(RL.to_bytes(x), n); o = RL.PPM_ORDERS[int(np.argmin(pp))]
    ms = [n // 2 ** j for j in range(6) if n // 2 ** j >= 64]
    r = np.array([RL.ppmd_rates(RL.to_bytes(x[:mm]), mm, (o,))[0] for mm in ms]); ms = np.array(ms, float)
    if len(ms) < 3: return float(np.clip(r[0], 0, np.log(A)))
    f = lambda p: (p[0] + p[1] * ms ** (p[2] - 1.0)) - r
    best = None
    for b0 in (0.3, 0.6, 0.9):
        try:
            s = least_squares(f, [max(r[0] * 0.8, 0.01), 1.0, b0], bounds=([0, 0, 0.01], [np.log(A), np.inf, 0.999]))
            if best is None or s.cost < best.cost: best = s
        except Exception:
            pass
    return float(np.clip(best.x[0], 0, np.log(A))) if best is not None else float(r[0])


def extra(x):
    hg, hn, A, xc = block_ests(np.asarray(x))
    return {"NSB k=3": hn[3], "Grassberger k=2": hg[2], "Hilberg extrapolation": hilberg(xc, A)}


if __name__ == "__main__":
    C, RD = sys.argv[1:3]; t0 = time.time()
    # ---------------------------------------------------------------- test sequences
    rows = []
    for rc in pickle.load(open(os.path.join(C, "eval", "test.pkl"), "rb"))["recs"]:
        if rc.get("skipped"): continue
        hg, hn, A, xc = block_ests(np.asarray(rc["x"]))
        row = dict(source=rc["source"], n=rc["n"], rep=rc["rep"], h=rc["h"], A=A)
        for k in range(6): row["Grassberger k=%d" % k] = hg[k]; row["NSB k=%d" % k] = hn[k]
        row["Hilberg extrapolation"] = hilberg(xc, A); rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(RD, "predictions_test_extra_baselines.csv"), index=False)
    print("test sequences", len(rows), "%.0fs" % (time.time() - t0), flush=True)
    # ---------------------------------------------------------------- application sequences (same draws as apps.py)
    import apps as AP
    S = pickle.load(open(os.path.join(C, "eval", "test_suite.pkl"), "rb")); out = {}
    rs = np.round(np.linspace(3.5, 4.0, 201), 6); rows = []
    for j, n in enumerate((1000, 10000)):
        for i, r in enumerate(rs):
            rng = np.random.default_rng(100 + i + 1000 * j); x = SRC.draw(("logistic", float(r)), n, rng)
            if len(np.unique(x)) < 2: continue
            rows.append(dict(r=float(r), n=n, **extra(x)))
    out["bifurcation"] = pd.DataFrame(rows)
    rows = []
    for nm in AP.CONV_SOURCES:
        for n in (300, 600, 1000, 2000, 3000, 6000, 10000, 20000, 30000, 60000, 100000):
            for rep in range(8):
                rng = np.random.default_rng([31, zlib.crc32(nm.encode()), n, rep]); x = SRC.draw(S[nm][0], n, rng)
                if len(np.unique(x)) < 2: continue
                rows.append(dict(source=nm, n=n, rep=rep, **extra(x)))
    out["convergence"] = pd.DataFrame(rows)
    SW = ["Bach soprano intervals, order 1", "English Edgeworth chars, order 3", "logistic map r=3.650", "E. coli proteome, order 1", "semi-Markov, 3 symbols, Poisson(4) runs"]
    rng = np.random.default_rng(61); parts, off = [], 0
    for nm in SW:
        x = SRC.draw(S[nm][0], 6000, rng); parts.append(x + off); off += int(x.max()) + 1
    seq = np.concatenate(parts)
    out["switch"] = pd.DataFrame([dict(start=a, **extra(seq[a:a + 2000])) for a in range(0, len(seq) - 2000 + 1, 200)])
    rows = []
    for nm, s0 in AP.real_corpora().items():
        _, s = np.unique(s0, return_inverse=True); rng = np.random.default_rng(zlib.crc32(nm.encode()))
        for ex in range(3):
            o = int(rng.integers(0, len(s) - 30000)); rows.append(dict(source=nm, excerpt=ex, **extra(s[o:o + 30000].astype(np.int64))))
    out["realmap"] = pd.DataFrame(rows)
    os.makedirs(os.path.join(C, "apps"), exist_ok=True); pickle.dump(out, open(os.path.join(C, "apps", "extra_baselines.pkl"), "wb"))
    print("application sequences done", "%.0fs" % (time.time() - t0))
