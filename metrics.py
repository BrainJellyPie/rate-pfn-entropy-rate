"""Error statistics: RMSE, bias, mean rank, ratios with bootstrap intervals, Wilcoxon tests, win rates and interval coverage."""
import pickle, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import ratelib as R

DISPLAY = {"Plug-in order 1": "Plug-in k=1", "Plug-in order 2": "Plug-in k=2", "Plug-in order 3": "Plug-in k=3", "Plug-in order 4": "Plug-in k=4",
           "Plug-in order 5": "Plug-in k=5", "Markov-BIC plug-in": "Markov-BIC plug-in", "Markov-BIC + CWJ": "Markov-BIC + CWJ",
           "CWJ order 3": "CWJ k=3", "CWJ order 5": "CWJ k=5", "KT mixture codelength": "KT mixture", "LZ78": "LZ78", "LZ76": "LZ76",
           "Match length": "Match length", "zlib": "zlib", "bz2": "bz2", "lzma": "lzma", "PPMd": "PPMd"}
CLASSICAL = [DISPLAY[b] for b in R.BASE] + ["CTW", "Markov-BIC + JVHW"]
LMS = ["GRU LM", "Transformer LM"]
OURS = "Rate-PFN"

def prediction_table(path, pfn, variants=()):
    """One row per evaluation sequence with the entropy rate and all estimates."""
    d = pickle.load(open(path, "rb")); meta = d["meta"]; recs = [r for r in d["recs"] if not r["skipped"]]
    F = np.array([r["F"] for r in recs]); E = np.array([r["E"] for r in recs]); A = np.array([r["A"] for r in recs], float)
    df = pd.DataFrame(dict(source=[r["source"] for r in recs], n=[r["n"] for r in recs], rep=[r["rep"] for r in recs], h=[r["h"] for r in recs], A=A))
    df["group"] = df.source.map(lambda s: meta[s]["group"])
    df[OURS] = pfn.predict(F, E, A)
    for v in variants: df["variant:" + v] = pfn.predict(F, E, A, v)
    df["variant:center"] = pfn.predict(F, E, A, "center")
    s = pfn.sigma(F, E); df["sigma"] = s
    for i, b in enumerate(R.BASE): df[DISPLAY[b]] = E[:, i]
    df["CTW"] = [r["CTW"] for r in recs]; df["Markov-BIC + JVHW"] = [r["Markov-BIC + JVHW"] for r in recs]
    skipped = [(r["source"], r["n"], r["rep"]) for r in d["recs"] if r["skipped"]]
    return df, meta, skipped, (F, E, A)

def rmse(e): e = np.asarray(e, float); return float(np.sqrt(np.mean(e ** 2)))

def err(df, cols): return df[cols].sub(df["h"], axis=0)

def summary(df, ests, by=None):
    e = err(df, ests)
    if by is None: return pd.DataFrame({"RMSE": e.pow(2).mean().pow(0.5), "bias": e.mean(), "MAE": e.abs().mean()})
    return e.pow(2).groupby(df[by]).mean().pow(0.5)

def mean_rank(df, ests):
    return err(df, ests).abs().rank(axis=1, method="average").mean()

def cluster_boot_ratio(df, a, b, B=4000, seed=0, cluster="source"):
    """RMSE of a divided by the RMSE of b, with the 95% interval from B bootstrap resamples of whole clusters."""
    g = df.groupby(cluster); sa = g.apply(lambda x: ((x[a] - x["h"]) ** 2).sum()).values; sb = g.apply(lambda x: ((x[b] - x["h"]) ** 2).sum()).values
    cnt = g.size().values; rng = np.random.default_rng(seed); k = len(sa); idx = rng.integers(0, k, (B, k))
    r = np.sqrt(sa[idx].sum(1) / cnt[idx].sum(1)) / np.sqrt(sb[idx].sum(1) / cnt[idx].sum(1))
    return float(np.sqrt(sa.sum() / cnt.sum()) / np.sqrt(sb.sum() / cnt.sum())), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))

def per_source_rmse(df, ests): return err(df, ests).pow(2).groupby(df["source"]).mean().pow(0.5)

def wilcoxon_p(df, a, b):
    ps = per_source_rmse(df, [a, b]); d = ps[a] - ps[b]
    if np.allclose(d, 0): return 1.0
    return float(wilcoxon(ps[a], ps[b]).pvalue)

def win_rate(df, a, b):
    e = err(df, [a, b]).abs(); return float((e[a] < e[b]).mean() + 0.5 * (e[a] == e[b]).mean())

def coverage(df, q, alpha):
    lo = np.clip(df[OURS] - q * df["sigma"], 0, np.log(df["A"])); hi = np.clip(df[OURS] + q * df["sigma"], 0, np.log(df["A"]))
    return float(((df["h"] >= lo - 1e-9) & (df["h"] <= hi + 1e-9)).mean()), float((hi - lo).median())
