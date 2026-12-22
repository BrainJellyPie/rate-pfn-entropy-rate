"""Statistics of the raw-corpus measurements, the long sequences, the word chains and the comparisons across source sets.
Usage: python corpora_summary.py WORKDIR RESULTSDIR
Reads the output of applications.py, raw_corpora.py, generated_text.py, word_chains.py and long_records.py and the prediction tables of
the test sources and of the further sources, and writes RESULTSDIR/corpora_summary.json."""
import os, sys, json, pickle, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ratelib as R, metrics as AN

OUR = "Rate-PFN"; DISP = {b: AN.DISPLAY[b] for b in R.BASE}
rms = lambda e: float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))


def table(path): return pd.DataFrame(pickle.load(open(path, "rb"))).rename(columns=DISP)


def boot(D, a, b, B=4000):
    """Interval of the RMSE ratio of the error columns a and b from resamples of whole sources."""
    g = pd.DataFrame(dict(a=D[a] ** 2, b=D[b] ** 2, s=D.source)).groupby("s").sum().values; rng = np.random.default_rng(0); r = []
    for _ in range(B): s = g[rng.integers(0, len(g), len(g))].sum(0); r.append(np.sqrt(s[0] / s[1]))
    return [float(np.sqrt(g[:, 0].sum() / g[:, 1].sum()))] + [float(v) for v in np.percentile(r, [2.5, 97.5])]


def pairwise(D, cols):
    """RMSE of the estimated difference between two sources, averaged over all pairs of sources."""
    E = D[cols].sub(D.h, axis=0); mu = E.groupby(D.source).mean().values; ms = (E ** 2).groupby(D.source).mean().values; i, j = np.triu_indices(len(mu), 1)
    return {c: float(np.sqrt((ms[i, k] + ms[j, k] - 2 * mu[i, k] * mu[j, k]).mean())) for k, c in enumerate(cols)}


def by_group(D, classical):
    """Most accurate classical estimator of each source group."""
    return np.sqrt((D[classical].sub(D.h, axis=0) ** 2).groupby(D.group).mean()).idxmin(axis=1)


if __name__ == "__main__":
    workdir, res = sys.argv[1:3]; ap = lambda f: os.path.join(workdir, "applications", f + ".pkl"); out = {}
    T = pd.read_csv(os.path.join(res, "predictions_test.csv")); X = pd.read_csv(os.path.join(res, "predictions_further.csv"))
    B = pd.read_csv(os.path.join(res, "predictions_test_reference_estimators.csv")); key = ["source", "n", "rep"]
    T = T.merge(B[key + ["NSB k=3", "Grassberger k=2", "Hilberg extrapolation"]], on=key) if "NSB k=3" not in T else T
    classical = [c for c in X.columns if c not in key + ["h", "A", "group", OUR, "sigma"]]
    # classical estimators chosen for each source group
    lab = {"test": by_group(T, classical), "further": by_group(X, classical)}; P = []
    for nm, D, other in (("test", T, "further"), ("further", X, "test")):
        D = D.reset_index(drop=True); D["e"] = D[OUR] - D.h; D["set"] = nm
        for k, l in (("same", lab[nm]), ("other", lab[other])): D[k] = [D.at[i, l[g]] - D.at[i, "h"] for i, g in enumerate(D.group)]
        P.append(D)
    P = pd.concat(P, ignore_index=True); sets = {"test": P[P.set == "test"], "further": P[P.set == "further"], "both": P}
    out["group_choice"] = {nm: {k: dict(ours=rms(D.e), chosen=rms(D[k]), ratio=boot(D, "e", k)) for k in ("same", "other")} for nm, D in sets.items()}
    out["pairwise"] = {nm: {int(n): pairwise(d, [OUR] + classical) for n, d in D.groupby("n")} for nm, D in (("test", T), ("further", X))}
    # raw corpora against the reference code length
    C = pd.DataFrame(pickle.load(open(ap("raw_excerpts"), "rb"))["recs"]).rename(columns=dict(DISP, pfn=OUR, **{"PPMd full corpus": "PPMd, whole corpus"})).merge(table(ap("reference")), on=["source", "excerpt"])
    C = C.merge(pickle.load(open(os.path.join(workdir, "applications", "reference_estimators.pkl"), "rb"))["raw_excerpts"], on=["source", "excerpt"]); EU = C.source.isin(["French", "German", "Finnish", "Greek", "Spanish", "Italian"])
    ests = [OUR, "NSB k=3", "CWJ k=3", "Match length", "PPMd, whole corpus", "PPMd", "CTW", "GRU LM", "Transformer LM"]
    out["reference"] = dict(by_corpus=C.groupby("source").reference.mean().to_dict(), covered=float(((C.reference >= C.lo) & (C.reference <= C.hi)).mean()),
                            spearman=float(C.groupby("source")[[OUR, "reference"]].mean().corr("spearman").iloc[0, 1]),
                            **{k: {e: dict(rms=rms((d[e] - d.reference).dropna()), mean=float((d[e] - d.reference).mean())) for e in ests} for k, d in (("all", C), ("european", C[EU]))})
    L = table(ap("languages")); g = L.groupby("source"); c_ = [OUR, "NSB k=3", "CWJ k=3", "Match length"]
    out["languages"] = dict(mean=g[c_].mean().to_dict(), sd=g[c_].std().to_dict(), n=int(g.size().iloc[0]))
    out["languages"]["second_half"] = table(ap("halves")).set_index("source").reference.to_dict()
    W = table(ap("prefixes")).merge(table(ap("reference")), on=["source", "excerpt"])
    out["prefixes"] = {int(n): {e: rms(d[e] - d.reference) for e in c_} for n, d in W.groupby("n")}
    out["prefixes_european"] = {int(n): {e: rms(d[e] - d.reference) for e in c_} for n, d in W[W.source.isin(C[EU].source)].groupby("n")}
    # 100,000 symbols, word chains and language models on long records
    ce = [OUR] + classical
    out["long"] = {}
    for f in ("long", "longest"):
        G = table(ap(f)); out["long"][int(G.n.iloc[0])] = dict(sequences=len(G), rmse={e: rms(G[e] - G.h) for e in ce}, bias={e: float((G[e] - G.h).mean()) for e in ce}, covered=float(((G.h >= G.lo - 1e-9) & (G.h <= G.hi + 1e-9)).mean()),
                                                              by_group={g: {e: rms(d[e] - d.h) for e in ce} for g, d in G.groupby("group")})
    out["learning"] = {k: dict(zip(d.learned.tolist(), d.reference.tolist())) for k, d in table(ap("learning")).groupby("source")}
    # classical estimators at the true order of the corpus chains, compressor on the test sequences
    K = pd.read_csv(os.path.join(res, "predictions_known_order.csv")).merge(pd.concat([T.assign(set="test"), X.assign(set="further")])[key + ["set", OUR]], on=key + ["set"]); K["source"] = K["set"] + K.source
    for e in (OUR, "CWJ", "NSB"): K["e " + e] = K[e] - K.h
    out["known_order"] = {nm: {e: dict(rmse=rms(d["e " + e]), ratio=boot(d, "e " + OUR, "e " + e)) for e in (OUR, "CWJ", "NSB")} for nm, d in (("test", K[K.set == "test"]), ("further", K[K.set == "further"]), ("both", K))}
    Z = pd.read_csv(os.path.join(res, "predictions_compressor.csv")); out["compressor"] = dict(rmse=rms(Z.compressor - Z.h), bias=float((Z.compressor - Z.h).mean()))
    D = table(ap("word_chains")); ce = [OUR, "compositional prior"] + classical
    out["word_chains"] = {str(o): dict(rmse={e: rms(d[e] - d.h) for e in ce}, bias={e: float((d[e] - d.h).mean()) for e in ce}, by_n={int(n): {e: rms(q[e] - q.h) for e in ce} for n, q in d.groupby("n")},
                                       covered=float(((d.h >= d.lo) & (d.h <= d.hi)).mean())) for o, d in D.groupby("order")}
    if os.path.exists(ap("long_lm")): out["long_lm"] = [{k: r[k] for k in ("source", "h", "n", "rep", "rate", "steps", "Rate-PFN", "lo", "hi")} for r in pickle.load(open(ap("long_lm"), "rb"))]
    # text generated by recurrent networks and Markov chains of order one to six, both from ten corpora
    for f, by in (("neural", "n"), ("orders", "order")):
        D = table(ap(f)); D["unit"] = D.source; ce = [OUR] + classical; D["e"] = D[OUR] - D.h
        cut = {"all": D, **({"n >= 3000": D[D.n >= 3000]} if f == "neural" else {}), **{"%s = %d" % (by, k): d for k, d in D.groupby(by)}}
        out[f] = {k: dict(sequences=len(d), rmse={e: rms(d[e] - d.h) for e in ce}, bias=float(d.e.mean()), covered=float(((d.h >= d.lo - 1e-9) & (d.h <= d.hi + 1e-9)).mean())) for k, d in cut.items()}
        for k, d in cut.items():
            b = min(classical, key=lambda e: out[f][k]["rmse"][e]); d = d.assign(b=d[b] - d.h); out[f][k].update(best=b, ratio=boot(d, "e", "b"))
        out[f]["rates"] = D.groupby("source").h.first().to_dict() if f == "neural" else {"%s, order %d" % k: float(v) for k, v in D.groupby(["source", "order"]).h.first().items()}
        if f == "neural": out[f]["largest standard error"] = float(D.se.max())
    json.dump(out, open(os.path.join(res, "corpora_summary.json"), "w"), indent=1)
