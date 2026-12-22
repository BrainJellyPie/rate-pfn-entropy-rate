"""Compute the evaluation statistics from the simulated sequences, the evaluation sequences and the trained models.
Writes OUTDIR/summary.json and OUTDIR/predictions_{dev,test}.csv.
Usage: python evaluate.py SIMDIR EVALDIR MODELDIR OUTDIR"""
import os, sys, json, pickle, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ratelib as R, metrics as AN
from ratepfn import RatePFN
from train_models import load

def to_json(x):
    if isinstance(x, np.ndarray): return to_json(x.tolist())
    if isinstance(x, dict): return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [to_json(v) for v in x]
    if isinstance(x, (np.floating, float)): return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.integer,)): return int(x)
    return x

if __name__ == "__main__":
    simdir, evd, mdir, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True); S = {}
    pfn = RatePFN(mdir); info = pfn.info; variants = [v for v in info if v not in ("main",) and not v.startswith("crossfit")]
    # ------------------------------------------------ held-out simulated sequences and calibration of the intervals
    Fh, Eh, Hh, Mh = load(simdir, "heldout_5*.npz"); Ah = Mh["A"].astype(float); kind = Mh["kind"]; nh = Mh["n"].astype(float)
    P = pd.DataFrame({"h": Hh, "A": Ah, "kind": kind, "n": nh, "chunk": Mh["chunk"]})
    P[AN.OURS] = pfn.predict(Fh, Eh, Ah); P["sigma"] = pfn.sigma(Fh, Eh); P["variant:center"] = pfn.predict(Fh, Eh, Ah, "center")
    for v in variants: P["variant:" + v] = pfn.predict(Fh, Eh, Ah, v)
    for i, b in enumerate(R.BASE): P[AN.DISPLAY[b]] = Eh[:, i]
    cal = P[P.chunk <= 5002]; tst = P[P.chunk > 5002]
    # each calibration score uses the model trained without the family of the sequence, so that the intervals allow for new families
    out_of_family = np.array([cal["variant:without_" + k].iloc[i] for i, k in enumerate(cal.kind)])
    sc = np.abs(cal["h"] - out_of_family) / cal["sigma"]; q = {}
    for a in (0.5, 0.2, 0.1, 0.05):
        k = int(np.ceil((len(sc) + 1) * (1 - a))); q[str(a)] = float(np.sort(sc)[min(k, len(sc)) - 1])
    json.dump(q, open(os.path.join(mdir, "conformal.json"), "w")); pfn.q = q
    classical17 = [AN.DISPLAY[b] for b in R.BASE]
    ests_h = [AN.OURS] + classical17
    S["heldout"] = dict(n=len(P), summary=AN.summary(P, ests_h).to_dict(), rank=AN.mean_rank(P, ests_h).to_dict(),
                        by_kind=AN.summary(P, ests_h, "kind").to_dict(), counts_kind=P.kind.value_counts().to_dict())
    P["nbin"] = pd.cut(P.n, [0, 1000, 3000, 10000, 1e9], labels=["<1k", "1k-3k", "3k-10k", ">10k"])
    S["heldout"]["by_nbin"] = AN.summary(P, ests_h, "nbin").to_dict()
    S["conformal"] = {"q": q, "heldout_test": {a: dict(zip(("coverage", "median_width"), AN.coverage(tst, qa, float(a)))) for a, qa in q.items()}}
    # ------------------------------------------------ simulated sequences by memory order or family and by length
    G = {}
    for pat, key in (("grid_*.npz", "order"), ("gridfam_*.npz", "family")):
        Fg, Eg, Hg, Mg = load(simdir, pat); Ag = Mg["A"].astype(float); D = pd.DataFrame({"h": Hg, "n": Mg["n"].astype(int), "kind": Mg["kind"]})
        D[AN.OURS] = pfn.predict(Fg, Eg, Ag)
        for i, b in enumerate(R.BASE): D[AN.DISPLAY[b]] = Eg[:, i]
        e = AN.err(D, ests_h); G[key] = dict(bias=e.groupby([D.kind, D.n]).mean().to_dict(), rmse=e.pow(2).groupby([D.kind, D.n]).mean().pow(0.5).to_dict(),
                                            rank=e.abs().rank(axis=1).groupby([D.kind, D.n]).mean().to_dict())
        G[key] = {m: {est: {"%s|%d" % k_: v for k_, v in d.items()} for est, d in G[key][m].items()} for m in G[key]}
    S["grid"] = G
    # ------------------------------------------------ development and test sources
    for which in ("dev", "test"):
        df, meta, skipped, (F, E, A) = AN.prediction_table(os.path.join(evd, which + ".pkl"), pfn, variants)
        lmcols = []
        for kind_, col in (("gru", "GRU LM"), ("tf", "Transformer LM")):
            f = os.path.join(evd, "%s_lm_%s.pkl" % (which, kind_))
            if os.path.exists(f):
                L = pickle.load(open(f, "rb")); df[col] = [L.get((s, n, r), {}).get("rate", np.nan) for s, n, r in zip(df.source, df.n, df.rep)]; lmcols.append(col)
        df.to_csv(os.path.join(out, "predictions_%s.csv" % which), index=False)
        ests = [AN.OURS] + AN.CLASSICAL; base = AN.CLASSICAL
        R_ = dict(n_seq=len(df), n_sources=int(df.source.nunique()), skipped=skipped, meta=meta)
        R_["summary"] = AN.summary(df, ests).to_dict()
        R_["rank"] = AN.mean_rank(df, ests).to_dict()
        R_["by_n"] = AN.summary(df, ests, "n").to_dict(); R_["by_group"] = AN.summary(df, ests, "group").to_dict()
        R_["bias_by_n"] = AN.err(df, ests).groupby(df.n).mean().to_dict()
        ps = AN.per_source_rmse(df, ests); R_["per_source"] = ps.to_dict()
        R_["best_classical_per_source"] = float(np.sqrt((AN.err(df, base).pow(2).groupby(df.source).mean().min(axis=1) * df.groupby("source").size()).sum() / len(df)))
        R_["sources_best"] = ps.idxmin(axis=1).value_counts().to_dict()
        R_["ratios"] = {}
        for b in base:
            r, lo, hi = AN.cluster_boot_ratio(df, AN.OURS, b); R_["ratios"][b] = dict(ratio=r, lo=lo, hi=hi, p=AN.wilcoxon_p(df, AN.OURS, b), win=AN.win_rate(df, AN.OURS, b))
        R_["group_of"] = {s: meta[s]["group"] for s in meta}
        R_["variants"] = {v: AN.summary(df, ["variant:" + v]).loc["variant:" + v, "RMSE"] for v in variants + ["center"]}
        R_["variants_by_group"] = AN.summary(df, ["variant:" + v for v in variants + ["center"]] + [AN.OURS], "group").to_dict()
        R_["conformal"] = {a: dict(zip(("coverage", "median_width"), AN.coverage(df, qa, float(a)))) for a, qa in q.items()}
        R_["conformal_by_group"] = {a: {g: AN.coverage(d, qa, float(a))[0] for g, d in df.groupby("group")} for a, qa in q.items()}
        if lmcols:
            sub = df[df[lmcols].notna().all(axis=1)].copy(); e2 = [AN.OURS] + base + lmcols
            R_["lm"] = dict(n_seq=len(sub), summary=AN.summary(sub, e2).to_dict(), by_n=AN.summary(sub, e2, "n").to_dict(), bias_by_n=AN.err(sub, e2).groupby(sub.n).mean().to_dict(),
                            rank=AN.mean_rank(sub, e2).to_dict(), by_group=AN.summary(sub, e2, "group").to_dict(),
                            ratios={b: dict(zip(("ratio", "lo", "hi"), AN.cluster_boot_ratio(sub, AN.OURS, b))) | {"p": AN.wilcoxon_p(sub, AN.OURS, b), "win": AN.win_rate(sub, AN.OURS, b)} for b in lmcols})
        S[which] = R_
    # ------------------------------------------------ variants of Rate-PFN on the held-out simulated sequences
    S["variants_heldout"] = {v: AN.rmse(P["variant:" + v] - P["h"]) for v in variants + ["center"]}
    S["without_heldout_kind"] = {k: dict(main=AN.rmse(P.loc[P.kind == k, AN.OURS] - P.loc[P.kind == k, "h"]), left_out=AN.rmse(P.loc[P.kind == k, "variant:without_" + k] - P.loc[P.kind == k, "h"]),
                                     best_classical=float(AN.summary(P[P.kind == k], classical17)["RMSE"].min()), n=int((P.kind == k).sum())) for k in np.unique(kind) if "variant:without_" + k in P}
    S["train_rmse_classical"] = dict(zip(AN.CLASSICAL[:17], map(float, pickle.load(open(os.path.join(mdir, "ratepfn_models.pkl"), "rb"))["train_rmse"])))
    S["center"] = [R.BASE[i] for i in pfn.cen]
    # compositional processes, which lie outside the eight training families
    Fl, El, Hl, Ml = load(simdir, "heldout_compositional_*.npz"); Al = Ml["A"].astype(float); D = pd.DataFrame({"h": Hl, "A": Al, "n": Ml["n"]})
    D[AN.OURS] = pfn.predict(Fl, El, Al); D["sigma"] = pfn.sigma(Fl, El)
    for i, b in enumerate(R.BASE): D[AN.DISPLAY[b]] = El[:, i]
    sm = AN.summary(D, ests_h); S["compositional"] = dict(n=len(D), summary=sm.to_dict(), rank=AN.mean_rank(D, ests_h).to_dict(),
        coverage90=AN.coverage(D, q["0.1"], 0.1)[0], by_nbin=AN.summary(D.assign(nb=pd.cut(D.n, [0, 1000, 3000, 10000, 1e9], labels=["<1k", "1k-3k", "3k-10k", ">10k"])), ests_h, "nb").to_dict())
    ab = os.path.join(os.path.dirname(mdir.rstrip("/")), "compare_priors.json")
    if os.path.exists(ab): S["prior_comparison"] = json.load(open(ab))
    tj = os.path.join(os.path.dirname(mdir.rstrip("/")), "capacity.json")
    if os.path.exists(tj): S["capacity"] = json.load(open(tj))
    md = pickle.load(open(os.path.join(mdir, "ratepfn_models.pkl"), "rb")); S["training"] = dict(n_train=md.get("n_train"), kinds=md.get("kinds"), lgb=md.get("lgb"))
    json.dump(to_json(S), open(os.path.join(out, "summary.json"), "w"), indent=1)
