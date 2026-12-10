"""Comparison with 22 classical estimators.
Adds NSB k=3, Grassberger k=2 and the Hilberg extrapolation (extra_baselines.py) and the learned baselines
(learned_baselines.py) to the test comparison, updates the test block of summary.json and writes comparison.json with
results by source class and memory order, cluster bootstraps, equal group weights, applications and the ground truth of
the hidden Markov models.
Usage: python comparison_analysis.py RESULTSDIR CACHEDIR"""
import os, sys, json, pickle, shutil, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analysis as AN
from run_analysis import jf

EXTRA = ["NSB k=3", "Grassberger k=2", "Hilberg extrapolation"]
CL22 = AN.CLASSICAL + EXTRA
CORPUS = ["English text", "European languages", "Korean jamo", "DNA / protein", "source code", "music"]
HMM = ["non-unifilar HMM", "large HMM"]
APP_NAME = {"Plug-in order 1": "Plug-in k=1", "Plug-in order 2": "Plug-in k=2", "Plug-in order 3": "Plug-in k=3", "Plug-in order 4": "Plug-in k=4",
            "Plug-in order 5": "Plug-in k=5", "CWJ order 3": "CWJ k=3", "CWJ order 5": "CWJ k=5", "KT mixture codelength": "KT mixture"}

def rm(d, c): return float(np.sqrt(np.mean((d[c] - d["h"]) ** 2)))

def cls_of(g): return "corpus chains" if g in CORPUS else ("hidden Markov models" if g in HMM else "classes absent from the prior")

if __name__ == "__main__":
    RD, CD = sys.argv[1:3]
    S = json.load(open(os.path.join(RD, "summary.json")))
    if not os.path.exists(os.path.join(RD, "summary_19classical.json")): shutil.copy(os.path.join(RD, "summary.json"), os.path.join(RD, "summary_19classical.json"))
    P = pd.read_csv(os.path.join(RD, "predictions_test.csv"))
    NB = pd.read_csv(os.path.join(RD, "predictions_test_extra_baselines.csv"))
    P = P.merge(NB[["source", "n", "rep"] + EXTRA], on=["source", "n", "rep"], how="left"); assert len(P) == 747 and P[EXTRA].notna().all().all()
    LB = pd.read_csv(os.path.join(RD, "predictions_test_learned_baselines.csv")).rename(columns={"selector": "Learned selector", "cwj_nA": "CWJ k=3, learned (n, A) correction"})
    P = P.merge(LB[["source", "n", "rep", "Learned selector", "CWJ k=3, learned (n, A) correction"]], on=["source", "n", "rep"], how="left")
    P.to_csv(os.path.join(RD, "predictions_test_all.csv"), index=False)
    # ---------------------------------------------------------------- test block with 22 classical estimators
    T = S["test"]; ests = [AN.OURS] + CL22
    T["summary"] = AN.summary(P, ests).to_dict(); T["rank"] = AN.mean_rank(P, ests).to_dict()
    T["by_n"] = AN.summary(P, ests, "n").to_dict(); T["by_group"] = AN.summary(P, ests, "group").to_dict()
    T["bias_by_n"] = AN.err(P, ests).groupby(P.n).mean().to_dict()
    ps = AN.per_source_rmse(P, ests); T["per_source"] = ps.to_dict(); T["sources_best"] = ps.idxmin(axis=1).value_counts().to_dict()
    T["oracle_best_classical"] = float(np.sqrt((AN.err(P, CL22).pow(2).groupby(P.source).mean().min(axis=1) * P.groupby("source").size()).sum() / len(P)))
    T["ratios"] = {}
    for b in CL22:
        r, lo, hi = AN.cluster_boot_ratio(P, AN.OURS, b); T["ratios"][b] = dict(ratio=r, lo=lo, hi=hi, p=AN.wilcoxon_p(P, AN.OURS, b), win=AN.win_rate(P, AN.OURS, b))
    lmcols = ["GRU LM", "Transformer LM"]; sub = P[P[lmcols].notna().all(axis=1)].copy(); e2 = [AN.OURS] + CL22 + lmcols
    T["lm"] = dict(n_seq=len(sub), summary=AN.summary(sub, e2).to_dict(), by_n=AN.summary(sub, e2, "n").to_dict(), bias_by_n=AN.err(sub, e2).groupby(sub.n).mean().to_dict(),
                   rank=AN.mean_rank(sub, e2).to_dict(), by_group=AN.summary(sub, e2, "group").to_dict(),
                   ratios={b: dict(zip(("ratio", "lo", "hi"), AN.cluster_boot_ratio(sub, AN.OURS, b))) | {"p": AN.wilcoxon_p(sub, AN.OURS, b), "win": AN.win_rate(sub, AN.OURS, b)} for b in lmcols})
    T["n_classical"] = len(CL22); S["test"] = T
    json.dump(jf(S), open(os.path.join(RD, "summary.json"), "w"), indent=1)
    # ---------------------------------------------------------------- analyses by class, order and cluster
    X = {}
    P["class"] = P.group.map(cls_of)
    X["classes"] = {}
    for c, d in P.groupby("class"):
        r = {b: rm(d, b) for b in CL22}; best = min(r, key=r.get)
        rr, lo, hi = AN.cluster_boot_ratio(d, AN.OURS, best)
        cov = float(((d[AN.OURS] - d.h).abs() <= S["conformal"]["q"]["0.1"] * d.sigma).mean())
        X["classes"][c] = dict(n_sources=int(d.source.nunique()), n_seq=len(d), pfn=rm(d, AN.OURS), bias=float((d[AN.OURS] - d.h).mean()), best=best, best_rmse=r[best],
                               ratio=rr, lo=lo, hi=hi, cwj3=r["CWJ k=3"], nsb3=r["NSB k=3"], coverage90=cov,
                               per_group_best={g: (min({b: rm(dg, b) for b in CL22}.items(), key=lambda kv: kv[1])) for g, dg in d.groupby("group")},
                               per_group_pfn={g: rm(dg, AN.OURS) for g, dg in d.groupby("group")})
    P["order"] = P.source.str.extract(r"order (\d)").astype(float)
    X["corpus_order"] = {}
    for o, d in P[P["class"] == "corpus chains"].groupby("order"):
        r = {b: rm(d, b) for b in CL22}; best = min(r, key=r.get)
        X["corpus_order"][int(o)] = dict(n_sources=int(d.source.nunique()), pfn=rm(d, AN.OURS), bias=float((d[AN.OURS] - d.h).mean()), best=best, best_rmse=r[best],
                                         nsb3=r["NSB k=3"], cwj3=r["CWJ k=3"], coverage90=float(((d[AN.OURS] - d.h).abs() <= S["conformal"]["q"]["0.1"] * d.sigma).mean()))
    P["corpus"] = P.source.str.replace(r",? order \d", "", regex=True)
    best_all = min(CL22, key=lambda b: rm(P, b)); X["best_classical"] = best_all
    X["cluster"] = {}
    for unit in ("source", "corpus", "group"):
        r, lo, hi = AN.cluster_boot_ratio(P, AN.OURS, best_all, cluster=unit); X["cluster"][unit] = dict(n_clusters=int(P[unit].nunique()), ratio=r, lo=lo, hi=hi)
    gm = P.groupby("group").apply(lambda d: pd.Series({"pfn": rm(d, AN.OURS), "best": rm(d, best_all)}))
    X["equal_groups"] = dict(pfn=float(np.sqrt((gm.pfn ** 2).mean())), best=float(np.sqrt((gm.best ** 2).mean())), ratio=float(np.sqrt((gm.pfn ** 2).mean() / (gm.best ** 2).mean())),
                             pfn_mean=float(gm.pfn.mean()), best_mean=float(gm.best.mean()))
    X["ratio_by_n"] = {int(n): rm(d, AN.OURS) / rm(d, best_all) for n, d in P.groupby("n")}
    X["bonferroni_max_p"] = float(max(T["ratios"][b]["p"] for b in CL22) * len(CL22))
    LBj = json.load(open(os.path.join(RD, "learned_baselines.json")))
    X["learned"] = dict(test={k: rm(P, k) for k in ("Learned selector", "CWJ k=3, learned (n, A) correction")}, dev=LBj["dev"], heldout=LBj["heldout_all"],
                        ratio_selector=AN.cluster_boot_ratio(P, AN.OURS, "Learned selector"), ratio_cwjna=AN.cluster_boot_ratio(P, AN.OURS, "CWJ k=3, learned (n, A) correction"))
    X["new_baselines_best_order"] = {"NSB": {k: rm(P.merge(NB[["source", "n", "rep", "NSB k=%d" % k]].rename(columns={"NSB k=%d" % k: "_x"}), on=["source", "n", "rep"]), "_x") for k in range(6)},
                                     "Grassberger": {k: rm(P.merge(NB[["source", "n", "rep", "Grassberger k=%d" % k]].rename(columns={"Grassberger k=%d" % k: "_x"}), on=["source", "n", "rep"]), "_x") for k in range(6)}}
    # ---------------------------------------------------------------- applications with the added estimators
    ex = pickle.load(open(os.path.join(CD, "apps", "extra_baselines.pkl"), "rb")); A = {}
    b = pickle.load(open(os.path.join(CD, "apps", "bifurcation.pkl"), "rb")); B = pd.DataFrame(b["recs"]); B = B[~B.skipped.astype(bool)]
    lam = dict(zip(np.round(b["r"], 5), np.maximum(b["lyap"], 0))); B["h"] = [lam[round(r, 5)] for r in B.r]; B = B.merge(ex["bifurcation"], on=["r", "n"]).rename(columns=APP_NAME)
    A["bifurcation"] = {int(n): {k: rm(d, k) for k in ["pfn"] + CL22} for n, d in B.groupby("n")}
    A["bifurcation_chaotic"] = {int(n): {k: rm(d[d.h > 0.01], k) for k in ["pfn"] + CL22} for n, d in B.groupby("n")}
    s = pickle.load(open(os.path.join(CD, "apps", "switch.pkl"), "rb")); W = pd.DataFrame(s["recs"]).merge(ex["switch"], on="start").rename(columns=APP_NAME); tr = np.array(s["truth"]); sg, w = s["seg"], s["w"]
    W["inside"] = [(a // sg) == ((a + w - 1) // sg) for a in W.start]; W = W[W.inside].copy(); W["h"] = [tr[a // sg] for a in W.start]
    A["switch"] = {k: rm(W, k) for k in ["pfn"] + [c for c in CL22 if c in W]}
    cv = pd.DataFrame(pickle.load(open(os.path.join(CD, "apps", "convergence.pkl"), "rb"))["recs"]); cv = cv[~cv.skipped.astype(bool)].merge(ex["convergence"], on=["source", "n", "rep"]).rename(columns=APP_NAME)
    A["convergence_median_error"] = {src: {int(n): {k: float(np.median(d[k] - d.h)) for k in ["pfn", "NSB k=3", "CWJ k=3", "Match length", "Hilberg extrapolation"]} for n, d in ds.groupby("n")} for src, ds in cv.groupby("source")}
    rmap = pd.DataFrame(pickle.load(open(os.path.join(CD, "apps", "realmap.pkl"), "rb"))["recs"]).merge(ex["realmap"], on=["source", "excerpt"]).rename(columns=APP_NAME)
    A["realmap_means"] = rmap.groupby("source")[["pfn", "NSB k=3", "CWJ k=3", "Match length", "LZ76", "PPMd full corpus"]].mean().to_dict()
    X["apps"] = A
    # ---------------------------------------------------------------- ground truth of the hidden Markov models
    meta = pickle.load(open(os.path.join(CD, "eval", "test.pkl"), "rb"))["meta"]
    X["hmm_truth"] = {s_: {k: v for k, v in meta[s_].get("info", {}).items() if k in ("gap", "se", "half_gap", "halfwidth")} for s_ in meta if "HMM" in s_}
    json.dump(jf(X), open(os.path.join(RD, "comparison.json"), "w"), indent=1)
    print("best classical", best_all, "| classes", {c: (round(v["pfn"], 3), v["best"], round(v["best_rmse"], 3), round(v["ratio"], 3)) for c, v in X["classes"].items()})
    print("cluster", {k: (round(v["ratio"], 3), round(v["lo"], 3), round(v["hi"], 3)) for k, v in X["cluster"].items()}, "equal", {k: round(v, 3) for k, v in X["equal_groups"].items()})
    print("ratio by n", {k: round(v, 3) for k, v in X["ratio_by_n"].items()}, "bonferroni", X["bonferroni_max_p"])
    print("learned", X["learned"]); print("hmm truth", X["hmm_truth"])
