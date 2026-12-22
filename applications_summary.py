"""Statistics of the applications (output of applications.py) in one JSON file.
Usage: python applications_summary.py APPLICATIONSDIR SOURCESPKL OUTJSON"""
import os, sys, json, pickle, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ratelib as R
from evaluate import to_json

NAME = {b: b for b in R.BASE}; NAME.update({"Plug-in order 1": "Plug-in k=1", "Plug-in order 2": "Plug-in k=2", "Plug-in order 3": "Plug-in k=3", "Plug-in order 4": "Plug-in k=4",
        "Plug-in order 5": "Plug-in k=5", "CWJ order 3": "CWJ k=3", "CWJ order 5": "CWJ k=5", "KT mixture codelength": "KT mixture"})
def ren(d): return {NAME.get(k, k): v for k, v in d.items()}

if __name__ == "__main__":
    ad, sourcefile, out = sys.argv[1:4]; S = pickle.load(open(sourcefile, "rb")); OUT = {}
    f = os.path.join(ad, "bifurcation.pkl")
    if os.path.exists(f):
        B = pickle.load(open(f, "rb")); r = B["r"]; lam = np.maximum(B["lyap"], 0); att = B["attractor"][:, ::2]
        est = {}; rm = {}
        for n in (1000, 10000):
            recs = {round(x["r"], 6): ren(x) for x in B["recs"] if x["n"] == n and not x["skipped"]}
            keys = ["pfn", "lo", "hi", "Match length", "Markov-BIC + CWJ", "CTW", "PPMd", "LZ76", "LZ78", "Markov-BIC + JVHW", "KT mixture"]
            E = {k: [recs.get(round(float(x), 6), {}).get(k, np.nan) for x in r] for k in keys}; E["Rate-PFN"] = E.pop("pfn"); est[str(n)] = E
            rm[str(n)] = {k: float(np.sqrt(np.nanmean((np.array(v, float) - lam) ** 2))) for k, v in E.items() if k not in ("lo", "hi")}
            rm[str(n)]["coverage90"] = float(np.nanmean((lam >= np.array(E["lo"]) - 1e-9) & (lam <= np.array(E["hi"]) + 1e-9)))
        OUT["bifurcation"] = dict(r=r, lyap_pos=lam, attractor=att, est=est, rmse=rm)
    f = os.path.join(ad, "convergence.pkl")
    if os.path.exists(f):
        C = pickle.load(open(f, "rb")); D = pd.DataFrame([ren(x) for x in C["recs"] if not x["skipped"]]); D = D.rename(columns={"pfn": "Rate-PFN"})
        curves = {}
        for nm in C["sources"]:
            d = D[D.source == nm]; cur = {"h": float(d.h.iloc[0])}
            for e in ("Rate-PFN", "CTW", "PPMd", "Match length", "Markov-BIC + CWJ", "LZ76"):
                g = d.groupby("n")[e]; cur[e] = dict(median=[g.median().get(n, np.nan) for n in C["n"]], q25=[g.quantile(0.25).get(n, np.nan) for n in C["n"]], q75=[g.quantile(0.75).get(n, np.nan) for n in C["n"]])
            cur["coverage90"] = [float(((d[d.n == n].h >= d[d.n == n]["lo"]) & (d[d.n == n].h <= d[d.n == n]["hi"])).mean()) for n in C["n"]]
            curves[nm] = cur
        short = {"English Edgeworth chars, order 3": "English, order-3 chain", "Korean jamo, order 4": "Korean jamo, order 4", "large HMM 3 (21 states, 8 symbols)": "large HMM (21 states)",
                 "semi-Markov, 2 symbols, zeta(2.3) runs": "semi-Markov, zeta(2.3) runs", "logistic map r=3.900": "logistic map, r = 3.9"}
        OUT["convergence"] = dict(sources=C["sources"], short=[short.get(s, s) for s in C["sources"]], n=list(C["n"]), curves=curves)
    f = os.path.join(ad, "source_change.pkl")
    if os.path.exists(f):
        Wd = pickle.load(open(f, "rb")); recs = sorted([ren(x) for x in Wd["recs"]], key=lambda x: x["start"])
        grp = {nm: S[nm][2] for nm in Wd["names"]}
        shortw = {"Bach soprano intervals, order 1": "Bach", "English Edgeworth chars, order 3": "English", "logistic map r=3.650": "logistic", "E. coli proteome, order 1": "protein", "semi-Markov, 3 symbols, Poisson(4) runs": "semi-Markov"}
        OUT["source_change"] = dict(center=[x["start"] + Wd["w"] / 2 for x in recs], **{"Rate-PFN": [x["pfn"] for x in recs], "lo": [x["lo"] for x in recs], "hi": [x["hi"] for x in recs]},
                             **{e: [x[e] for x in recs] for e in ("Match length", "Markov-BIC + CWJ", "PPMd", "LZ76")}, true_rate=Wd["true_rate"], seg=Wd["seg"], w=Wd["w"],
                             names=Wd["names"], short=[shortw[n] for n in Wd["names"]], groups=[grp[n] for n in Wd["names"]])
        # windows that lie inside one segment
        c = np.array(OUT["source_change"]["center"]); seg = Wd["seg"]; w = Wd["w"]; inside = np.array([(cc - w / 2) // seg == (cc + w / 2 - 1) // seg for cc in c])
        tv = np.array([Wd["true_rate"][int((cc - w / 2) // seg)] for cc in c])
        OUT["source_change"]["rmse_inside"] = {e: float(np.sqrt(np.mean((np.array(OUT["source_change"][e])[inside] - tv[inside]) ** 2))) for e in ("Rate-PFN", "Match length", "Markov-BIC + CWJ", "PPMd", "LZ76")}
    f = os.path.join(ad, "raw_excerpts.pkl")
    if os.path.exists(f):
        RM = pickle.load(open(f, "rb")); D = pd.DataFrame([ren(x) for x in RM["recs"]]).rename(columns={"pfn": "Rate-PFN", "PPMd full corpus": "PPMd full"})
        cols = ["Rate-PFN", "lo", "hi", "GRU LM", "Transformer LM", "PPMd", "CTW", "Markov-BIC + CWJ", "Markov-BIC + JVHW", "Match length", "PPMd full"]
        rows = {nm: {c_: float(d[c_].mean()) for c_ in cols} | {"sd_Rate-PFN": float(d["Rate-PFN"].std(ddof=1)), "A": int(d.A.max())} for nm, d in D.groupby("source")}
        OUT["raw_excerpts"] = dict(rows=rows, sizes=RM["sizes"])
    json.dump(to_json(OUT), open(out, "w"))
