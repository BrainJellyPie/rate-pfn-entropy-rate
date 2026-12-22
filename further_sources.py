"""Evaluate Rate-PFN and the classical estimators on the further set of 44 sources (three sequences at each of five lengths).
Usage: python further_sources.py WORKDIR RESULTSDIR
Writes RESULTSDIR/predictions_further.csv and RESULTSDIR/further.json (errors, ratios and interval coverage)."""
import os, sys, json, pickle, numpy as np, pandas as pd
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ratelib as R, sources as SRC, metrics as AN, reference_estimators as XB
from ratepfn import RatePFN
from multiprocessing import Pool

LENS = (300, 1000, 3000, 10000, 30000)
EXTRA = ["CTW", "Markov-BIC + JVHW", "NSB k=3", "Grassberger k=2", "Hilberg extrapolation"]


def work(item):
    i, name, spec, h, n, rep = item; rng = np.random.default_rng([13, i, n, rep]); x = SRC.draw(spec, n, rng)
    if len(np.unique(x)) < 2: return None
    F, E = R.analyse(x, rng); out = dict(source=name, n=n, rep=rep, h=h, A=int(len(np.unique(x))), F=F, E=E)
    out["CTW"] = R.ctw_best(x); out["Markov-BIC + JVHW"] = R.markov_jvhw(x); out.update(XB.extra(x)); return out


if __name__ == "__main__":
    workdir, res = sys.argv[1:3]; f = os.path.join(workdir, "evaluation", "further_sources.pkl")
    if os.path.exists(f): S = pickle.load(open(f, "rb"))
    else: S = SRC.build_sources("further"); pickle.dump(S, open(f, "wb"))
    items = [(i, nm, v[0], v[1], n, r) for i, (nm, v) in enumerate(S.items()) for n in LENS for r in range(3)]
    items.sort(key=lambda it: -it[4])
    with Pool(int(os.environ.get("RATEPFN_JOBS", os.cpu_count() or 1))) as pool: recs = [r for r in pool.imap_unordered(work, items) if r is not None]
    model = RatePFN(os.path.join(workdir, "models")); F, E = (np.array([r[k] for r in recs]) for k in "FE"); A = np.array([r["A"] for r in recs], float)
    D = pd.DataFrame({k: [r[k] for r in recs] for k in ["source", "n", "rep", "h", "A"] + EXTRA}); D["group"] = D.source.map(lambda s: S[s][2])
    D[AN.OURS] = model.predict(F, E, A); D["sigma"] = model.sigma(F, E)
    for i, b in enumerate(R.BASE): D[AN.DISPLAY[b]] = E[:, i]
    classical = [AN.DISPLAY[b] for b in R.BASE] + EXTRA; ests = [AN.OURS] + classical
    D.sort_values(["source", "n", "rep"]).to_csv(os.path.join(res, "predictions_further.csv"), index=False)
    out = dict(n_sources=int(D.source.nunique()), n_sequences=len(D), summary=AN.summary(D, ests).to_dict(), rank=AN.mean_rank(D, ests).to_dict(),
               by_group=AN.summary(D, ests, "group").to_dict(), coverage={a: AN.coverage(D, q, float(a)) for a, q in model.q.items()},
               coverage90_by_group={g: AN.coverage(d, model.q["0.1"], 0.1)[0] for g, d in D.groupby("group")},
               ratios={b: dict(zip(("ratio", "lo", "hi"), AN.cluster_boot_ratio(D, AN.OURS, b))) | {"p": AN.wilcoxon_p(D, AN.OURS, b), "win": AN.win_rate(D, AN.OURS, b)} for b in classical})
    json.dump(out, open(os.path.join(res, "further.json"), "w"), indent=1)
