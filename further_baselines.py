"""Block estimators at the true order of the corpus chains, and a context-mixing compressor on the test sequences.
Usage: python further_baselines.py WORKDIR RESULTSDIR

known_order   CWJ and NSB conditional entropies at the true order of each chain fitted to a corpus (test set and further set)
compressor    code length of each test sequence under the context-mixing compressor, without any other text"""
import os, sys, re, pickle, tempfile, numpy as np, pandas as pd
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ratelib as R, sources as SRC, reference_estimators as XB, raw_corpora as RC, further_sources as FS


def known_order(x, k):
    x = R.canon(np.asarray(x).astype(np.int64)); A = int(x.max()) + 1; n = len(x); hc, hn = [0.0, 0.0], [0.0, 0.0]
    for j, m in enumerate((k, k + 1)):
        _, c = R.kgram_counts(x, m, A); v, f = R.fingerprint(c); hc[j] = R.h_cwj(v, f, n - m + 1); hn[j] = XB.H_nsb(v, f, float(A) ** m)
    return tuple(float(np.clip(h[1] - h[0], 0.0, np.log(A))) for h in (hc, hn))


if __name__ == "__main__":
    workdir, res = sys.argv[1:3]; folder = tempfile.mkdtemp(); RC.build(folder); orders, codes = [], []
    test = [dict(set="test", **{k: r[k] for k in ("source", "n", "rep", "h", "x")}) for r in pickle.load(open(os.path.join(workdir, "evaluation", "test.pkl"), "rb"))["recs"] if r is not None and not r.get("skipped")]
    S = pickle.load(open(os.path.join(workdir, "evaluation", "further_sources.pkl"), "rb")); further = []
    for i, (nm, v) in enumerate(S.items()):                 # the sequences of further_sources.py
        if "order" in nm: further += [dict(set="further", source=nm, n=n, rep=rep, h=v[1], x=SRC.draw(v[0], n, np.random.default_rng([13, i, n, rep]))) for n in FS.LENS for rep in range(3)]
    for r in test + further:
        x = r.pop("x"); m = re.search(r"order (\d)", r["source"])
        if m: c, h = known_order(x, int(m.group(1))); orders.append(dict(r, order=int(m.group(1)), CWJ=c, NSB=h))
        if r["set"] == "test": codes.append(dict(r, compressor=RC.code_length(np.unique(x, return_inverse=True)[1], 0, folder)))
    pd.DataFrame(orders).to_csv(os.path.join(res, "predictions_known_order.csv"), index=False); pd.DataFrame(codes).to_csv(os.path.join(res, "predictions_compressor.csv"), index=False)
