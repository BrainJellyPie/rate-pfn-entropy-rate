"""Inference API: Rate-PFN point estimate and split-conformal interval for one symbol sequence."""
import os, json, pickle, numpy as np
import ratelib as R

def design(F, E, cen, fcols=None, ecols=None):
    F = np.atleast_2d(F); E = np.atleast_2d(E); m = np.median(E[:, cen], axis=1)
    Fs = F if fcols is None else F[:, fcols]; Es = E if ecols is None else E[:, ecols]; Es = np.where(np.isfinite(Es), Es, m[:, None])
    return np.c_[Fs, Es - m[:, None], m], m

class RatePFN:
    def __init__(self, modeldir):
        d = pickle.load(open(os.path.join(modeldir, "ratepfn_models.pkl"), "rb"))
        self.models, self.info, self.cen = d["models"], d["info"], d["cen"]
        cf = os.path.join(modeldir, "conformal.json"); self.q = json.load(open(cf)) if os.path.exists(cf) else None

    def predict(self, F, E, A, name="main"):
        F = np.atleast_2d(F); E = np.atleast_2d(E); A = np.atleast_1d(A).astype(float); inf = self.info.get(name, self.info["main"])
        if name == "centre": p = np.median(E[:, self.cen], axis=1)
        elif inf["target"] == "direct":
            X = np.c_[F if inf["fcols"] is None else F[:, inf["fcols"]], np.nan_to_num(E)]; p = self.models[name].predict(np.nan_to_num(X))
        else:
            X, m = design(F, E, inf["cen"], inf["fcols"], inf["ecols"])
            p = m + self.models[name].predict(np.nan_to_num(X) if inf["kind"] == "mlp" else X)
        return np.clip(p, 0.0, np.log(A))

    def sigma(self, F, E):
        X, _ = design(F, E, self.cen); return np.maximum(self.models["sigma"].predict(X), 0.005)

    def interval(self, F, E, A, alpha=0.1):
        h = self.predict(F, E, A); s = self.sigma(F, E); q = self.q[str(alpha)]
        return h, np.clip(h - q * s, 0, np.log(np.atleast_1d(A).astype(float))), np.clip(h + q * s, 0, np.log(np.atleast_1d(A).astype(float)))

    def estimate(self, x, rng=None, alpha=0.1):
        """Entropy rate (nats/symbol) of one sequence with a (1 - alpha) split-conformal interval."""
        rng = rng or np.random.default_rng(0); F, E = R.analyse(np.asarray(x), rng); A = len(np.unique(x))
        h, lo, hi = self.interval(F, E, A, alpha); return float(h[0]), float(lo[0]), float(hi[0])
