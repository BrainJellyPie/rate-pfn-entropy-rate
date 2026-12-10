"""Neural language-model baselines: a per-sequence GRU and a per-sequence causal transformer.

The estimate is the held-out cross-entropy (nats/symbol) on the last 20 % of the sequence after training on the first
70 % with early stopping on the 10 % in between. This is how model loss is read as an estimate of the entropy rate.
"""
import math, time, numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)

class GRULM(nn.Module):
    def __init__(self, A, H=64):
        super().__init__(); self.emb = nn.Embedding(A, 32); self.rnn = nn.GRU(32, H, batch_first=True); self.out = nn.Linear(H, A)
    def forward(self, x, h=None):
        y, h = self.rnn(self.emb(x), h); return self.out(y), h

class TinyTransformer(nn.Module):
    def __init__(self, A, d=64, L=2, heads=4, ctx=64):
        super().__init__(); self.emb = nn.Embedding(A, d); self.pos = nn.Embedding(ctx, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L); self.ln = nn.LayerNorm(d); self.out = nn.Linear(d, A); self.ctx = ctx
        self.register_buffer("mask", torch.triu(torch.full((ctx, ctx), float("-inf")), 1))
    def forward(self, x, h=None):
        T = x.shape[1]; z = self.emb(x) + self.pos(torch.arange(T))[None]; z = self.enc(z, mask=self.mask[:T, :T], is_causal=True)
        return self.out(self.ln(z)), None

def _windows(seq, ctx, idx):
    return torch.stack([seq[i:i + ctx + 1] for i in idx])

@torch.no_grad()
def _eval_gru(model, warm, seq):
    """Sequential evaluation with the hidden state warmed up on the preceding segment."""
    model.eval(); _, h = model(warm[None, :-1]) if len(warm) > 1 else (None, None)
    inp = torch.cat([warm[-1:], seq[:-1]])[None]; logits, _ = model(inp, h)
    return nn.functional.cross_entropy(logits[0], seq, reduction="sum").item() / len(seq)

@torch.no_grad()
def _eval_tf(model, warm, seq, ctx):
    """Score each target with at least ctx/2 symbols of context (blocks of ctx/2 targets)."""
    model.eval(); full = torch.cat([warm[-ctx:], seq]); t = len(full) - len(seq); tot = 0.0; half = ctx // 2
    while t < len(full):
        e = min(t + half, len(full)); a = max(0, e - ctx)
        logits, _ = model(full[a:e - 1][None]); lp = nn.functional.cross_entropy(logits[0], full[a + 1:e], reduction="none")
        tot += lp[t - (a + 1):].sum().item(); t = e
    return tot / len(seq)

def lm_rate(x, kind="gru", seed=0, ctx=64, batch=32, max_steps=800, min_steps=100, epochs=40, eval_every=25, patience=6):
    x = np.asarray(x); _, x = np.unique(x, return_inverse=True); A = int(x.max()) + 1; n = len(x)
    seq = torch.as_tensor(x, dtype=torch.long); a, b = int(0.7 * n), int(0.8 * n); tr, va, te = seq[:a], seq[a:b], seq[b:]
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = GRULM(A) if kind == "gru" else TinyTransformer(A, ctx=ctx)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3 if kind == "gru" else 1e-3, weight_decay=0.01)
    c = min(ctx, len(tr) - 2); steps = int(np.clip(epochs * len(tr) / (batch * c), min_steps, max_steps))
    best, best_state, bad = float("inf"), None, 0; t0 = time.time()
    for st in range(1, steps + 1):
        model.train(); idx = rng.integers(0, len(tr) - c - 1, batch); w = _windows(tr, c, idx)
        logits, _ = model(w[:, :-1]); loss = nn.functional.cross_entropy(logits.reshape(-1, A), w[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if st % eval_every == 0 or st == steps:
            v = _eval_gru(model, tr, va) if kind == "gru" else _eval_tf(model, tr, va, ctx)
            if v < best - 1e-4: best, bad = v, 0; best_state = {k: t.clone() for k, t in model.state_dict().items()}
            else: bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    warm = seq[:b]
    test = _eval_gru(model, warm, te) if kind == "gru" else _eval_tf(model, warm, te, ctx)
    return dict(rate=test, val=best, steps=st, sec=time.time() - t0)
