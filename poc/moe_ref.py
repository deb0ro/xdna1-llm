"""FP32 NumPy reference for Qwen3-MoE (Qwen3-30B-A3B GPTQ-Int4, dequantized).

The numerical reference the NPU MoE engine is checked against. Weights are
dequantized on demand from the memory-mapped checkpoint (moe_weights.py) and
used transposed ([in, out], y = x @ W) in FP32: attention matrices on every
use, experts through a small LRU cache (~19 MB each). A teacher-forced run can be saved so that the NPU validation does not
need the reference in memory at the same time:

    python moe_ref.py --positions 64 --save ../cache/moe_ref.npz

Saved: token ids, the final-RMSNorm hidden state per position, the reference
argmax and top-2 margin, and per layer the router's experts and weights.
"""

import argparse
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from moe_weights import MoEWeights

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "Qwen3-30B-A3B-GPTQ-Int4"


def rmsnorm(x, gamma, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * gamma


def rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def silu(x):
    return x / (1.0 + np.exp(-x))


def render(user, system=None):
    """Qwen3 chat template with thinking switched off (enable_thinking=False)."""
    s = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    return s + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def route(router, x, k, normalize=True):
    """(experts [k], weights [k]) of the router on x: softmax, top-k, renormalized."""
    logits = router @ x
    p = np.exp(logits - logits.max())
    p /= p.sum()
    top = np.argsort(-p, kind="stable")[:k]
    wts = p[top]
    if normalize:
        wts = wts / wts.sum()
    return top, wts


class MoERef:
    def __init__(self, w, context=2048, expert_cache=100):
        self.w, md = w, w.metadata
        self.md = md
        self.eps = md["rms_norm_eps"]
        self.H, self.KV, self.D = md["attention_heads"], md["kv_heads"], md["head_dim"]
        self.L, self.k = md["layers"], md["experts_per_token"]
        self.inv_freq = w.rope_inv_freq()
        self.context = context
        self._attn = {}
        self._experts = OrderedDict()
        self._expert_cache = expert_cache
        self.routers = [w.router(i) for i in range(self.L)]
        self.norms = [{k: w.norm(i, k) for k in ("input", "post", "q", "k")} for i in range(self.L)]
        self.final = w.final_norm()
        self.embedding = w.embedding()
        self._lm_head = None
        self.reset()

    def reset(self):
        self.keys = np.zeros((self.L, self.KV, self.context, self.D), np.float32)
        self.values = np.zeros((self.L, self.KV, self.context, self.D), np.float32)

    def attn(self, layer):
        # dequantized on every use: FP32 for all 48 layers would take 3.6 GB,
        # and numpy's FP16 -> FP32 conversion is slower than dequantizing
        return {p: self.w.dequant_t(self.w.attn(layer, p)) for p in "qkvo"}

    def expert(self, layer, e):
        key = (layer, e)
        if key in self._experts:
            self._experts.move_to_end(key)
            return self._experts[key]
        ex = {p: self.w.dequant_t(self.w.expert(layer, e, p)) for p in ("gate", "up", "down")}
        self._experts[key] = ex
        if len(self._experts) > self._expert_cache:
            self._experts.popitem(last=False)
        return ex

    def moe(self, layer, x, experts=None):
        """MoE output for normalized x; experts: forced (ids, weights) or None."""
        top, wts = experts if experts is not None else route(self.routers[layer], x, self.k,
                                                             self.md["norm_topk_prob"])
        out = np.zeros_like(x)
        for e, wt in zip(top, wts):
            ex = self.expert(layer, int(e))
            h = silu(x @ ex["gate"]) * (x @ ex["up"])
            out += wt * (h @ ex["down"])
        return out, (top, wts)

    def step(self, token, pos, forced=None):
        """Final-RMSNorm hidden (FP32) after token at pos; per-layer routing in
        self.last_routes. forced: per-layer (ids, weights) to use instead."""
        H, KV, D = self.H, self.KV, self.D
        x = self.embedding[token].astype(np.float32)
        ang = pos * self.inv_freq
        cos, sin = np.cos(ang), np.sin(ang)
        self.last_routes = []
        for i in range(self.L):
            a, n = self.attn(i), self.norms[i]
            h = rmsnorm(x, n["input"], self.eps)
            q = (h @ a["q"]).reshape(H, D)
            k = (h @ a["k"]).reshape(KV, D)
            v = (h @ a["v"]).reshape(KV, D)
            q = rope(rmsnorm(q, n["q"], self.eps), cos, sin)
            k = rope(rmsnorm(k, n["k"], self.eps), cos, sin)
            self.keys[i, :, pos], self.values[i, :, pos] = k, v
            att = np.empty((H, D), np.float32)
            for hh in range(H):
                g = hh // (H // KV)
                s = self.keys[i, g, :pos + 1] @ q[hh] / np.sqrt(D)
                p = np.exp(s - s.max())
                att[hh] = (p / p.sum()) @ self.values[i, g, :pos + 1]
            x = x + att.reshape(-1) @ a["o"]
            h = rmsnorm(x, n["post"], self.eps)
            out, r = self.moe(i, h, forced[i] if forced is not None else None)
            self.last_routes.append(r)
            x = x + out
        return rmsnorm(x, self.final, self.eps)

    def logits(self, h):
        if self._lm_head is None:
            self._lm_head = self.w.lm_head()
        out = np.empty(self._lm_head.shape[0], np.float32)
        for a in range(0, out.size, 16384):
            out[a:a + 16384] = self._lm_head[a:a + 16384].astype(np.float32) @ h
        return out


def reference_identity(prompt):
    """What a saved reference depends on: checkpoint (cache_id), tokenizer,
    prompt, zero offset and the code's commit."""
    import hashlib
    import subprocess
    import cache_id
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip()
    except OSError:
        commit = ""
    return dict(checkpoint=cache_id.checkpoint_id(MODEL),
                tokenizer=hashlib.sha256((MODEL / "tokenizer.json").read_bytes()).hexdigest()[:16],
                prompt=prompt, commit=commit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Explain in simple terms why the sky looks blue during the day.")
    ap.add_argument("--positions", type=int, default=48)
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    w = MoEWeights(MODEL)
    print("zero offset check (signed int4 range):", w.check_zero_offset())
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    ids = tok.encode(render(args.prompt), add_special_tokens=False).ids
    ref = MoERef(w)
    seq = list(ids)
    n = args.positions
    D = w.metadata["hidden_size"]
    hidden = np.zeros((n, D), np.float32)
    want, margin = np.zeros(n, np.int64), np.zeros(n, np.float32)
    experts = np.zeros((n, ref.L, ref.k), np.int16)
    weights = np.zeros((n, ref.L, ref.k), np.float32)
    t0 = time.perf_counter()
    for pos in range(n):
        h = ref.step(seq[pos], pos)
        lg = ref.logits(h)
        top2 = np.sort(lg)[-2:]
        hidden[pos], want[pos], margin[pos] = h, int(np.argmax(lg)), top2[1] - top2[0]
        for i, (e, wt) in enumerate(ref.last_routes):
            experts[pos, i], weights[pos, i] = e, wt
        if pos + 1 >= len(seq):
            seq.append(int(want[pos]))
        if pos % 8 == 7:
            print(f"  {pos + 1}/{n} positions, {(time.perf_counter() - t0) / (pos + 1):.1f} s each", flush=True)
    print("prompt tokens", len(ids), "| continuation:", repr(tok.decode(seq[len(ids):])))
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save, ids=np.array(seq[:n]), prompt_len=len(ids), hidden=hidden, argmax=want,
                 margin=margin, experts=experts, weights=weights, **reference_identity(args.prompt))
        print("saved", args.save)


if __name__ == "__main__":
    main()
