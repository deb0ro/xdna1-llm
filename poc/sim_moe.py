"""The planned NPU arithmetic of the Qwen3-MoE engine in NumPy, against the
FP32 reference saved by moe_ref.py (teacher-forced on its tokens):

- every GEMV input quantized per 128-group to 15 bits (W4_A16: max/16383),
  int4 GPTQ weights exact, FP32 accumulation, outputs rounded to BF16;
- the residual stream, norms' outputs, q/k/v, the KV cache and the attended
  heads in BF16;
- the router on the CPU in FP32 from the BF16 post-attention norm;
- experts in 128-row groups spread over seven tiles (tile t: groups 7t..7t+6
  of the 48 = 8 experts x 6), the routing weight applied to the group's
  activation before quantization, each tile's down partial sum over its groups
  rounded to BF16 (``--fp32-partials``: kept in FP32) and summed by the hub.

Reports top-1 against the reference argmax, the logit margin of misses and
how often the NPU-side router picks the same experts.

    python sim_moe.py [--ref ../cache/moe_ref.npz] [--fp32-partials]
"""

import argparse
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from moe_ref import MODEL, MoERef, rmsnorm, rope, route, silu
from moe_weights import MoEWeights

ROOT = Path(__file__).resolve().parents[1]
GROUP = 128
TILES = 7


def bf(x):
    return np.asarray(x, np.float32).astype(bfloat16).astype(np.float32)


def a16(x):
    """W4_A16 activation quantization (per 128-group, max/16383), dequantized."""
    x = np.asarray(x, np.float32)
    xg = x.reshape(-1, GROUP)
    mx = np.abs(xg).max(axis=1, keepdims=True)
    mx[~(mx > 0)] = 1.0
    q = np.clip(np.rint(xg * (np.float32(16383.0) / mx)), -16383, 16383)
    return (q * (mx / np.float32(16383.0))).reshape(x.shape).astype(np.float32)


def tile_groups():
    """Global expert-group indices (slot * 6 + j) of each tile."""
    return [list(range(7 * t, min(7 * t + 7, 48))) for t in range(TILES)]


class SimMoE(MoERef):
    def __init__(self, w, fp32_partials=False, **kw):
        super().__init__(w, **kw)
        self.fp32_partials = fp32_partials

    def gemv(self, W, x):
        """W transposed [in, out] as cached by MoERef."""
        return bf(a16(x) @ W)

    def moe_npu(self, layer, x, top, wts):
        """x: BF16 post-attention norm; experts in the tile/group order."""
        xq = a16(x)
        per = self.md["moe_intermediate_size"] // GROUP          # 6 groups per expert
        total = np.zeros_like(x)
        for groups in tile_groups():
            partial = np.zeros_like(x)
            for G in groups:
                slot, j = divmod(G, per)
                ex = self.expert(layer, int(top[slot]))
                rows = slice(j * GROUP, (j + 1) * GROUP)
                g = bf(xq @ ex["gate"][:, rows])
                u = bf(xq @ ex["up"][:, rows])
                act = bf(silu(g) * u * wts[slot])
                partial += a16(act) @ ex["down"][rows]
            total += partial if self.fp32_partials else bf(partial)
        return bf(total)

    def step(self, token, pos, forced=None):
        H, KV, D = self.H, self.KV, self.D
        x = bf(self.embedding[token])
        ang = pos * self.inv_freq
        cos, sin = np.cos(ang), np.sin(ang)
        self.last_routes = []
        for i in range(self.L):
            a, n = self.attn(i), self.norms[i]
            h = bf(rmsnorm(x, n["input"], self.eps))
            q = self.gemv(a["q"], h).reshape(H, D)
            k = self.gemv(a["k"], h).reshape(KV, D)
            v = self.gemv(a["v"], h).reshape(KV, D)
            q = bf(rope(rmsnorm(q, n["q"], self.eps), cos, sin))
            k = bf(rope(rmsnorm(k, n["k"], self.eps), cos, sin))
            self.keys[i, :, pos], self.values[i, :, pos] = k, v
            att = np.empty((H, D), np.float32)
            for hh in range(H):
                g = hh // (H // KV)
                s = self.keys[i, g, :pos + 1] @ q[hh] / np.sqrt(D)
                p = np.exp(s - s.max())
                att[hh] = (bf(p / p.sum())) @ self.values[i, g, :pos + 1]
            x = bf(x + self.gemv(a["o"], bf(att.reshape(-1))))
            h = bf(rmsnorm(x, n["post"], self.eps))
            top, wts = forced[i] if forced is not None else route(self.routers[i], h, self.k,
                                                                  self.md["norm_topk_prob"])
            self.last_routes.append((top, wts))
            x = bf(x + self.moe_npu(i, h, top, wts))
        return bf(rmsnorm(x, self.final, self.eps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, default=ROOT / "cache" / "moe_ref.npz")
    ap.add_argument("--fp32-partials", action="store_true")
    ap.add_argument("--positions", type=int)
    args = ap.parse_args()
    ref = np.load(args.ref)
    ids, want, margin = ref["ids"], ref["argmax"], ref["margin"]
    n = min(args.positions or len(ids), len(ids))
    start = int(ref["prompt_len"]) - 1          # judge the generated positions
    sim = SimMoE(MoEWeights(MODEL), fp32_partials=args.fp32_partials)
    agree = total = same_experts = routes = 0
    misses, cos = [], []
    t0 = time.perf_counter()
    for pos in range(n):
        h = sim.step(int(ids[pos]), pos)
        for i, (e, _) in enumerate(sim.last_routes):
            same_experts += set(e.tolist()) == set(ref["experts"][pos, i].tolist())
            routes += 1
        if pos < start:
            continue
        cos.append(float(h @ ref["hidden"][pos] / np.linalg.norm(h) / np.linalg.norm(ref["hidden"][pos])))
        got = int(np.argmax(sim.logits(h)))
        total += 1
        if got == want[pos]:
            agree += 1
        else:
            misses.append((pos, round(float(margin[pos]), 2)))
    hard = [m for m in misses if m[1] >= 0.5]
    print(f"{'FP32' if args.fp32_partials else 'BF16'} partials: top-1 {agree}/{total} = {agree / max(total, 1):.1%}, "
          f"hard misses {hard}, mean cos {np.mean(cos):.5f}, min cos {min(cos):.5f}, "
          f"same top-8 experts {same_experts / routes:.1%} ({(time.perf_counter() - t0) / n:.1f} s/position)")


if __name__ == "__main__":
    main()
