"""FP32 CPU reference K/V for debug_pf_kv.py's prompt: which path (batched
prefill or token-by-token decode) is closer at the positions where they differ?

    python debug_pf_kv_ref.py [--tokens 256] [--npz ../cache/debug_pf_kv.npz]
"""

import argparse
import time
from pathlib import Path

import numpy as np

from moe_ref import MODEL, MoERef
from moe_weights import MoEWeights

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--npz", type=Path, default=ROOT / "cache" / "debug_pf_kv.npz")
    args = ap.parse_args()
    d = np.load(args.npz)
    N = min(args.tokens, len(d["ids"]))
    ref = MoERef(MoEWeights(MODEL), context=N)
    routes = []
    t = time.perf_counter()
    for p in range(N):
        ref.step(int(d["ids"][p]), p)
        routes.append([np.sort(np.asarray(r[0])) for r in ref.last_routes])
        if p % 32 == 31:
            print(f"{p + 1} positions, {time.perf_counter() - t:.0f} s", flush=True)
    np.savez(args.npz.with_name("debug_pf_kv_ref.npz"), k=ref.keys[:, :, :N], v=ref.values[:, :, :N],
             routes=np.asarray(routes))

    def c(a, b):
        return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30)
    rk, rv = ref.keys[:, :, :N], ref.values[:, :, :N]
    for name in ("dec", "pf"):
        ck = c(d[f"{name}_k"][:, :, :N], rk)
        cv = c(d[f"{name}_v"][:, :, :N], rv)
        m = np.minimum(ck, cv)                          # [layer, head, pos]
        per_pos = m.min(axis=(0, 1))
        bad = np.nonzero(per_pos < 0.99)[0]
        print(f"{name} vs FP32: mean K cos {ck.mean():.5f}, mean V cos {cv.mean():.5f}, "
              f"min {m.min():.4f}, positions < 0.99: {len(bad)} {bad.tolist()[:30]}")
        print(f"  per-layer min: " + " ".join(f"{v:.3f}" for v in m.min(axis=(1, 2))))
        for p in (131, 254):
            if p < N:
                print(f"  position {p}: min cos {per_pos[p]:.4f}")


if __name__ == "__main__":
    main()
