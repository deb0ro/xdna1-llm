"""Where do the K/V of the batched MoE prefill and of the token-by-token decode
path differ? Saves both caches (and the hidden states) for the first N prompt
tokens of validate_moe_prefill's prompt and lists the worst (layer, position,
head, K|V) entries.

    python debug_pf_kv.py [--tokens 300] [--out ../cache/debug_pf_kv.npz]
"""

import argparse
from pathlib import Path

import numpy as np

from moe_ref import MODEL
from moe_weights import MoEWeights
from validate_moe_prefill import cos, prompt_ids

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--out", type=Path, default=ROOT / "cache" / "debug_pf_kv.npz")
    args = ap.parse_args()
    N = args.tokens
    from qmoe_host import QMoEEngine
    from designs import qmoe_layout as L
    ids = prompt_ids(N)
    w = MoEWeights(MODEL)
    eng = QMoEEngine(w, max_context=2048, verbose=False)
    emb = w.embedding()
    x = emb[ids].astype(np.float32)

    def cache(n):
        kv = [eng.layer_kv(layer).read(n) for layer in range(L.LAYERS)]
        return (np.stack([np.asarray(k[0], np.float32) for k, _ in kv]),
                np.stack([np.asarray(v[0], np.float32) for _, v in kv]))

    eng.reset()
    dec_h = np.stack([np.asarray(eng.step(x[p], p), np.float32) for p in range(N)])
    dec_k, dec_v = cache(N)
    eng.prefill(x[:2], 0)
    eng.reset()
    pf_h = np.asarray(eng.prefill(x, 0), np.float32)
    pf_k, pf_v = cache(N)
    eng.close()
    np.savez(args.out, ids=ids, dec_h=dec_h, pf_h=pf_h, dec_k=dec_k, dec_v=dec_v, pf_k=pf_k, pf_v=pf_v)
    print(f"saved {args.out}; last hidden cos {cos(dec_h[-1], pf_h):.5f}")
    rows = []
    for kind, a, b in (("K", dec_k, pf_k), ("V", dec_v, pf_v)):
        num = (a * b).sum(-1)
        den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30
        c = num / den                                   # [layer, head, pos]
        for idx in np.argsort(c, axis=None)[:15]:
            layer, head, pos = np.unravel_index(idx, c.shape)
            rows.append((float(c[layer, head, pos]), kind, int(layer), int(pos), int(head),
                         float(np.linalg.norm(a[layer, head, pos])), float(np.linalg.norm(b[layer, head, pos]))))
        per_pos = c.min(axis=(0, 1))
        print(f"{kind}: positions with min cos < 0.99: {np.nonzero(per_pos < 0.99)[0].tolist()[:40]}")
        print(f"{kind}: per-layer min cos: " + " ".join(f"{v:.3f}" for v in c.min(axis=(1, 2))))
    for r in sorted(rows)[:20]:
        print("cos {:.4f} {} layer {:2d} pos {:4d} head {}  |decode| {:.3f} |prefill| {:.3f}".format(*r))


if __name__ == "__main__":
    main()
