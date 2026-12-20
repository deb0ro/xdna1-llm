"""Locate the projections/layers whose int4 (RTN, g128) weights break Qwen2.5-1.5B."""

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import sim_quant as sq
from cpu_ref import CPUDecoder
from hf_weights import HFWeights
from validate_qwen import render

MODEL = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-1.5B-Instruct"


def score(w, ids, ref, select):
    d = CPUDecoder(w, context=64)
    for li, layer in enumerate(d.layers):
        for k in sq.PROJECTIONS:
            if select(li, k):
                layer[k] = sq.quant_weight(layer[k], 4, 128)
    cs = [float(h @ r / np.linalg.norm(h) / np.linalg.norm(r))
          for h, r in ((d.hidden_step(t, p), ref[p]) for p, t in enumerate(ids))]
    return min(cs), float(np.mean(cs))


def main():
    w = HFWeights(MODEL)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    ids = tok.encode(render("Why is the sky blue?")).ids[:10]
    fp = CPUDecoder(w, context=64)
    ref = [fp.hidden_step(t, p) for p, t in enumerate(ids)]
    for k in sq.PROJECTIONS:
        print(f"W4 only {k:8s}: min/mean cos {score(w, ids, ref, lambda li, kk: kk == k)}", flush=True)
    L = len(fp.layers)
    for a in range(0, L, 4):
        s = score(w, ids, ref, lambda li, kk: a <= li < a + 4)
        print(f"W4 layers {a:2d}-{a + 3:2d}: min/mean cos {s}", flush=True)


if __name__ == "__main__":
    main()
