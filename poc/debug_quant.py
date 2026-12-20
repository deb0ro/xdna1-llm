"""Which part of W4A8 hurts Qwen2.5-1.5B? Hidden-state cosine with FP32 per
position for weight-only and activation-only quantization, per projection."""

import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import sim_quant as sq
from cpu_ref import CPUDecoder
from hf_weights import HFWeights
from validate_qwen import render

MODEL = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-1.5B-Instruct"


class Custom(CPUDecoder):
    """wbits/wgroup for weights (None = FP32); act_group per projection key."""

    def __init__(self, w, wbits=None, wgroup=128, act=None, keys=sq.PROJECTIONS):
        super().__init__(w, context=64)
        self.act, self.keys = act, keys
        if wbits:
            for layer in self.layers:
                for k in keys:
                    layer[k] = sq.quant_weight(layer[k], wbits, wgroup)

    def hidden_step(self, token, pos):
        if not self.act:
            return super().hidden_step(token, pos)
        saved = [dict(l) for l in self.layers]
        try:
            for layer in self.layers:
                for k in self.keys:
                    layer[k] = sq._QMat(layer[k], self.act)
            return super().hidden_step(token, pos)
        finally:
            for layer, orig in zip(self.layers, saved):
                layer.update(orig)


def main():
    w = HFWeights(MODEL)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    ids = tok.encode(render("Why is the sky blue?")).ids[:10]
    fp = CPUDecoder(w, context=64)
    ref = [fp.hidden_step(t, p) for p, t in enumerate(ids)]
    variants = {
        "W4g128 only": dict(wbits=4),
        "W4g32 only": dict(wbits=4, wgroup=32),
        "W8row only": dict(wbits=8, wgroup=None),
        "A8g128 only": dict(act=128),
        "A8g32 only": dict(act=32),
        "A8g128 qkv,o,gate_up": dict(act=128, keys=("qkv", "o", "gate_up")),
        "A8g128 down only": dict(act=128, keys=("down",)),
    }
    for name, kw in variants.items():
        d = Custom(w, **kw)
        cs = [float(h @ r / np.linalg.norm(h) / np.linalg.norm(r))
              for h, r in ((d.hidden_step(t, p), ref[p]) for p, t in enumerate(ids))]
        print(f"{name:24s} " + " ".join(f"{c:.3f}" for c in cs), flush=True)


if __name__ == "__main__":
    main()
