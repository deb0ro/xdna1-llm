"""The dynamic-window engine (one design, patched cache DMA) against the bucket
designs on the same random cache: the final hidden state, the new K/V of both
hubs and the whole cache after the step must be identical, at chunk borders
(positions 0, 1, 31, 32, 33) and up to the extrapolated full window. Exits
non-zero on any difference.

    python test_dyn_window.py [qwen2.5-3b-w4]
"""

import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from gate import Gate
from gptq_weights import GPTQWeights
from npu_engine import Qwen15Engine
from smol import MODELS

ROOT = Path(__file__).resolve().parents[1]


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-3b-w4"
    w = GPTQWeights(ROOT / "models" / MODELS[model]["dir"])
    eng = Qwen15Engine(w, max_context=2048, w4=True)
    assert eng._dyn is not None, "dynamic window not active"
    print(f"patched instruction words: {eng._dyn.words}")
    rng = np.random.default_rng(0)
    L, KV, D = eng.layers, eng.ql.KV_HEADS, eng.ql.HEAD_DIM
    keys = rng.standard_normal((L, KV, 2048, D)).astype(np.float32)
    values = rng.standard_normal((L, KV, 2048, D)).astype(np.float32)
    emb = (rng.standard_normal(eng.ql.HIDDEN) * 0.05).astype(bfloat16)
    dyn = eng._dyn
    gate = Gate(f"test_dyn_window {model}")
    for pos in (0, 1, 31, 32, 33, 700, 1000, 2047):
        out = {}
        for name, d in (("dynamic", dyn), ("buckets", None)):
            eng.reset()
            eng.write_kv(0, keys[:, :, :pos], values[:, :, :pos])
            eng._dyn = d
            h = np.asarray(eng.step(emb, pos), np.float32)
            parts = {"hidden": h, "kv_new": np.array(eng.kv_new.data, copy=True)}
            if eng.kv_new_b is not None:
                parts["kv_new_b"] = np.array(eng.kv_new_b.data, copy=True)
            parts["cache K"], parts["cache V"] = eng.read_kv(pos + 1)
            out[name] = parts, eng.bucket(pos)
        eng._dyn = dyn
        (a_, ca), (b_, cb) = out["dynamic"], out["buckets"]
        diff = [k for k in a_ if not np.array_equal(a_[k].view(np.uint8), b_[k].view(np.uint8))]
        gate.check(f"position {pos:4d} (chunks dynamic {ca} / bucket {cb})", not diff,
                   f"differs in {', '.join(diff)}" if diff else f"identical {', '.join(a_)}")
    gate.done()

if __name__ == "__main__":
    main()
