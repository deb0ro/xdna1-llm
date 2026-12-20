"""Consistency of the GPU prefill paths without a CPU reference (cheap in
memory): the same prompt through (a) the short-past session with the zero
past bound on the GPU, (b) the 2048-past session, (c) two segments, the
second uploading the first's K/V as past. The final hidden state and K/V must
agree to FP16 precision (cos >= 0.9999, else exit 1).

    python check_prefill_paths.py [qwen2.5-3b-w4]
"""

import sys
from pathlib import Path

import numpy as np

from gate import Gate
from gpu_prefill import GPUPrefill
from gptq_weights import GPTQWeights
from smol import MODELS

ROOT = Path(__file__).resolve().parents[1]


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-3b-w4"
    spec = MODELS[model]
    w = GPTQWeights(ROOT / "models" / spec["dir"])
    ids = list(np.random.default_rng(1).integers(100, 40000, 60))
    cos = lambda a, b: float(np.ravel(a) @ np.ravel(b) / np.linalg.norm(a) / np.linalg.norm(b))
    small = GPUPrefill(w, ROOT / "cache", max_context=spec["context"], int4=spec.get("prefill_int4", False),
                       sessions=((64, 256),))
    ha, ka, va = small.run(ids)
    del small
    big = GPUPrefill(w, ROOT / "cache", max_context=spec["context"], int4=spec.get("prefill_int4", False),
                     sessions=((64, 2048),))
    hb, kb, vb = big.run(ids)
    h1, k1, v1 = big.run(ids[:30])
    hc, k2, v2 = big.run(ids[30:], k1, v1)
    kc, vc = np.concatenate([k1, k2], axis=2), np.concatenate([v1, v2], axis=2)
    gate = Gate(f"check_prefill_paths {model}")
    for name, x, y in (("(a) short past", (ha, ka, va), (hb, kb, vb)),
                       ("(c) two segments", (hc, kc, vc), (hb, kb, vb))):
        c = [cos(p, q) for p, q in zip(x, y)]
        gate.check(f"{name} vs (b) 2048 past", min(c) >= 0.9999,
                   "hidden {:.6f} keys {:.6f} values {:.6f}".format(*c))
    gate.done()


if __name__ == "__main__":
    main()
