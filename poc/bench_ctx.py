"""NPU step time over the context of the W4A8 Qwen engines (the cache content
does not change the work, so zeros are fine).

    python bench_ctx.py qwen2.5-3b-w4 [--context 2048]
"""

import argparse
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from gptq_weights import GPTQWeights
from npu_engine import Qwen15Engine
from smol import MODELS

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=[m for m in MODELS if MODELS[m].get("gptq")])
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=8)
    args = ap.parse_args()
    t = time.perf_counter()
    w = GPTQWeights(ROOT / "models" / MODELS[args.model]["dir"])
    eng = Qwen15Engine(w, max_context=args.context, w4=True)
    print(f"load + pack/cache: {time.perf_counter() - t:.1f}s")
    t = time.perf_counter()
    eng.warmup()
    print(f"compile/load {len(eng.buckets)} buckets {eng.buckets}: {time.perf_counter() - t:.1f}s")
    x = np.zeros(w.metadata["hidden_size"], bfloat16)
    for pos in sorted({0, 127, 128, 511, 512, 1023, 1024, 1535, args.context - 1}):
        if pos >= args.context:
            continue
        ts = []
        for _ in range(args.reps):
            t = time.perf_counter()
            eng.step(x, pos)
            ts.append(time.perf_counter() - t)
        print(f"position {pos:5d} (bucket {eng.bucket(pos):3d} chunks): {np.median(ts) * 1e3:6.1f} ms")


if __name__ == "__main__":
    main()
