"""GPU prefill of a GPTQ model with FP16 MatMul vs MatMulNBits int4 weights:
build/load time and prefill speed (and agreement of the two, when both are
built). Accuracy against the FP32 reference: validate_prefill.py.

    python bench_prefill4.py qwen2.5-3b-w4 [--fp16]
"""

import argparse
import time
from pathlib import Path

import numpy as np

from gpu_prefill import GPUPrefill
from gptq_weights import GPTQWeights
from smol import MODELS

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=[m for m in MODELS if MODELS[m].get("gptq")])
    ap.add_argument("--fp16", action="store_true", help="also the FP16 graph (compare outputs)")
    ap.add_argument("--t-buckets", type=int, nargs="+", help="override the model's T buckets")
    ap.add_argument("--lengths", type=int, nargs="+", default=[16, 64, 200, 480])
    args = ap.parse_args()
    spec = MODELS[args.model]
    w = GPTQWeights(ROOT / "models" / spec["dir"])
    runs = {}
    for int4 in ([True, False] if args.fp16 else [True]):
        t = time.perf_counter()
        pf = GPUPrefill(w, ROOT / "cache", max_context=spec["context"],
                        p_buckets=spec["prefill_p_buckets"],
                        t_buckets=tuple(args.t_buckets or spec["prefill_t_buckets"]),
                        int4=int4 if spec.get("prefill_int4") or args.fp16 else False)
        pf._warm.join()
        print(f"int4={int4}: build/load {time.perf_counter() - t:.1f}s ({pf.provider})")
        ids = list(np.random.default_rng(0).integers(100, 40000, 200))
        runs[int4] = pf.run(ids)
        for T in args.lengths:
            ids = list(np.random.default_rng(T).integers(100, 40000, T))
            pf.run(ids)
            t = time.perf_counter()
            for _ in range(3):
                pf.run(ids)
            dt = (time.perf_counter() - t) / 3
            print(f"  T={T:4d} {dt * 1e3:7.1f} ms ({T / dt:5.0f} tok/s)")
        del pf
    if len(runs) == 2:
        c = lambda a, b: float(a.ravel() @ b.ravel() / np.linalg.norm(a) / np.linalg.norm(b))
        a, b = runs[True], runs[False]
        print(f"int4 vs fp16: cos hidden {c(a[0], b[0]):.5f} keys {c(a[1], b[1]):.5f} "
              f"values {c(a[2], b[2]):.5f}")


if __name__ == "__main__":
    main()
