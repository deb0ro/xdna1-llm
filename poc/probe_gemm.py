"""NPU GEMM (mlir-aie whole_array example, bf16 in / bf16 out, 4x4 tiles of
64x64x64) on the shapes of Qwen3-Embedding-0.6B with realistic values:
error against FP32 and time per call.

    python probe_gemm.py
"""

import sys
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron.device import from_name
from aie.utils.hostruntime import set_current_device

sys.path.insert(0, str(Path(__import__("os").environ["IRON_ROOT"]) /
                       "programming_examples/basic/matrix_multiplication/whole_array"))
from whole_array import whole_array  # noqa: E402

TILE = dict(m=64, k=64, n=64, n_aie_cols=4, dtype_in_str="bf16", dtype_out_str="bf16")
OUT = bfloat16


def run(M, K, N, rng, reps=5):
    a = rng.standard_normal((M, K)).astype(np.float32)
    b = (rng.standard_normal((K, N)) * 0.04).astype(np.float32)
    A = iron.tensor(a.astype(bfloat16), dtype=bfloat16, device="npu")
    B = iron.tensor(b.astype(bfloat16), dtype=bfloat16, device="npu")
    C = iron.zeros((M, N), dtype=OUT, device="npu")
    whole_array(A, B, C, M=M, K=K, N=N, **TILE)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        whole_array(A, B, C, M=M, K=K, N=N, **TILE)
        ts.append(time.perf_counter() - t)
    got = np.asarray(C.numpy(), np.float32).reshape(M, N)
    ref = a.astype(bfloat16).astype(np.float32) @ b.astype(bfloat16).astype(np.float32)
    err = np.abs(got - ref)
    rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    return min(ts), rel, float(err.max()), float(np.abs(ref).max())


def main():
    global TILE, OUT
    set_current_device(from_name("npu", n_cols=4))
    if len(sys.argv) > 1:                      # m k n out, e.g. 64 64 32 f32
        m, k, n, out = sys.argv[1:5]
        TILE = dict(m=int(m), k=int(k), n=int(n), n_aie_cols=4, dtype_in_str="bf16", dtype_out_str=out)
        OUT = np.float32 if out == "f32" else bfloat16
    print(TILE, flush=True)
    rng = np.random.default_rng(0)
    for M, K, N in ((2048, 1024, 4096), (2048, 2048, 1024), (2048, 1024, 6144),
                    (2048, 3072, 1024), (2048, 1536, 1024)):
        try:
            t, rel, emax, rmax = run(M, K, N, rng)
            print(f"M={M} K={K} N={N}: {t * 1e3:6.2f} ms ({2 * M * K * N / t / 1e12:.2f} TFLOPS), "
                  f"rel. error {rel:.2e}, max abs err {emax:.3f} (|ref| max {rmax:.1f})", flush=True)
        except Exception as e:
            print(f"M={M} K={K} N={N}: {type(e).__name__}: {str(e)[:200]}", flush=True)


if __name__ == "__main__":
    main()
