"""Compile-and-run probe of the Qwen2.5-3B W4A8 design with zero weights:
checks that the cores fit program and data memory, and times a dispatch.
--flags adds kernel flags (e.g. -DW4_NOGEMV: stream weights, skip the
arithmetic) to see whether a token is bound by the weight stream or by
compute. A failed build keeps its directory for llvm-size."""

import argparse
import time

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
import aie.utils.compile.jit.compilabledesign as cd
from aie.iron import set_current_device
from aie.iron.device import from_name

import importlib

from designs.kernel_hash import W4_SOURCES, kernel_hash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--design", choices=["q3w4", "q3w7", "q3h2"], default="q3w4")
    ap.add_argument("--max-chunks", type=int, default=16)
    ap.add_argument("--flags", nargs="*", default=[])
    ap.add_argument("--drop", nargs="*", default=[], help="layout kernel flags to leave out")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--chunks", type=int, default=1, help="cache chunks streamed; position = chunks*32-1")
    args = ap.parse_args()
    qe = importlib.import_module(f"designs.{args.design}_engine")
    ql = importlib.import_module(f"designs.{args.design}_layout")
    run = getattr(qe, f"{args.design}_engine")
    cd._cleanup_failed_compilation = lambda d: print("keeping failed build:", d)
    ql.KERNEL_FLAGS[:] = [f for f in ql.KERNEL_FLAGS if f not in args.drop] + args.flags
    # (the design reads this list at call time)
    khash = kernel_hash(*W4_SOURCES, extra=" ".join(ql.KERNEL_FLAGS))
    set_current_device(from_name("npu", n_cols=4))
    _, total = ql.tile_offsets(args.layers)
    w = iron.zeros(total, dtype=np.int8, device="npu")
    cache = iron.zeros(qe.cache_elements(args.layers, args.max_chunks), dtype=bfloat16, device="npu")
    kv = iron.zeros(args.layers * ql.KV_NEW, dtype=bfloat16, device="npu")
    hidden = iron.zeros(ql.HIDDEN, dtype=bfloat16, device="npu")
    for base in getattr(qe, "HEADER_COPIES", (0,)):
        cache.data.view(np.uint16)[base + ql.HEADER_POSITION] = args.chunks * 32 - 1
    cache._sync_to_device()
    times = []
    for i in range(args.runs):
        t = time.perf_counter()
        extra_kv = [kv] if getattr(qe, "KV_OUTPUTS", 1) == 2 else []
        run(w, cache, kv, *extra_kv, hidden, layers=args.layers, chunks=args.chunks,
                       max_chunks=args.max_chunks, kernels=khash)
        times.append(time.perf_counter() - t)
    best = min(times[1:]) if len(times) > 1 else times[0]
    print(f"first {times[0]:.2f}s, best {best * 1e3:.1f} ms, median {np.median(times[1:]) * 1e3:.1f} ms "
          f"({total / best / 1e9:.1f} GB/s of weights)")
    print("hidden finite:", bool(np.isfinite(hidden.numpy().astype(np.float32)).all()))


if __name__ == "__main__":
    main()
