"""Single-tile W4A8 GEMV on the NPU: correctness against the NumPy model of
the kernel, and throughput (one weight stream, like one GEMV tile of the
decoder engines)."""

import argparse
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.iron.kernel import ExternalFunction, Kernel
from aie.utils import config
from aie.utils.hostruntime import set_current_device

import w4a8

KERNELS = Path(__file__).resolve().parent / "kernels"


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def w4a8_bench(X: In, W: In, Y: Out, *, k: CompileTime[int], nblk: CompileTime[int],
               reps: CompileTime[int], debug: CompileTime[tuple] = ()):
    bb = w4a8.block_bytes(k)
    x_ty = np.ndarray[(k,), np.dtype[bfloat16]]
    blk_ty = np.ndarray[(bb,), np.dtype[np.int8]]
    y_ty = np.ndarray[(nblk * 16,), np.dtype[bfloat16]]
    xq_ty = np.ndarray[(k,), np.dtype[np.int8]]
    sx_ty = np.ndarray[(k // 128,), np.dtype[np.float32]]
    quant = ExternalFunction("w4_quant_x", source_file=str(KERNELS / "w4a8_gemv.cc"),
                             arg_types=[x_ty, xq_ty, sx_ty],
                             include_dirs=[config.cxx_header_path(), str(KERNELS)],
                             compile_flags=[f"-DW4_K={k}"] + [f"-DW4_DEBUG_{d}" for d in debug])
    gemv = Kernel("w4_gemv16", quant.object_file_name, [blk_ty, xq_ty, sx_ty, y_ty, np.int32])
    xf = ObjectFifo(x_ty, depth=1, name="x")
    wf = ObjectFifo(blk_ty, depth=2, name="w")
    yf = ObjectFifo(y_ty, depth=1, name="y")

    def core(xc, wc, yp, xq, sx, quant, gemv):
        x = xc.acquire(1)
        quant(x, xq, sx)
        xc.release(1)
        for _ in range_(reps):
            y = yp.acquire(1)
            for b in range_(nblk):
                w = wc.acquire(1)
                gemv(w, xq, sx, y, b * 16)
                wc.release(1)
            yp.release(1)

    worker = Worker(core, [xf.cons(), wf.cons(), yf.prod(), Buffer(xq_ty, name="xq"),
                           Buffer(sx_ty, name="sx"), quant, gemv], tile=Tile(0, 2), stack_size=2048)
    xp, wp, yc = xf.prod(tile=Tile(0, 0)), wf.prod(tile=Tile(0, 0)), yf.cons(tile=Tile(0, 0))

    def seq(x, wbuf, y, xp, wp, yc):
        tg = TaskGroup()
        xp.fill(x, group=tg)
        for _ in range(reps):
            wp.fill(wbuf, tap=TensorAccessPattern((nblk * bb,), 0, [1, 1, nblk, bb], [0, 0, bb, 1]),
                    group=tg)
        yc.drain(y, tap=TensorAccessPattern((reps * nblk * 16,), 0, [1, 1, reps, nblk * 16],
                                            [0, 0, nblk * 16, 1]), wait=True, group=tg)
        tg.finish()

    rt = Runtime(seq, [x_ty, np.ndarray[(nblk * bb,), np.dtype[np.int8]],
                       np.ndarray[(reps * nblk * 16,), np.dtype[bfloat16]], xp, wp, yc])
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1536)
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--debug", nargs="*", default=[])
    args = ap.parse_args()
    set_current_device(from_name("npu", n_cols=4))
    rng = np.random.default_rng(0)
    wf = (rng.standard_normal((args.rows, args.k)) * 0.02).astype(np.float32)
    x = (rng.standard_normal(args.k) * 1.0).astype(bfloat16)
    x[5] = bfloat16(40.0)   # an outlier channel, as in real activations
    q, s = w4a8.quantize_weights(wf)
    ref = w4a8.reference_gemv(q, s, x)
    nblk = args.rows // 16
    for low_first in (True, False):
        blocks = w4a8.pack_blocks(q, s, nibble_low_first=low_first)
        X = iron.tensor(np.asarray(x), dtype=bfloat16, device="npu")
        W = iron.tensor(blocks.reshape(-1).view(np.int8), dtype=np.int8, device="npu")
        Y = iron.zeros(args.reps * nblk * 16, dtype=bfloat16, device="npu")
        w4a8_bench(X, W, Y, k=args.k, nblk=nblk, reps=args.reps, debug=tuple(args.debug))
        y = Y.numpy().astype(np.float32).reshape(args.reps, -1)
        want = ref.astype(bfloat16).astype(np.float32)
        exact = np.mean(y[0] == want)
        rel = np.max(np.abs(y[0] - ref) / (np.abs(ref) + 1e-3))
        same = all(np.array_equal(y[0], y[i]) for i in range(args.reps))
        print(f"nibble_low_first={low_first}: bf16-exact {exact:.1%}, max rel err {rel:.2e}, "
              f"reps identical {same}")
        if exact > 0.9:
            break
    times = []
    for _ in range(5):
        t = time.perf_counter()
        w4a8_bench(X, W, Y, k=args.k, nblk=nblk, reps=args.reps)
        times.append(time.perf_counter() - t)
    t = np.median(times)
    nbytes = args.reps * blocks.size
    macs = args.reps * args.rows * args.k
    print(f"median {t * 1e3:.2f} ms for {args.reps} x {args.rows} rows x K={args.k}: "
          f"{nbytes / t / 1e9:.2f} GB/s of W4 blocks, {macs / t / 1e9:.1f} GMAC/s, "
          f"{t / (args.reps * nblk) * 1e6:.2f} us per 16-row block")


if __name__ == "__main__":
    main()
