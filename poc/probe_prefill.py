"""Prefill feasibility: how the W4A16 GEMV compute of one tile scales with the
tokens processed per weight block (kernels/probe_prefill.cc).

One tile consumes `blocks` 8448-byte weight blocks (8 rows x 2048 columns)
from DDR and runs pf_block for PF_TOKENS tokens on each. Tokens 0 = DMA only.
Two tokens share every MAC (rows 0-1 and 2-3 of the 4-row A matrix); the FP32
scaling is per token. Reported: time per block and per block-token.

    python probe_prefill.py
"""

import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.iron.kernel import ExternalFunction
from aie.utils import config
from aie.utils.hostruntime import set_current_device

BLOCK = 8448
KERNELS = Path(__file__).resolve().parent / "kernels"


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def pf_probe(W: In, *, blocks: CompileTime[int], tokens: CompileTime[int]):
    i8, bf16, f32 = np.dtype[np.int8], np.dtype[bfloat16], np.dtype[np.float32]
    blk_ty = np.ndarray[(BLOCK,), i8]
    t = max(tokens, 1)
    xq_ty = np.ndarray[(t * 2048 * 2,), i8]
    sx_ty = np.ndarray[(t * 2 * 16 * 8,), bf16]
    out_ty = np.ndarray[(t * 8 if t > 1 else 16,), f32]
    kern = ExternalFunction(
        "pf_block", source_file=str(KERNELS / "probe_prefill.cc"),
        arg_types=[blk_ty, xq_ty, sx_ty, out_ty],
        include_dirs=[config.cxx_header_path(), str(Path(config.root_path()) / "aie_runtime_lib" / "AIE2"),
                      str(KERNELS)],
        compile_flags=[f"-DPF_TOKENS={tokens}", "-DQCFG_HIDDEN=2048", "-DQCFG_SLICE=768", "-DQCFG_TILES=7",
                       "-DQCFG_HEADS_PER_TILE=6", "-DQCFG_OUT_LIST=320,320,320,320,256,256,256"])
    fifo = ObjectFifo(blk_ty, depth=2, name="pw")
    m = Tile(0, 3)

    def core(wf, xq, sx, out, k):
        for _ in range_(blocks):
            w = wf.acquire(1)
            k(w, xq, sx, out)
            wf.release(1)

    worker = Worker(core, [fifo.cons(), Buffer(xq_ty, name="pxq", tile=m), Buffer(sx_ty, name="psx", tile=m),
                           Buffer(out_ty, name="pout", tile=m), kern], tile=Tile(0, 2), stack_size=2048)

    def seq(w, p):
        tg = TaskGroup()
        p.fill(w, tap=TensorAccessPattern((blocks * BLOCK,), 0, [1, 1, blocks, BLOCK], [0, 0, BLOCK, 1]),
               wait=True, group=tg)
        tg.finish()

    rt = Runtime(seq, [np.ndarray[(blocks * BLOCK,), i8], fifo.prod(tile=Tile(0, 0))])
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()


def main():
    set_current_device(from_name("npu", n_cols=4))
    blocks = 2000
    w = iron.zeros(blocks * BLOCK, dtype=np.int8, device="npu")
    w.data[:] = np.random.default_rng(0).integers(-128, 127, blocks * BLOCK).astype(np.int8)
    w._sync_to_device()
    base = None
    print(f"{'tokens':>6} {'us/block':>9} {'us/block-token':>15} {'speedup/token':>14}")
    for tokens in (0, 1, 2, 4, 8):
        pf_probe(w, blocks=blocks, tokens=tokens)
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            pf_probe(w, blocks=blocks, tokens=tokens)
            ts.append(time.perf_counter() - t)
        us = min(ts) / blocks * 1e6
        per = us / max(tokens, 1)
        if tokens == 1:
            base = per
        print(f"{tokens:6d} {us:9.2f} {per:15.2f} {('' if not base or tokens < 1 else f'{base / per:.2f}x'):>14}",
              flush=True)


if __name__ == "__main__":
    main()
