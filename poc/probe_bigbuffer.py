"""Probe: can one XRT buffer larger than 2 GiB be streamed by the NPU, and
does a shim DMA read data correctly past the 2 GiB / 4 GiB byte offsets?

The Qwen2.5-1.5B engine streams ~2.6 GB of BF16 weights per token from one
buffer; this checks the driver and the DMA addressing before building it.
"""

import sys
import time

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.utils.hostruntime import set_current_device

CHUNK = 1024


@iron.jit
def probe(Big: In, Result: Out, *, total: CompileTime[int], offsets: CompileTime[tuple]):
    bf16 = np.dtype[bfloat16]
    chunk_ty = np.ndarray[(CHUNK,), bf16]
    fin = ObjectFifo(chunk_ty, depth=2, name="fin")
    fout = fin.cons().forward(obj_type=chunk_ty, name="fout", tile=Tile(0, 1))
    prod = fin.prod(tile=Tile(0, 0))
    cons = fout.cons(tile=Tile(0, 0))

    def seq(big, result, p, c):
        tg = TaskGroup()
        for i, off in enumerate(offsets):
            p.fill(big, tap=TensorAccessPattern((total,), off, [1, 1, 1, CHUNK], [0, 0, 0, 1]), group=tg)
        c.drain(result, tap=TensorAccessPattern((len(offsets) * CHUNK,), 0,
                                                [1, 1, len(offsets), CHUNK], [0, 0, CHUNK, 1]),
                wait=True, group=tg)
        tg.finish()

    rt = Runtime(seq, [np.ndarray[(total,), bf16], np.ndarray[(len(offsets) * CHUNK,), bf16], prod, cons])
    return Program(iron.get_current_device(), rt).resolve_program()


def main():
    gib = float(sys.argv[1]) if len(sys.argv) > 1 else 2.7  # buffer size; then optional offsets
    total = int(gib * 2**30) // 2 // CHUNK * CHUNK
    set_current_device(from_name("npu", n_cols=4))
    t = time.perf_counter()
    big = iron.zeros(total, dtype=bfloat16, device="npu")
    host = big.data.view(np.uint16)
    print(f"allocated {total * 2 / 2**30:.2f} GiB in {time.perf_counter() - t:.1f}s")
    # Each probed chunk holds its own chunk index as a pattern.
    offsets = (0, (2**30 // 2), (2**31 // 2) - CHUNK // 2, (2**31 // 2) + CHUNK, total - CHUNK)
    if len(sys.argv) > 2:  # explicit byte offsets in GiB
        offsets = tuple(int(float(g) * 2**30) // 2 // CHUNK * CHUNK for g in sys.argv[2:])
    offsets = tuple(o for o in offsets if 0 <= o <= total - CHUNK)
    for i, off in enumerate(offsets):
        host[off:off + CHUNK] = (np.arange(CHUNK, dtype=np.uint16) * 7 + i * 1000) & 0x7F7F
    big._sync_to_device()
    result = iron.zeros(len(offsets) * CHUNK, dtype=bfloat16, device="npu")
    probe(big, result, total=total, offsets=offsets)
    got = result.numpy().view(np.uint16).reshape(len(offsets), CHUNK)
    for i, off in enumerate(offsets):
        want = (np.arange(CHUNK, dtype=np.uint16) * 7 + i * 1000) & 0x7F7F
        ok = np.array_equal(got[i], want)
        print(f"byte offset {off * 2 / 2**30:6.3f} GiB: {'OK' if ok else 'MISMATCH'}")


if __name__ == "__main__":
    main()
