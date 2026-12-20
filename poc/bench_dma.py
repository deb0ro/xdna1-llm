"""DDR -> tile streaming ceiling: N weight-like streams, each from a chosen
shim column to its own compute tile, which only acquires and releases the
8448-byte blocks (no compute). Tells whether the W4A8 decode (~29 GB/s over
six streams) is limited per stream, per shim column, or in total.

    python bench_dma.py            # streams / shim columns (8448-byte blocks)
    python bench_dma.py --sweep    # one and four streams: block size and FIFO depth
    python bench_dma.py --fit      # steady-state rate: transfers of 25-203 MB, line fit

The sweep tests where the per-stream loss against the stream clock limit
lies (32 bits per cycle: 6.4 GB/s at 1.6 GHz vs ~4.85 GB/s measured): if the
lock hand-off per block costs time, larger blocks / deeper FIFOs are faster.
"""

import time

import numpy as np

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.utils.hostruntime import set_current_device

BLOCK = 8448
TILES = [Tile(0, 2), Tile(0, 3), Tile(1, 2), Tile(1, 3), Tile(2, 2), Tile(2, 3), Tile(3, 3), Tile(3, 2)]


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def dma_bench(W: In, *, config: CompileTime[tuple], blocks: CompileTime[int],
              block: CompileTime[int] = BLOCK, depth: CompileTime[int] = 2):
    """config: tuple of (shim column, tile index) per stream; stream i reads
    its own `blocks` x BLOCK bytes of W."""
    i8 = np.dtype[np.int8]
    BLOCK = block
    blk_ty = np.ndarray[(BLOCK,), i8]
    fifos = [ObjectFifo(blk_ty, depth=depth, name=f"s{i}") for i in range(len(config))]

    def core(wc):
        for _ in range_(blocks):
            wc.acquire(1)
            wc.release(1)

    workers = [Worker(core, [f.cons()], tile=TILES[t]) for f, (_, t) in zip(fifos, config)]
    prods = [f.prod(tile=Tile(c, 0)) for f, (c, _) in zip(fifos, config)]
    total = len(config) * blocks * BLOCK

    def seq(w, *ps):
        tg = TaskGroup()
        for i, p in enumerate(ps):
            p.fill(w, tap=TensorAccessPattern((total,), i * blocks * BLOCK, [1, 1, blocks, BLOCK],
                                              [0, 0, BLOCK, 1]), wait=True, group=tg)
        tg.finish()

    rt = Runtime(seq, [np.ndarray[(total,), i8]] + prods)
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


def run(config, blocks=3000, block=BLOCK, depth=2):
    w = iron.zeros(len(config) * blocks * block, dtype=np.int8, device="npu")
    dma_bench(w, config=config, blocks=blocks, block=block, depth=depth)
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        dma_bench(w, config=config, blocks=blocks, block=block, depth=depth)
        ts.append(time.perf_counter() - t)
    t = min(ts)
    gb = len(config) * blocks * block / 1e9
    return gb / t, gb / t / len(config)


def sweep():
    """Same bytes per stream (~25 MB) with other block sizes and FIFO depths."""
    total = 3000 * BLOCK
    one, four = ((0, 0),), ((0, 0), (1, 2), (2, 4), (3, 6))
    for name, cfg in (("1 stream", one), ("4 streams", four)):
        for block, depth in ((1056, 2), (2112, 2), (4224, 2), (8448, 2), (16896, 2), (25344, 2),
                             (8448, 3), (8448, 4), (8448, 6), (4224, 6)):
            tot, per = run(cfg, blocks=total // block, block=block, depth=depth)
            print(f"{name:9s} block {block:5d} B depth {depth}: per stream {per:4.2f} GB/s "
                  f"(total {tot:5.1f})", flush=True)


def fit():
    """Rate without the per-call overhead: time vs bytes over 25-203 MB, line fit.
    (A single 25 MB call includes ~1-1.6 ms of fixed dispatch overhead.)"""
    for name, cfg in (("1 stream", ((0, 0),)),
                      ("8 streams", ((0, 0), (0, 1), (1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7)))):
        pts = []
        for blocks in (3000, 6000, 12000, 24000):
            w = iron.zeros(len(cfg) * blocks * BLOCK, dtype=np.int8, device="npu")
            dma_bench(w, config=cfg, blocks=blocks)
            ts = []
            for _ in range(5):
                t = time.perf_counter()
                dma_bench(w, config=cfg, blocks=blocks)
                ts.append(time.perf_counter() - t)
            pts.append((blocks * BLOCK, min(ts)))
            del w
        x, y = np.array([q[0] for q in pts], float), np.array([q[1] for q in pts])
        slope, icpt = np.polyfit(x, y, 1)
        print(f"{name:9s}: {1 / slope / 1e9:.2f} GB/s per stream ({len(cfg) / slope / 1e9:.1f} total), "
              f"fixed overhead {icpt * 1e3:.2f} ms per call", flush=True)


def main():
    import sys
    import npu_power
    npu_power.pin()
    set_current_device(from_name("npu", n_cols=4))
    if "--sweep" in sys.argv:
        return sweep()
    if "--fit" in sys.argv:
        return fit()
    cases = {
        "1 stream (col 0)": ((0, 0),),
        "2 streams, same column": ((0, 0), (0, 1)),
        "2 streams, two columns": ((0, 0), (1, 2)),
        "3 streams, one per column": ((0, 0), (1, 2), (2, 4)),
        "4 streams, one per column": ((0, 0), (1, 2), (2, 4), (3, 6)),
        "6 streams, cols 0-2 (engine)": ((0, 0), (0, 1), (1, 2), (1, 3), (2, 4), (2, 5)),
        "7 streams, + col 3": ((0, 0), (0, 1), (1, 2), (1, 3), (2, 4), (2, 5), (3, 6)),
        "8 streams, cols 0-3": ((0, 0), (0, 1), (1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7)),
    }
    for name, cfg in cases.items():
        total, per = run(cfg)
        print(f"{name:30s} total {total:5.1f} GB/s, per stream {per:4.2f} GB/s", flush=True)


if __name__ == "__main__":
    main()
