"""MoE feasibility probe: the cost of one NPU dispatch per decoder layer that
streams weight blocks chosen by the host at run time (the experts the router
picked), without compute.

A MoE layer cannot run inside one fixed dispatch per token: which experts to
stream is known only after the router ran. So the decode becomes one
dispatch per layer (experts of layer L-1 + attention and router of layer L),
with the host choosing the experts between dispatches and patching their
offsets into the instruction stream (as dyn_window.py patches chunk counts).

Measured here, with `streams` shim streams each reading `blocks` x 8448 bytes
from a host-chosen offset of a large buffer:

- the patchable instruction words (offsets must be linear, like dyn_window);
- time per dispatch vs bytes (raw pyxrt, as the engines dispatch);
- the same with fresh random offsets every dispatch (patch + sync);
- the data really comes from the patched offsets (tiles return a checksum).

    python probe_moe.py [--gib 3.9] [--streams 8]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pyxrt

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.iron.kernel import ExternalFunction
from aie.utils import DefaultNPURuntime
from aie.utils.hostruntime import set_current_device

BLOCK = 8448
TILES = [Tile(0, 2), Tile(0, 3), Tile(1, 2), Tile(1, 3), Tile(2, 2), Tile(2, 3), Tile(3, 3), Tile(3, 2)]
COLS = [0, 0, 1, 1, 2, 2, 3, 3]
_TO = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
_FROM = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def moe_stream(W: In, Sums: Out, *, total: CompileTime[int], blocks: CompileTime[int],
               offsets: CompileTime[tuple]):
    """Stream i reads `blocks` blocks at byte offset offsets[i] of W; its tile
    adds up the first int32 word of every block and writes the sum to Sums[i]."""
    i8 = np.dtype[np.int8]
    i32 = np.dtype[np.int32]
    blk_ty = np.ndarray[(BLOCK,), i8]
    sum_ty = np.ndarray[(16,), i32]
    n = len(offsets)
    fifos = [ObjectFifo(blk_ty, depth=2, name=f"w{i}") for i in range(n)]
    outs = [ObjectFifo(sum_ty, depth=1, name=f"o{i}") for i in range(n)]
    first_word = ExternalFunction("probe_first_word", source_file=str(KERNEL_FILE),
                                  arg_types=[blk_ty, sum_ty, np.int32])

    def core(wc, oc, k):
        o = oc.acquire(1)
        for j in range_(blocks):
            w = wc.acquire(1)
            k(w, o, j)
            wc.release(1)
        oc.release(1)

    workers = [Worker(core, [f.cons(), o.prod(), first_word], tile=TILES[i])
               for i, (f, o) in enumerate(zip(fifos, outs))]

    def seq(w, sums, *ps):
        tg = TaskGroup()
        for i in range(n):
            ps[2 * i].fill(w, tap=TensorAccessPattern((total,), offsets[i], [1, 1, blocks, BLOCK],
                                                      [0, 0, BLOCK, 1]), group=tg)
        for i in range(n):
            ps[2 * i + 1].drain(sums, tap=TensorAccessPattern((n * 16,), i * 16, [1, 1, 1, 16],
                                                              [0, 0, 0, 1]), wait=True, group=tg)
        tg.finish()

    endpoints = []
    for i, (f, o) in enumerate(zip(fifos, outs)):
        endpoints += [f.prod(tile=Tile(COLS[i], 0)), o.cons(tile=Tile(COLS[i], 0))]
    rt = Runtime(seq, [np.ndarray[(total,), i8], np.ndarray[(n * 16,), i32]] + endpoints)
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


KERNEL_FILE = Path(__file__).resolve().parent / "kernels" / "probe_moe.cc"


class Patched:
    """moe_stream on its own XRT context with the stream offsets patchable."""

    def __init__(self, total, blocks, streams, device):
        base_off = tuple(i * blocks * BLOCK for i in range(streams))
        other_off = tuple(o + 2 * BLOCK * (i + 1) for i, o in enumerate(base_off))
        kw = dict(total=total, blocks=blocks)
        xclbin_path, insts = moe_stream.specialize(**kw, offsets=base_off).compilable.compile()
        _, insts2 = moe_stream.specialize(**kw, offsets=other_off).compilable.compile()
        a = np.fromfile(insts, dtype=np.uint32)
        b = np.fromfile(insts2, dtype=np.uint32)
        assert a.shape == b.shape, "instruction length depends on the offsets"
        idx = np.nonzero(a != b)[0]
        # each stream's offset appears (as base + offset) in the words that
        # changed by exactly that stream's offset change
        delta = b[idx].astype(np.int64) - a[idx].astype(np.int64)
        want = np.array([2 * BLOCK * (i + 1) for i in range(streams)])
        self.words, self.stream_of = [], []
        for i in range(streams):
            hit = idx[delta == want[i]]
            assert hit.size >= 1, f"stream {i}: no offset word"
            self.words += hit.tolist()
            self.stream_of += [i] * hit.size
        assert len(self.words) == idx.size, "offset changes outside the stream offset words"
        self.stream_of = np.array(self.stream_of)
        # linearity: a third offset set predicted from the template
        third = tuple(o + 7 * BLOCK * (i + 3) for i, o in enumerate(base_off))
        _, insts3 = moe_stream.specialize(**kw, offsets=third).compilable.compile()
        c = np.fromfile(insts3, dtype=np.uint32).astype(np.int64)
        pred = a.astype(np.int64).copy()
        pred[self.words] += (np.array(third) - np.array(base_off))[self.stream_of]
        assert np.array_equal(pred, c), "offset words are not linear"
        self.base_off = np.array(base_off, np.int64)
        self.template = a
        xclbin = pyxrt.xclbin(str(xclbin_path))
        device.register_xclbin(xclbin)
        self.ctx = pyxrt.hw_context(device, xclbin.get_uuid())
        self.kernel = pyxrt.kernel(self.ctx, xclbin.get_kernels()[0].get_name())
        self.bo = pyxrt.bo(device, a.nbytes, pyxrt.bo.cacheable, self.kernel.group_id(1))
        self.host = np.frombuffer(self.bo.map(), dtype=np.uint32)
        self.host[:] = a
        self.bo.sync(_TO)
        self.nbytes = a.nbytes

    def run(self, offsets, w, sums, patch=True):
        if patch:
            d = (np.asarray(offsets, np.int64) - self.base_off)[self.stream_of]
            self.host[self.words] = (self.template[self.words].astype(np.int64) + d).astype(np.uint32)
            self.bo.sync(_TO)
        r = self.kernel(3, self.bo, self.nbytes, w.buffer_object(), sums.buffer_object())
        if r.wait() != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError("NPU run failed")

    def close(self):
        for n in ("host", "kernel", "bo", "ctx"):
            if hasattr(self, n):
                delattr(self, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gib", type=float, default=3.9, help="weight buffer size (<= 4 GiB addressable)")
    ap.add_argument("--streams", type=int, default=8)
    args = ap.parse_args()
    set_current_device(from_name("npu", n_cols=4))
    total = int(args.gib * 2**30) // BLOCK * BLOCK
    w = iron.zeros(total, dtype=np.int8, device="npu")
    words = w.data.view(np.int32)
    # the first word of each block holds its block index
    words[::BLOCK // 4] = np.arange(total // BLOCK, dtype=np.int32)
    w._sync_to_device()
    n = args.streams
    sums = iron.zeros(n * 16, dtype=np.int32, device="npu")
    dev = DefaultNPURuntime._device
    rng = np.random.default_rng(0)
    print(f"weight buffer {total / 2**30:.2f} GiB, {n} streams")
    print(f"{'MB/dispatch':>11} {'blocks/stream':>13} {'ms fixed':>9} {'ms patched':>11} {'GB/s':>6}  check")
    for blocks in (1, 36, 144, 288, 432, 576):
        pk = Patched(total, blocks, n, dev)
        slots = total // (blocks * BLOCK)
        ok = True
        ts_fixed, ts_patch = [], []
        pk.run(pk.base_off, w, sums)
        for _ in range(20):
            t = time.perf_counter()
            pk.run(pk.base_off, w, sums, patch=False)
            ts_fixed.append(time.perf_counter() - t)
        for _ in range(20):
            off = rng.choice(slots, n, replace=False) * blocks * BLOCK   # "experts" anywhere
            t = time.perf_counter()
            pk.run(off, w, sums)
            ts_patch.append(time.perf_counter() - t)
            sums.buffer_object().sync(_FROM)
            got = sums.data.reshape(n, 16)[:, 0]
            first = off // BLOCK
            want = (blocks * first + blocks * (blocks - 1) // 2).astype(np.int64)
            ok &= np.array_equal(got.astype(np.int64), want)
        mb = n * blocks * BLOCK / 1e6
        tf, tp = np.median(ts_fixed) * 1e3, np.median(ts_patch) * 1e3
        if blocks == 1:
            print(f"patched instruction words: {len(pk.words)} ({len(pk.words) // n} per stream)")
        print(f"{mb:11.2f} {blocks:13d} {tf:9.3f} {tp:11.3f} {mb / tp:6.1f}  {'OK' if ok else 'WRONG DATA'}",
              flush=True)
        pk.close()


if __name__ == "__main__":
    main()
