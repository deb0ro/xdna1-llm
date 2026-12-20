"""Prompt prefill of the Qwen3-30B-A3B MoE engine: the dense projections
(qkv, o_proj) for a batch of tokens per weight pass (kernels/qmoe_pf.cc).

Seven independent GEMV tiles (the decode placement, buffers in the tile to
the north), no hubs: every tile streams, from one shim channel, per pass the
activation blocks of its tokens (host-quantized, shared by all tiles) and then
its own weight blocks -- the decode engine's attention buffer, whose per-tile
qkv / o regions are exactly these projections -- and writes its result rows
straight back to DDR from the other direction of its column's shim DMA.
Norms, RoPE, attention and routing run on the host (qmoe_prefill.py).

    kind "qkv"   rows = the tile's qkv slice rows (qmoe_layout.QKV_ROWS),
                 K 2048, 8 tokens per pass
    kind "o"     rows = the tile's o_proj rows (OUT_ROWS), K 4096 as two
                 blocks per 8 rows, 4 tokens per pass (both halves resident)

Output per tile and pass: rows / 64 objects of [8 tokens][64 rows] BF16.
Patched per dispatch (qmoe_host.OffsetPatch): each tile's weight offset.
"""

from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction, Kernel
from aie.utils import config

from designs.kernel_hash import kernel_hash
from designs.qmoe_engine import BUFFER_PLACEMENT, GEMV_PLACEMENT, KERNEL_FLAGS
from designs.qmoe_layout import BLOCK_BYTES, GEMV_TILES, OUT_ROWS, QKV_ROWS

KERNELS = Path(__file__).resolve().parents[1] / "kernels"
PF_SOURCES = ("qmoe_pf.cc", "q15_common.h", "q_fast.h", "fp32_emulation.h")
KERNEL_HASH = kernel_hash(*PF_SOURCES, extra=" ".join(KERNEL_FLAGS))
PF_T = 8                     # token slots per pass (output objects are [8][64])
ROWS_OBJ = 64
OBJ_ELEMS = PF_T * ROWS_OBJ  # BF16 per output object
KINDS = {"qkv": (QKV_ROWS, 1, 8), "o": (OUT_ROWS, 2, 4)}   # rows per tile, K halves, tokens per pass


def geometry(kind, tokens):
    """(rows per tile, halves, tokens per pass, passes, act blocks per pass)."""
    rows, halves, n = KINDS[kind]
    assert tokens % n == 0
    return rows, halves, n, tokens // n, n * halves


def out_elements(kind, tokens):
    """Output buffer elements: per tile, per pass, rows / 64 objects."""
    rows, _, _, passes, _ = geometry(kind, tokens)
    return sum(r // ROWS_OBJ for r in rows) * passes * OBJ_ELEMS


def out_offsets(kind, tokens):
    rows, _, _, passes, _ = geometry(kind, tokens)
    offs, at = [], 0
    for r in rows:
        offs.append(at)
        at += r // ROWS_OBJ * passes * OBJ_ELEMS
    return offs


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def qmoe_pf_dense(
    Weights: In,
    Acts: In,
    Out_: Out,
    *,
    kind: CompileTime[str],
    tokens: CompileTime[int],
    weight_bytes: CompileTime[int],
    offsets: CompileTime[tuple],
    kernels: CompileTime[str] = "",
):
    i8, bf16, f32 = np.dtype[np.int8], np.dtype[bfloat16], np.dtype[np.float32]
    rows, halves, n, passes, act_blocks = geometry(kind, tokens)
    block_ty = np.ndarray[(BLOCK_BYTES,), i8]
    xq_ty = np.ndarray[(PF_T * 2048 * 2,), i8]            # 8 tokens x K 2048 or 4 x K 4096
    sx_ty = np.ndarray[(PF_T * 256,), bf16]
    rows_ty = np.ndarray[(PF_T * ROWS_OBJ,), f32]
    obj_ty = np.ndarray[(OBJ_ELEMS,), bf16]
    include_dirs = [config.cxx_header_path(), str(Path(config.root_path()) / "aie_runtime_lib" / "AIE2"),
                    str(KERNELS)]
    load_act = ExternalFunction("pf_load_act", source_file=str(KERNELS / "qmoe_pf.cc"),
                                arg_types=[block_ty, xq_ty, sx_ty, np.int32, np.int32, np.int32],
                                include_dirs=include_dirs, compile_flags=KERNEL_FLAGS)
    obj = load_act.object_file_name
    dense = Kernel("pf_dense", obj, [block_ty, xq_ty, sx_ty, rows_ty, np.int32, np.int32, np.int32,
                                     np.int32])
    emit = Kernel("pf_emit", obj, [rows_ty, obj_ty])

    ins = [ObjectFifo(block_ty, depth=2, name=f"pfw{i}") for i in range(GEMV_TILES)]
    outs = [ObjectFifo(obj_ty, depth=2, name=f"pfo{i}") for i in range(GEMV_TILES)]

    def program(tile):
        n_obj = rows[tile] // ROWS_OBJ

        def core(wf, of, xq, sx, stage, load_act, dense, emit):
            for _ in range_(passes):
                for t in range_(n):
                    for h in range_(halves):
                        a = wf.acquire(1)
                        load_act(a, xq, sx, t, h, halves)
                        wf.release(1)
                for ob in range_(n_obj):
                    for b in range_(ROWS_OBJ // 8):
                        for h in range_(halves):
                            w = wf.acquire(1)
                            dense(w, xq, sx, stage, n, b * 8, h, halves)
                            wf.release(1)
                    o = of.acquire(1)
                    emit(stage, o)
                    of.release(1)
        return core

    workers = []
    for i in range(GEMV_TILES):
        m = Tile(BUFFER_PLACEMENT[i].col, BUFFER_PLACEMENT[i].row)
        workers.append(Worker(program(i), [
            ins[i].cons(), outs[i].prod(),
            Buffer(xq_ty, name=f"pfxq{i}", tile=m), Buffer(sx_ty, name=f"pfsx{i}", tile=m),
            Buffer(rows_ty, name=f"pfst{i}", tile=m), load_act, dense, emit,
        ], tile=GEMV_PLACEMENT[i], stack_size=2048, dynamic_objfifo_lowering=True))

    prods = [ins[i].prod(tile=Tile(GEMV_PLACEMENT[i].col, 0)) for i in range(GEMV_TILES)]
    conss = [outs[i].cons(tile=Tile(GEMV_PLACEMENT[i].col, 0)) for i in range(GEMV_TILES)]
    act_total = passes * act_blocks * BLOCK_BYTES
    out_total = out_elements(kind, tokens)
    o_offs = out_offsets(kind, tokens)

    def blocks_tap(total, offset, count):
        return TensorAccessPattern((total,), offset, [1, 1, count, BLOCK_BYTES], [0, 0, BLOCK_BYTES, 1])

    def sequence(w, acts, out, *eps):
        ps, cs = eps[:GEMV_TILES], eps[GEMV_TILES:]
        # the drains run through the whole dispatch; the fills go per pass, each
        # pass's group waited for and freed (a shim tile has 16 buffer descriptors)
        drains = TaskGroup()
        for t in range(GEMV_TILES):
            n_out = rows[t] // ROWS_OBJ * passes * OBJ_ELEMS
            cs[t].drain(out, tap=TensorAccessPattern((out_total,), o_offs[t], [1, 1, 1, n_out],
                                                     [0, 0, 0, 1]), wait=True, group=drains)
        for p in range(passes):
            tg = TaskGroup()
            for t in range(GEMV_TILES):
                ps[t].fill(acts, tap=blocks_tap(act_total, p * act_blocks * BLOCK_BYTES, act_blocks),
                           group=tg)
                ps[t].fill(w, tap=blocks_tap(weight_bytes, offsets[t], rows[t] // 8 * halves),
                           wait=True, group=tg)
            tg.finish()
        drains.finish()

    rt = Runtime(sequence, [np.ndarray[(weight_bytes,), i8], np.ndarray[(act_total,), i8],
                            np.ndarray[(out_total,), bf16]] + prods + conss)
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


# -- experts ------------------------------------------------------------------------------
PF_SLOTS = 12                      # expert slots per tile and dispatch (kernels/qmoe_pf.cc)
PF_TE = 4                          # tokens per slot
CTL = 16                           # int32 per slot in the control block
EXPERT_BLOCKS = 6 * 48             # qmoe_layout.EXPERT_BLOCKS
DUMMY_BLOCKS = 2                   # weight blocks an unused slot streams (and drops)
SLOT_OBJS = 16                     # output objects [4 tokens][128 rows] of a used slot


def expert_slots():
    """Patch slot names: per tile and slot its weight run, per tile its drain."""
    return [f"w{t}.{s}" for t in range(GEMV_TILES) for s in range(PF_SLOTS)] + \
        [f"d{t}" for t in range(GEMV_TILES)]


def expert_act_blocks():
    """Activation buffer blocks: per tile a control block and 4 per slot."""
    return GEMV_TILES * (1 + PF_SLOTS * PF_TE)


def expert_act_base(tile):
    """Block index of the tile's control block in the activation buffer."""
    return tile * (1 + PF_SLOTS * PF_TE)


def expert_out_elements():
    """Output buffer elements: every tile's region for all slots used, plus slack
    for the drain-offset probes of the patch search."""
    return GEMV_TILES * PF_SLOTS * SLOT_OBJS * OBJ_ELEMS + 2 * 1024 * 1024


def expert_out_offset(tile):
    return tile * PF_SLOTS * SLOT_OBJS * OBJ_ELEMS


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def qmoe_pf_experts(
    Experts: In,
    Acts: In,
    Out_: Out,
    *,
    expert_bytes: CompileTime[int],
    offsets: CompileTime[tuple],
    counts: CompileTime[tuple],
    kernels: CompileTime[str] = "",
):
    """offsets / counts per expert_slots(): a slot's weight run (offset, blocks:
    EXPERT_BLOCKS or DUMMY_BLOCKS) and a tile's drain (offset, elements)."""
    i8, bf16, f32, i32 = np.dtype[np.int8], np.dtype[bfloat16], np.dtype[np.float32], np.dtype[np.int32]
    block_ty = np.ndarray[(BLOCK_BYTES,), i8]
    xq_ty = np.ndarray[(PF_TE * 2048 * 2,), i8]
    sx_ty = np.ndarray[(PF_TE * 256,), bf16]
    stage_ty = np.ndarray[(PF_T * ROWS_OBJ,), f32]
    acc_ty = np.ndarray[(PF_TE * 2048,), f32]
    act_ty = np.ndarray[(PF_TE * 128,), bf16]
    xqa_ty = np.ndarray[(PF_TE * 256,), i8]
    sxa_ty = np.ndarray[(PF_TE * 16,), bf16]
    ctl_ty = np.ndarray[(PF_SLOTS * CTL,), i32]
    cur_ty = np.ndarray[(CTL,), i32]
    obj_ty = np.ndarray[(OBJ_ELEMS,), bf16]
    include_dirs = [config.cxx_header_path(), str(Path(config.root_path()) / "aie_runtime_lib" / "AIE2"),
                    str(KERNELS)]
    load_act = ExternalFunction("pf_load_act", source_file=str(KERNELS / "qmoe_pf.cc"),
                                arg_types=[block_ty, xq_ty, sx_ty, np.int32, np.int32, np.int32],
                                include_dirs=include_dirs, compile_flags=KERNEL_FLAGS)
    obj = load_act.object_file_name
    k_ctl = Kernel("pf_ctl", obj, [block_ty, ctl_ty])
    k_slot = Kernel("pf_slot", obj, [ctl_ty, cur_ty, np.int32])
    k_gu = Kernel("pf_gu", obj, [block_ty, xq_ty, sx_ty, stage_ty, ctl_ty, np.int32, np.int32])
    k_silu = Kernel("pf_silu", obj, [stage_ty, act_ty, ctl_ty, np.int32, np.int32])
    k_rq = Kernel("pf_route_quant", obj, [act_ty, ctl_ty, xqa_ty, sxa_ty, np.int32])
    k_zero = Kernel("pf_zero_acc", obj, [acc_ty])
    k_down = Kernel("pf_down", obj, [block_ty, xqa_ty, sxa_ty, acc_ty, ctl_ty, np.int32, np.int32])
    k_emit = Kernel("pf_emit_acc", obj, [acc_ty, obj_ty, np.int32])

    ins = [ObjectFifo(block_ty, depth=2, name=f"pew{i}") for i in range(GEMV_TILES)]
    outs = [ObjectFifo(obj_ty, depth=2, name=f"peo{i}") for i in range(GEMV_TILES)]

    def core(wf, of, ctl, cur, xq, sx, stage, acc, act, xqa, sxa, load_act, k_ctl, k_slot, k_gu, k_silu,
             k_rq, k_zero, k_down, k_emit):
        c = wf.acquire(1)
        k_ctl(c, ctl)
        wf.release(1)
        for s in range_(PF_SLOTS):
            k_slot(ctl, cur, s)                       # this slot's loop bounds at cur[1], cur[2]
            for t in range_(PF_TE):
                a = wf.acquire(1)
                load_act(a, xq, sx, t, 0, 1)
                wf.release(1)
            for _ in range_(cur[1]):                  # the expert (0: unused slot)
                k_zero(acc)
                for g in range_(6):
                    for it in range_(8):
                        for sub in range_(4):         # gate rows 0-7, 8-15, up rows 0-7, 8-15
                            w = wf.acquire(1)
                            k_gu(w, xq, sx, stage, ctl, s, sub * 8)
                            wf.release(1)
                        k_silu(stage, act, ctl, s, it)
                    k_rq(act, ctl, xqa, sxa, s)
                    for d in range_(16):
                        w = wf.acquire(1)
                        k_down(w, xqa, sxa, acc, ctl, s, d)
                        wf.release(1)
                for d in range_(16):
                    o = of.acquire(1)
                    k_emit(acc, o, d)
                    of.release(1)
            for _ in range_(cur[2]):                  # an unused slot's dummy blocks
                wf.acquire(1)
                wf.release(1)

    workers = []
    for i in range(GEMV_TILES):
        m = Tile(BUFFER_PLACEMENT[i].col, BUFFER_PLACEMENT[i].row)
        workers.append(Worker(core, [
            ins[i].cons(), outs[i].prod(),
            Buffer(ctl_ty, name=f"pec{i}", tile=m), Buffer(cur_ty, name=f"pecur{i}", tile=m),
            Buffer(xq_ty, name=f"pexq{i}", tile=m), Buffer(sx_ty, name=f"pesx{i}", tile=m),
            Buffer(stage_ty, name=f"pest{i}", tile=m), Buffer(acc_ty, name=f"peacc{i}", tile=m),
            Buffer(act_ty, name=f"pea{i}"), Buffer(xqa_ty, name=f"pexa{i}"), Buffer(sxa_ty, name=f"pesa{i}"),
            load_act, k_ctl, k_slot, k_gu, k_silu, k_rq, k_zero, k_down, k_emit,
        ], tile=GEMV_PLACEMENT[i], stack_size=2048, dynamic_objfifo_lowering=True))

    prods = [ins[i].prod(tile=Tile(GEMV_PLACEMENT[i].col, 0)) for i in range(GEMV_TILES)]
    conss = [outs[i].cons(tile=Tile(GEMV_PLACEMENT[i].col, 0)) for i in range(GEMV_TILES)]
    act_total = expert_act_blocks() * BLOCK_BYTES
    out_total = expert_out_elements()
    slot = {name: i for i, name in enumerate(expert_slots())}

    def blocks_tap(total, offset, count):
        return TensorAccessPattern((total,), offset, [1, 1, count, BLOCK_BYTES], [0, 0, BLOCK_BYTES, 1])

    def sequence(ew, acts, out, *eps):
        ps, cs = eps[:GEMV_TILES], eps[GEMV_TILES:]
        drains = TaskGroup()
        for t in range(GEMV_TILES):
            cs[t].drain(out, tap=TensorAccessPattern((out_total,), offsets[slot[f"d{t}"]],
                                                     [1, 1, 1, counts[slot[f"d{t}"]]], [0, 0, 0, 1]),
                        wait=True, group=drains)
        tg = TaskGroup()
        for t in range(GEMV_TILES):
            ps[t].fill(acts, tap=blocks_tap(act_total, expert_act_base(t) * BLOCK_BYTES, 1), wait=True, group=tg)
        tg.finish()
        for s in range(PF_SLOTS):          # one slot of every tile per group (16 BDs per shim tile)
            tg = TaskGroup()
            for t in range(GEMV_TILES):
                ps[t].fill(acts, tap=blocks_tap(act_total, (expert_act_base(t) + 1 + s * PF_TE) * BLOCK_BYTES,
                                                PF_TE), group=tg)
                name = f"w{t}.{s}"
                ps[t].fill(ew, tap=blocks_tap(expert_bytes, offsets[slot[name]], counts[slot[name]]),
                           wait=True, group=tg)
            tg.finish()
        drains.finish()

    rt = Runtime(sequence, [np.ndarray[(expert_bytes,), i8], np.ndarray[(act_total,), i8],
                            np.ndarray[(out_total,), bf16]] + prods + conss)
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()
