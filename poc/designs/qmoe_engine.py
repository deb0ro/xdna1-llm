"""Per-layer W4A8 dispatch of the Qwen3-30B-A3B MoE engine (layout designs/qmoe_layout.py).

One dispatch runs the experts the router picked for layer L-1 and the
attention of layer L (``experts`` / ``attention`` select the parts: the first
dispatch has no experts, the last one no attention but the final RMSNorm).
Between dispatches the host routes (FP32 router on the returned hidden state)
and patches the buffer offsets of this template: the layer's params and
attention blocks, the picked experts' runs and the layer's cache region
(all CompileTime tuples below, found in the instruction stream by diffing
compilations, see qmoe_host.py).

Tiles as the two-hub 3B engine (designs/q3h2_engine.py): seven GEMV tiles in
rows 2 and 4 with their buffers in the tile to the north, hub A (3,2) for KV
heads 0-1 (query heads 0-15) and the broadcasts, hub B (3,3) for KV heads 2-3,
tile 6 at (3,4) reaching hub B over shared memory. Rounds per dispatch:

    experts   hub A broadcasts [hidden | routing weights]; every tile runs its
              expert groups into an FP32 partial sum; four rounds carry its
              quarters to hub A (tile 6 through hub B), which adds them up and
              broadcasts the MoE output; hidden += it
    attention qkv (joined slices, tile 6 to hub B), the hubs attend their two
              KV heads each (the cache streams KV heads 0/2 then 1/3), hub A
              broadcasts the 32 attended heads, o_proj rows (K 4096) come back
              and hidden += them
    output    tile 0 drains the hidden state (last dispatch: its final RMSNorm)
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
from designs.qmoe_layout import (
    BLOCK_BYTES, BROWS, DOWN_BLOCKS, GEMV_TILES, GU_BLOCKS, GROUP_BLOCKS, HIDDEN, OUT_ROWS, QKV_ROWS,
    SLICE, TILE_GROUPS, VECTOR, attn_blocks, tile_runs,
)

KERNELS = Path(__file__).resolve().parents[1] / "kernels"
KERNEL_FLAGS = [
    "-DQCFG_MOE", f"-DQCFG_HIDDEN={HIDDEN}", f"-DQCFG_SLICE={SLICE}", f"-DQCFG_TILES={GEMV_TILES}",
    f"-DQCFG_VECTOR={VECTOR}", "-DQCFG_OUT_LIST=" + ",".join(map(str, OUT_ROWS)),
    "-DQCFG_HEADS_PER_TILE=6", "-DQCFG_HPK=8", "-DW4_A16", "-DQ_NO_SOFT_DIV",
]
MOE_SOURCES = ("qmoe_gemv.cc", "qmoe_hub.cc", "q15_hub_online.cc", "q15_common.h", "q_fast.h",
               "fp32_emulation.h")
KERNEL_HASH = kernel_hash(*MOE_SOURCES, extra=" ".join(KERNEL_FLAGS))
GEMV_PLACEMENT = [Tile(0, 2), Tile(1, 2), Tile(2, 2), Tile(0, 4), Tile(1, 4), Tile(2, 4), Tile(3, 4)]
BUFFER_PLACEMENT = [Tile(t.col, t.row + 1) for t in GEMV_PLACEMENT]
HUB_A, HUB_B = Tile(3, 2), Tile(3, 3)
CHUNK = 32
CHUNK_ELEMS = CHUNK * 128                 # one K or V chunk of one head (8 KB)
PAIR = 2 * CHUNK_ELEMS                    # one hub's [K | V] object
HEADER_REGION = 2 * PAIR                  # header object: a copy in each hub's half
HEADER_COPIES = (0, PAIR)
KV_LAYOUT = "layer_pass_chunk_hub"        # [layer][pass][chunk][hub][K | V] (kv_layout.py)
KV_TILED = True
KV_NEW = 2 * 2 * 128                      # per hub: two KV heads x [K | V]
MAX_CONTEXT = 2048
HPK = 8
PARTIAL_ROUNDS = HIDDEN // 512


def layer_elements(max_chunks):
    """Cache elements of one layer: two passes x chunks x both hubs' [K | V]."""
    return 2 * max_chunks * 2 * PAIR


def cache_elements(layers, max_chunks):
    return HEADER_REGION + layers * layer_elements(max_chunks)


def patch_slots(experts=1, attention=1):
    """Names of the patchable offsets of a variant, in the order of ``offsets``."""
    names = [f"params{t}" for t in range(GEMV_TILES)]
    if experts:
        names += [f"run{t}.{r}" for t in range(GEMV_TILES) for r in range(len(tile_runs(t)))]
    if attention:
        names += [f"attn{t}" for t in range(GEMV_TILES)] + ["cache"]
    return names


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def qmoe_layer(
    Attn: In,
    Experts: In,
    Cache: In,
    KvNew: Out,
    KvNewB: Out,
    Hidden: Out,
    *,
    attn_bytes: CompileTime[int],
    expert_bytes: CompileTime[int],
    offsets: CompileTime[tuple],
    experts: CompileTime[int] = 1,
    attention: CompileTime[int] = 1,
    chunks: CompileTime[int] = 1,
    max_chunks: CompileTime[int] = 64,
    layers: CompileTime[int] = 48,
    kernels: CompileTime[str] = "",
    dynamic: CompileTime[int] = 0,
):
    # dynamic: the hubs loop over ctl[0] = max(1, ceil(position / 32)) chunks
    # (h_chunk_count) and the host patches the cache DMA of this `chunks`
    # template to the same count (qmoe_host.OffsetPatch).
    bf16 = np.dtype[bfloat16]
    f32 = np.dtype[np.float32]
    i8 = np.dtype[np.int8]
    block_ty = np.ndarray[(BLOCK_BYTES,), i8]
    xq_ty = np.ndarray[(2 * HIDDEN * 2,), i8]                 # the 4096 attended values, 15-bit
    sx_ty = np.ndarray[(2 * HIDDEN // 128 * 8,), f32]
    xqa_ty = np.ndarray[(128 * 2,), i8]
    sxa_ty = np.ndarray[(16,), f32]
    slice_ty = np.ndarray[(SLICE,), bf16]
    six_ty = np.ndarray[(6 * SLICE,), bf16]
    vector_ty = np.ndarray[(VECTOR,), bf16]
    hidden_ty = np.ndarray[(HIDDEN,), bf16]
    routes_ty = np.ndarray[(48,), f32]
    g16_ty = np.ndarray[(16,), bf16]
    act_ty = np.ndarray[(128,), bf16]
    partial_ty = np.ndarray[(HIDDEN,), f32]
    orows_ty = np.ndarray[(max(OUT_ROWS),), f32]
    chunk_ty = np.ndarray[(CHUNK_ELEMS,), bf16]
    q_ty = np.ndarray[(2 * 8 * 128,), bf16]
    state_ty = np.ndarray[(32 + 8 * CHUNK + 8 * CHUNK,), f32]
    acc_ty = np.ndarray[(8 * 128,), f32]
    kv_ty = np.ndarray[(KV_NEW,), bf16]
    lut_ty = np.ndarray[(512,), bf16]
    qkg_ty = np.ndarray[(256,), bf16]
    pair_ty = np.ndarray[(PAIR,), bf16]
    both_ty = np.ndarray[(2 * PAIR,), bf16]
    toa_ty = np.ndarray[(2 * HPK * 128,), bf16]
    staging_ty = np.ndarray[(HIDDEN,), bf16]

    include_dirs = [config.cxx_header_path(),
                    str(Path(config.root_path()) / "aie_runtime_lib" / "AIE2"), str(KERNELS)]
    m_load = ExternalFunction("m_load", source_file=str(KERNELS / "qmoe_gemv.cc"),
                              arg_types=[vector_ty, hidden_ty, routes_ty, qkg_ty], include_dirs=include_dirs,
                              compile_flags=KERNEL_FLAGS)
    obj = m_load.object_file_name
    k = {
        "save_params": Kernel("m_save_params", obj, [block_ty, hidden_ty, hidden_ty]),
        "norm": Kernel("m_norm", obj, [hidden_ty, hidden_ty, hidden_ty]),
        "quant_h": Kernel("m_quant_h", obj, [hidden_ty, xq_ty, sx_ty]),
        "quant_att": Kernel("m_quant_att", obj, [vector_ty, xq_ty, sx_ty]),
        "rows": Kernel("m_rows", obj, [block_ty, xq_ty, sx_ty, slice_ty, np.int32]),
        "orows": Kernel("m_orows", obj, [block_ty, xq_ty, sx_ty, orows_ty, slice_ty, np.int32, np.int32]),
        "rows16": Kernel("m_rows16", obj, [block_ty, xq_ty, sx_ty, g16_ty, np.int32]),
        "silu": Kernel("m_silu", obj, [g16_ty, g16_ty, act_ty, np.int32]),
        "route_quant": Kernel("m_route_quant", obj, [act_ty, routes_ty, xqa_ty, sxa_ty, np.int32]),
        "zero_partial": Kernel("m_zero_partial", obj, [partial_ty]),
        "down128": Kernel("m_down128", obj, [block_ty, xqa_ty, sxa_ty, partial_ty, np.int32]),
        "emit_partial": Kernel("m_emit_partial", obj, [partial_ty, slice_ty, np.int32]),
        "add_moe": Kernel("m_add_moe", obj, [hidden_ty, vector_ty]),
        "residual": Kernel("m_residual", obj, [hidden_ty, vector_ty, hidden_ty]),
        "zero_tail": Kernel("m_zero_tail", obj, [slice_ty, np.int32, np.int32]),
        "copy_hidden": Kernel("m_copy_hidden", obj, [hidden_ty, hidden_ty]),
        "qknorm": Kernel("m_qknorm", obj, [slice_ty, qkg_ty, np.int32, np.int32, np.int32]),
    }
    k["load"] = m_load
    KNAMES = sorted(k)

    hm_init = ExternalFunction("hm_init", source_file=str(KERNELS / "qmoe_hub.cc"),
                               arg_types=[pair_ty, lut_ty, vector_ty], include_dirs=include_dirs,
                               compile_flags=KERNEL_FLAGS)
    hobj = hm_init.object_file_name
    hm_init_lut = Kernel("hm_init_lut", hobj, [pair_ty, lut_ty])
    hm_begin_a = Kernel("hm_begin_a", hobj, [six_ty, lut_ty, q_ty, state_ty, acc_ty, kv_ty, np.int32])
    hm_begin_b = Kernel("hm_begin_b", hobj, [six_ty, slice_ty, lut_ty, q_ty, state_ty, acc_ty, kv_ty,
                                             np.int32])
    attn_kv = Kernel("h_attn_kv", hobj, [pair_ty, lut_ty, q_ty, state_ty, acc_ty, np.int32])
    attn_end = Kernel("h_attn_end", hobj, [lut_ty, state_ty, acc_ty, vector_ty, np.int32])
    attn_end_b = Kernel("h_attn_end_b", hobj, [lut_ty, state_ty, acc_ty, toa_ty, np.int32])
    hm_merge = Kernel("hm_merge", hobj, [toa_ty, vector_ty])
    hm_sum = Kernel("hm_sum", hobj, [six_ty, toa_ty, staging_ty, np.int32])
    hm_moe_out = Kernel("hm_moe_out", hobj, [staging_ty, vector_ty])
    copy_vector2b = Kernel("h_copy_vector2b", hobj, [six_ty, toa_ty, vector_ty])
    ctl_ty = np.ndarray[(16,), np.dtype[np.int32]]
    chunk_count = Kernel("h_chunk_count", hobj, [lut_ty, ctl_ty, np.int32])
    fwd_seventh = Kernel("h_fwd_seventh", hobj, [slice_ty, toa_ty])

    weight_fifos = [ObjectFifo(block_ty, depth=2, name=f"mw{i}") for i in range(GEMV_TILES)]
    joined = ObjectFifo(six_ty, depth=2, name="mjoined")
    seventh = ObjectFifo(slice_ty, depth=2, name="mslice6")        # tile 6 -> hub B
    to_a = ObjectFifo(toa_ty, depth=2, name="mtoa")                  # hub B -> hub A
    slices = joined.prod().join(
        [i * SLICE for i in range(6)], obj_types=[slice_ty] * 6,
        names=[f"mslice{i}" for i in range(6)], depths=[2] * 6, tile=Tile(1, 1),
    ) + [seventh]
    broadcast = ObjectFifo(vector_ty, depth=1, name="mbroadcast")
    cache = ObjectFifo(both_ty, depth=2, name="mcache")
    cache_a, cache_b = cache.cons().split(
        [0, PAIR], obj_types=[pair_ty, pair_ty], names=["mcache_a", "mcache_b"],
        depths=[1, 1], tile=Tile(3, 1))
    kv_new = ObjectFifo(kv_ty, depth=1, name="mkv_new")
    kv_new_b = ObjectFifo(kv_ty, depth=1, name="mkv_new_b")
    hidden_fifo = ObjectFifo(hidden_ty, depth=1, name="mhidden_out")

    def gemv_program(tile):
        groups = TILE_GROUPS[tile]
        qkv_blocks = QKV_ROWS[tile] // BROWS
        o_blocks = OUT_ROWS[tile] // BROWS

        # qk-norm slots of the tile's qkv slice: (query heads from slot 0, first
        # key slot, key heads)
        nq, ks, nk = ((6, 0, 0), (6, 0, 0), (6, 0, 0), (6, 0, 0), (6, 0, 0), (2, 2, 2), (0, 0, 2))[tile]

        def gemv_tile(wf, bc, out, hidden, x, gamma_in, gamma_post, routes, qk_gamma, gate, up, act,
                      xq, sx, xqa, sxa, partial, orows, *rest):
            k = dict(zip(KNAMES, rest[:len(KNAMES)]))
            tail = rest[len(KNAMES):]
            b = bc.acquire(1)
            k["load"](b, hidden, routes, qk_gamma)
            bc.release(1)
            w = wf.acquire(1)
            k["save_params"](w, gamma_in, gamma_post)
            wf.release(1)
            if experts:
                k["norm"](hidden, gamma_post, x)
                k["quant_h"](x, xq, sx)
                k["zero_partial"](partial)
                for g in range_(len(groups)):
                    for it in range_(8):
                        for sub in range_(2):
                            w = wf.acquire(1)
                            k["rows16"](w, xq, sx, gate, sub * BROWS)
                            wf.release(1)
                        for sub in range_(2):
                            w = wf.acquire(1)
                            k["rows16"](w, xq, sx, up, sub * BROWS)
                            wf.release(1)
                        k["silu"](gate, up, act, it * 16)
                    k["route_quant"](act, routes, xqa, sxa, groups[0] + g)
                    for d in range_(DOWN_BLOCKS):
                        w = wf.acquire(1)
                        k["down128"](w, xqa, sxa, partial, d * 128)
                        wf.release(1)
                for r in range_(4):
                    s = out.acquire(1)
                    k["emit_partial"](partial, s, r)
                    out.release(1)
                moe = bc.acquire(1)
                k["add_moe"](hidden, moe)
                bc.release(1)
            if attention:
                k["norm"](hidden, gamma_in, x)
                k["quant_h"](x, xq, sx)
                s = out.acquire(1)
                for blk in range_(qkv_blocks):
                    w = wf.acquire(1)
                    k["rows"](w, xq, sx, s, blk * BROWS)
                    wf.release(1)
                k["qknorm"](s, qk_gamma, nq, ks, nk)
                if QKV_ROWS[tile] < SLICE:
                    k["zero_tail"](s, QKV_ROWS[tile], SLICE)
                out.release(1)
                att = bc.acquire(1)
                k["quant_att"](att, xq, sx)
                bc.release(1)
                s = out.acquire(1)
                for blk in range_(o_blocks):
                    for half in range_(2):
                        w = wf.acquire(1)
                        k["orows"](w, xq, sx, orows, s, blk * BROWS, half)
                        wf.release(1)
                out.release(1)
                o_rows = bc.acquire(1)
                k["residual"](hidden, o_rows, x)
                bc.release(1)
            if tail:
                h = tail[0].acquire(1)
                if attention:
                    k["copy_hidden"](hidden, h)
                else:               # last dispatch: the final RMSNorm (gamma in the params block)
                    k["norm"](hidden, gamma_in, h)
                tail[0].release(1)
        return gemv_tile

    def hub_a(cf, jn, jb, bc, kv, lut, q, state, acc, staging, hm_init, hm_begin_a, attn_kv,
              attn_end, hm_merge, hm_sum, hm_moe_out, copy_vector2b, ctl, chunk_count):
        header = cf.acquire(1)
        first = bc.acquire(1)
        hm_init(header, lut, first)
        if dynamic:
            chunk_count(lut, ctl, max_chunks)
        cf.release(1)
        bc.release(1)
        if experts:
            for r in range_(4):
                six = jn.acquire(1)
                from_b = jb.acquire(1)
                hm_sum(six, from_b, staging, r)
                jn.release(1)
                jb.release(1)
            moe = bc.acquire(1)
            hm_moe_out(staging, moe)
            bc.release(1)
        if attention:
            qkv = jn.acquire(1)
            attended = bc.acquire(1)
            new_rows = kv.acquire(1)
            for h in range_(2):
                hm_begin_a(qkv, lut, q, state, acc, new_rows, h)
                for c in range_(ctl[0] if dynamic else chunks):
                    pair = cf.acquire(1)
                    attn_kv(pair, lut, q, state, acc, c)
                    cf.release(1)
                attn_end(lut, state, acc, attended, h)
            from_b = jb.acquire(1)
            hm_merge(from_b, attended)
            jb.release(1)
            kv.release(1)
            jn.release(1)
            bc.release(1)
            rows = jn.acquire(1)                # o rows
            rows7 = jb.acquire(1)
            forwarded = bc.acquire(1)
            copy_vector2b(rows, rows7, forwarded)
            jn.release(1)
            jb.release(1)
            bc.release(1)

    def hub_b(cf, jn, j7, ta, kv, lut, q, state, acc, hm_init_lut, hm_begin_b, attn_kv, attn_end_b,
              fwd_seventh, ctl, chunk_count):
        header = cf.acquire(1)
        hm_init_lut(header, lut)
        if dynamic:
            chunk_count(lut, ctl, max_chunks)
        cf.release(1)
        if experts:
            for r in range_(4):         # tile 6's partial quarters to hub A
                jn.acquire(1)           # (the joined vector is multicast to both hubs)
                jn.release(1)
                rows7 = j7.acquire(1)
                out = ta.acquire(1)
                fwd_seventh(rows7, out)
                j7.release(1)
                ta.release(1)
        if attention:
            qkv = jn.acquire(1)
            kvs = j7.acquire(1)
            new_rows = kv.acquire(1)
            out = ta.acquire(1)
            for h in range_(2):
                hm_begin_b(qkv, kvs, lut, q, state, acc, new_rows, h)
                for c in range_(ctl[0] if dynamic else chunks):
                    pair = cf.acquire(1)
                    attn_kv(pair, lut, q, state, acc, c)
                    cf.release(1)
                attn_end_b(lut, state, acc, out, h)
            ta.release(1)
            kv.release(1)
            jn.release(1)
            j7.release(1)
            jn.acquire(1)               # o rows: forward tile 6's
            jn.release(1)
            rows7 = j7.acquire(1)
            out = ta.acquire(1)
            fwd_seventh(rows7, out)
            j7.release(1)
            ta.release(1)

    workers = []
    for i in range(GEMV_TILES):
        m = Tile(BUFFER_PLACEMENT[i].col, BUFFER_PLACEMENT[i].row)
        args = [
            weight_fifos[i].cons(), broadcast.cons(), slices[i].prod(),
            Buffer(hidden_ty, name=f"mh{i}", tile=m), Buffer(hidden_ty, name=f"mx{i}", tile=m),
            Buffer(hidden_ty, name=f"mgi{i}", tile=m), Buffer(hidden_ty, name=f"mgp{i}", tile=m),
            Buffer(routes_ty, name=f"mr{i}", tile=m), Buffer(qkg_ty, name=f"mqk{i}", tile=m),
            Buffer(g16_ty, name=f"mg{i}", tile=m),
            Buffer(g16_ty, name=f"mu{i}", tile=m), Buffer(act_ty, name=f"ma{i}", tile=m),
            Buffer(xq_ty, name=f"mxq{i}", tile=m), Buffer(sx_ty, name=f"msx{i}", tile=m),
            Buffer(xqa_ty, name=f"mxqa{i}", tile=m), Buffer(sxa_ty, name=f"msxa{i}", tile=m),
            Buffer(partial_ty, name=f"mp{i}", tile=m), Buffer(orows_ty, name=f"mo{i}", tile=m),
        ] + [k[n] for n in KNAMES]
        if i == 0:
            args.append(hidden_fifo.prod())
        workers.append(Worker(gemv_program(i), args, tile=GEMV_PLACEMENT[i], stack_size=2048,
                              dynamic_objfifo_lowering=True))
    workers.append(Worker(
        hub_a,
        [cache_a.cons(), joined.cons(depth=1), to_a.cons(), broadcast.prod(), kv_new.prod(),
         Buffer(lut_ty, name="mlut"), Buffer(q_ty, name="mq"), Buffer(state_ty, name="mstate"),
         Buffer(acc_ty, name="macc"), Buffer(staging_ty, name="mstaging"),
         hm_init, hm_begin_a, attn_kv, attn_end, hm_merge, hm_sum, hm_moe_out, copy_vector2b,
         Buffer(ctl_ty, name="mctl"), chunk_count],
        tile=HUB_A, stack_size=2048, dynamic_objfifo_lowering=True))
    workers.append(Worker(
        hub_b,
        [cache_b.cons(), joined.cons(depth=1), seventh.cons(), to_a.prod(), kv_new_b.prod(),
         Buffer(lut_ty, name="mlut_b"), Buffer(q_ty, name="mq_b"), Buffer(state_ty, name="mstate_b"),
         Buffer(acc_ty, name="macc_b"), hm_init_lut, hm_begin_b, attn_kv, attn_end_b, fwd_seventh,
         Buffer(ctl_ty, name="mctl_b"), chunk_count],
        tile=HUB_B, stack_size=2048, dynamic_objfifo_lowering=True))

    slot = {name: i for i, name in enumerate(patch_slots(experts, attention))}
    total_cache = cache_elements(layers, max_chunks)
    layer_elems = layer_elements(max_chunks)
    weight_prods = [weight_fifos[i].prod(tile=Tile(GEMV_PLACEMENT[i].col, 0)) for i in range(GEMV_TILES)]
    cache_prod = cache.prod(tile=Tile(3, 0))
    kv_cons = kv_new.cons(tile=Tile(3, 0))
    kv_b_cons = kv_new_b.cons(tile=Tile(2, 0))
    hidden_cons = hidden_fifo.cons(tile=Tile(0, 0))

    def blocks_tap(total, offset, n):
        return TensorAccessPattern((total,), offset, [1, 1, n, BLOCK_BYTES], [0, 0, BLOCK_BYTES, 1])

    def sequence(attn_w, exp_w, cache_in, kv_out, kv_b_out, hidden, w_prods, c_prod, k_cons,
                 kb_cons, h_cons):
        tg = TaskGroup()
        for t in range(GEMV_TILES):
            w_prods[t].fill(attn_w, tap=blocks_tap(attn_bytes, offsets[slot[f"params{t}"]], 1), group=tg)
            if experts:
                for r, (_, _, n) in enumerate(tile_runs(t)):
                    w_prods[t].fill(exp_w, tap=blocks_tap(expert_bytes, offsets[slot[f"run{t}.{r}"]],
                                                          n * GROUP_BLOCKS), group=tg)
            if attention:
                w_prods[t].fill(attn_w, tap=blocks_tap(attn_bytes, offsets[slot[f"attn{t}"]],
                                                       attn_blocks(t)), group=tg)
        c_prod.fill(cache_in, tap=TensorAccessPattern(
            (total_cache,), 0, [1, 1, 4, CHUNK_ELEMS], [0, 0, CHUNK_ELEMS, 1]), group=tg)
        if attention:
            # the layer's two passes (KV heads 0/2, then 1/3), each its first
            # `chunks` chunks of both hubs' [K | V]
            c_prod.fill(cache_in, tap=TensorAccessPattern(
                (total_cache,), offsets[slot["cache"]],
                [2, chunks, 16, CHUNK_ELEMS // 4],
                [max_chunks * 2 * PAIR, 2 * PAIR, CHUNK_ELEMS // 4, 1]), group=tg)
            k_cons.drain(kv_out, tap=TensorAccessPattern((KV_NEW,), 0, [1, 1, 1, KV_NEW], [0, 0, 0, 1]),
                         wait=True, group=tg)
            kb_cons.drain(kv_b_out, tap=TensorAccessPattern((KV_NEW,), 0, [1, 1, 1, KV_NEW], [0, 0, 0, 1]),
                          wait=True, group=tg)
        h_cons.drain(hidden, wait=True, group=tg)
        tg.finish()

    rt = Runtime(sequence, [
        np.ndarray[(attn_bytes,), i8], np.ndarray[(expert_bytes,), i8],
        np.ndarray[(total_cache,), bf16], np.ndarray[(KV_NEW,), bf16], np.ndarray[(KV_NEW,), bf16],
        hidden_ty, weight_prods, cache_prod, kv_cons, kv_b_cons, hidden_cons,
    ])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()
