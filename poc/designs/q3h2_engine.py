"""Two-hub seven-tile W4A8 Qwen2.5-3B decoder engine (layout designs/q3w7_layout.py).

designs/q3w7_engine.py with attention split over two hub tiles, one per KV
head, which halves the attention time of long contexts:

    hub A (3,2): KV head 0; builds every broadcast vector
    hub B (3,3): KV head 1; hands hub A its attended heads and tile 6's
                 slices over shared memory (tile 6 moves to (3,4))

All eight shim DMA channels are taken (seven weight streams, the cache), so
the cache keeps one stream: its DDR layout is [layer][chunk][KV head][K | V]
and MemTile (3,1) splits every 32 KB (chunk, both heads) object into the two
hubs' 16 KB [K | V] halves. The header precedes it as one such object with a
copy in each half. Both hubs read the joined qkv vector (MemTile multicast)
and drain their own new K/V rows.
"""

from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker,
)
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction, Kernel
from aie.utils import config

from designs.kernel_hash import W4_SOURCES, kernel_hash
from designs.q3w7_layout import (
    BLOCK_BYTES, BROWS, DOWN_CHUNKS, GEMV_TILES, GROUP, HIDDEN, KERNEL_FLAGS, KV_HEADS, KV_NEW,
    ACT_BYTES, MLP_GROUPS, OUT_ROWS, PARTS, QKV_ROWS, SLICE, SLICES, VECTOR, VECTOR_PAD, down_blocks,
    tile_blocks, tile_offsets,
)

KERNELS = Path(__file__).resolve().parents[1] / "kernels"
KERNEL_HASH = kernel_hash(*W4_SOURCES, extra=" ".join(KERNEL_FLAGS))
GEMV_PLACEMENT = [Tile(0, 2), Tile(1, 2), Tile(2, 2), Tile(0, 4), Tile(1, 4), Tile(2, 4), Tile(3, 4)]
# working buffers of each GEMV tile: the unused tile to its north
BUFFER_PLACEMENT = [Tile(t.col, t.row + 1) for t in GEMV_PLACEMENT]
HUB_PLACEMENT = Tile(3, 2)
HUB_B_PLACEMENT = Tile(3, 3)
CHUNK = 32                      # positions per cache chunk
CHUNK_ELEMS = CHUNK * 128       # 8 KB
PAIR = 2 * CHUNK_ELEMS           # one hub's [K chunk | V chunk] object
HEADER_REGION = 2 * PAIR         # header object: a header copy in each hub's half
HEADER_COPIES = (0, PAIR)
KV_LAYOUT = "layer_chunk_head"   # [layer][chunk][KV head][K | V] (npu_engine)
KV_TILED = True                  # chunks in the hub's matrix-tile order (npu_engine)
KV_OUTPUTS = 2                   # hub A and hub B drain their own new K/V rows
MAX_CONTEXT = 2048
HPK = 8                         # query heads per KV head


def layer_elements(max_chunks):
    """Cache elements of one layer: per chunk both heads' [K | V]."""
    return max_chunks * KV_HEADS * PAIR


def cache_elements(layers, max_chunks):
    return HEADER_REGION + layers * layer_elements(max_chunks)


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def q3h2_engine(
    Weights: In,
    Cache: In,
    KvNew: Out,
    KvNewB: Out,
    Hidden: Out,
    *,
    layers: CompileTime[int] = 36,
    chunks: CompileTime[int] = 1,
    max_chunks: CompileTime[int] = 16,
    mlp_groups: CompileTime[tuple] = MLP_GROUPS,
    kernels: CompileTime[str] = "",
    dynamic: CompileTime[int] = 0,
):
    # mlp_groups is a compile-time argument (not just the imported constant) so
    # that a layout change also changes the JIT cache key.
    bf16 = np.dtype[bfloat16]
    f32 = np.dtype[np.float32]
    i8 = np.dtype[np.int8]
    block_ty = np.ndarray[(BLOCK_BYTES,), i8]
    xq_ty = np.ndarray[(HIDDEN * ACT_BYTES,), i8]
    sx_ty = np.ndarray[(HIDDEN // GROUP * 8,), f32]   # 16 BF16 scale parts per group
    xqv_ty = np.ndarray[(VECTOR_PAD * ACT_BYTES,), i8]
    sxv_ty = np.ndarray[(VECTOR_PAD // GROUP * 8,), f32]
    slice_ty = np.ndarray[(SLICE,), bf16]
    slice_b_ty = np.ndarray[(SLICES[-1],), bf16]            # the seventh tile's slice
    six_ty = np.ndarray[(6 * SLICE,), bf16]
    vector_ty = np.ndarray[(VECTOR,), bf16]
    hidden_ty = np.ndarray[(HIDDEN,), bf16]
    bias_ty = np.ndarray[(max(QKV_ROWS),), f32]
    group_ty = np.ndarray[(16,), bf16]
    rows_ty = np.ndarray[(max(OUT_ROWS),), f32]
    chunk_ty = np.ndarray[(CHUNK_ELEMS,), bf16]
    q_ty = np.ndarray[(2 * 8 * 128,), bf16]            # rows + A tiles, 8 rows
    state_ty = np.ndarray[(32 + 8 * CHUNK + 8 * CHUNK,), f32]  # m | l | S tiles | P tiles
    acc_ty = np.ndarray[(8 * 128,), f32]                # C tiles [32][8 h][4 d]
    kv_ty = np.ndarray[(KV_NEW,), bf16]
    lut_ty = np.ndarray[(512,), bf16]
    pair_ty = np.ndarray[(PAIR,), bf16]
    both_ty = np.ndarray[(2 * PAIR,), bf16]
    toa_ty = np.ndarray[(2 * HPK * 128,), bf16]         # hub B -> hub A

    include_dirs = [config.cxx_header_path(),
                    str(Path(config.root_path()) / "aie_runtime_lib" / "AIE2"), str(KERNELS)]
    load_hidden = ExternalFunction("g_load_hidden", source_file=str(KERNELS / "q15w4_gemv.cc"),
                                   arg_types=[vector_ty, hidden_ty], include_dirs=include_dirs,
                                   compile_flags=KERNEL_FLAGS)
    obj = load_hidden.object_file_name
    norm_params = Kernel("g_norm_params", obj, [hidden_ty, block_ty, hidden_ty])
    norm_local = Kernel("g_norm_local", obj, [hidden_ty, hidden_ty, hidden_ty])
    save_gamma = Kernel("g_save_gamma", obj, [block_ty, hidden_ty])
    save_bias = Kernel("g_save_bias", obj, [block_ty, bias_ty])
    quant_h = Kernel("w4_quant_h", obj, [hidden_ty, xq_ty, sx_ty])
    quant_v = Kernel("w4_quant_v", obj, [vector_ty, xqv_ty, sxv_ty])
    rows_out = Kernel("w4_rows", obj, [block_ty, xq_ty, sx_ty, slice_ty, np.int32])
    rows_group = Kernel("w4_rows_group", obj, [block_ty, xq_ty, sx_ty, group_ty, np.int32])
    down = Kernel("w4_down", obj, [block_ty, xqv_ty, sxv_ty, rows_ty, np.int32, np.int32, np.int32])
    add_bias = Kernel("g_add_bias", obj, [slice_ty, bias_ty])
    residual = Kernel("g_residual", obj, [hidden_ty, vector_ty, hidden_ty])
    silu16 = Kernel("g_silu16", obj, [group_ty, group_ty, slice_ty, np.int32])
    zero_tail = Kernel("g_zero_tail", obj, [slice_ty, np.int32, np.int32])
    down_emit = Kernel("g_down_emit", obj, [rows_ty, slice_ty])
    slice_kernels = (rows_out, add_bias, silu16, zero_tail, down_emit)
    slice_kernels_b = (
        Kernel("w4_rows_b", obj, [block_ty, xq_ty, sx_ty, slice_b_ty, np.int32]),
        Kernel("g_add_bias_b", obj, [slice_b_ty, bias_ty]),
        Kernel("g_silu16_b", obj, [group_ty, group_ty, slice_b_ty, np.int32]),
        Kernel("g_zero_tail_b", obj, [slice_b_ty, np.int32, np.int32]),
        Kernel("g_down_emit_b", obj, [rows_ty, slice_b_ty]),
    )

    hub_init = ExternalFunction("h_init", source_file=str(KERNELS / "q15_hub_online.cc"),
                                arg_types=[pair_ty, lut_ty, vector_ty], include_dirs=include_dirs,
                                compile_flags=KERNEL_FLAGS)
    hobj = hub_init.object_file_name
    # dynamic: one design for every context length -- the hub loops over
    # ctl[0] cache chunks (h_chunk_count), and the host patches the cache DMA
    # of this `chunks` = max_chunks template to the same count (npu_engine).
    ctl_ty = np.ndarray[(16,), np.dtype[np.int32]]
    chunk_count = Kernel("h_chunk_count", hobj, [lut_ty, ctl_ty, np.int32])
    copy_vector = Kernel("h_copy_vector", hobj, [vector_ty, vector_ty])
    attn_begin = Kernel("h_attn_begin", hobj,
                        [six_ty, lut_ty, q_ty, state_ty, acc_ty, kv_ty, np.int32])
    copy_vector2 = Kernel("h_copy_vector2", hobj, [six_ty, slice_b_ty, vector_ty])
    attn_keys = Kernel("h_attn_keys", hobj, [chunk_ty, lut_ty, q_ty, state_ty, np.int32])
    attn_values = Kernel("h_attn_values", hobj, [chunk_ty, lut_ty, state_ty, acc_ty, np.int32])
    attn_end = Kernel("h_attn_end", hobj, [lut_ty, state_ty, acc_ty, vector_ty, np.int32])
    attn_end_b = Kernel("h_attn_end_b", hobj, [lut_ty, state_ty, acc_ty, toa_ty, np.int32])
    attn_kv = Kernel("h_attn_kv", hobj, [pair_ty, lut_ty, q_ty, state_ty, acc_ty, np.int32])
    init_lut = Kernel("h_init_lut", hobj, [pair_ty, lut_ty])
    merge_half = Kernel("h_merge_half", hobj, [toa_ty, vector_ty])
    copy_vector2b = Kernel("h_copy_vector2b", hobj, [six_ty, toa_ty, vector_ty])
    fwd_seventh = Kernel("h_fwd_seventh", hobj, [slice_b_ty, toa_ty])

    weight_fifos = [ObjectFifo(block_ty, depth=2, name=f"q8w{i}") for i in range(GEMV_TILES)]
    joined = ObjectFifo(six_ty, depth=2, name="q8joined")
    seventh = ObjectFifo(slice_b_ty, depth=2, name="q8slice6")   # tile 6 -> hub B, shared memory
    to_a = ObjectFifo(toa_ty, depth=2, name="q8toa")               # hub B -> hub A, shared memory
    slices = joined.prod().join(
        [i * SLICE for i in range(6)], obj_types=[slice_ty] * 6,
        names=[f"q8slice{i}" for i in range(6)], depths=[2] * 6, tile=Tile(1, 1),
    ) + [seventh]
    broadcast = ObjectFifo(vector_ty, depth=2, name="q8broadcast")
    cache = ObjectFifo(both_ty, depth=2, name="q8cache")
    cache_a, cache_b = cache.cons().split(
        [0, PAIR], obj_types=[pair_ty, pair_ty], names=["q8cache_a", "q8cache_b"],
        depths=[1, 1], tile=Tile(3, 1))
    kv_new = ObjectFifo(kv_ty, depth=1, name="q8kv_new")
    kv_new_b = ObjectFifo(kv_ty, depth=1, name="q8kv_new_b")
    hidden_fifo = ObjectFifo(hidden_ty, depth=1, name="q8hidden_out")

    def gemv_program(qkv_blocks, out_blocks, mlp_groups, d_blocks, slice_len):
        def gemv_tile(wf, bc, out, hidden, x, gamma_post, bias, gate, up, rows, xq, sx, xqv, sxv,
                      load_hidden, norm_params, norm_local, save_gamma, save_bias, quant_h,
                      quant_v, rows_out, rows_group, down, add_bias, residual, silu16,
                      zero_tail, down_emit, *tail):
            b = bc.acquire(1)
            load_hidden(b, hidden)
            bc.release(1)
            for _ in range_(layers):
                # Round 1: input RMSNorm, qkv rows + bias.
                w = wf.acquire(1)
                norm_params(hidden, w, x)
                save_gamma(w, gamma_post)
                wf.release(1)
                w = wf.acquire(1)
                save_bias(w, bias)
                wf.release(1)
                quant_h(x, xq, sx)
                s = out.acquire(1)
                if qkv_blocks:
                    for blk in range_(qkv_blocks):
                        w = wf.acquire(1)
                        rows_out(w, xq, sx, s, blk * BROWS)
                        wf.release(1)
                    add_bias(s, bias)
                else:  # no qkv rows on this tile
                    zero_tail(s, 0, slice_len)
                out.release(1)
                # Round 2: o_proj rows from the attended heads.
                attended = bc.acquire(1)
                load_hidden(attended, x)
                bc.release(1)
                quant_h(x, xq, sx)
                s = out.acquire(1)
                for blk in range_(out_blocks):
                    w = wf.acquire(1)
                    rows_out(w, xq, sx, s, blk * BROWS)
                    wf.release(1)
                out.release(1)
                o_rows = bc.acquire(1)
                residual(hidden, o_rows, x)
                bc.release(1)
                norm_local(hidden, gamma_post, x)
                quant_h(x, xq, sx)
                # Rounds 3-6: the MLP parts, each followed by its share of the
                # down projection on the quantized activation.
                for part in range_(PARTS):
                    s = out.acquire(1)
                    for group in range_(mlp_groups * 8):
                        for sub in range_(2):
                            w = wf.acquire(1)
                            rows_group(w, xq, sx, gate, sub * BROWS)
                            wf.release(1)
                        for sub in range_(2):
                            w = wf.acquire(1)
                            rows_group(w, xq, sx, up, sub * BROWS)
                            wf.release(1)
                        silu16(gate, up, s, group * 16)
                    zero_tail(s, mlp_groups * 128, slice_len)
                    out.release(1)
                    mlp = bc.acquire(1)
                    quant_v(mlp, xqv, sxv)
                    bc.release(1)
                    for blk in range_(d_blocks):
                        for chunk in range_(DOWN_CHUNKS):
                            w = wf.acquire(1)
                            down(w, xqv, sxv, rows, blk * 16, chunk, part + chunk)
                            wf.release(1)
                # Round 7: down rows.
                s = out.acquire(1)
                down_emit(rows, s)
                out.release(1)
                down_rows = bc.acquire(1)
                residual(hidden, down_rows, x)
                bc.release(1)
            if tail:
                w = wf.acquire(1)
                h = tail[0].acquire(1)
                norm_params(hidden, w, h)
                tail[0].release(1)
                wf.release(1)
        return gemv_tile

    def hub_a(cf, jn, jb, bc, kv, lut, q, state, acc, hub_init, attn_begin, attn_kv,
              attn_end, merge_half, copy_vector2b, ctl, chunk_count):
        header = cf.acquire(1)
        first = bc.acquire(1)
        hub_init(header, lut, first)
        if dynamic:
            chunk_count(lut, ctl, max_chunks)
        cf.release(1)
        bc.release(1)
        for _ in range_(layers):
            qkv = jn.acquire(1)
            attended = bc.acquire(1)
            new_rows = kv.acquire(1)
            attn_begin(qkv, lut, q, state, acc, new_rows, 0)
            for c in range_(ctl[0] if dynamic else chunks):
                pair = cf.acquire(1)
                attn_kv(pair, lut, q, state, acc, c)
                cf.release(1)
            attn_end(lut, state, acc, attended, 0)
            from_b = jb.acquire(1)
            merge_half(from_b, attended)
            jb.release(1)
            kv.release(1)
            jn.release(1)
            bc.release(1)
            for _ in range_(2 + PARTS):   # o rows, MLP parts, down rows
                rows = jn.acquire(1)
                rows7 = jb.acquire(1)
                forwarded = bc.acquire(1)
                copy_vector2b(rows, rows7, forwarded)
                jn.release(1)
                jb.release(1)
                bc.release(1)

    def hub_b(cf, jn, j7, ta, kv, lut, q, state, acc, init_lut, attn_begin, attn_kv,
              attn_end_b, fwd_seventh, ctl, chunk_count):
        header = cf.acquire(1)
        init_lut(header, lut)
        if dynamic:
            chunk_count(lut, ctl, max_chunks)
        cf.release(1)
        for _ in range_(layers):
            qkv = jn.acquire(1)
            j7.acquire(1)                 # tile 6 has no qkv rows
            new_rows = kv.acquire(1)
            attn_begin(qkv, lut, q, state, acc, new_rows, 1)
            for c in range_(ctl[0] if dynamic else chunks):
                pair = cf.acquire(1)
                attn_kv(pair, lut, q, state, acc, c)
                cf.release(1)
            out = ta.acquire(1)
            attn_end_b(lut, state, acc, out, 1)
            ta.release(1)
            kv.release(1)
            jn.release(1)
            j7.release(1)
            for _ in range_(2 + PARTS):   # forward tile 6's slices to hub A
                jn.acquire(1)             # (the joined vector is multicast to both hubs)
                jn.release(1)
                rows7 = j7.acquire(1)
                out = ta.acquire(1)
                fwd_seventh(rows7, out)
                j7.release(1)
                ta.release(1)

    workers = []
    for i in range(GEMV_TILES):
        m = Tile(BUFFER_PLACEMENT[i].col, BUFFER_PLACEMENT[i].row)  # fresh per design build
        s_rows, s_bias, s_silu, s_zero, s_emit = slice_kernels_b if i == 6 else slice_kernels
        args = [
            weight_fifos[i].cons(), broadcast.cons(), slices[i].prod(),
            Buffer(hidden_ty, name=f"q8hidden{i}", tile=m), Buffer(hidden_ty, name=f"q8x{i}", tile=m),
            Buffer(hidden_ty, name=f"q8gamma{i}", tile=m), Buffer(bias_ty, name=f"q8bias{i}", tile=m),
            Buffer(group_ty, name=f"q8gate{i}", tile=m), Buffer(group_ty, name=f"q8up{i}", tile=m),
            Buffer(rows_ty, name=f"q8rows{i}", tile=m), Buffer(xq_ty, name=f"q8xq{i}", tile=m),
            Buffer(sx_ty, name=f"q8sx{i}", tile=m), Buffer(xqv_ty, name=f"q8xqv{i}", tile=m),
            Buffer(sxv_ty, name=f"q8sxv{i}", tile=m),
            load_hidden, norm_params, norm_local, save_gamma, save_bias, quant_h, quant_v,
            s_rows, rows_group, down, s_bias, residual, s_silu, s_zero, s_emit,
        ]
        if i == 0:
            args += [hidden_fifo.prod()]
        workers.append(Worker(gemv_program(QKV_ROWS[i] // BROWS, OUT_ROWS[i] // BROWS,
                                           mlp_groups[i], down_blocks(i), SLICES[i]), args,
                              tile=GEMV_PLACEMENT[i], stack_size=2048,
                              dynamic_objfifo_lowering=True))
    workers.append(Worker(
        hub_a,
        [cache_a.cons(), joined.cons(depth=1), to_a.cons(), broadcast.prod(), kv_new.prod(),
         Buffer(lut_ty, name="q8lut"), Buffer(q_ty, name="q8q"),
         Buffer(state_ty, name="q8state"), Buffer(acc_ty, name="q8acc"),
         hub_init, attn_begin, attn_kv, attn_end, merge_half, copy_vector2b,
         Buffer(ctl_ty, name="q8ctl"), chunk_count],
        tile=HUB_PLACEMENT, stack_size=2048, dynamic_objfifo_lowering=True,
    ))
    workers.append(Worker(
        hub_b,
        [cache_b.cons(), joined.cons(depth=1), seventh.cons(), to_a.prod(), kv_new_b.prod(),
         Buffer(lut_ty, name="q8lut_b"), Buffer(q_ty, name="q8q_b"),
         Buffer(state_ty, name="q8state_b"), Buffer(acc_ty, name="q8acc_b"),
         init_lut, attn_begin, attn_kv, attn_end_b, fwd_seventh,
         Buffer(ctl_ty, name="q8ctl_b"), chunk_count],
        tile=HUB_B_PLACEMENT, stack_size=2048, dynamic_objfifo_lowering=True,
    ))

    offsets, total_weights = tile_offsets(layers)
    total_cache = cache_elements(layers, max_chunks)
    layer_elems = layer_elements(max_chunks)
    # one stream per GEMV tile from the shim of its column (column 3: the
    # seventh weight stream next to the cache stream)
    weight_prods = [weight_fifos[i].prod(tile=Tile(GEMV_PLACEMENT[i].col, 0))
                    for i in range(GEMV_TILES)]
    cache_prod = cache.prod(tile=Tile(3, 0))
    kv_cons = kv_new.cons(tile=Tile(3, 0))
    kv_b_cons = kv_new_b.cons(tile=Tile(2, 0))
    hidden_cons = hidden_fifo.cons(tile=Tile(0, 0))

    def sequence(weights, cache_in, kv_out, kv_b_out, hidden, w_prods, c_prod, k_cons, kb_cons,
                 h_cons):
        tg = TaskGroup()
        for i in range(GEMV_TILES):
            w_prods[i].fill(
                weights,
                tap=TensorAccessPattern((total_weights,), offsets[i],
                                        [1, 1, tile_blocks(i, layers), BLOCK_BYTES],
                                        [0, 0, BLOCK_BYTES, 1]),
                group=tg,
            )
        c_prod.fill(cache_in, tap=TensorAccessPattern(
            (total_cache,), 0, [1, 1, 4, CHUNK_ELEMS], [0, 0, CHUNK_ELEMS, 1]), group=tg)
        c_prod.fill(cache_in, tap=TensorAccessPattern(
            (total_cache,), HEADER_REGION,
            # per layer (repeat dimension, 36 <= 64): its first `chunks` chunks,
            # each both heads' [K | V] (16 x 2048 elements)
            [layers, chunks, 16, CHUNK_ELEMS // 4],
            [layer_elems, 2 * PAIR, CHUNK_ELEMS // 4, 1]), group=tg)
        k_cons.drain(kv_out, tap=TensorAccessPattern(
            (layers * KV_NEW,), 0, [1, 1, layers, KV_NEW], [0, 0, KV_NEW, 1]),
            wait=True, group=tg)
        kb_cons.drain(kv_b_out, tap=TensorAccessPattern(
            (layers * KV_NEW,), 0, [1, 1, layers, KV_NEW], [0, 0, KV_NEW, 1]),
            wait=True, group=tg)
        h_cons.drain(hidden, wait=True, group=tg)
        tg.finish()

    rt = Runtime(sequence, [
        np.ndarray[(total_weights,), i8],
        np.ndarray[(total_cache,), bf16],
        np.ndarray[(layers * KV_NEW,), bf16],
        np.ndarray[(layers * KV_NEW,), bf16],
        hidden_ty,
        weight_prods, cache_prod, kv_cons, kv_b_cons, hidden_cons,
    ])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()
