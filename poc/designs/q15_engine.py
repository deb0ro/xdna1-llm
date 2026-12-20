"""Qwen2.5-1.5B decoder engine: all 28 layers in one NPU dispatch.

Same dataflow as the Qwen2.5-0.5B long-context engine (designs/
qwen_engine_long.py): six GEMV tiles, each with its own weight stream and a
fixed slice of every projection's output rows, a MemTile join, and a hub tile
for attention over a K/V cache streamed in chunks. Adapted to 1.5B shapes
(layout in designs/q15_layout.py):

  per layer   round 1  input RMSNorm, qkv rows + bias -> hub: RoPE, attention
              round 2  o_proj rows                    -> hub forwards; residual
              round 3  MLP half 0: gate/up, SiLU      -> hub forwards activation
                       down-projection partial sums over half 0 (FP32)
              round 4  MLP half 1: gate/up, SiLU      -> hub forwards activation
                       down partial sums over half 1, rounded -> round 5
              round 5  down rows                      -> hub forwards; residual

The MLP is split in two halves so a round's result slice (768 slots) and the
joined/broadcast vector (6 x 768) fit next to the 6 KB weight blocks in a
tile's 64 KB. Attention: head_dim 128, six query heads per KV head, 32
positions per 8 KB cache chunk (kernels/q15_hub.cc). After the last layer
tile 0 applies the final RMSNorm and streams the hidden state to DDR; the LM
head runs on the iGPU.

Cache buffer (BF16): [header chunk] then per (layer, kv head) K chunks
0..max_chunks-1 (Kt[128][32]) and V chunks 0..max_chunks-1 (V[32][128]); a
design compiled for ``chunks`` streams only the first ``chunks`` of each.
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

from designs.kernel_hash import kernel_hash  # noqa: E402
from designs.q15_layout import (
    BLOCK, DOWN_CHUNKS, DOWN_GROUPS, GEMV_TILES, HIDDEN, KV_HEADS, KV_NEW, MLP_GROUPS,
    OUT_ROWS, QKV_ROWS, ROWS, SLICE, VECTOR, tile_blocks, tile_offsets,
)

KERNELS = Path(__file__).resolve().parents[1] / "kernels"
GEMV_PLACEMENT = [Tile(0, 2), Tile(0, 3), Tile(1, 2), Tile(1, 3), Tile(2, 2), Tile(2, 3)]
HUB_PLACEMENT = Tile(3, 2)
CHUNK = 32                      # positions per cache chunk
CHUNK_ELEMS = CHUNK * 128       # 8 KB
HEADER_REGION = CHUNK_ELEMS
HPK = 6                         # query heads per KV head


def pair_elements(max_chunks):
    return 2 * max_chunks * CHUNK_ELEMS


def cache_elements(layers, max_chunks):
    return HEADER_REGION + layers * KV_HEADS * pair_elements(max_chunks)


# JIT cache key for the kernel sources (see designs/kernel_hash.py); the host
# passes it as ``kernels``.
KERNEL_HASH = kernel_hash("q15_gemv.cc", "q15_hub.cc")


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def q15_engine(
    Weights: In,
    Cache: In,
    KvNew: Out,
    Hidden: Out,
    *,
    layers: CompileTime[int] = 28,
    chunks: CompileTime[int] = 1,
    max_chunks: CompileTime[int] = 16,
    kernels: CompileTime[str] = "",
):
    bf16 = np.dtype[bfloat16]
    f32 = np.dtype[np.float32]
    block_ty = np.ndarray[(BLOCK,), bf16]
    slice_ty = np.ndarray[(SLICE,), bf16]
    vector_ty = np.ndarray[(VECTOR,), bf16]
    hidden_ty = np.ndarray[(HIDDEN,), bf16]
    bias_ty = np.ndarray[(max(QKV_ROWS),), f32]
    group_ty = np.ndarray[(16,), bf16]
    partial_ty = np.ndarray[(4 * 32,), f32]
    rows_ty = np.ndarray[(OUT_ROWS,), f32]
    chunk_ty = np.ndarray[(CHUNK_ELEMS,), bf16]
    sc = max_chunks * CHUNK + 16
    q_ty = np.ndarray[(HPK * 128,), bf16]
    scores_ty = np.ndarray[(HPK * sc + 16,), f32]
    acc_ty = np.ndarray[(HPK * 128,), f32]
    kv_ty = np.ndarray[(KV_NEW,), bf16]
    lut_ty = np.ndarray[(512,), bf16]

    include_dirs = [config.cxx_header_path(),
                    str(Path(config.root_path()) / "aie_runtime_lib" / "AIE2"), str(KERNELS)]
    load_hidden = ExternalFunction("g_load_hidden", source_file=str(KERNELS / "q15_gemv.cc"),
                                   arg_types=[vector_ty, hidden_ty], include_dirs=include_dirs)
    obj = load_hidden.object_file_name
    norm_params = Kernel("g_norm_params", obj, [hidden_ty, block_ty, hidden_ty])
    norm_local = Kernel("g_norm_local", obj, [hidden_ty, hidden_ty, hidden_ty])
    save_gamma = Kernel("g_save_gamma", obj, [block_ty, hidden_ty])
    save_bias = Kernel("g_save_bias", obj, [block_ty, bias_ty])
    gemv = Kernel("g_gemv", obj, [block_ty, hidden_ty, slice_ty, np.int32])
    gemv_group = Kernel("g_gemv_group", obj, [block_ty, hidden_ty, group_ty, np.int32])
    add_bias = Kernel("g_add_bias", obj, [slice_ty, bias_ty])
    residual = Kernel("g_residual", obj, [hidden_ty, vector_ty, hidden_ty])
    silu16 = Kernel("g_silu16", obj, [group_ty, group_ty, slice_ty, np.int32])
    zero_tail = Kernel("g_zero_tail", obj, [slice_ty, np.int32])
    down_block = Kernel("g_down_block", obj,
                        [block_ty, vector_ty, partial_ty, np.int32, rows_ty, np.int32, np.int32])
    down_half = Kernel("g_down_half", obj, [partial_ty, rows_ty, np.int32])
    down_emit = Kernel("g_down_emit", obj, [rows_ty, slice_ty])

    hub_init = ExternalFunction("h_init", source_file=str(KERNELS / "q15_hub.cc"),
                                arg_types=[chunk_ty, lut_ty, vector_ty], include_dirs=include_dirs,
                                compile_flags=[f"-DQH_MAX_CONTEXT={max_chunks * CHUNK}"])
    hobj = hub_init.object_file_name
    copy_vector = Kernel("h_copy_vector", hobj, [vector_ty, vector_ty])
    attn_begin = Kernel("h_attn_begin", hobj,
                        [vector_ty, lut_ty, q_ty, scores_ty, acc_ty, kv_ty, np.int32])
    attn_scores = Kernel("h_attn_scores", hobj, [chunk_ty, lut_ty, q_ty, scores_ty, np.int32])
    attn_softmax = Kernel("h_attn_softmax", hobj, [lut_ty, scores_ty])
    attn_values = Kernel("h_attn_values", hobj, [chunk_ty, lut_ty, scores_ty, acc_ty, np.int32])
    attn_end = Kernel("h_attn_end", hobj, [kv_ty, lut_ty, scores_ty, acc_ty, vector_ty, np.int32])

    weight_fifos = [ObjectFifo(block_ty, depth=2, name=f"q15w{i}") for i in range(GEMV_TILES)]
    joined = ObjectFifo(vector_ty, depth=2, name="q15joined")
    slices = joined.prod().join(
        [i * SLICE for i in range(GEMV_TILES)],
        obj_types=[slice_ty] * GEMV_TILES,
        names=[f"q15slice{i}" for i in range(GEMV_TILES)],
        depths=[2] * GEMV_TILES,
        tile=Tile(1, 1),
    )
    broadcast = ObjectFifo(vector_ty, depth=2, name="q15broadcast")
    cache = ObjectFifo(chunk_ty, depth=1, name="q15cache")
    kv_new = ObjectFifo(kv_ty, depth=1, name="q15kv_new")
    hidden_fifo = ObjectFifo(hidden_ty, depth=1, name="q15hidden_out")

    def gemv_program(qkv_blocks, mlp_groups):
        def gemv_tile(wf, bc, out, hidden, x, gamma_post, bias, gate, up, partial, rows,
                      load_hidden, norm_params, norm_local, save_gamma, save_bias, gemv,
                      gemv_group, add_bias, residual, silu16, zero_tail, down_block,
                      down_half, down_emit, *tail):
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
                s = out.acquire(1)
                for blk in range_(qkv_blocks):
                    w = wf.acquire(1)
                    gemv(w, x, s, blk * ROWS)
                    wf.release(1)
                add_bias(s, bias)
                out.release(1)
                # Round 2: o_proj rows from the attended heads.
                attended = bc.acquire(1)
                load_hidden(attended, x)
                bc.release(1)
                s = out.acquire(1)
                for blk in range_(OUT_ROWS // ROWS):
                    w = wf.acquire(1)
                    gemv(w, x, s, blk * ROWS)
                    wf.release(1)
                out.release(1)
                o_rows = bc.acquire(1)
                residual(hidden, o_rows, x)
                bc.release(1)
                norm_local(hidden, gamma_post, x)
                # Rounds 3 and 4: the two MLP halves, each followed by its share
                # of the down projection.
                for half in range_(2):
                    s = out.acquire(1)
                    for group in range_(mlp_groups):
                        for part in range_(8):
                            w = wf.acquire(1)
                            gemv_group(w, x, gate, part * ROWS)
                            wf.release(1)
                        for part in range_(8):
                            w = wf.acquire(1)
                            gemv_group(w, x, up, part * ROWS)
                            wf.release(1)
                        silu16(gate, up, s, group * 16)
                    zero_tail(s, mlp_groups * 16)
                    out.release(1)
                    mlp = bc.acquire(1)
                    for grp in range_(DOWN_GROUPS):
                        for chunk in range_(DOWN_CHUNKS):
                            w = wf.acquire(1)
                            down_block(w, mlp, partial, chunk, rows, grp * 4, half)
                            wf.release(1)
                        down_half(partial, rows, grp * 4)
                    bc.release(1)
                # Round 5: down rows.
                s = out.acquire(1)
                down_emit(rows, s)
                out.release(1)
                down_rows = bc.acquire(1)
                residual(hidden, down_rows, x)
                bc.release(1)
            if tail:
                # Tile 0: final RMSNorm straight into the output FIFO buffer.
                w = wf.acquire(1)
                h = tail[0].acquire(1)
                norm_params(hidden, w, h)
                tail[0].release(1)
                wf.release(1)
        return gemv_tile

    def hub_tile(cf, jn, bc, kv, lut, q, scores, acc, hub_init, attn_begin, attn_scores,
                 attn_softmax, attn_values, attn_end, copy_vector):
        header = cf.acquire(1)
        first = bc.acquire(1)
        hub_init(header, lut, first)
        cf.release(1)
        bc.release(1)
        for _ in range_(layers):
            qkv = jn.acquire(1)
            attended = bc.acquire(1)
            new_rows = kv.acquire(1)
            for head in range_(KV_HEADS):
                attn_begin(qkv, lut, q, scores, acc, new_rows, head)
                for c in range_(chunks):
                    k = cf.acquire(1)
                    attn_scores(k, lut, q, scores, c)
                    cf.release(1)
                attn_softmax(lut, scores)
                for c in range_(chunks):
                    v = cf.acquire(1)
                    attn_values(v, lut, scores, acc, c)
                    cf.release(1)
                attn_end(new_rows, lut, scores, acc, attended, head)
            kv.release(1)
            jn.release(1)
            bc.release(1)
            for _ in range_(4):   # o rows, MLP half 0, MLP half 1, down rows
                rows = jn.acquire(1)
                forwarded = bc.acquire(1)
                copy_vector(rows, forwarded)
                jn.release(1)
                bc.release(1)

    workers = []
    for i in range(GEMV_TILES):
        args = [
            weight_fifos[i].cons(), broadcast.cons(), slices[i].prod(),
            Buffer(hidden_ty, name=f"q15hidden{i}"), Buffer(hidden_ty, name=f"q15x{i}"),
            Buffer(hidden_ty, name=f"q15gamma{i}"), Buffer(bias_ty, name=f"q15bias{i}"),
            Buffer(group_ty, name=f"q15gate{i}"), Buffer(group_ty, name=f"q15up{i}"),
            Buffer(partial_ty, name=f"q15partial{i}"), Buffer(rows_ty, name=f"q15rows{i}"),
            load_hidden, norm_params, norm_local, save_gamma, save_bias, gemv, gemv_group,
            add_bias, residual, silu16, zero_tail, down_block, down_half, down_emit,
        ]
        if i == 0:
            args += [hidden_fifo.prod()]
        workers.append(Worker(gemv_program(QKV_ROWS[i] // ROWS, MLP_GROUPS[i]), args,
                              tile=GEMV_PLACEMENT[i], stack_size=2048,
                              dynamic_objfifo_lowering=True))
    workers.append(Worker(
        hub_tile,
        [cache.cons(), joined.cons(depth=1), broadcast.prod(), kv_new.prod(),
         Buffer(lut_ty, name="q15lut"), Buffer(q_ty, name="q15q"),
         Buffer(scores_ty, name="q15scores"), Buffer(acc_ty, name="q15acc"),
         hub_init, attn_begin, attn_scores, attn_softmax, attn_values, attn_end, copy_vector],
        tile=HUB_PLACEMENT, stack_size=2048, dynamic_objfifo_lowering=True,
    ))

    offsets, total_weights = tile_offsets(layers)
    total_cache = cache_elements(layers, max_chunks)
    pairs = layers * KV_HEADS
    pair_elems = pair_elements(max_chunks)
    weight_prods = [weight_fifos[i].prod(tile=Tile(i // 2, 0)) for i in range(GEMV_TILES)]
    cache_prod = cache.prod(tile=Tile(3, 0))
    kv_cons = kv_new.cons(tile=Tile(3, 0))
    hidden_cons = hidden_fifo.cons(tile=Tile(0, 0))

    def sequence(weights, cache_in, kv_out, hidden, w_prods, c_prod, k_cons, h_cons):
        tg = TaskGroup()
        for i in range(GEMV_TILES):
            w_prods[i].fill(
                weights,
                tap=TensorAccessPattern((total_weights,), offsets[i],
                                        [1, 1, tile_blocks(i, layers), BLOCK], [0, 0, BLOCK, 1]),
                group=tg,
            )
        c_prod.fill(cache_in, tap=TensorAccessPattern(
            (total_cache,), 0, [1, 1, 1, CHUNK_ELEMS], [0, 0, 0, 1]), group=tg)
        c_prod.fill(cache_in, tap=TensorAccessPattern(
            (total_cache,), HEADER_REGION,
            [pairs, 2, chunks * 4, CHUNK_ELEMS // 4],
            [pair_elems, max_chunks * CHUNK_ELEMS, CHUNK_ELEMS // 4, 1]), group=tg)
        k_cons.drain(kv_out, tap=TensorAccessPattern(
            (layers * KV_NEW,), 0, [1, 1, layers, KV_NEW], [0, 0, KV_NEW, 1]),
            wait=True, group=tg)
        h_cons.drain(hidden, wait=True, group=tg)
        tg.finish()

    rt = Runtime(sequence, [
        np.ndarray[(total_weights,), bf16],
        np.ndarray[(total_cache,), bf16],
        np.ndarray[(layers * KV_NEW,), bf16],
        hidden_ty,
        weight_prods, cache_prod, kv_cons, hidden_cons,
    ])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()
