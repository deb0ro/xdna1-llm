"""Long-context Qwen2.5 0.5B decoder engine (up to 512 positions).

Same GEMV dataflow as designs/qwen_engine.py (six weight streams, MemTile
join, hub broadcast, LM head on the NPU). Only the hub's attention changes:
the K/V cache streams in 64-position chunks through an 8 KB ObjectFifo, and
the hub runs two passes per KV head with the FP32-emulated arithmetic of the
original engine (kernels/qwen_long_hub.cc).

Cache buffer layout (BF16), shared with the host (npu_engine.QwenLongEngine):

    [header: one chunk -- LUT (cos/sin as 3 BF16 parts, position u16) | hidden]
    for layer, for kv head:
        K chunks 0..max_chunks-1, each Kt[64 dims][64 positions]
        V chunks 0..max_chunks-1, each V[64 positions][64 dims]

A design compiled for ``chunks`` streams only the first ``chunks`` K and V
chunks of every head. Only the LM-head variant exists: prompt positions are
normally prefilled on the iGPU, and one design per chunk count keeps the
number of NPU hardware contexts low.

``npu_head=False`` stops after the last layer instead: tile 0 applies the
final RMSNorm and streams the normalized hidden state (896 BF16) to DDR, and
the host runs the LM head elsewhere (the iGPU). The other tiles then read no
LM-head blocks at all, so a token streams ~272 MB less over the shim.

Hub data memory (64 KB) is the limit: joined (10.5 KB) + broadcast (21 KB) +
cache chunk + scores (7 heads x (context + 16) FP32). At 512 positions the
cache FIFO is single-buffered.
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
from designs.qwen_engine_layout import (
    BLOCK,
    DOWN_CHUNKS,
    GEMV_TILES,
    HIDDEN,
    KV_HEADS,
    KV_NEW,
    LM_GROUP,
    LM_GROUPS,
    LM_START,
    MLP_ROWS,
    OUT_ROWS,
    QKV_ROWS,
    ROWS,
    SLICE,
    VECTOR,
    VOCAB,
    tile_blocks,
    tile_offsets,
)


KERNELS = Path(__file__).resolve().parents[1] / "kernels"
SRC = KERNELS / "qwen_engine_bf16.cc"
HUB_SRC = KERNELS / "qwen_long_hub.cc"
CHUNK = 64
CHUNK_ELEMS = CHUNK * 64
HEADER_REGION = CHUNK_ELEMS


def pair_elements(max_chunks):
    return 2 * max_chunks * CHUNK_ELEMS


def cache_elements(layers, max_chunks):
    return HEADER_REGION + layers * KV_HEADS * pair_elements(max_chunks)
GEMV_PLACEMENT = [Tile(0, 2), Tile(0, 3), Tile(1, 2), Tile(1, 3), Tile(2, 2), Tile(2, 3)]
HUB_PLACEMENT = Tile(3, 2)


# JIT cache key for the kernel sources (see designs/kernel_hash.py); the host
# passes it as ``kernels``.
KERNEL_HASH = kernel_hash("qwen_engine_bf16.cc", "qwen_long_hub.cc")


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def qwen_engine_long(
    Weights: In,
    Cache: In,
    KvNew: Out,
    Logits: Out,
    *,
    layers: CompileTime[int] = 24,
    chunks: CompileTime[int] = 1,
    max_chunks: CompileTime[int] = 8,
    npu_head: CompileTime[bool] = True,
    kernels: CompileTime[str] = "",
):
    lm_head = npu_head
    bf16 = np.dtype[bfloat16]
    f32 = np.dtype[np.float32]
    block_ty = np.ndarray[(BLOCK,), bf16]
    slice_ty = np.ndarray[(SLICE,), bf16]
    vector_ty = np.ndarray[(VECTOR,), bf16]
    hidden_ty = np.ndarray[(HIDDEN,), bf16]
    bias_ty = np.ndarray[(QKV_ROWS,), f32]
    group_ty = np.ndarray[(16,), bf16]
    partial_ty = np.ndarray[(ROWS * 32,), f32]
    chunk_ty = np.ndarray[(CHUNK_ELEMS,), bf16]
    sc = max_chunks * CHUNK + 16
    q_ty = np.ndarray[(7 * 64,), bf16]
    scores_ty = np.ndarray[(7 * sc + 16,), f32]
    acc_ty = np.ndarray[(7 * 64,), f32]
    kv_ty = np.ndarray[(KV_NEW,), bf16]
    lut_ty = np.ndarray[(256,), bf16]
    logits_ty = np.ndarray[(LM_GROUP,), f32]

    include_dirs = [
        config.cxx_header_path(),
        str(Path(config.root_path()) / "aie_runtime_lib" / "AIE2"),
        str(KERNELS),
    ]
    # Two object files: each AIE2 core has 16 KB of program memory, and the
    # GEMV tiles must not carry the hub's attention code (or vice versa).
    load_hidden = ExternalFunction(
        "q_load_hidden", source_file=str(SRC),
        arg_types=[vector_ty, hidden_ty], include_dirs=include_dirs,
    )
    obj = load_hidden.object_file_name
    hub_init = ExternalFunction(
        "ql_hub_init", source_file=str(HUB_SRC),
        arg_types=[chunk_ty, lut_ty, vector_ty], include_dirs=include_dirs,
        compile_flags=[f"-DQL_MAX_CONTEXT={max_chunks * CHUNK}"],
    )
    hub_obj = hub_init.object_file_name
    norm_params = Kernel("q_norm_params", obj, [hidden_ty, block_ty, hidden_ty])
    norm_local = Kernel("q_norm_local", obj, [hidden_ty, hidden_ty, hidden_ty])
    save_params = Kernel("q_save_params", obj, [block_ty, hidden_ty, bias_ty])
    gemv_slice = Kernel("q_gemv_slice", obj, [block_ty, hidden_ty, slice_ty, np.int32])
    gemv_group = Kernel("q_gemv_gate", obj, [block_ty, hidden_ty, group_ty, np.int32])
    add_bias = Kernel("q_add_bias", obj, [slice_ty, bias_ty])
    residual = Kernel("q_residual", obj, [hidden_ty, vector_ty, hidden_ty])
    silu16 = Kernel("q_silu16", obj, [group_ty, group_ty, slice_ty, np.int32])
    down_chunk = Kernel("q_down_chunk", obj, [block_ty, vector_ty, partial_ty, np.int32])
    down_finish = Kernel("q_down_finish", obj, [partial_ty, slice_ty, np.int32])
    zero_tail = Kernel("q_zero_tail", obj, [slice_ty, np.int32])
    gemv_logits = Kernel("q_gemv_logits", obj, [block_ty, hidden_ty, logits_ty, np.int32])
    copy_vector = Kernel("ql_copy_vector", hub_obj, [vector_ty, vector_ty])
    attn_begin = Kernel("ql_attn_begin", hub_obj,
                        [vector_ty, lut_ty, q_ty, scores_ty, acc_ty, kv_ty, np.int32])
    attn_scores = Kernel("ql_attn_scores", hub_obj, [chunk_ty, lut_ty, q_ty, scores_ty, np.int32])
    attn_softmax = Kernel("ql_attn_softmax", hub_obj, [lut_ty, scores_ty])
    attn_values = Kernel("ql_attn_values", hub_obj, [chunk_ty, lut_ty, scores_ty, acc_ty, np.int32])
    attn_end = Kernel("ql_attn_end", hub_obj,
                      [kv_ty, lut_ty, scores_ty, acc_ty, vector_ty, np.int32])

    weight_fifos = [
        ObjectFifo(block_ty, depth=2, name=f"qweights{i}") for i in range(GEMV_TILES)
    ]
    joined = ObjectFifo(vector_ty, depth=2, name="qjoined")
    slices = joined.prod().join(
        [i * SLICE for i in range(GEMV_TILES)],
        obj_types=[slice_ty] * GEMV_TILES,
        names=[f"qslice{i}" for i in range(GEMV_TILES)],
        depths=[2] * GEMV_TILES,
        tile=Tile(1, 1),
    )
    broadcast = ObjectFifo(vector_ty, depth=2, name="qbroadcast")
    cache = ObjectFifo(chunk_ty, depth=2 if max_chunks <= 4 else 1, name="qcache")
    kv_new = ObjectFifo(kv_ty, depth=1, name="qkv_new")
    logit_fifos = [
        ObjectFifo(logits_ty, depth=2, name=f"qlogits{i}") for i in range(GEMV_TILES)
    ]
    hidden_fifo = ObjectFifo(hidden_ty, depth=1, name="qhidden_out")

    def gemv_program(out_blocks, mlp_groups, lm_groups):
        def gemv_tile(
            wf, bc, out, hidden, x, gamma_post, bias, gate, up, partial,
            load_hidden, norm_params, norm_local, save_params, gemv_slice,
            gemv_group, add_bias, residual, silu16,
            down_chunk, down_finish, zero_tail, *tail,
        ):
            b = bc.acquire(1)
            load_hidden(b, hidden)
            bc.release(1)
            for _ in range_(layers):
                # Round 1: input RMSNorm, qkv rows, bias.
                w = wf.acquire(1)
                norm_params(hidden, w, x)
                save_params(w, gamma_post, bias)
                wf.release(1)
                s = out.acquire(1)
                for blk in range_(QKV_ROWS // ROWS):
                    w = wf.acquire(1)
                    gemv_slice(w, x, s, blk * ROWS)
                    wf.release(1)
                add_bias(s, bias)
                out.release(1)
                # Round 2: o_proj rows from the attended heads.
                attended = bc.acquire(1)
                load_hidden(attended, x)
                bc.release(1)
                s = out.acquire(1)
                for blk in range_(out_blocks):
                    w = wf.acquire(1)
                    gemv_slice(w, x, s, blk * ROWS)
                    wf.release(1)
                out.release(1)
                o_rows = bc.acquire(1)
                residual(hidden, o_rows, x)
                bc.release(1)
                norm_local(hidden, gamma_post, x)
                # Round 3: 16-row gate and up groups, SiLU.
                s = out.acquire(1)
                for group in range_(mlp_groups):
                    for part in range_(4):
                        w = wf.acquire(1)
                        gemv_group(w, x, gate, part * ROWS)
                        wf.release(1)
                    for part in range_(4):
                        w = wf.acquire(1)
                        gemv_group(w, x, up, part * ROWS)
                        wf.release(1)
                    silu16(gate, up, s, group * 16)
                zero_tail(s, mlp_groups * 16)
                out.release(1)
                # Round 4: down rows over the six activation chunks.
                mlp = bc.acquire(1)
                s = out.acquire(1)
                for blk in range_(out_blocks):
                    for chunk in range_(DOWN_CHUNKS):
                        w = wf.acquire(1)
                        down_chunk(w, mlp, partial, chunk)
                        wf.release(1)
                    down_finish(partial, s, blk * ROWS)
                out.release(1)
                bc.release(1)
                down_rows = bc.acquire(1)
                residual(hidden, down_rows, x)
                bc.release(1)
            if len(tail) == 1:
                # Hidden-state output (tile 0 only): the final RMSNorm, written
                # straight into the output FIFO buffer -- no extra kernel code on
                # a core whose 16 KB of program memory is nearly full. The
                # dispatch also waits on this drain for the end of the layers.
                w = wf.acquire(1)
                h = tail[0].acquire(1)
                norm_params(hidden, w, h)
                tail[0].release(1)
                wf.release(1)
            elif tail:
                logits, gemv_logits = tail
                w = wf.acquire(1)
                norm_params(hidden, w, x)
                wf.release(1)
                for _ in range_(lm_groups):
                    out_logits = logits.acquire(1)
                    for part in range_(LM_GROUP // ROWS):
                        w = wf.acquire(1)
                        gemv_logits(w, x, out_logits, part * ROWS)
                        wf.release(1)
                    logits.release(1)

        return gemv_tile

    def hub_tile(cf, jn, bc, kv, lut, q, scores, acc,
                 hub_init, attn_begin, attn_scores, attn_softmax, attn_values,
                 attn_end, copy_vector):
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
            for _ in range_(3):
                rows = jn.acquire(1)
                forwarded = bc.acquire(1)
                copy_vector(rows, forwarded)
                jn.release(1)
                bc.release(1)

    workers = []
    for i in range(GEMV_TILES):
        args = [
            weight_fifos[i].cons(), broadcast.cons(), slices[i].prod(),
            Buffer(hidden_ty, name=f"qhidden{i}"),
            Buffer(hidden_ty, name=f"qnormed{i}"),
            Buffer(hidden_ty, name=f"qgamma_post{i}"),
            Buffer(bias_ty, name=f"qbias{i}"),
            Buffer(group_ty, name=f"qgate{i}"),
            Buffer(group_ty, name=f"qup{i}"),
            Buffer(partial_ty, name=f"qpartial{i}"),
            load_hidden, norm_params, norm_local, save_params, gemv_slice,
            gemv_group, add_bias, residual, silu16,
            down_chunk, down_finish, zero_tail,
        ]
        if lm_head:
            args += [logit_fifos[i].prod(), gemv_logits]
        elif i == 0:
            args += [hidden_fifo.prod()]
        workers.append(Worker(
            gemv_program(OUT_ROWS[i] // ROWS, MLP_ROWS[i] // 16, LM_GROUPS[i]),
            args, tile=GEMV_PLACEMENT[i], stack_size=3072,
            dynamic_objfifo_lowering=True,
        ))
    workers.append(Worker(
        hub_tile,
        [cache.cons(), joined.cons(depth=1), broadcast.prod(), kv_new.prod(),
         Buffer(lut_ty, name="qlut"), Buffer(q_ty, name="qq"),
         Buffer(scores_ty, name="qscores"), Buffer(acc_ty, name="qacc"),
         hub_init, attn_begin, attn_scores, attn_softmax, attn_values, attn_end, copy_vector],
        tile=HUB_PLACEMENT, stack_size=2048,
        dynamic_objfifo_lowering=True,
    ))

    offsets, total_weights = tile_offsets(layers)
    total_cache = cache_elements(layers, max_chunks)
    pairs = layers * KV_HEADS
    pair_elems = pair_elements(max_chunks)
    weight_prods = [weight_fifos[i].prod(tile=Tile(i // 2, 0)) for i in range(GEMV_TILES)]
    cache_prod = cache.prod(tile=Tile(3, 0))
    kv_cons = kv_new.cons(tile=Tile(3, 0))
    if lm_head:
        logit_cons = [logit_fifos[i].cons(tile=Tile(i // 2, 0)) for i in range(GEMV_TILES)]
    else:
        logit_cons = [hidden_fifo.cons(tile=Tile(0, 0))]

    def weight_blocks(i):
        # Without the LM head only tile 0 reads one extra block: the final
        # RMSNorm gamma at the start of its head blocks.
        return tile_blocks(i, layers, lm_head) + (1 if not lm_head and i == 0 else 0)

    def sequence(weights, cache_in, kv_out, logits, w_prods, c_prod, k_cons, l_cons):
        tg = TaskGroup()
        for i in range(GEMV_TILES):
            w_prods[i].fill(
                weights,
                tap=TensorAccessPattern(
                    (total_weights,), offsets[i],
                    [1, 1, weight_blocks(i), BLOCK], [0, 0, BLOCK, 1],
                ),
                group=tg,
            )
        # Header chunk, then per (layer, head) the first `chunks` K chunks and
        # the first `chunks` V chunks (48 pairs: within the 64-repeat limit).
        c_prod.fill(
            cache_in,
            tap=TensorAccessPattern((total_cache,), 0, [1, 1, 1, CHUNK_ELEMS], [0, 0, 0, 1]),
            group=tg,
        )
        c_prod.fill(
            cache_in,
            tap=TensorAccessPattern(
                (total_cache,), HEADER_REGION,
                [pairs, 2, chunks * 4, CHUNK_ELEMS // 4],
                [pair_elems, max_chunks * CHUNK_ELEMS, CHUNK_ELEMS // 4, 1],
            ),
            group=tg,
        )
        k_cons.drain(
            kv_out,
            tap=TensorAccessPattern(
                (layers * KV_NEW,), 0, [1, 1, layers, KV_NEW], [0, 0, KV_NEW, 1]
            ),
            wait=True, group=tg,
        )
        if lm_head:
            for i in range(GEMV_TILES):
                l_cons[i].drain(
                    logits,
                    tap=TensorAccessPattern(
                        (VOCAB,), LM_START[i],
                        [1, 1, LM_GROUPS[i], LM_GROUP], [0, 0, LM_GROUP, 1],
                    ),
                    wait=True, group=tg,
                )
        else:
            l_cons[0].drain(logits, wait=True, group=tg)  # normalized hidden state
        tg.finish()

    rt = Runtime(sequence, [
        np.ndarray[(total_weights,), bf16],
        np.ndarray[(total_cache,), bf16],
        np.ndarray[(layers * KV_NEW,), bf16],
        np.ndarray[(VOCAB,), f32] if lm_head else hidden_ty,
        weight_prods, cache_prod, kv_cons, logit_cons,
    ])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()
