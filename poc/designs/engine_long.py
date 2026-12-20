"""Long-context variant of the row-split SmolLM decoder engine.

Same GEMV dataflow as designs/engine.py (six weight streams, MemTile join,
hub broadcast); only the hub's attention changes. Instead of one 64-position
K/V object per KV head, the hub now receives the cache in 64-position chunks
through an 8 KB ObjectFifo and runs two passes per KV head (scores over the
K chunks, softmax, weighted sum over the V chunks), so the context length is
bounded by DDR and a per-head score array, not by the hub tile's memory.

Cache buffer layout (BF16), shared with the host runtime (npu_engine.py):

    [header: HEADER_REGION]
    for layer, for kv head:
        K chunks 0..max_chunks-1, each Kt[64 dims][64 positions]
        V chunks 0..max_chunks-1, each V[64 positions][64 dims]

A design compiled for ``chunks`` streams only the first ``chunks`` K and V
chunks of every head, so short sequences do not pay for the full context.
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
from designs.engine_layout import (
    BLOCK, DOWN_BLOCKS, GEMV_TILES, HIDDEN, KV_HEADS, KV_NEW,
    MLP_GROUPS, O_BLOCKS, QKV_BLOCKS, SLICE, VECTOR, tile_blocks,
)

KERNELS = Path(__file__).resolve().parents[1] / "kernels"
GEMV_PLACEMENT = [Tile(0, 2), Tile(0, 3), Tile(1, 2), Tile(1, 3), Tile(2, 2), Tile(2, 3)]
HUB_PLACEMENT = Tile(3, 2)

CHUNK = 64                      # positions per cache chunk
CHUNK_ELEMS = CHUNK * 64        # one K or V chunk of one head
HEADER = 768                    # [LUT 128 | hidden 576 | pad]
HEADER_REGION = CHUNK_ELEMS     # header padded to one chunk in the buffer
PAIR_GROUP = 30                 # (layer, head) pairs per DMA fill (<= 64)


def pair_elements(max_chunks):
    return 2 * max_chunks * CHUNK_ELEMS


def cache_elements(layers, max_chunks):
    return HEADER_REGION + layers * KV_HEADS * pair_elements(max_chunks)


# JIT cache key for the kernel sources (see designs/kernel_hash.py); the host
# passes it as ``kernels``.
KERNEL_HASH = kernel_hash("engine_bf16.cc", "engine_hub_bf16.cc")


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def decoder_engine_long(
    Weights: In,
    Cache: In,
    KvNew: Out,
    Hidden: Out,
    *,
    layers: CompileTime[int] = 30,
    chunks: CompileTime[int] = 1,
    max_chunks: CompileTime[int] = 16,
    kernels: CompileTime[str] = "",
):
    bf16 = np.dtype[bfloat16]
    f32 = np.dtype[np.float32]
    block_ty = np.ndarray[(BLOCK,), bf16]
    slice_ty = np.ndarray[(SLICE,), bf16]
    vector_ty = np.ndarray[(VECTOR,), bf16]
    chunk_ty = np.ndarray[(CHUNK_ELEMS,), bf16]
    kv_ty = np.ndarray[(KV_NEW,), bf16]
    hidden_ty = np.ndarray[(HIDDEN,), bf16]
    up_ty = np.ndarray[(16,), bf16]
    lut_ty = np.ndarray[(128,), bf16]
    q_ty = np.ndarray[(3 * 64,), bf16]
    sc = max_chunks * CHUNK + 16
    scores_ty = np.ndarray[(3 * sc + 16,), f32]
    weights_ty = np.ndarray[(3 * sc,), bf16]
    acc_ty = np.ndarray[(3 * 64,), f32]
    rt_dirs = [config.cxx_header_path(), str(Path(config.root_path()) / "aie_runtime_lib" / "AIE2")]

    # GEMV tiles: unchanged kernels from engine_bf16.cc.
    load_hidden = ExternalFunction(
        "eng_load_hidden", source_file=str(KERNELS / "engine_bf16.cc"),
        arg_types=[vector_ty, hidden_ty], include_dirs=rt_dirs,
    )
    obj = load_hidden.object_file_name
    store_hidden = Kernel("eng_store_hidden", obj, [hidden_ty, hidden_ty])
    final_norm = Kernel("eng_final_norm", obj, [hidden_ty, block_ty, hidden_ty])
    save_gamma = Kernel("eng_save_gamma", obj, [block_ty, hidden_ty])
    rmsnorm_block = Kernel("eng_rmsnorm_block", obj, [hidden_ty, block_ty, hidden_ty])
    gemv576_x = Kernel("eng_gemv8_hidden", obj, [block_ty, hidden_ty, slice_ty, np.int32])
    copy_attended = Kernel("eng_copy_attended", obj, [vector_ty, hidden_ty])
    copy_mlp = Kernel("eng_copy_mlp", obj, [vector_ty, vector_ty])
    gemv576_up = Kernel("eng_gemv8_up", obj, [block_ty, hidden_ty, up_ty, np.int32])
    gemv1536 = Kernel("eng_gemv3_k1536", obj, [block_ty, vector_ty, slice_ty, np.int32])
    swiglu = Kernel("eng_swiglu16", obj, [up_ty, slice_ty, np.int32])
    residual = Kernel("eng_residual96", obj, [hidden_ty, vector_ty])
    rmsnorm_local = Kernel("eng_rmsnorm_local", obj, [hidden_ty, hidden_ty, hidden_ty])

    # Hub tile: chunked two-pass attention from engine_hub_bf16.cc.
    hub_init = ExternalFunction(
        "hub_init", source_file=str(KERNELS / "engine_hub_bf16.cc"),
        arg_types=[chunk_ty, lut_ty, vector_ty], include_dirs=rt_dirs,
        compile_flags=[f"-DHUB_MAX_CONTEXT={max_chunks * CHUNK}"],
    )
    hobj = hub_init.object_file_name
    copy_vector = Kernel("hub_copy1536", hobj, [vector_ty, vector_ty])
    attn_begin = Kernel("hub_attn_begin", hobj,
                        [vector_ty, lut_ty, q_ty, scores_ty, acc_ty, kv_ty, np.int32])
    attn_scores = Kernel("hub_attn_scores", hobj,
                         [chunk_ty, lut_ty, q_ty, scores_ty, np.int32])
    attn_softmax = Kernel("hub_attn_softmax", hobj, [lut_ty, scores_ty, weights_ty])
    attn_values = Kernel("hub_attn_values", hobj,
                         [chunk_ty, lut_ty, weights_ty, acc_ty, np.int32])
    attn_end = Kernel("hub_attn_end", hobj,
                      [kv_ty, lut_ty, weights_ty, acc_ty, vector_ty, np.int32])

    weight_fifos = [ObjectFifo(block_ty, depth=2, name=f"weights{i}") for i in range(GEMV_TILES)]
    joined = ObjectFifo(vector_ty, depth=2, name="joined")
    slices = joined.prod().join(
        [i * SLICE for i in range(GEMV_TILES)],
        obj_types=[slice_ty] * GEMV_TILES,
        names=[f"slice{i}" for i in range(GEMV_TILES)],
        depths=[2] * GEMV_TILES,
        tile=Tile(1, 1),
    )
    broadcast = ObjectFifo(vector_ty, depth=2, name="broadcast")
    cache = ObjectFifo(chunk_ty, depth=2, name="cache")
    kv_new = ObjectFifo(kv_ty, depth=1, name="kv_new")
    hidden_out = ObjectFifo(hidden_ty, depth=1, name="hidden_out")

    def gemv_tile(
        wf, bc, out, hidden, x, gamma_post, up, mlp_local,
        load_hidden, rmsnorm_block, save_gamma, gemv576_x, copy_attended, copy_mlp,
        gemv576_up, gemv1536, swiglu, residual, rmsnorm_local, *final,
    ):
        b = bc.acquire(1)
        load_hidden(b, hidden)
        bc.release(1)
        for _ in range_(layers):
            w = wf.acquire(1)
            rmsnorm_block(hidden, w, x)
            save_gamma(w, gamma_post)
            wf.release(1)
            s = out.acquire(1)
            for blk in range_(QKV_BLOCKS):
                w = wf.acquire(1)
                gemv576_x(w, x, s, blk * 8)
                wf.release(1)
            out.release(1)
            attended = bc.acquire(1)
            copy_attended(attended, x)
            bc.release(1)
            s = out.acquire(1)
            for blk in range_(O_BLOCKS):
                w = wf.acquire(1)
                gemv576_x(w, x, s, blk * 8)
                wf.release(1)
            out.release(1)
            o_rows = bc.acquire(1)
            residual(hidden, o_rows)
            bc.release(1)
            rmsnorm_local(hidden, gamma_post, x)
            s = out.acquire(1)
            for group in range_(MLP_GROUPS):
                w = wf.acquire(1)
                gemv576_x(w, x, s, group * 16)
                wf.release(1)
                w = wf.acquire(1)
                gemv576_x(w, x, s, group * 16 + 8)
                wf.release(1)
                w = wf.acquire(1)
                gemv576_up(w, x, up, 0)
                wf.release(1)
                w = wf.acquire(1)
                gemv576_up(w, x, up, 8)
                wf.release(1)
                swiglu(up, s, group * 16)
            out.release(1)
            mlp = bc.acquire(1)
            copy_mlp(mlp, mlp_local)
            bc.release(1)
            s = out.acquire(1)
            for blk in range_(DOWN_BLOCKS):
                w = wf.acquire(1)
                gemv1536(w, mlp_local, s, blk * 3)
                wf.release(1)
            out.release(1)
            down_rows = bc.acquire(1)
            residual(hidden, down_rows)
            bc.release(1)
        w = wf.acquire(1)
        if final:
            final_fifo, store_hidden, final_norm = final
            final_norm(hidden, w, x)
            h = final_fifo.acquire(1)
            store_hidden(x, h)
            final_fifo.release(1)
        wf.release(1)

    def hub_tile(cf, jn, bc, kv, lut, q, scores, weights, acc,
                 hub_init, attn_begin, attn_scores, attn_softmax, attn_values,
                 attn_end, copy_vector):
        hdr = cf.acquire(1)
        first = bc.acquire(1)
        hub_init(hdr, lut, first)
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
                attn_softmax(lut, scores, weights)
                for c in range_(chunks):
                    v = cf.acquire(1)
                    attn_values(v, lut, weights, acc, c)
                    cf.release(1)
                attn_end(new_rows, lut, weights, acc, attended, head)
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
            Buffer(hidden_ty, name=f"hidden{i}"),
            Buffer(hidden_ty, name=f"normed{i}"),
            Buffer(hidden_ty, name=f"gamma_post{i}"),
            Buffer(up_ty, name=f"up{i}"),
            Buffer(vector_ty, name=f"mlp{i}"),
            load_hidden, rmsnorm_block, save_gamma, gemv576_x, copy_attended, copy_mlp,
            gemv576_up, gemv1536, swiglu, residual, rmsnorm_local,
        ]
        if i == 0:
            args += [hidden_out.prod(), store_hidden, final_norm]
        workers.append(Worker(gemv_tile, args, tile=GEMV_PLACEMENT[i], stack_size=2048,
                              dynamic_objfifo_lowering=False))
    workers.append(Worker(
        hub_tile,
        [cache.cons(), joined.cons(), broadcast.prod(), kv_new.prod(),
         Buffer(lut_ty, name="lut"), Buffer(q_ty, name="q"),
         Buffer(scores_ty, name="scores"), Buffer(weights_ty, name="attn_w"),
         Buffer(acc_ty, name="acc"),
         hub_init, attn_begin, attn_scores, attn_softmax, attn_values, attn_end, copy_vector],
        tile=HUB_PLACEMENT, stack_size=2048, dynamic_objfifo_lowering=False,
    ))

    per_tile = tile_blocks(layers) * BLOCK
    total_weights = GEMV_TILES * per_tile
    total_cache = cache_elements(layers, max_chunks)
    pairs = layers * KV_HEADS
    pair_elems = pair_elements(max_chunks)
    weight_prods = [weight_fifos[i].prod(tile=Tile(i // 2, 0)) for i in range(GEMV_TILES)]
    cache_prod = cache.prod(tile=Tile(3, 0))
    kv_cons = kv_new.cons(tile=Tile(3, 0))
    hidden_cons = hidden_out.cons(tile=Tile(0, 0))

    def sequence(weights, cache_in, kv_out, hidden, w_prods, c_prod, k_cons, o_cons):
        tg = TaskGroup()
        for i in range(GEMV_TILES):
            w_prods[i].fill(
                weights,
                tap=TensorAccessPattern(
                    (total_weights,), i * per_tile,
                    [1, 1, tile_blocks(layers), BLOCK], [0, 0, BLOCK, 1],
                ),
                group=tg,
            )
        # First cache object: the header (LUT + hidden), padded to one chunk.
        c_prod.fill(
            cache_in,
            tap=TensorAccessPattern((total_cache,), 0, [1, 1, 1, CHUNK_ELEMS], [0, 0, 0, 1]),
            group=tg,
        )
        # Per (layer, head): the first `chunks` K chunks, then the first
        # `chunks` V chunks. Split so no DMA dimension exceeds 64 repeats.
        for first in range(0, pairs, PAIR_GROUP):
            count = min(PAIR_GROUP, pairs - first)
            c_prod.fill(
                cache_in,
                tap=TensorAccessPattern(
                    (total_cache,), HEADER_REGION + first * pair_elems,
                    [count, 2, chunks * 4, CHUNK_ELEMS // 4],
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
        o_cons.drain(hidden, wait=True, group=tg)
        tg.finish()

    rt = Runtime(sequence, [
        np.ndarray[(total_weights,), bf16],
        np.ndarray[(total_cache,), bf16],
        np.ndarray[(layers * KV_NEW,), bf16],
        hidden_ty,
        weight_prods, cache_prod, kv_cons, hidden_cons,
    ])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()
