"""Data layout of the W4A8 Qwen2.5-3B engine (designs/q3w4_engine.py).

The dataflow of the W4A8 Qwen2.5-1.5B engine (q15w4_layout.py) at the 3B
shapes (hidden 2048, MLP 11008, 16 query / 2 KV heads, 36 layers). Weight
blocks are 8 rows x 2048 columns of int4 plus BF16 scales per row and
128-column group, 8448 bytes. Six GEMV tiles, 512 result slots each
(3072-slot joined / broadcast vector):

    qkv       tiles 0-3 four query heads each, tile 4 both key heads,
              tile 5 both value heads
    o_proj    288 rows on tiles 0-3, 448 on tiles 4-5 (8-row blocks), which
              balances the tiles' total work
    gate/up   in four MLP parts of the intermediate size padded with zero
              rows to 88 x 128 (11264); per part four 128-row groups on
              tiles 0-3 and three on tiles 4-5 (the same every part, so the
              core loops over the parts: an unrolled part loop does not fit
              16 KB of program memory), streamed in 16-row groups (gate 0-7,
              gate 8-15, up 0-7, up 8-15). 128-row alignment keeps every
              128-column group of the padded down-projection input one GPTQ
              group, so a GPTQ-Int4 checkpoint is packed without
              re-quantizing.
    down_proj the tile's o rows; per part, 16-row blocks over the part's
              three 1024-column chunks, each block being two 8-row x 1024
              sub-blocks (same 8448 bytes as a qkv/o block)

Per layer a tile's stream is: [input gamma | post gamma], [qkv bias FP32],
qkv blocks, o blocks, then per MLP part its gate/up blocks and down blocks.
Tile 0's stream ends with the final RMSNorm gamma.
"""

import os

import numpy as np
from ml_dtypes import bfloat16

import w4a8

GEMV_TILES = 6
HIDDEN = 2048
INTERMEDIATE = 11008
HEAD_DIM = 128
Q_HEADS = 16
KV_HEADS = 2
SLICE = 512
VECTOR = GEMV_TILES * SLICE
KV_NEW = KV_HEADS * 2 * HEAD_DIM
VOCAB = 151936
QKV_ROWS = (512, 512, 512, 512, 256, 256)
QKV_START = tuple(int(sum(QKV_ROWS[:t])) for t in range(GEMV_TILES))
OUT_ROWS = (288, 288, 288, 288, 448, 448)
OUT_START = tuple(int(sum(OUT_ROWS[:t])) for t in range(GEMV_TILES))
BROWS = 8
GROUP = 128
BLOCK_BYTES = w4a8.block_bytes(HIDDEN, GROUP, BROWS)          # 8448
DOWN_K = HIDDEN // 2                                          # sub-block columns
DOWN_CHUNKS = VECTOR // DOWN_K                                # 3
PARTS = 4
MLP_GROUPS = (4, 4, 4, 4, 3, 3)          # 128-row MLP groups per tile and part
PADDED = PARTS * sum(MLP_GROUPS) * GROUP  # 11264
# Header (first cache object), as in q15_layout.py.
HEADER_COS = 0
HEADER_SIN = 192
HEADER_POSITION = 384
HEADER_HIDDEN = 512

# Kernel compile flags (kernels/q15_common.h).
KERNEL_FLAGS = [
    f"-DQCFG_HIDDEN={HIDDEN}", f"-DQCFG_SLICE={SLICE}",
    "-DQCFG_OUT_LIST=" + ",".join(map(str, OUT_ROWS)),
    f"-DQCFG_HEADS_PER_TILE={QKV_ROWS[0] // HEAD_DIM}", "-DW4_DOWN16", "-DQ_NO_SOFT_DIV",
] + os.environ.get("Q3_EXTRA_FLAGS", "").split()   # debugging aid

SUPPORTED = {
    "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE, "attention_heads": Q_HEADS,
    "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "model_family": "qwen2", "vocab_size": VOCAB,
}

assert sum(QKV_ROWS) == (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM
assert sum(OUT_ROWS) == HIDDEN and all(r % 32 == 0 for r in OUT_ROWS)
assert INTERMEDIATE <= PADDED and max(MLP_GROUPS) * GROUP <= SLICE
assert 2 * HIDDEN * 2 <= BLOCK_BYTES and max(QKV_ROWS) * 4 <= BLOCK_BYTES
assert 2 * w4a8.block_bytes(DOWN_K, GROUP, BROWS) == BLOCK_BYTES


def supports(metadata):
    return all(metadata.get(k) == v for k, v in SUPPORTED.items())


def mlp_start(part, tile):
    """First (padded) intermediate row of (part, tile): parts in order, tiles within a part."""
    return (part * sum(MLP_GROUPS) + sum(MLP_GROUPS[:tile])) * GROUP


def down_blocks(tile):
    return OUT_ROWS[tile] // 16


def layer_blocks(tile):
    return (2 + QKV_ROWS[tile] // BROWS + OUT_ROWS[tile] // BROWS
            + PARTS * MLP_GROUPS[tile] * 32 + PARTS * down_blocks(tile) * DOWN_CHUNKS)


def tile_blocks(tile, layers):
    return layers * layer_blocks(tile) + (1 if tile == 0 else 0)


def tile_offsets(layers):
    offsets, total = [], 0
    for tile in range(GEMV_TILES):
        offsets.append(total)
        total += tile_blocks(tile, layers) * BLOCK_BYTES
    return offsets, total


def _blocks(q, s):
    return w4a8.pack_blocks(q, np.asarray(s, np.float32).astype(bfloat16), GROUP, rows=BROWS)


def _int4(model, name):
    """(signed int4 as int8 [out, in], FP32 scales [out, in/128]) of a projection."""
    if hasattr(model, "int4_projection"):
        return model.int4_projection(name)
    q, s = w4a8.quantize_weights(np.asarray(model.raw(name), np.float32), GROUP)
    return q, s.astype(np.float32)


def _down_part(q, s, part):
    """down_proj columns of one MLP part in joined-slice order: q [2048, 3072],
    s [2048, 24]; padding columns are zero with scale 1."""
    qp = np.zeros((HIDDEN, VECTOR), np.int8)
    sp = np.ones((HIDDEN, VECTOR // GROUP), np.float32)
    for t in range(GEMV_TILES):
        c0, n = mlp_start(part, t), MLP_GROUPS[t] * GROUP
        qp[:, t * SLICE:t * SLICE + n] = q[:, c0:c0 + n]
        sp[:, t * SLICE // GROUP:(t * SLICE + n) // GROUP] = s[:, c0 // GROUP:(c0 + n) // GROUP]
    return qp, sp


def _pad_rows(q, s, rows):
    qp = np.zeros((rows, q.shape[1]), np.int8)
    sp = np.ones((rows, s.shape[1]), np.float32)
    qp[:q.shape[0]], sp[:s.shape[0]] = q, s
    return qp, sp


def _pad_cols(q, s, cols):
    qp = np.zeros((q.shape[0], cols), np.int8)
    sp = np.ones((s.shape[0], cols // GROUP), np.float32)
    qp[:, :q.shape[1]], sp[:, :s.shape[1]] = q, s
    return qp, sp


def _param(values):
    b = np.zeros(BLOCK_BYTES, np.uint8)
    raw = np.ascontiguousarray(values).view(np.uint8)
    b[:raw.size] = raw
    return b[None]


def layer_streams(model, layer):
    p = f"layer{layer:02d}"
    qkv_q, qkv_s = _int4(model, f"{p}.qkv")
    bias = np.asarray(model.raw(f"{p}.qkv_bias"), np.float32)
    o_q, o_s = _int4(model, f"{p}.o_proj")
    gu_q, gu_s = _int4(model, f"{p}.gate_up")
    # zero rows (gate and up) / columns (down) up to the padded MLP size
    g_q, g_s = _pad_rows(gu_q[:INTERMEDIATE], gu_s[:INTERMEDIATE], PADDED)
    u_q, u_s = _pad_rows(gu_q[INTERMEDIATE:], gu_s[INTERMEDIATE:], PADDED)
    gu_q, gu_s = np.concatenate([g_q, u_q]), np.concatenate([g_s, u_s])
    d_q, d_s = _pad_cols(*_int4(model, f"{p}.down_proj"), PADDED)
    g_in = np.asarray(model.raw(f"{p}.input_norm")).astype(bfloat16)
    g_post = np.asarray(model.raw(f"{p}.post_attn_norm")).astype(bfloat16)
    downs = [_down_part(d_q, d_s, part) for part in range(PARTS)]
    ngs = DOWN_K // GROUP
    streams = []
    for t in range(GEMV_TILES):
        rows = slice(QKV_START[t], QKV_START[t] + QKV_ROWS[t])
        orow = slice(OUT_START[t], OUT_START[t] + OUT_ROWS[t])
        parts = [_param(np.concatenate([g_in, g_post])), _param(bias[rows]),
                 _blocks(qkv_q[rows], qkv_s[rows]), _blocks(o_q[orow], o_s[orow])]
        nb = down_blocks(t)
        for part in range(PARTS):
            first = mlp_start(part, t)
            sel = []
            for g in range(MLP_GROUPS[t] * 8):
                r0 = first + g * 16
                sel += [np.arange(r0, r0 + 16), PADDED + np.arange(r0, r0 + 16)]
            sel = np.concatenate(sel)
            parts.append(_blocks(gu_q[sel], gu_s[sel]))
            dq, ds = downs[part]
            # [16-row block, chunk, sub-block (rows 0-7 / 8-15), 8 rows, 1024 columns]
            mq = dq[orow].reshape(nb, 2, BROWS, DOWN_CHUNKS, DOWN_K).transpose(0, 3, 1, 2, 4)
            ms = ds[orow].reshape(nb, 2, BROWS, DOWN_CHUNKS, ngs).transpose(0, 3, 1, 2, 4)
            sub = _blocks(mq.reshape(-1, DOWN_K), ms.reshape(-1, ngs))   # [nb*3*2, 4224]
            parts.append(sub.reshape(nb * DOWN_CHUNKS, BLOCK_BYTES))
        s = np.concatenate(parts)
        if s.shape != (layer_blocks(t), BLOCK_BYTES):
            raise RuntimeError(f"{p} tile {t} packed into {s.shape}")
        streams.append(s)
    return streams


def pack_weights(model, layers, out=None):
    offsets, total = tile_offsets(layers)
    packed = np.zeros(total, np.uint8) if out is None else out
    for layer in range(layers):
        for t, s in enumerate(layer_streams(model, layer)):
            start = offsets[t] + layer * layer_blocks(t) * BLOCK_BYTES
            packed[start:start + s.size] = s.reshape(-1)
    final = offsets[0] + layers * layer_blocks(0) * BLOCK_BYTES
    packed[final:final + BLOCK_BYTES] = _param(np.asarray(model.raw("final_norm")).astype(bfloat16))[0]
    return packed
