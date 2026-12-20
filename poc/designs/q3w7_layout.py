"""Data layout of the seven-tile W4A8 Qwen2.5-3B engine (designs/q3w7_engine.py).

q3w4_layout.py with a seventh GEMV tile and weight stream (the free second
DMA channel of shim column 3), balanced per synchronization round rather than
per total: the tiles meet at every round (qkv, o, MLP parts, final down), so a
round costs its slowest tile.

    qkv       tiles 0-3 four query heads each, tile 4 both key heads,
              tile 5 both value heads, tile 6 none (it emits a zero slice)
    o_proj    320 rows on tiles 0-5, 128 on tile 6 (8-row blocks)
    gate/up   three MLP parts of 29 x 128 rows (intermediate padded from
              11008 to 11136): four 128-row groups per part on tiles 0-5 and
              five on tile 6, whose slice has 640 slots (the others 512)
    down_proj the tile's o rows; per part 16-row blocks over four 1024-column
              chunks of the part's 3712-slot activation, padded to 4096 (the
              last chunk carries three zero groups)

Per round (8448-byte blocks per layer): qkv 66, o 40, part 1 160 (tile 6),
parts 2-3 208, final down 80 -- 762 against 880 for the six-tile layout.
Per layer a tile's stream is: [input gamma | post gamma], [qkv bias FP32],
qkv blocks, o blocks, then per MLP part its gate/up blocks and down blocks.
Tile 0's stream ends with the final RMSNorm gamma.
"""

import os

import numpy as np
from ml_dtypes import bfloat16

import w4a8

GEMV_TILES = 7
HIDDEN = 2048
INTERMEDIATE = 11008
HEAD_DIM = 128
Q_HEADS = 16
KV_HEADS = 2
SLICE = 512                                  # slots of tiles 0-5
SLICES = (512, 512, 512, 512, 512, 512, 640)
SLICE_START = tuple(int(sum(SLICES[:t])) for t in range(GEMV_TILES))
VECTOR = sum(SLICES)                         # 3712
KV_NEW = KV_HEADS * 2 * HEAD_DIM
VOCAB = 151936
QKV_ROWS = (512, 512, 512, 512, 256, 256, 0)
QKV_START = tuple(int(sum(QKV_ROWS[:t])) for t in range(GEMV_TILES))
OUT_ROWS = (320, 320, 320, 320, 320, 320, 128)
OUT_START = tuple(int(sum(OUT_ROWS[:t])) for t in range(GEMV_TILES))
BROWS = 8
GROUP = 128
BLOCK_BYTES = w4a8.block_bytes(HIDDEN, GROUP, BROWS)          # 8448
DOWN_K = HIDDEN // 2                                          # sub-block columns
DOWN_CHUNKS = 4
VECTOR_PAD = DOWN_CHUNKS * DOWN_K                             # 4096
PARTS = 3
MLP_GROUPS = (4, 4, 4, 4, 4, 4, 5)       # 128-row MLP groups per tile and part
PADDED = PARTS * sum(MLP_GROUPS) * GROUP  # 11136
HEADER_COS = 0
HEADER_SIN = 192
HEADER_POSITION = 384
HEADER_HIDDEN = 512

KERNEL_FLAGS = [
    f"-DQCFG_HIDDEN={HIDDEN}", f"-DQCFG_SLICE={SLICE}", f"-DQCFG_TILES={GEMV_TILES}",
    f"-DQCFG_VECTOR={VECTOR}", f"-DQCFG_VECTOR_PAD={VECTOR_PAD}",
    "-DQCFG_OUT_LIST=" + ",".join(map(str, OUT_ROWS)),
    f"-DQCFG_HEADS_PER_TILE={QKV_ROWS[0] // HEAD_DIM}", "-DW4_DOWN16", "-DQ_NO_SOFT_DIV",
] + os.environ.get("Q3_EXTRA_FLAGS", "").split()   # debugging aid
# 15-bit activations as two int8 rows of the MAC (kernels/q15w4_gemv.cc W4_A16):
# int8 activations cost Qwen2.5-3B ~5 points of top-1 against its FP32 math.
A16 = os.environ.get("XDNA_A16", "1") != "0"
ACT_BYTES = 2 if A16 else 1
if A16:
    KERNEL_FLAGS.append("-DW4_A16")

SUPPORTED = {
    "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE, "attention_heads": Q_HEADS,
    "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "model_family": "qwen2", "vocab_size": VOCAB,
}

assert sum(QKV_ROWS) == (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM
assert sum(OUT_ROWS) == HIDDEN and all(r % 16 == 0 for r in OUT_ROWS)
assert INTERMEDIATE <= PADDED and all(g * GROUP <= s for g, s in zip(MLP_GROUPS, SLICES))
assert all(r <= s for r, s in zip(OUT_ROWS, SLICES)) and VECTOR <= VECTOR_PAD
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
    if hasattr(model, "int4_projection"):
        return model.int4_projection(name)
    q, s = w4a8.quantize_weights(np.asarray(model.raw(name), np.float32), GROUP)
    return q, s.astype(np.float32)


def _down_part(q, s, part):
    """down_proj columns of one MLP part in joined-slice order, padded to
    VECTOR_PAD: q [2048, 4096], s [2048, 32]; padding is zero with scale 1."""
    qp = np.zeros((HIDDEN, VECTOR_PAD), np.int8)
    sp = np.ones((HIDDEN, VECTOR_PAD // GROUP), np.float32)
    for t in range(GEMV_TILES):
        c0, n, at = mlp_start(part, t), MLP_GROUPS[t] * GROUP, SLICE_START[t]
        qp[:, at:at + n] = q[:, c0:c0 + n]
        sp[:, at // GROUP:(at + n) // GROUP] = s[:, c0 // GROUP:(c0 + n) // GROUP]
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
        parts = [_param(np.concatenate([g_in, g_post])), _param(bias[rows])]
        if QKV_ROWS[t]:
            parts.append(_blocks(qkv_q[rows], qkv_s[rows]))
        parts.append(_blocks(o_q[orow], o_s[orow]))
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
            mq = dq[orow].reshape(nb, 2, BROWS, DOWN_CHUNKS, DOWN_K).transpose(0, 3, 1, 2, 4)
            ms = ds[orow].reshape(nb, 2, BROWS, DOWN_CHUNKS, ngs).transpose(0, 3, 1, 2, 4)
            sub = _blocks(mq.reshape(-1, DOWN_K), ms.reshape(-1, ngs))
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
