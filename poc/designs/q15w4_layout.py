"""Data layout of the W4A8 Qwen2.5-1.5B engine (designs/q15w4_engine.py).

Same row ownership and stream order as designs/q15_layout.py, with every
projection stored as W4A8 blocks (w4a8.py, kernels/q15w4_gemv.cc): 8 rows x
1536 columns of int4 plus BF16 scales per row and 128-column group, 6336
bytes. The down projection's 4608-slot MLP half (six 768-slot slices) is
split into three 1536-column blocks per 8 rows. Parameter blocks keep the
same byte size: [input gamma | post gamma] and [qkv bias as FP32].

The MLP halves are split between tiles in whole 128-row groups (768 rows on
tiles 0-4, 640 on tile 5), so every 128-column group of the padded down-
projection input is one GPTQ group (or padding): a GPTQ-Int4 checkpoint
(gptq_weights.py) is packed without re-quantizing. Other checkpoints are
quantized here with round-to-nearest (much worse for Qwen2.5-1.5B).
"""

import os

import numpy as np
from ml_dtypes import bfloat16

import w4a8
from designs.q15_layout import (  # noqa: F401  (re-exported for the design)
    GEMV_TILES, HALF, HEAD_DIM, HEADER_COS, HEADER_HIDDEN, HEADER_POSITION, HEADER_SIN, HIDDEN,
    INTERMEDIATE, KV_HEADS, KV_NEW, Q_HEADS, QKV_ROWS,
    QKV_START, SLICE, VECTOR, VOCAB, supports,
)

BROWS = 8
GROUP = 128
# o_proj / down_proj rows per tile. Moving rows to the lighter tiles 4-5
# (240 x 4, 256, 320: 644 blocks per layer on every tile instead of up to 658)
# made a token slower (25.2 -> 27.0 ms): the tiles synchronize every round
# (qkv, o, MLP halves, down), and the o and last down rounds grew on tile 5.
OUT_ROWS = (256, 256, 256, 256, 256, 256)
OUT_START = tuple(int(sum(OUT_ROWS[:t])) for t in range(GEMV_TILES))
assert sum(OUT_ROWS) == HIDDEN and all(r % 16 == 0 for r in OUT_ROWS)
KERNEL_FLAGS = ["-DQCFG_OUT_LIST=" + ",".join(map(str, OUT_ROWS))]
# 15-bit activations as two int8 rows of the MAC (kernels/q15w4_gemv.cc W4_A16)
A16 = os.environ.get("XDNA_A16", "1") != "0"
ACT_BYTES = 2 if A16 else 1
if A16:
    KERNEL_FLAGS.append("-DW4_A16")
MLP_GROUPS = (48, 48, 48, 48, 48, 40)          # 16-row groups per tile and MLP half
MLP_ROWS = tuple(g * 16 for g in MLP_GROUPS)
MLP_START = tuple(int(sum(MLP_ROWS[:t])) for t in range(GEMV_TILES))
assert sum(MLP_ROWS) == HALF and all(r % GROUP == 0 for r in MLP_ROWS)
BLOCK_BYTES = w4a8.block_bytes(HIDDEN, GROUP, BROWS)      # 6336
DOWN_CHUNKS = VECTOR // HIDDEN                            # 3


def down_blocks(tile):
    return OUT_ROWS[tile] // BROWS


def layer_blocks(tile):
    return (2 + QKV_ROWS[tile] // BROWS + OUT_ROWS[tile] // BROWS
            + 2 * (MLP_GROUPS[tile] * 4 + down_blocks(tile) * DOWN_CHUNKS))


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


def _down_padded(q, s, half):
    """One MLP half of down_proj in joined-slice column order: q [1536, 4608],
    s [1536, 36]; padding columns are zero with scale 1."""
    qp = np.zeros((HIDDEN, VECTOR), np.int8)
    sp = np.ones((HIDDEN, VECTOR // GROUP), np.float32)
    base = half * HALF
    for t in range(GEMV_TILES):
        c0, n = base + MLP_START[t], MLP_ROWS[t]
        qp[:, t * SLICE:t * SLICE + n] = q[:, c0:c0 + n]
        sp[:, t * SLICE // GROUP:(t * SLICE + n) // GROUP] = s[:, c0 // GROUP:(c0 + n) // GROUP]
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
    d_q, d_s = _int4(model, f"{p}.down_proj")
    g_in = np.asarray(model.raw(f"{p}.input_norm")).astype(bfloat16)
    g_post = np.asarray(model.raw(f"{p}.post_attn_norm")).astype(bfloat16)
    downs = [_down_padded(d_q, d_s, h) for h in (0, 1)]
    ng = HIDDEN // GROUP
    streams = []
    for t in range(GEMV_TILES):
        rows = slice(QKV_START[t], QKV_START[t] + QKV_ROWS[t])
        orow = slice(OUT_START[t], OUT_START[t] + OUT_ROWS[t])
        parts = [_param(np.concatenate([g_in, g_post])), _param(bias[rows]),
                 _blocks(qkv_q[rows], qkv_s[rows]), _blocks(o_q[orow], o_s[orow])]
        for h in (0, 1):
            first = h * HALF + MLP_START[t]
            sel = []
            for g in range(MLP_GROUPS[t]):
                r0 = first + g * 16
                # per 16-row group: gate rows 0-7, gate 8-15, up 0-7, up 8-15
                sel += [np.arange(r0, r0 + 16), INTERMEDIATE + np.arange(r0, r0 + 16)]
            sel = np.concatenate(sel)
            parts.append(_blocks(gu_q[sel], gu_s[sel]))
            dq, ds = downs[h]
            nb = down_blocks(t)
            mine_q = dq[orow].reshape(nb, BROWS, DOWN_CHUNKS, HIDDEN).transpose(0, 2, 1, 3)
            mine_s = ds[orow].reshape(nb, BROWS, DOWN_CHUNKS, ng).transpose(0, 2, 1, 3)
            parts.append(_blocks(mine_q.reshape(-1, HIDDEN), mine_s.reshape(-1, ng)))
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
