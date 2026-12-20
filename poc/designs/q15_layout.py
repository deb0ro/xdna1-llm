"""Data layout of the Qwen2.5-1.5B decoder engine (designs/q15_engine.py).

Pure NumPy, no MLIR-AIE import. Six GEMV tiles each read their own weight
stream of 2-row blocks (2 x 1536 BF16 = 6 KB) and own a fixed slice of every
projection's output rows:

    qkv       by head (128 rows): tiles 0-3 three query heads each,
              tile 4 both key heads, tile 5 both value heads
    o_proj    256 rows per tile
    gate/up   in two halves of the 8960-row MLP (4480 rows each): per half,
              16-row groups, 47/47/47/47/46/46 groups per tile
    down_proj 256 rows per tile, per MLP half as 4-row x 768-column blocks
              over the six 768-slot chunks of that half's activation

Per layer a tile's stream is: [input gamma | post gamma], [qkv bias (FP32)],
qkv rows, o rows, half 0 gate/up groups, half 0 down blocks, half 1 gate/up
groups, half 1 down blocks. Tile 0's stream ends with the final RMSNorm gamma.
"""

import numpy as np
from ml_dtypes import bfloat16

GEMV_TILES = 6
HIDDEN = 1536
INTERMEDIATE = 8960
HALF = INTERMEDIATE // 2
HEAD_DIM = 128
Q_HEADS = 12
KV_HEADS = 2
SLICE = 768
VECTOR = GEMV_TILES * SLICE
ROWS = 2
BLOCK = ROWS * HIDDEN
QKV_ROWS = (384, 384, 384, 384, 256, 256)
QKV_START = tuple(int(sum(QKV_ROWS[:t])) for t in range(GEMV_TILES))
OUT_ROWS = 256
MLP_GROUPS = (47, 47, 47, 47, 46, 46)
MLP_ROWS = tuple(g * 16 for g in MLP_GROUPS)
MLP_START = tuple(int(sum(MLP_ROWS[:t])) for t in range(GEMV_TILES))
DOWN_GROUPS = OUT_ROWS // 4
DOWN_CHUNKS = GEMV_TILES
KV_NEW = KV_HEADS * 2 * HEAD_DIM
VOCAB = 151936
# Header (first cache object): cos (hi, mid, lo x 64), sin (same), position
# (raw uint16), token embedding.
HEADER_COS = 0
HEADER_SIN = 192
HEADER_POSITION = 384
HEADER_HIDDEN = 512

SUPPORTED = {
    "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE, "attention_heads": Q_HEADS,
    "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "model_family": "qwen2", "vocab_size": VOCAB,
}

assert sum(QKV_ROWS) == (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM
assert sum(MLP_ROWS) == HALF and max(MLP_ROWS) <= SLICE
assert GEMV_TILES * OUT_ROWS == HIDDEN
assert 2 * max(QKV_ROWS) <= BLOCK


def supports(metadata):
    return all(metadata.get(k) == v for k, v in SUPPORTED.items())


def layer_blocks(tile):
    return (2 + QKV_ROWS[tile] // ROWS + OUT_ROWS // ROWS
            + 2 * (MLP_GROUPS[tile] * 16 + DOWN_GROUPS * DOWN_CHUNKS))


def tile_blocks(tile, layers):
    return layers * layer_blocks(tile) + (1 if tile == 0 else 0)


def tile_offsets(layers):
    offsets, total = [], 0
    for tile in range(GEMV_TILES):
        offsets.append(total)
        total += tile_blocks(tile, layers) * BLOCK
    return offsets, total


def _down_padded(down, half):
    """down_proj columns of one MLP half, in joined-slice order: [1536, 6 x 768]."""
    padded = np.zeros((HIDDEN, VECTOR), dtype=bfloat16)
    base = half * HALF
    for t in range(GEMV_TILES):
        padded[:, t * SLICE:t * SLICE + MLP_ROWS[t]] = down[:, base + MLP_START[t]:
                                                           base + MLP_START[t] + MLP_ROWS[t]]
    return padded


def layer_streams(model, layer):
    """The six tiles' blocks for one layer, each as [n_blocks, BLOCK] BF16."""
    p = f"layer{layer:02d}"
    qkv = np.asarray(model.bf16_projection(f"{p}.qkv"))
    bias = np.asarray(model.raw(f"{p}.qkv_bias"), dtype=np.float32)
    o_proj = np.asarray(model.bf16_projection(f"{p}.o_proj"))
    gate_up = np.asarray(model.bf16_projection(f"{p}.gate_up"))
    gate, up = gate_up[:INTERMEDIATE], gate_up[INTERMEDIATE:]
    down = np.asarray(model.bf16_projection(f"{p}.down_proj"))
    downs = [_down_padded(down, h) for h in (0, 1)]
    g_in = np.asarray(model.raw(f"{p}.input_norm")).astype(bfloat16)
    g_post = np.asarray(model.raw(f"{p}.post_attn_norm")).astype(bfloat16)
    streams = []
    for t in range(GEMV_TILES):
        params = np.zeros((2, BLOCK), dtype=bfloat16)
        params[0, :HIDDEN] = g_in
        params[0, HIDDEN:] = g_post
        rows = slice(QKV_START[t], QKV_START[t] + QKV_ROWS[t])
        params[1, :2 * QKV_ROWS[t]] = bias[rows].view(bfloat16)
        parts = [params, qkv[rows].reshape(-1, BLOCK),
                 o_proj[t * OUT_ROWS:(t + 1) * OUT_ROWS].reshape(-1, BLOCK)]
        for h in (0, 1):
            first = h * HALF + MLP_START[t]
            for g in range(MLP_GROUPS[t]):
                r = slice(first + g * 16, first + g * 16 + 16)
                parts.append(gate[r].reshape(-1, BLOCK))
                parts.append(up[r].reshape(-1, BLOCK))
            mine = downs[h][t * OUT_ROWS:(t + 1) * OUT_ROWS]      # [256, 4608]
            blocks = mine.reshape(DOWN_GROUPS, 4, DOWN_CHUNKS, SLICE).transpose(0, 2, 1, 3)
            parts.append(blocks.reshape(-1, BLOCK))                # (group, chunk) order
        s = np.concatenate(parts).astype(bfloat16, copy=False)
        if s.shape != (layer_blocks(t), BLOCK):
            raise RuntimeError(f"{p} tile {t} packed into {s.shape}")
        streams.append(s)
    return streams


def pack_weights(model, layers, out=None):
    """All six tile streams, tile-major, into ``out`` (or a new array)."""
    offsets, total = tile_offsets(layers)
    packed = np.zeros(total, dtype=bfloat16) if out is None else out
    for layer in range(layers):
        for t, s in enumerate(layer_streams(model, layer)):
            start = offsets[t] + layer * layer_blocks(t) * BLOCK
            packed[start:start + s.size] = s.reshape(-1)
    final = offsets[0] + layers * layer_blocks(0) * BLOCK
    packed[final:final + HIDDEN] = np.asarray(model.raw("final_norm")).astype(bfloat16)
    return packed
