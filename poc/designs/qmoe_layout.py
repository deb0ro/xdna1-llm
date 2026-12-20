"""Data layout of the Qwen3-30B-A3B MoE engine (designs/qmoe_engine.py).

The decode runs one NPU dispatch per layer: the experts the router picked for
layer L-1, then the attention of layer L (the first dispatch has no experts,
the last one no attention but the final RMSNorm). Every GEMV tile streams from
one shim channel, in this order per dispatch:

    params     one block: [input gamma of L | post-attention gamma of L-1]
    experts    the tile's expert groups of layer L-1 (at most two runs)
    attention  qkv blocks, then o_proj blocks (two K halves per 8 rows)

Seven GEMV tiles, 768-slot result slices (joined vector 5376):

    qkv       tiles 0-4 six query heads each, tile 5 query heads 30-31, key
              heads 0-1 and value heads 0-1 (all hub A needs besides the
              queries), tile 6 key heads 2-3 and value heads 2-3 (to hub B only)
    o_proj    2048 rows (320 x 4, 256 x 3), K = 4096 in two halves
    experts   the 8 picked experts x 6 groups of 128 intermediate rows = 48
              groups; tile t takes groups 7t..7t+6 (tile 6: 42..47). A group
              is the gate/up rows (32 blocks, as the dense engines stream an
              MLP group) and the down columns for all 2048 outputs (16 blocks
              of 128 rows x K 128), so each tile's down projection is local
              (a partial sum over its groups, reduced by the hub).

Buffers (each read below its 4 GiB offset limit, see probe_bigbuffer.py):

    attention  every layer's params + attention blocks, per layer per tile
    experts    four buffers of 12 layers: expert (L, e) at
               ((L % 12) * 128 + e) * EXPERT_BYTES of buffer L // 12,
               stored as 6 groups x 48 blocks
"""

import numpy as np
from ml_dtypes import bfloat16

import w4a8

HIDDEN = 2048
HEAD_DIM = 128
Q_HEADS = 32
KV_HEADS = 4
LAYERS = 48
EXPERTS = 128
TOPK = 8
MOE_INTER = 768
GROUP = 128
EGROUPS = MOE_INTER // GROUP                  # 6 groups of 128 rows per expert
GROUPS = TOPK * EGROUPS                       # 48 per token and layer
GEMV_TILES = 7
SLICE = 768
VECTOR = GEMV_TILES * SLICE                   # 5376
Q_ROWS, KV_ROWS = Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
QKV_ROWS = (768, 768, 768, 768, 768, 768, 512)
QKV_START = tuple(int(sum(QKV_ROWS[:t])) for t in range(GEMV_TILES))
OUT_ROWS = (320, 320, 320, 320, 256, 256, 256)
OUT_START = tuple(int(sum(OUT_ROWS[:t])) for t in range(GEMV_TILES))
BROWS = 8
BLOCK_BYTES = w4a8.block_bytes(HIDDEN, GROUP, BROWS)            # 8448
GU_BLOCKS = 32                                                  # gate/up blocks per group
DOWN_BLOCKS = HIDDEN // 128                                     # 16: 128 rows x K 128 each
GROUP_BLOCKS = GU_BLOCKS + DOWN_BLOCKS                          # 48
EXPERT_BLOCKS = EGROUPS * GROUP_BLOCKS                          # 288
EXPERT_BYTES = EXPERT_BLOCKS * BLOCK_BYTES                      # 2,433,024
LAYERS_PER_BUFFER = 12
EXPERT_BUFFERS = LAYERS // LAYERS_PER_BUFFER
EXPERT_BUFFER_BYTES = LAYERS_PER_BUFFER * EXPERTS * EXPERT_BYTES
TILE_GROUPS = tuple(tuple(range(7 * t, min(7 * t + 7, GROUPS))) for t in range(GEMV_TILES))

assert sum(QKV_ROWS) == Q_ROWS + 2 * KV_ROWS and all(r <= SLICE for r in QKV_ROWS)
assert sum(OUT_ROWS) == HIDDEN and all(r % 16 == 0 for r in OUT_ROWS)
assert 16 * w4a8.block_bytes(GROUP, GROUP, BROWS) == BLOCK_BYTES     # down block: 16 x (8 rows x 128)
assert EXPERT_BUFFER_BYTES < 2**32
assert sum(len(g) for g in TILE_GROUPS) == GROUPS

SUPPORTED = {"hidden_size": HIDDEN, "attention_heads": Q_HEADS, "kv_heads": KV_HEADS,
             "head_dim": HEAD_DIM, "layers": LAYERS, "experts": EXPERTS,
             "experts_per_token": TOPK, "moe_intermediate_size": MOE_INTER}


def supports(metadata):
    return all(metadata.get(k) == v for k, v in SUPPORTED.items())


# -- stream geometry -------------------------------------------------------------------
def attn_blocks(tile):
    """Blocks of one layer's attention part of a tile's stream (after the params)."""
    return QKV_ROWS[tile] // BROWS + 2 * OUT_ROWS[tile] // BROWS


def tile_runs(tile):
    """The tile's expert groups as runs [(slot, first group j, groups)]."""
    runs = []
    for G in TILE_GROUPS[tile]:
        slot, j = divmod(G, EGROUPS)
        if runs and runs[-1][0] == slot:
            runs[-1][2] += 1
        else:
            runs.append([slot, j, 1])
    return [tuple(r) for r in runs]


def attn_layout(layers=LAYERS):
    """Offsets in the attention buffer: params[layer][tile], attn[layer][tile]
    and the total size. Layer `layers` is a dummy whose attention blocks are
    all zero: the last dispatch (experts of the last layer) runs the same
    design as the others and its attention adds nothing."""
    params, attn, at = [], [], 0
    for layer in range(layers + 1):
        p, a = [], []
        for t in range(GEMV_TILES):
            p.append(at)
            at += BLOCK_BYTES
            a.append(at)
            at += attn_blocks(t) * BLOCK_BYTES
        params.append(p)
        attn.append(a)
    return params, attn, at


def expert_offset(layer, expert):
    """(buffer index, byte offset) of expert `expert` of `layer`."""
    return layer // LAYERS_PER_BUFFER, ((layer % LAYERS_PER_BUFFER) * EXPERTS + expert) * EXPERT_BYTES


def run_offsets(layer, experts):
    """Byte offsets of every tile's expert runs for the picked experts (slot
    order) of `layer`: [tile][run], all in buffer layer // 12."""
    out = []
    for t in range(GEMV_TILES):
        out.append([expert_offset(layer, int(experts[slot]))[1] + j * GROUP_BLOCKS * BLOCK_BYTES
                    for slot, j, _ in tile_runs(t)])
    return out


# -- packing -----------------------------------------------------------------------------
def _blocks(q, s, rows=BROWS):
    return w4a8.pack_blocks(q, np.asarray(s, np.float32).astype(bfloat16), GROUP, rows=rows)


def _param(values):
    b = np.zeros(BLOCK_BYTES, np.uint8)
    raw = np.ascontiguousarray(values).view(np.uint8)
    b[:raw.size] = raw
    return b


def params_block(w, layer):
    """[input gamma of layer | post gamma of layer-1] (final: [final gamma | post 47])."""
    g_in = w.final_norm() if layer == LAYERS else w.norm(layer, "input")
    g_post = w.norm(layer - 1, "post") if layer > 0 else np.zeros(HIDDEN, np.float32)
    return _param(np.concatenate([g_in, g_post]).astype(bfloat16))


def qkv_row_order():
    """Rows of the concatenated [q | k | v] projection in slice order (QKV_ROWS)."""
    k0, v0 = Q_ROWS, Q_ROWS + KV_ROWS
    head = lambda base, h: np.arange(base + h * HEAD_DIM, base + (h + 1) * HEAD_DIM)
    order = [np.arange(Q_ROWS)]                                      # q heads 0-31 (tiles 0-5)
    order += [head(k0, 0), head(k0, 1), head(v0, 0), head(v0, 1)]    # tile 5 after q 30-31
    order += [head(k0, 2), head(k0, 3), head(v0, 2), head(v0, 3)]    # tile 6
    return np.concatenate(order)


def attention_streams(w, layer):
    """Per tile: uint8 [attn_blocks(t) * BLOCK_BYTES] (qkv blocks, then o blocks
    with the two K halves of each 8 rows adjacent)."""
    q = [w.linear(w.attn(layer, p)) for p in "qkv"]
    order = qkv_row_order()
    qkv_q = np.concatenate([a for a, _ in q])[order]
    qkv_s = np.concatenate([s for _, s in q])[order]
    o_q, o_s = w.linear(w.attn(layer, "o"))                 # [2048, 4096], [2048, 32]
    half = HIDDEN
    streams = []
    for t in range(GEMV_TILES):
        rows = slice(QKV_START[t], QKV_START[t] + QKV_ROWS[t])
        parts = [_blocks(qkv_q[rows], qkv_s[rows])]
        orow = slice(OUT_START[t], OUT_START[t] + OUT_ROWS[t])
        lo = _blocks(o_q[orow, :half], o_s[orow, :half // GROUP])
        hi = _blocks(o_q[orow, half:], o_s[orow, half // GROUP:])
        parts.append(np.stack([lo, hi], axis=1).reshape(-1, BLOCK_BYTES))
        s = np.concatenate(parts)
        assert s.shape == (attn_blocks(t), BLOCK_BYTES), (layer, t, s.shape)
        streams.append(s.reshape(-1))
    return streams


def down_blocks_of(q, s):
    """Down columns of one group (q [2048, 128], s [2048, 1]) as 16 blocks of
    128 output rows: the 16 sub-blocks' int4 data (8 rows x K 128, 512 bytes
    each), then their BF16 scales (16 bytes each) -- sub-blocks at 528-byte
    strides would leave every other one 16-byte aligned, and the matrix-unit
    loads need 32."""
    sub = _blocks(q, s).reshape(DOWN_BLOCKS, 16, 528)
    return np.concatenate([sub[:, :, :512].reshape(DOWN_BLOCKS, -1),
                           sub[:, :, 512:].reshape(DOWN_BLOCKS, -1)], axis=1)


def unpack_down(blocks):
    """Inverse of down_blocks_of: (q [2048, 128], s BF16 [2048, 1])."""
    b = np.asarray(blocks, np.uint8).reshape(DOWN_BLOCKS, BLOCK_BYTES)
    sub = np.concatenate([b[:, :8192].reshape(DOWN_BLOCKS, 16, 512),
                          b[:, 8192:].reshape(DOWN_BLOCKS, 16, 16)], axis=2)
    return w4a8.unpack_blocks(sub.reshape(-1), GROUP, rows=BROWS)


def expert_block(w, layer, e):
    """uint8 [EXPERT_BYTES]: per group j of 128 intermediate rows, its gate/up
    blocks (per 16 rows: gate rows 0-7, 8-15, then up rows 0-7, 8-15) and its
    down blocks (down_blocks_of)."""
    gq, gs = w.linear(w.expert(layer, e, "gate"))          # [768, 2048], [768, 16]
    uq, us = w.linear(w.expert(layer, e, "up"))
    dq, ds = w.linear(w.expert(layer, e, "down"))          # [2048, 768], [2048, 6]
    parts = []
    for j in range(EGROUPS):
        sel_q, sel_s = [], []
        for it in range(8):
            r0 = j * GROUP + it * 16
            for mq, ms in ((gq, gs), (uq, us)):
                sel_q.append(mq[r0:r0 + 16])
                sel_s.append(ms[r0:r0 + 16])
        parts.append(_blocks(np.concatenate(sel_q), np.concatenate(sel_s)))           # 32 blocks
        cols = slice(j * GROUP, (j + 1) * GROUP)
        parts.append(down_blocks_of(dq[:, cols], ds[:, j:j + 1]))
    out = np.concatenate(parts)
    assert out.shape == (EXPERT_BLOCKS, BLOCK_BYTES)
    return out.reshape(-1)
