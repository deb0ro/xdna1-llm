"""Host side of the W4A8 GEMV format (kernels/w4a8_gemv.cc).

quantize_weights  symmetric int4 per (row, group of G columns), BF16 scales
pack_blocks       16-row blocks: int4 B tiles [group][16-col chunk][row half]
                  (16x8, element (k, n) at k*8+n, two per byte) + BF16 scales
reference_gemv    the kernel's arithmetic in NumPy (int8 activations per
                  group, int32 dots, FP32 scaling), for bit-level checks
"""

import numpy as np
from ml_dtypes import bfloat16

ROWS = 16


def block_bytes(k, group=128, rows=ROWS):
    return rows * k // 2 + (k // group) * rows * 2


def quantize_weights(w, group=128):
    """w [R, K] -> (q int8 in [-8, 7] [R, K], scales BF16 [R, K/G])."""
    w = np.asarray(w, np.float32)
    r, k = w.shape
    wg = w.reshape(r, k // group, group)
    s = (np.abs(wg).max(axis=2) / 7.0).astype(bfloat16)
    s[s == 0] = bfloat16(1.0)
    sf = s.astype(np.float32)[:, :, None]
    q = np.clip(np.rint(wg / sf), -8, 7).astype(np.int8)
    return q.reshape(r, k), s


def pack_blocks(q, s, group=128, nibble_low_first=True, rows=ROWS):
    """(q [R, K], s [R, K/G]) -> uint8 [R/rows, block_bytes]; rows = 8 or 16."""
    r, k = q.shape
    ng, ch = k // group, group // 16
    assert r % rows == 0
    nb = r // rows
    # [blocks, half, n(8 rows), groups, chunks, k(16)] -> [blocks, groups, chunks, half, k, n]
    t = q.reshape(nb, rows // 8, 8, ng, ch, 16).transpose(0, 3, 4, 1, 5, 2)
    e = (t.reshape(nb, -1).astype(np.int16) & 0xF).astype(np.uint8)
    lo, hi = (e[:, 0::2], e[:, 1::2]) if nibble_low_first else (e[:, 1::2], e[:, 0::2])
    packed = lo | (hi << 4)
    scales = s.reshape(nb, rows, ng).transpose(0, 2, 1).reshape(nb, -1)
    return np.concatenate([packed, np.ascontiguousarray(scales).view(np.uint8)], axis=1)


def unpack_blocks(blocks, k, group=128, rows=ROWS):
    """Inverse of pack_blocks: uint8 [N, block_bytes] -> (q int8 [N*rows, K],
    s BF16 [N*rows, K/G])."""
    blocks = np.asarray(blocks, np.uint8).reshape(-1, block_bytes(k, group, rows))
    nb = blocks.shape[0]
    ng, ch = k // group, group // 16
    packed = blocks[:, :rows * k // 2]
    e = np.empty((nb, rows * k), np.uint8)
    e[:, 0::2], e[:, 1::2] = packed & 0xF, packed >> 4
    q = e.astype(np.int8)
    q[q > 7] -= 16
    q = q.reshape(nb, ng, ch, rows // 8, 16, 8).transpose(0, 3, 5, 1, 2, 4).reshape(nb * rows, k)
    s = np.ascontiguousarray(blocks[:, rows * k // 2:]).view(bfloat16)
    s = s.reshape(nb, ng, rows).transpose(0, 2, 1).reshape(nb * rows, ng)
    return q, s


def quantize_act(x, group=128):
    """The kernel's activation quantization: int8 and FP32 scale per group."""
    x = np.asarray(x, bfloat16).astype(np.float32)
    xg = x.reshape(-1, group)
    mx = np.abs(xg).max(axis=1).astype(np.float32)
    mx[~(mx > 0)] = 1.0
    inv = (np.float32(127.0) / mx).astype(np.float32)
    q = np.clip(np.rint((xg * inv[:, None]).astype(np.float32)), -128, 127).astype(np.int8)
    return q.reshape(-1), (mx / np.float32(127.0)).astype(np.float32)


def reference_gemv(q, s, x, group=128):
    """FP32 result of the kernel for all rows (before the final BF16 rounding)."""
    xq, sx = quantize_act(x, group)
    r, k = q.shape
    dots = np.einsum("rgk,gk->rg", q.reshape(r, k // group, group).astype(np.int64),
                     xq.reshape(k // group, group).astype(np.int64)).astype(np.float32)
    scale = (sx[None, :] * s.astype(np.float32)).astype(np.float32)
    return (dots * scale).astype(np.float32).sum(axis=1, dtype=np.float32)
