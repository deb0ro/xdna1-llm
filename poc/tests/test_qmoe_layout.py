"""The MoE packer (designs/qmoe_layout.py) against the checkpoint: blocks
unpacked back give the GPTQ int4 values and scales of the right rows/columns.
Needs the Qwen3-30B-A3B checkpoint (skipped without it); no NPU."""

from pathlib import Path

import numpy as np
import pytest
from ml_dtypes import bfloat16

import w4a8
from designs import qmoe_layout as L

MODEL = Path(__file__).resolve().parents[2] / "models" / "Qwen3-30B-A3B-GPTQ-Int4"
pytestmark = pytest.mark.skipif(not (MODEL / "model.safetensors").exists(), reason="no MoE checkpoint")


@pytest.fixture(scope="module")
def w():
    from moe_weights import MoEWeights
    return MoEWeights(MODEL)


def bf(s):
    return np.asarray(s, np.float32).astype(bfloat16)


def test_block_round_trip():
    rng = np.random.default_rng(0)
    for k in (128, 2048):
        q = rng.integers(-8, 8, (16, k)).astype(np.int8)
        s = bf(rng.random((16, k // 128)))
        q2, s2 = w4a8.unpack_blocks(w4a8.pack_blocks(q, s, 128, rows=8), k, rows=8)
        assert np.array_equal(q, q2) and np.array_equal(s.view(np.uint16), s2.view(np.uint16))


def test_expert_block(w):
    layer, e = 3, 77
    blob = L.expert_block(w, layer, e).reshape(L.EXPERT_BLOCKS, L.BLOCK_BYTES)
    gq, gs = w.linear(w.expert(layer, e, "gate"))
    uq, us = w.linear(w.expert(layer, e, "up"))
    dq, ds = w.linear(w.expert(layer, e, "down"))
    for j in range(L.EGROUPS):
        g = blob[j * L.GROUP_BLOCKS:(j + 1) * L.GROUP_BLOCKS]
        q, s = w4a8.unpack_blocks(g[:L.GU_BLOCKS], L.HIDDEN, rows=8)     # 256 rows
        for it in range(8):
            r0 = j * 128 + it * 16
            blk = slice(it * 32, it * 32 + 32)
            assert np.array_equal(q[blk][:16], gq[r0:r0 + 16]) and np.array_equal(q[blk][16:], uq[r0:r0 + 16])
            assert np.array_equal(s[blk][:16], bf(gs[r0:r0 + 16])) and np.array_equal(s[blk][16:], bf(us[r0:r0 + 16]))
        q, s = L.unpack_down(g[L.GU_BLOCKS:])                                   # 2048 rows x 128
        assert np.array_equal(q, dq[:, j * 128:(j + 1) * 128])
        assert np.array_equal(s[:, 0], bf(ds[:, j]))


def test_attention_streams(w):
    layer = 5
    streams = L.attention_streams(w, layer)
    parts = [w.linear(w.attn(layer, p)) for p in "qkv"]
    qkv_q = np.concatenate([a for a, _ in parts])[L.qkv_row_order()]
    o_q, o_s = w.linear(w.attn(layer, "o"))
    for t, st in enumerate(streams):
        blocks = st.reshape(-1, L.BLOCK_BYTES)
        nq = L.QKV_ROWS[t] // 8
        q, _ = w4a8.unpack_blocks(blocks[:nq], L.HIDDEN, rows=8)
        assert np.array_equal(q, qkv_q[L.QKV_START[t]:L.QKV_START[t] + L.QKV_ROWS[t]])
        o = blocks[nq:].reshape(-1, 2, L.BLOCK_BYTES)
        lo, slo = w4a8.unpack_blocks(o[:, 0], L.HIDDEN, rows=8)
        hi, shi = w4a8.unpack_blocks(o[:, 1], L.HIDDEN, rows=8)
        rows = slice(L.OUT_START[t], L.OUT_START[t] + L.OUT_ROWS[t])
        assert np.array_equal(np.concatenate([lo, hi], axis=1), o_q[rows])
        assert np.array_equal(np.concatenate([slo, shi], axis=1), bf(o_s[rows]))


def test_geometry():
    params, attn, total = L.attn_layout()
    assert total < 2**32 and len(params) == len(attn) == L.LAYERS + 1
    runs = [L.tile_runs(t) for t in range(L.GEMV_TILES)]
    assert all(len(r) <= 2 for r in runs)
    assert sum(n for r in runs for _, _, n in r) == L.GROUPS
    offs = L.run_offsets(13, list(range(8)))
    assert offs[0][0] == L.expert_offset(13, 0)[1]


def test_qkv_slots_match_the_hub():
    """Tile 5 = q30 q31 k0 k1 v0 v1 and tile 6 = k2 k3 v2 v3 (kernels/qmoe_hub.cc)."""
    order = L.qkv_row_order()
    head = lambda t, slot: order[L.QKV_START[t] + slot * 128] // 128   # global 128-row index
    q, k, v = 0, L.Q_HEADS, L.Q_HEADS + L.KV_HEADS
    assert [head(5, s) for s in range(6)] == [q + 30, q + 31, k, k + 1, v, v + 1]
    assert [head(6, s) for s in range(4)] == [k + 2, k + 3, v + 2, v + 3]
    assert sorted(order.tolist()) == list(range(L.Q_ROWS + 2 * L.KV_ROWS))
