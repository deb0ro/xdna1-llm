"""kv_layout.KVLayout against an independent statement of every cache layout:
round trips across chunk borders, and each element at the offset the hub
kernels read it from."""

import types

import numpy as np
import pytest
from ml_dtypes import bfloat16

from kv_layout import KVLayout

L, KV, D, C, N = 2, 2, 128, 32, 4
CE = C * D
HEADER = 2 * 2 * CE


def design(**flags):
    return types.SimpleNamespace(HEADER_REGION=HEADER, CHUNK=C, CHUNK_ELEMS=CE, **flags)


LAYOUTS = {
    "separate": design(),
    "interleaved": design(KV_INTERLEAVED=True),
    "interleaved_tiled": design(KV_INTERLEAVED=True, KV_TILED=True),
    "layer_chunk_head_tiled": design(KV_LAYOUT="layer_chunk_head", KV_TILED=True),
}
LAYOUTS_4 = {"layer_pass_chunk_hub_tiled": design(KV_LAYOUT="layer_pass_chunk_hub", KV_TILED=True)}


def chunk_base(qe, l, h, c, which):
    """Offset of the K (which=0) or V (1) chunk c of (layer l, KV head h)."""
    if getattr(qe, "KV_LAYOUT", "") == "layer_chunk_head":
        return HEADER + (((l * N + c) * KV + h) * 2 + which) * CE
    if getattr(qe, "KV_INTERLEAVED", False):
        return HEADER + (((l * KV + h) * N + c) * 2 + which) * CE
    return HEADER + (((l * KV + h) * 2 + which) * N + c) * CE


def in_chunk(qe, t, d, which):
    """Offset inside a chunk of position t, dimension d."""
    if not getattr(qe, "KV_TILED", False):
        return d * C + t if which == 0 else t * D + d          # Kt[d][t], V[t][d]
    if which == 0:  # [16 d-blocks][8 t-blocks][8 d][4 t]
        return ((d // 8) * 8 + t // 4) * 32 + (d % 8) * 4 + t % 4
    return ((t // 8) * 32 + d // 4) * 32 + (t % 8) * 4 + d % 4  # [4 t-blocks][32 d-blocks][8 t][4 d]


def buffer():
    return np.zeros(HEADER + L * KV * 2 * N * CE + 7, bfloat16)[:HEADER + L * KV * 2 * N * CE]


def rand(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape).astype(bfloat16).astype(np.float32)


@pytest.mark.parametrize("name", LAYOUTS)
def test_offsets(name):
    qe = LAYOUTS[name]
    host = buffer()
    kv = KVLayout(host, qe, L, KV, D, N)
    count = N * C
    k, v = rand((L, KV, count, D), 1), rand((L, KV, count, D), 2)
    kv.write(0, k, v)
    for l, h, t in [(0, 0, 0), (1, 1, 31), (0, 1, 32), (1, 0, 33), (1, 1, count - 1), (0, 0, 77)]:
        c, tt = divmod(t, C)
        d = np.arange(D)
        np.testing.assert_array_equal(
            host[chunk_base(qe, l, h, c, 0) + in_chunk(qe, tt, d, 0)].astype(np.float32), k[l, h, t])
        np.testing.assert_array_equal(
            host[chunk_base(qe, l, h, c, 1) + in_chunk(qe, tt, d, 1)].astype(np.float32), v[l, h, t])
    assert not host[:HEADER].any(), "the header region must stay untouched"


@pytest.mark.parametrize("name", LAYOUTS)
def test_round_trip_across_chunks(name):
    host = buffer()
    kv = KVLayout(host, LAYOUTS[name], L, KV, D, N)
    k, v = rand((L, KV, 77, D), 3), rand((L, KV, 77, D), 4)
    kv.write(0, k[:, :, :30], v[:, :, :30])
    kv.write(30, k[:, :, 30:], v[:, :, 30:])       # a second segment crossing two chunk borders
    k2, v2 = kv.read(77)
    np.testing.assert_array_equal(k2, k)
    np.testing.assert_array_equal(v2, v)


@pytest.mark.parametrize("name", LAYOUTS)
def test_put_matches_write(name):
    a, b = buffer(), buffer()
    ka, kb = KVLayout(a, LAYOUTS[name], L, KV, D, N), KVLayout(b, LAYOUTS[name], L, KV, D, N)
    k, v = rand((L, KV, 40, D), 5), rand((L, KV, 40, D), 6)
    ka.write(0, k, v)
    for t in range(40):
        kb.put(t, k[:, :, t].astype(bfloat16), v[:, :, t].astype(bfloat16))
    np.testing.assert_array_equal(a.view(np.uint16), b.view(np.uint16))


def test_real_designs_match_their_declared_layout():
    """The engines' own constants select the layouts tested above."""
    pytest.importorskip("aie")
    from designs import q3h2_engine, q15h2_engine, q15w4_engine
    for qe in (q3h2_engine, q15h2_engine):
        assert qe.KV_LAYOUT == "layer_chunk_head" and qe.KV_TILED and qe.CHUNK == C
    assert q15w4_engine.KV_INTERLEAVED and q15w4_engine.CHUNK == C


def test_moe_layout_offsets():
    """Four KV heads on two hubs: [layer][pass][chunk][hub][K | V], head = 2 hub + pass."""
    qe = LAYOUTS_4["layer_pass_chunk_hub_tiled"]
    kv4 = 4
    host = np.zeros(HEADER + L * kv4 * 2 * N * CE, bfloat16)
    lay = KVLayout(host, qe, L, kv4, D, N)
    k, v = rand((L, kv4, N * C, D), 7), rand((L, kv4, N * C, D), 8)
    lay.write(0, k, v)
    for l, h, t in [(0, 0, 0), (1, 3, 33), (0, 2, 77), (1, 1, 127)]:
        c, tt = divmod(t, C)
        hub, pas = divmod(h, 2)
        base = HEADER + (((l * 2 + pas) * N + c) * 2 + hub) * 2 * CE
        d = np.arange(D)
        np.testing.assert_array_equal(host[base + in_chunk(qe, tt, d, 0)].astype(np.float32), k[l, h, t])
        np.testing.assert_array_equal(host[base + CE + in_chunk(qe, tt, d, 1)].astype(np.float32), v[l, h, t])
    k2, v2 = lay.read(N * C)
    np.testing.assert_array_equal(k2, k)
    np.testing.assert_array_equal(v2, v)
