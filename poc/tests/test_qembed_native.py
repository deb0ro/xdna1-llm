"""The native host functions (native/qembed_host, Rust) against the numpy
reference of qembed.py on random data. Skipped when the module is not built
(cd native/qembed_host && maturin develop --release)."""

import numpy as np
import pytest

import qembed as Q

native = pytest.importorskip("qembed_host")
T = 300
LENS, STARTS = [120, 100, 80], [0, 120, 220]


def bf(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    return dict(h=rng.standard_normal((T, 1024)).astype(np.float32),
                w=rng.standard_normal(1024).astype(np.float32),
                qkv=rng.standard_normal((T, 4096)).astype(np.float32),
                gu=rng.standard_normal((T, 6144)).astype(np.float32) * 4,
                w128=rng.standard_normal(128).astype(np.float32))


def test_rmsnorm_and_residual(data):
    out = np.zeros((T + 5, 1024), np.uint16)
    native.rmsnorm_bf16(data["h"], data["w"], out)
    assert rel(bf(out[:T]), Q.rmsnorm(data["h"], data["w"])) < 4e-3 and not out[T:].any()
    h, o = data["h"].copy(), data["h"][::-1].copy()
    native.add_rmsnorm_bf16(h, o, data["w"], out)
    ref = data["h"] + o
    assert np.allclose(h, ref) and rel(bf(out[:T]), Q.rmsnorm(ref, data["w"])) < 4e-3


def test_qk_norm_rope(data):
    pos = np.arange(T, dtype=np.float32)
    ang = pos[:, None] * (1.0 / Q.THETA ** (np.arange(0, 128, 2, dtype=np.float32) / 128))[None, :]
    cos, sin = np.cos(ang), np.sin(ang)
    q = np.empty((T, 2048), np.float32)
    k = np.empty((T, 1024), np.float32)
    native.qk_norm_rope(data["qkv"], data["w128"], data["w128"], np.ascontiguousarray(cos),
                        np.ascontiguousarray(sin), q, k)
    rq = Q._rope(Q.rmsnorm(data["qkv"][:, :2048].reshape(T, 16, 128), data["w128"]), cos[:, None], sin[:, None])
    rk = Q._rope(Q.rmsnorm(data["qkv"][:, 2048:3072].reshape(T, 8, 128), data["w128"]), cos[:, None], sin[:, None])
    assert rel(q, rq.reshape(T, -1)) < 1e-5 and rel(k, rk.reshape(T, -1)) < 1e-5


def test_attention_per_text(data):
    q = data["qkv"][:, :2048].copy()
    k = data["qkv"][:, 2048:3072].copy()
    out = np.zeros((T, 2048), np.uint16)
    native.attention_bf16(q, k, data["qkv"], STARTS, LENS, out)
    ref = np.concatenate([Q._attention(q.reshape(T, 16, 128)[s:s + n], k.reshape(T, 8, 128)[s:s + n],
                                       data["qkv"][:, 3072:].reshape(T, 8, 128)[s:s + n]).reshape(n, -1)
                          for s, n in zip(STARTS, LENS)])
    assert rel(bf(out), ref) < 4e-3


def test_silu_mul_and_add(data):
    out = np.zeros((T, 3072), np.uint16)
    native.silu_mul_bf16(data["gu"], out)
    x = data["gu"][:, :3072]
    assert rel(bf(out), x / (1 + np.exp(-x)) * data["gu"][:, 3072:]) < 4e-3
    h = data["h"].copy()
    native.add_inplace(h, data["h"])
    assert np.allclose(h, 2 * data["h"])


def test_shape_errors_are_reported(data):
    with pytest.raises(ValueError):
        native.rmsnorm_bf16(data["h"], data["w"][:10], np.zeros((T, 1024), np.uint16))
    with pytest.raises(ValueError):
        native.attention_bf16(data["qkv"][:, :2048].copy(), data["qkv"][:, 2048:3072].copy(), data["qkv"],
                              [0], [T + 1], np.zeros((T, 2048), np.uint16))
