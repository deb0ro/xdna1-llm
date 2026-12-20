"""Host views of the K/V cache region of the Qwen NPU engines' cache buffer.

K chunks are Kt[128 dims][32 positions], V chunks V[32 positions][128 dims].
Per (layer, KV head) the design module selects the chunk order:

- default: all K chunks, then all V chunks;
- ``KV_INTERLEAVED`` (W4A8 one-hub engines): K0, V0, K1, V1, ...;
- ``KV_LAYOUT = "layer_chunk_head"`` (two-hub engines): [layer][chunk]
  [KV head][K | V], so each hub's pair of a chunk is contiguous;
- ``KV_LAYOUT = "layer_pass_chunk_hub"`` (MoE engine, four KV heads on two
  hubs): [layer][pass][chunk][hub][K | V] with head = 2 hub + pass, so the
  cache streams KV heads 0/2 for every chunk, then 1/3.

With ``KV_TILED`` the elements of a chunk are in the matrix-unit tile order
of kernels/q15_hub_online.cc: a K chunk as [16 d-blocks][8 t-blocks][8 d]
[4 t], a V chunk as [4 t-blocks][32 d-blocks][8 t][4 d].

Pure NumPy (no device): tests/test_kv_layout.py checks it without the NPU.
"""

import numpy as np
from ml_dtypes import bfloat16


class KVLayout:
    def __init__(self, host, qe, layers, kv_heads, head_dim, max_chunks):
        """host: the whole cache buffer (header region first); qe: the design
        module (HEADER_REGION, CHUNK, CHUNK_ELEMS and the layout flags)."""
        L, KV, D, n = layers, kv_heads, head_dim, max_chunks
        self.chunk, self.layers, self.kv_heads, self.head_dim = qe.CHUNK, L, KV, D
        region = host[qe.HEADER_REGION:qe.HEADER_REGION + L * KV * 2 * n * qe.CHUNK_ELEMS]
        # head axes of the views: (KV,), or (hub, pass) for the MoE layout,
        # whose heads are not evenly strided (head = 2 hub + pass)
        self.heads = (KV,)
        if getattr(qe, "KV_LAYOUT", "") == "layer_pass_chunk_hub":
            assert KV == 4
            flat = region.reshape(L, 2, n, 2, 2, qe.CHUNK_ELEMS)       # layer, pass, chunk, hub, K|V
            k = flat[:, :, :, :, 0].transpose(0, 3, 1, 2, 4)            # layer, hub, pass, chunk
            v = flat[:, :, :, :, 1].transpose(0, 3, 1, 2, 4)
            self.heads = (2, 2)
        elif getattr(qe, "KV_LAYOUT", "") == "layer_chunk_head":
            flat = region.reshape(L, n, KV, 2, qe.CHUNK_ELEMS)
            k = flat[:, :, :, 0].transpose(0, 2, 1, 3)
            v = flat[:, :, :, 1].transpose(0, 2, 1, 3)
        elif getattr(qe, "KV_INTERLEAVED", False):
            flat = region.reshape(L, KV, n, 2, qe.CHUNK_ELEMS)
            k, v = flat[:, :, :, 0], flat[:, :, :, 1]
        else:
            flat = region.reshape(L, KV, 2, n, qe.CHUNK_ELEMS)
            k, v = flat[:, :, 0], flat[:, :, 1]
        hs = self.heads
        self._all = (slice(None),) * (1 + len(hs))       # layer and head axes
        self.tiled = getattr(qe, "KV_TILED", False)
        if self.tiled:
            assert qe.CHUNK == 32 and D == 128, "tile order is defined for 32 x 128 chunks"
            # views ordered (..., d-block, d, t-block, t) and (..., t-block, t, d-block, d)
            nk = len(hs) + 2
            perm = tuple(range(nk)) + (nk, nk + 2, nk + 1, nk + 3)
            self.k = k.reshape(L, *hs, n, 16, 8, 8, 4).transpose(perm)
            self.v = v.reshape(L, *hs, n, 4, 32, 8, 4).transpose(perm)
        else:
            assert len(hs) == 1
            self.k = k.reshape(L, KV, n, D, qe.CHUNK)
            self.v = v.reshape(L, KV, n, qe.CHUNK, D)
        assert np.shares_memory(self.k, host) and np.shares_memory(self.v, host)

    def put(self, position, keys, values):
        """K and V [layers, KV heads, head_dim] of one position."""
        c, t = divmod(position, self.chunk)
        L = keys.shape[0]
        if self.tiled:
            self.k[self._all + (c, slice(None), slice(None), t // 4, t % 4)] = keys.reshape(L, *self.heads, 16, 8)
            self.v[self._all + (c, t // 8, t % 8)] = values.reshape(L, *self.heads, 32, 4)
        else:
            self.k[:, :, c, :, t] = keys
            self.v[:, :, c, t, :] = values

    def read(self, count):
        """K and V [layers, KV heads, count, head_dim] (FP32) of positions 0..count-1."""
        C, L, KV, D = self.chunk, self.layers, self.kv_heads, self.head_dim
        nc = -(-count // C)
        k = self.k[self._all + (slice(0, nc),)]
        v = self.v[self._all + (slice(0, nc),)]
        nk = len(self.heads) + 2
        if self.tiled:  # (..., d-block, d, t-block, t) -> positions x dims
            k = k.transpose(tuple(range(nk)) + (nk + 2, nk + 3, nk, nk + 1))
        else:
            k = k.transpose(0, 1, 2, 4, 3)
        k = k.reshape(L, KV, nc * C, D)
        v = v.reshape(L, KV, nc * C, D)
        return k[:, :, :count].astype(np.float32), v[:, :, :count].astype(np.float32)

    def write(self, start, keys, values):
        """K and V [layers, KV heads, T, head_dim] of positions start..start+T-1."""
        T = keys.shape[2]
        keys = np.asarray(keys).astype(bfloat16)
        values = np.asarray(values).astype(bfloat16)
        if self.tiled:
            for a in range(T):
                self.put(start + a, keys[:, :, a], values[:, :, a])
            return
        C, pos = self.chunk, start
        while pos < start + T:
            c, t = divmod(pos, C)
            n = min(C - t, start + T - pos)
            a = pos - start
            self.k[:, :, c, :, t:t + n] = keys[:, :, a:a + n].transpose(0, 1, 3, 2)
            self.v[:, :, c, t:t + n, :] = values[:, :, a:a + n]
            pos += n
