"""Host side of the row-split SmolLM decoder engine (designs/engine.py).

Adapted from hawkpoint-npu-llm runtime/engine.py (Apache-2.0 WITH
LLVM-exception). One call to ``step`` runs all 30 decoder layers plus the
final RMSNorm for one token in a single NPU dispatch; the host appends the
new K/V rows the hub tile returns to the cache buffer.
"""

import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))

import aie.iron as iron  # noqa: E402
from aie.iron.device import from_name  # noqa: E402
from aie.utils.hostruntime import set_current_device  # noqa: E402

from designs.engine import KERNEL_HASH, decoder_engine  # noqa: E402
from designs.engine_layout import (  # noqa: E402
    CACHE_HEAD, CONTEXT, HEAD_DIM, HEADER_HIDDEN, HIDDEN, KV_HEADS, KV_NEW,
    cache_elements, pack_weights, supports,
)


PACKED_DIR = Path(__file__).resolve().parents[1] / "cache" / "packed"
PACKED_FORMAT = 2


def _packed_cache(weights, layout, layers, nbytes):
    """File for a packed weight buffer, keyed by the checkpoint (cache_id.py),
    the sources of the layout and of every local module it uses (so a packer
    behind a re-exporting layout counts too), the weight reader, the layout's
    settings and the size; None if the checkpoint has no directory."""
    import cache_id
    root = getattr(weights, "root", None)
    if root is None:
        return None
    k = cache_id.key(PACKED_FORMAT, cache_id.checkpoint_id(root),
                     cache_id.module_fingerprint(layout, weights), layers, nbytes)
    return PACKED_DIR / f"{Path(root).name}_{k}.bin"


class NPUDecoderEngine:
    """All decoder layers + final RMSNorm for one token per NPU dispatch."""

    context = CONTEXT

    def __init__(self, weights):
        if not supports(weights.metadata):
            raise ValueError("the decoder engine supports SmolLM 135M layouts only")
        set_current_device(from_name("npu", n_cols=4))
        self.layers = int(weights.metadata["layers"])
        self.rope_inv_freq = np.asarray(weights.rope_inv_freq(), dtype=np.float32)
        self.weights = iron.tensor(pack_weights(weights, self.layers), dtype=bfloat16, device="npu")
        self.cache = iron.zeros(cache_elements(self.layers), dtype=bfloat16, device="npu")
        self.kv_new = iron.zeros(self.layers * KV_NEW, dtype=bfloat16, device="npu")
        self.hidden = iron.zeros(HIDDEN, dtype=bfloat16, device="npu")
        # Host view of the cache: [header][layer][kv head][K 64x64 | V 64x64].
        self._cache_host = self.cache.data
        self._layers_view = self._cache_host[CACHE_HEAD:].reshape(
            self.layers, KV_HEADS, 2, CONTEXT, HEAD_DIM)

    def reset(self):
        self._cache_host.fill(0)

    def _write_header(self, embedding, position):
        angle = np.float32(position) * self.rope_inv_freq
        header = self._cache_host[:CACHE_HEAD]
        header[:32] = np.cos(angle).astype(bfloat16)
        header[32:64] = np.sin(angle).astype(bfloat16)
        header[64] = bfloat16(position)
        header[65] = bfloat16(0.0)
        header[HEADER_HIDDEN:HEADER_HIDDEN + HIDDEN] = embedding

    def step(self, embedding, position):
        """Run every layer for one token; return the final-RMSNorm output (BF16)."""
        if not 0 <= position < CONTEXT:
            raise ValueError(f"position {position} outside the {CONTEXT}-token context")
        self._write_header(embedding, position)
        self.cache._sync_to_device()
        decoder_engine(self.weights, self.cache, self.kv_new, self.hidden, layers=self.layers,
                       kernels=KERNEL_HASH)
        new = self.kv_new.numpy().reshape(self.layers, KV_HEADS, 2, HEAD_DIM)
        self._layers_view[:, :, :, position, :] = new
        return self.hidden.numpy()


class NPULongEngine:
    """Long-context engine (designs/engine_long.py): the K/V cache is streamed
    to the hub in 64-position chunks. Designs are compiled per power-of-two
    chunk count ("bucket"), so a step only streams the chunks it needs."""

    def __init__(self, weights, max_context=1024):
        from designs import engine_long as el
        if not supports(weights.metadata):
            raise ValueError("the decoder engine supports SmolLM 135M layouts only")
        n = max_context // el.CHUNK
        if n < 1 or max_context % el.CHUNK or n & (n - 1) or max_context > 1024:
            raise ValueError("max_context must be 64 x a power of two, at most 1024")
        set_current_device(from_name("npu", n_cols=4))
        self.el = el
        self.context = max_context
        self.max_chunks = max_context // el.CHUNK
        self.buckets = [1 << i for i in range(self.max_chunks.bit_length())]
        self.layers = int(weights.metadata["layers"])
        self.rope_inv_freq = np.asarray(weights.rope_inv_freq(), dtype=np.float32)
        self.weights = iron.tensor(pack_weights(weights, self.layers), dtype=bfloat16, device="npu")
        self.cache = iron.zeros(el.cache_elements(self.layers, self.max_chunks),
                                dtype=bfloat16, device="npu")
        self.kv_new = iron.zeros(self.layers * KV_NEW, dtype=bfloat16, device="npu")
        self.hidden = iron.zeros(HIDDEN, dtype=bfloat16, device="npu")
        host = self.cache.data
        self._header = host[:el.HEADER]
        self._header_u16 = self._header.view(np.uint16)
        # [layer][kv head][K|V][chunk][64][64]
        self._pairs = host[el.HEADER_REGION:].reshape(
            self.layers, KV_HEADS, 2, self.max_chunks, el.CHUNK, HEAD_DIM)
        self._host = host

    def reset(self):
        self._host.fill(0)

    def bucket(self, position):
        need = position // self.el.CHUNK + 1
        return next(b for b in self.buckets if b >= need)

    def warmup(self):
        """Compile/load every bucket's design once (first use JIT-compiles)."""
        for b in self.buckets:
            self.step(np.zeros(HIDDEN, bfloat16), b * self.el.CHUNK - 1)
        self.reset()

    def step(self, embedding, position):
        if not 0 <= position < self.context:
            raise ValueError(f"position {position} outside the {self.context}-token context")
        angle = np.float32(position) * self.rope_inv_freq
        self._header[:32] = np.cos(angle).astype(bfloat16)
        self._header[32:64] = np.sin(angle).astype(bfloat16)
        self._header_u16[64] = position
        self._header[128:128 + HIDDEN] = embedding
        self.cache._sync_to_device()
        self.el.decoder_engine_long(
            self.weights, self.cache, self.kv_new, self.hidden,
            layers=self.layers, chunks=self.bucket(position), max_chunks=self.max_chunks,
            kernels=self.el.KERNEL_HASH)
        new = self.kv_new.numpy().reshape(self.layers, KV_HEADS, 2, HEAD_DIM)
        c, t = divmod(position, self.el.CHUNK)
        self._pairs[:, :, 0, c, :, t] = new[:, :, 0, :]   # K transposed: Kt[dim][pos]
        self._pairs[:, :, 1, c, t, :] = new[:, :, 1, :]   # V: V[pos][dim]
        return self.hidden.numpy()

    # -- K/V hand-off (GPU prefill) --------------------------------------------
    def read_kv(self, count):
        """Cached keys/values of positions 0..count-1 as FP32 [L, KV, count, 64]."""
        nc = -(-count // self.el.CHUNK)
        L = self.layers
        k = self._pairs[:, :, 0, :nc].transpose(0, 1, 2, 4, 3).reshape(L, KV_HEADS, nc * 64, HEAD_DIM)
        v = self._pairs[:, :, 1, :nc].reshape(L, KV_HEADS, nc * 64, HEAD_DIM)
        return k[:, :, :count].astype(np.float32), v[:, :, :count].astype(np.float32)

    def write_kv(self, start, keys, values):
        """Store keys/values [L, KV, T, 64] (RoPE already applied to keys) for
        positions start..start+T-1 in the chunked cache layout."""
        T = keys.shape[2]
        if start + T > self.context:
            raise ValueError("K/V hand-off exceeds the context window")
        keys = np.asarray(keys).astype(bfloat16)
        values = np.asarray(values).astype(bfloat16)
        pos = start
        while pos < start + T:
            c, t = divmod(pos, self.el.CHUNK)
            n = min(self.el.CHUNK - t, start + T - pos)
            a = pos - start
            self._pairs[:, :, 0, c, :, t:t + n] = keys[:, :, a:a + n].transpose(0, 1, 3, 2)
            self._pairs[:, :, 1, c, t:t + n, :] = values[:, :, a:a + n]
            pos += n


def _split3(values):
    """FP32 values as three BF16 parts whose sum carries every mantissa bit."""
    values = np.asarray(values, dtype=np.float32)
    hi = values.astype(bfloat16)
    rest = values - hi.astype(np.float32)
    mid = rest.astype(bfloat16)
    lo = (rest - mid.astype(np.float32)).astype(bfloat16)
    return hi, mid, lo


class QwenNPUEngine:
    """Qwen2.5-0.5B: all 24 layers, final RMSNorm and the 151,936-row LM head in
    one NPU dispatch (designs/qwen_engine.py, adapted from hawkpoint-npu-llm
    runtime/qwen_engine.py). 64-token context."""

    def __init__(self, weights):
        from designs import qwen_engine_layout as ql
        from designs.qwen_engine import KERNEL_HASH, qwen_engine
        if not ql.supports(weights.metadata):
            raise ValueError("the Qwen engine supports Qwen2.5 0.5B layouts only")
        set_current_device(from_name("npu", n_cols=4))
        self.ql, self._run, self._kernels = ql, qwen_engine, KERNEL_HASH
        self.context = ql.CONTEXT
        self.layers = int(weights.metadata["layers"])
        self.rope_inv_freq = np.asarray(weights.rope_inv_freq(), np.float32)
        self.weights = iron.tensor(ql.pack_weights(weights, self.layers), dtype=bfloat16, device="npu")
        self.cache = iron.zeros(ql.cache_elements(self.layers), dtype=bfloat16, device="npu")
        self.kv_new = iron.zeros(self.layers * ql.KV_NEW, dtype=bfloat16, device="npu")
        self.logits = iron.zeros(ql.VOCAB, dtype=np.float32, device="npu")
        self._host = self.cache.data
        self._layers_view = self._host[ql.CACHE_HEAD:].reshape(
            self.layers, ql.KV_HEADS, 2, ql.CONTEXT, ql.HEAD_DIM)

    def reset(self):
        self._host.fill(0)

    def step(self, embedding, position, logits=True):
        """One token through every layer; FP32 logits, or None with logits=False
        (prefill positions: the dispatch stops before the LM head)."""
        ql = self.ql
        if not 0 <= position < self.context:
            raise ValueError(f"position {position} outside the {self.context}-token context")
        angle = np.float32(position) * self.rope_inv_freq
        header = self._host[:ql.CACHE_HEAD]
        for base, values in ((ql.HEADER_COS, np.cos(angle)), (ql.HEADER_SIN, np.sin(angle))):
            for i, part in enumerate(_split3(values)):
                header[base + i * 32:base + (i + 1) * 32] = part
        header[ql.HEADER_POSITION] = bfloat16(position)
        header[ql.HEADER_HIDDEN:ql.HEADER_HIDDEN + ql.HIDDEN] = embedding
        self.cache._sync_to_device()
        self._run(self.weights, self.cache, self.kv_new, self.logits,
                  layers=self.layers, lm_head=bool(logits), kernels=self._kernels)
        new = self.kv_new.numpy().reshape(self.layers, ql.KV_HEADS, 2, ql.HEAD_DIM)
        self._layers_view[:, :, :, position, :] = new
        return np.array(self.logits.numpy(), copy=True) if logits else None

    # -- K/V hand-off (GPU prefill); cache layout [layer][kv head][K|V][pos][dim]
    def read_kv(self, count):
        v = self._layers_view[:, :, :, :count, :].astype(np.float32)
        return v[:, :, 0], v[:, :, 1]

    def write_kv(self, start, keys, values):
        T = keys.shape[2]
        if start + T > self.context:
            raise ValueError("K/V hand-off exceeds the context window")
        self._layers_view[:, :, 0, start:start + T, :] = np.asarray(keys).astype(bfloat16)
        self._layers_view[:, :, 1, start:start + T, :] = np.asarray(values).astype(bfloat16)


class QwenLongEngine:
    """Qwen2.5-0.5B with the chunked K/V cache (designs/qwen_engine_long.py):
    context up to 512, one design per power-of-two chunk count. With
    npu_head=True every step returns FP32 logits (LM head on the NPU); with
    npu_head=False it returns the final-RMSNorm hidden state (BF16) for an LM
    head elsewhere."""

    def __init__(self, weights, max_context=512, npu_head=True):
        from designs import qwen_engine_layout as ql
        from designs import qwen_engine_long as qe
        if not ql.supports(weights.metadata):
            raise ValueError("the Qwen engine supports Qwen2.5 0.5B layouts only")
        n = max_context // qe.CHUNK
        if n < 1 or max_context % qe.CHUNK or n & (n - 1) or max_context > 512:
            raise ValueError("max_context must be 64 x a power of two, at most 512")
        set_current_device(from_name("npu", n_cols=4))
        self.ql, self.qe = ql, qe
        self.context, self.max_chunks = max_context, n
        # At most five chunk-count buckets (one NPU design and hardware context
        # each): the smallest ones are dropped for long contexts.
        self.buckets = [1 << i for i in range(n.bit_length())][-5:]
        self.layers = int(weights.metadata["layers"])
        self.rope_inv_freq = np.asarray(weights.rope_inv_freq(), np.float32)
        self.weights = iron.tensor(ql.pack_weights(weights, self.layers), dtype=bfloat16, device="npu")
        self.cache = iron.zeros(qe.cache_elements(self.layers, n), dtype=bfloat16, device="npu")
        self.kv_new = iron.zeros(self.layers * ql.KV_NEW, dtype=bfloat16, device="npu")
        self.npu_head = npu_head
        self.logits = (iron.zeros(ql.VOCAB, dtype=np.float32, device="npu") if npu_head
                       else iron.zeros(ql.HIDDEN, dtype=bfloat16, device="npu"))
        host = self.cache.data
        self._host = host
        self._header = host[:qe.HEADER_REGION]
        self._header_u16 = self._header.view(np.uint16)
        self._pairs = host[qe.HEADER_REGION:].reshape(
            self.layers, ql.KV_HEADS, 2, n, qe.CHUNK, ql.HEAD_DIM)

    def reset(self):
        self._host.fill(0)

    def bucket(self, position):
        need = position // self.qe.CHUNK + 1
        return next(b for b in self.buckets if b >= need)

    def warmup(self):
        for b in self.buckets:
            self.step(np.zeros(self.ql.HIDDEN, bfloat16), b * self.qe.CHUNK - 1)
        self.reset()

    def step(self, embedding, position, logits=True):
        """One token through every layer: FP32 logits (npu_head) or the normed
        BF16 hidden state. With logits=False nothing is returned (the dispatch
        is the same; ``logits`` exists for interface compatibility)."""
        ql = self.ql
        if not 0 <= position < self.context:
            raise ValueError(f"position {position} outside the {self.context}-token context")
        angle = np.float32(position) * self.rope_inv_freq
        for base, values in ((ql.HEADER_COS, np.cos(angle)), (ql.HEADER_SIN, np.sin(angle))):
            for i, part in enumerate(_split3(values)):
                self._header[base + i * 32:base + (i + 1) * 32] = part
        self._header_u16[ql.HEADER_POSITION] = position
        self._header[ql.HEADER_HIDDEN:ql.HEADER_HIDDEN + ql.HIDDEN] = embedding
        self.cache._sync_to_device()
        self.qe.qwen_engine_long(self.weights, self.cache, self.kv_new, self.logits,
                                 layers=self.layers, chunks=self.bucket(position),
                                 max_chunks=self.max_chunks, npu_head=self.npu_head,
                                 kernels=self.qe.KERNEL_HASH)
        new = self.kv_new.numpy().reshape(self.layers, ql.KV_HEADS, 2, ql.HEAD_DIM)
        c, t = divmod(position, self.qe.CHUNK)
        self._pairs[:, :, 0, c, :, t] = new[:, :, 0, :]   # K transposed: Kt[dim][pos]
        self._pairs[:, :, 1, c, t, :] = new[:, :, 1, :]   # V: V[pos][dim]
        return np.array(self.logits.numpy(), copy=True) if logits else None

    def read_kv(self, count):
        nc = -(-count // self.qe.CHUNK)
        L, KV, D = self.layers, self.ql.KV_HEADS, self.ql.HEAD_DIM
        k = self._pairs[:, :, 0, :nc].transpose(0, 1, 2, 4, 3).reshape(L, KV, nc * 64, D)
        v = self._pairs[:, :, 1, :nc].reshape(L, KV, nc * 64, D)
        return k[:, :, :count].astype(np.float32), v[:, :, :count].astype(np.float32)

    def write_kv(self, start, keys, values):
        T = keys.shape[2]
        if start + T > self.context:
            raise ValueError("K/V hand-off exceeds the context window")
        keys = np.asarray(keys).astype(bfloat16)
        values = np.asarray(values).astype(bfloat16)
        pos = start
        while pos < start + T:
            c, t = divmod(pos, self.qe.CHUNK)
            n = min(self.qe.CHUNK - t, start + T - pos)
            a = pos - start
            self._pairs[:, :, 0, c, :, t:t + n] = keys[:, :, a:a + n].transpose(0, 1, 3, 2)
            self._pairs[:, :, 1, c, t:t + n, :] = values[:, :, a:a + n]
            pos += n


class Qwen15Engine:
    """Qwen2.5-1.5B (designs/q15_engine.py) and, in W4A8, Qwen2.5-3B
    (designs/q3w4_engine.py): all layers + final RMSNorm per
    dispatch, returning the normed hidden state (the LM head runs on the iGPU).
    K/V cache streamed in 32-position chunks, context up to 512."""

    npu_head = False

    def __init__(self, weights, max_context=512, w4=False):
        """w4: W4A8 projections (designs/q15w4_engine.py, 683 MB per token)
        instead of BF16 (2.64 GB per token)."""
        from designs import q15_engine as qe
        from designs import q15_layout as ql
        from designs import q3w4_layout as q3l
        if q3l.supports(weights.metadata):
            # Qwen2.5-3B: W4A8 only. Seven GEMV tiles and weight streams
            # (designs/q3w7_engine.py) by default; XDNA_Q3_ENGINE=q3w4 selects
            # the six-tile engine.
            import importlib
            import os
            if not w4:
                raise ValueError("Qwen2.5-3B runs in W4A8 only")
            name = os.environ.get("XDNA_Q3_ENGINE", "q3h2")
            q3e = importlib.import_module(f"designs.{name}_engine")
            q3l = importlib.import_module(f"designs.{name}_layout")
            self._run, self._wl, ql, qe = getattr(q3e, f"{name}_engine"), q3l, q3l, q3e
            self._kernel_hash = q3e.KERNEL_HASH
        elif not ql.supports(weights.metadata):
            raise ValueError("the q15 engine supports Qwen2.5-1.5B and 3B layouts only")
        elif w4:
            # two attention hubs (designs/q15h2_engine.py) by default;
            # XDNA_Q15_ENGINE=q15w4 selects the one-hub engine
            import importlib
            import os
            from designs import q15w4_layout as qwl
            name = os.environ.get("XDNA_Q15_ENGINE", "q15h2")
            qw = importlib.import_module(f"designs.{name}_engine")
            self._run, self._wl, qe = getattr(qw, f"{name}_engine"), qwl, qw
            self._kernel_hash = qw.KERNEL_HASH
        else:
            self._run, self._wl = qe.q15_engine, ql
        n = max_context // qe.CHUNK
        limit = getattr(qe, "MAX_CONTEXT", 512)
        if n < 1 or max_context % qe.CHUNK or n & (n - 1) or max_context > limit:
            raise ValueError(f"max_context must be 32 x a power of two, at most {limit}")
        set_current_device(from_name("npu", n_cols=4))
        self.ql, self.qe = ql, qe
        self.context, self.max_chunks = max_context, n
        # At most five chunk-count buckets (one NPU design and hardware context
        # each): the smallest ones are dropped for long contexts.
        self.buckets = [1 << i for i in range(n.bit_length())][-5:]
        self.layers = int(weights.metadata["layers"])
        self.rope_inv_freq = np.asarray(weights.rope_inv_freq(), np.float32)
        self._w4 = w4
        _, total = self._wl.tile_offsets(self.layers)
        dtype = np.int8 if w4 else bfloat16
        self.weights = iron.zeros(total, dtype=dtype, device="npu")
        data = self.weights.data.view(np.uint8) if w4 else self.weights.data
        cached = _packed_cache(weights, self._wl, self.layers, data.nbytes) if w4 else None
        import cache_id
        loaded = False
        if cached is not None and cache_id.valid(cached) and cached.stat().st_size == data.nbytes:
            with open(cached, "rb") as f:        # ~1 s instead of ~30 s of GPTQ unpacking
                loaded = f.readinto(memoryview(data).cast("B")) == data.nbytes
        if not loaded:
            self._wl.pack_weights(weights, self.layers, out=data)  # packed in place
            if cached is not None:
                cache_id.publish(cached, data.tofile)
        self.weights._sync_to_device()
        self.cache = iron.zeros(qe.cache_elements(self.layers, n), dtype=bfloat16, device="npu")
        self.kv_new = iron.zeros(self.layers * ql.KV_NEW, dtype=bfloat16, device="npu")
        # two-hub engine: hub B drains its own new K/V rows (KV head 1)
        self.kv_new_b = (iron.zeros(self.layers * ql.KV_NEW, dtype=bfloat16, device="npu")
                         if getattr(qe, "KV_OUTPUTS", 1) == 2 else None)
        self.hidden = iron.zeros(ql.HIDDEN, dtype=bfloat16, device="npu")
        self._header_copies = getattr(qe, "HEADER_COPIES", (0,))
        host = self.cache.data
        self._host = host
        self._header = host[:qe.HEADER_REGION]
        self._header_u16 = self._header.view(np.uint16)
        from kv_layout import KVLayout
        self.kv = KVLayout(host, qe, self.layers, ql.KV_HEADS, ql.HEAD_DIM, n)
        # W4A8 engines: one design for every window (dyn_window.py) unless
        # XDNA_DYNAMIC=0 or the patch cannot be derived; otherwise buckets.
        self._dyn = None
        import os
        if w4 and n >= 3 and os.environ.get("XDNA_DYNAMIC", "1") != "0":
            from aie.utils import DefaultNPURuntime
            from dyn_window import PatchError, PatchedKernel
            try:
                self._dyn = PatchedKernel(
                    self._run, dict(layers=self.layers, max_chunks=n, dynamic=1,
                                    **self._compile_args()),
                    n, DefaultNPURuntime._device)
            except PatchError as e:
                print(f"dynamic KV window unavailable ({e}); using bucket designs", flush=True)

    def _put(self, position, keys, values):
        """K and V [layers, KV heads, 128] of one position into the cache."""
        self.kv.put(position, keys, values)

    def reset(self):
        self._host.fill(0)

    def bucket(self, position):
        """Cache chunks streamed for `position`: exactly the filled ones with the
        dynamic window (h_chunk_count's max(1, ceil(position / 32))), else the
        smallest bucket design that covers them."""
        if self._dyn is not None:
            return min(max(1, -(-position // self.qe.CHUNK)), self.max_chunks)
        need = position // self.qe.CHUNK + 1
        return next(b for b in self.buckets if b >= need)

    def warmup(self):
        for b in ([self.max_chunks] if self._dyn is not None else self.buckets):
            self.step(np.zeros(self.ql.HIDDEN, bfloat16), b * self.qe.CHUNK - 1)
        self.reset()

    def step(self, embedding, position, logits=True):
        """One token through all layers; returns the final-RMSNorm hidden (BF16)."""
        ql = self.ql
        if not 0 <= position < self.context:
            raise ValueError(f"position {position} outside the {self.context}-token context")
        angle = np.float32(position) * self.rope_inv_freq          # 64 frequencies
        for copy in self._header_copies:   # two-hub engine: one header per hub
            h = self._header[copy:]
            for base, values in ((ql.HEADER_COS, np.cos(angle)), (ql.HEADER_SIN, np.sin(angle))):
                for i, part in enumerate(_split3(values)):
                    h[base + i * 64:base + (i + 1) * 64] = part
            h.view(np.uint16)[ql.HEADER_POSITION] = position
            h[ql.HEADER_HIDDEN:ql.HEADER_HIDDEN + ql.HIDDEN] = embedding
        self.cache._sync_to_device()
        kv_out = [self.kv_new] + ([self.kv_new_b] if self.kv_new_b is not None else [])
        if self._dyn is not None:  # one design, cache DMA patched to the exact window
            self._dyn.run(self.bucket(position), [self.weights, self.cache, *kv_out, self.hidden],
                          outputs=[*kv_out, self.hidden])
            new, hidden = self.kv_new.data, self.hidden.data
            new_b = self.kv_new_b.data if self.kv_new_b is not None else None
        else:
            self._run(self.weights, self.cache, *kv_out, self.hidden,
                      layers=self.layers, chunks=self.bucket(position),
                      max_chunks=self.max_chunks, **self._compile_args())
            new, hidden = self.kv_new.numpy(), self.hidden.numpy()
            new_b = self.kv_new_b.numpy() if self.kv_new_b is not None else None
        new = new.reshape(self.layers, ql.KV_HEADS, 2, ql.HEAD_DIM)
        if new_b is not None:  # KV head 1 comes from hub B
            new = new.copy()
            new[:, 1] = new_b.reshape(self.layers, ql.KV_HEADS, 2, ql.HEAD_DIM)[:, 1]
        self._put(position, new[:, :, 0, :], new[:, :, 1, :])
        return np.array(hidden, copy=True) if logits else None

    def _compile_args(self):
        # The JIT cache key covers the design, not the kernel sources: their
        # hash goes in as a compile-time argument.
        return ({"mlp_groups": tuple(self._wl.MLP_GROUPS), "kernels": self._kernel_hash}
                if self._w4 else {"kernels": self.qe.KERNEL_HASH})

    def read_kv(self, count):
        return self.kv.read(count)

    def write_kv(self, start, keys, values):
        if start + keys.shape[2] > self.context:
            raise ValueError("K/V hand-off exceeds the context window")
        self.kv.write(start, keys, values)
