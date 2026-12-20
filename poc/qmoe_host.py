"""Host side of the Qwen3-30B-A3B MoE engine (designs/qmoe_engine.py).

A token runs 49 dispatches of one template design per variant: attention of
layer 0; then per layer L the experts of L-1 and the attention of L; finally
the experts of layer 47 and the final RMSNorm. Between dispatches the host
routes in FP32 (softmax over the 128 experts of the router on the post-
attention RMSNorm of the returned hidden state, top 8, renormalized) and
patches the template's buffer offsets: the layer's params / attention blocks,
the eight experts' runs and the layer's cache region. The patchable words
are found by compiling the design with every offset moved by its own amount
and diffing the instruction streams (linearity checked with a third build).

Weights live in five XRT buffers (attention; experts of layers 0-11, 12-23,
24-35, 36-47: each under the 4 GiB a buffer can be addressed in) and are
packed once into cache/packed (~15.4 GB, cache_id.py identity).
"""

import time
from pathlib import Path

import numpy as np
import pyxrt
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron.device import from_name
from aie.utils import DefaultNPURuntime
from aie.utils.hostruntime import set_current_device

import cache_id
from designs import qmoe_engine as qe
from designs import qmoe_layout as L
from kv_layout import KVLayout

ROOT = Path(__file__).resolve().parents[1]
PACKED_DIR = ROOT / "cache" / "packed"
PACKED_FORMAT = 1
_TO = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
_FROM = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE


def _split3(values):
    """FP32 values as three BF16 parts (hi, mid, lo) whose sum is exact."""
    v = np.asarray(values, np.float32)
    hi = v.astype(bfloat16)
    r = v - hi.astype(np.float32)
    mid = r.astype(bfloat16)
    lo = (r - mid.astype(np.float32)).astype(bfloat16)
    return hi, mid, lo


NEEDED_RAM = 17 * 2**30
RETRIES = 3


def _free_ram():
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
            (n, ctypes.c_uint64) for n in ("total", "avail", "total_page", "avail_page",
                                           "total_virtual", "avail_virtual", "ext")]
    st = Status()
    st.dwLength = ctypes.sizeof(st)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.avail


def rmsnorm(x, gamma, eps=1e-6):
    x = np.asarray(x, np.float32)
    return x / np.sqrt(np.mean(x * x) + eps) * gamma


def packed_files(w):
    key = cache_id.key(PACKED_FORMAT, cache_id.checkpoint_id(w.root), cache_id.module_fingerprint(L, w))
    return [PACKED_DIR / f"qwen3moe_attn_{key}.bin"] +         [PACKED_DIR / f"qwen3moe_experts{i}_{key}.bin" for i in range(L.EXPERT_BUFFERS)]


def pack_to_disk(w, log=print):
    """The five packed weight files (cache_id publish), written layer by layer
    so that packing needs no more memory than one attention buffer (0.5 GB)."""
    files = packed_files(w)
    params_off, attn_off, attn_total = L.attn_layout()

    def attention(path):
        data = np.zeros(attn_total, np.uint8)
        for layer in range(L.LAYERS + 1):
            for t in range(L.GEMV_TILES):
                data[params_off[layer][t]:params_off[layer][t] + L.BLOCK_BYTES] = L.params_block(w, layer)
            if layer < L.LAYERS:     # (the dummy layer's attention blocks stay zero)
                for t, st in enumerate(L.attention_streams(w, layer)):
                    data[attn_off[layer][t]:attn_off[layer][t] + st.size] = st
        data.tofile(path)

    def experts(path, buffer):
        with open(path, "wb") as f:   # experts (layer, e) are contiguous in this order
            for layer in range(buffer * L.LAYERS_PER_BUFFER, (buffer + 1) * L.LAYERS_PER_BUFFER):
                for e in range(L.EXPERTS):
                    f.write(L.expert_block(w, layer, e).tobytes())

    builders = [attention] + [lambda p, i=i: experts(p, i) for i in range(L.EXPERT_BUFFERS)]
    for f, build in zip(files, builders):
        if not cache_id.valid(f):
            t = time.perf_counter()
            cache_id.publish(f, build)
            log(f"packed {f.name} in {time.perf_counter() - t:.0f} s")
    return files


DYNAMIC_MIN_CHUNKS = 4


def window_plan(max_chunks, fixed=None):
    """(dynamic, chunk counts the design is compiled with). The dynamic window
    needs max_chunks >= 4: its patch is derived from builds for max_chunks - 1
    and max_chunks - 2 and checked at 1 chunk, all of which must be valid DMA
    sizes. Smaller windows (and ``fixed``) use one static design."""
    if fixed is None and max_chunks >= DYNAMIC_MIN_CHUNKS:
        top = max_chunks - 1
        return True, [top, top, top - 1, 1]
    n = fixed or max_chunks
    return False, [n, n]


_XCLBINS = {}


def hw_context(device, xclbin_path):
    """A new hardware context for the xclbin, registering it with the device
    only once per process (registering the same xclbin again while a context
    of it is alive crashes)."""
    key = str(xclbin_path)
    if key not in _XCLBINS:
        xclbin = pyxrt.xclbin(key)
        device.register_xclbin(xclbin)
        _XCLBINS[key] = xclbin
    xclbin = _XCLBINS[key]
    return pyxrt.hw_context(device, xclbin.get_uuid()), xclbin.get_kernels()[0].get_name()


def wait_run(run):
    state = run.wait()
    if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        raise RuntimeError(f"NPU dispatch returned {state}")


class OffsetPatch:
    """One variant of the layer design on its own XRT context, with the
    offsets of ``qe.patch_slots()`` and (dynamic window) the cache chunk
    count patchable per dispatch."""

    def __init__(self, kw, base, eb, device, max_chunks=None, design=None):
        """kw: CompileTime arguments but ``offsets`` (and ``chunks`` when
        max_chunks is given); base: valid offsets per slot (in the slot's
        buffer elements); eb: bytes per element per slot. max_chunks: patch the
        chunk count too -- the template is built for max_chunks - 1 chunks (at
        the full window the compiler merges the cache DMA's dimensions into a
        different encoding) and the count is extrapolated linearly, checked
        down to one chunk (dyn_window.py)."""
        self.design = design or qe.qmoe_layer
        n = len(base)
        base = np.asarray(base, np.int64)
        eb = np.asarray(eb, np.int64)
        step = 8448                       # distinct byte moves: (i + 1) * step
        moves = (np.arange(n) + 1) * step // eb
        if max_chunks:
            dynamic, counts = window_plan(max_chunks)
            assert dynamic
            top = counts[0]
        else:
            top = None
        assert "chunks" in kw or top or self.design is not qe.qmoe_layer, "a static design needs its chunk count"
        ck = (lambda c: dict(kw, chunks=c)) if top else (lambda c: kw)
        if top and top - 1 < 1:
            raise ValueError("the dynamic window needs at least four chunks")
        xclbin_path, a = self._compile(ck(top), base)
        _, b = self._compile(ck(top), base + moves)
        _, c = self._compile(ck(top - 1), base) if top else (None, a)
        _, d = self._compile(ck(1), base + 3 * moves) if top else self._compile(kw, base + 3 * moves)
        if not (a.shape == b.shape == c.shape == d.shape):
            raise RuntimeError("instruction length depends on the offsets or the chunk count")
        idx = np.nonzero(a != b)[0]
        delta = b[idx].astype(np.int64) - a[idx].astype(np.int64)
        words, slot_of = [], []
        for i in range(n):
            hit = idx[delta == moves[i] * eb[i]]
            if hit.size == 0:
                raise RuntimeError(f"offset slot {i} not found in the instructions")
            words += hit.tolist()
            slot_of += [i] * hit.size
        if len(words) != idx.size:
            raise RuntimeError("instruction words change with the offsets that are no offset")
        self.words, self.slot_of = np.array(words), np.array(slot_of)
        self.cwords = np.nonzero(a != c)[0]
        if np.intersect1d(self.cwords, self.words).size:
            raise RuntimeError("offset and chunk-count words overlap")
        self.cdelta = a[self.cwords].astype(np.int64) - c[self.cwords].astype(np.int64)
        pred = a.astype(np.int64).copy()
        pred[self.words] += 3 * (moves * eb)[self.slot_of]
        if top:
            pred[self.cwords] += (1 - top) * self.cdelta
        if not np.array_equal(pred, d.astype(np.int64)):
            raise RuntimeError("offset / chunk-count words are not linear")
        self.base, self.eb, self.template, self.top = base, eb, a, top
        self.ctx, name = hw_context(device, xclbin_path)
        self.kernel = pyxrt.kernel(self.ctx, name)
        self.bo = pyxrt.bo(device, a.nbytes, pyxrt.bo.cacheable, self.kernel.group_id(1))
        self.host = np.frombuffer(self.bo.map(), dtype=np.uint32)
        self.host[:] = a
        self.bo.sync(_TO)
        self.nbytes = a.nbytes

    def _compile(self, kw, offsets):
        xclbin, insts = self.design.specialize(**kw, offsets=tuple(int(o) for o in offsets)).compilable.compile()
        return xclbin, np.fromfile(insts, dtype=np.uint32)

    def run(self, offsets, bos, chunks=None):
        wait_run(self.start(offsets, bos, chunks))

    def start(self, offsets, bos, chunks=None):
        """Patch and launch; returns the XRT run (wait_run() it)."""
        d = ((np.asarray(offsets, np.int64) - self.base) * self.eb)[self.slot_of]
        self.host[self.words] = (self.template[self.words].astype(np.int64) + d).astype(np.uint32)
        if self.top and self.cwords.size:
            v = self.template[self.cwords].astype(np.int64) + (chunks - self.top) * self.cdelta
            self.host[self.cwords] = v.astype(np.uint32)
        if not hasattr(self, "_span"):
            allw = np.concatenate([self.words, self.cwords]) if self.top else self.words
            self._span = (int(allw.min()) // 16 * 16, min(self.template.size, (int(allw.max()) // 16 + 1) * 16))
        lo, hi = self._span
        self.bo.sync(_TO, (hi - lo) * 4, lo * 4)      # only the patched words' range
        return self.kernel(3, self.bo, self.nbytes, *bos)

    def clone(self, device):
        """The same design on the same hardware context and kernel with its own
        instruction buffer (the NPU holds only a few contexts; a buffer per
        in-flight batch lets batches patch while another's dispatch runs)."""
        import copy
        c = copy.copy(self)
        c.bo = pyxrt.bo(device, self.nbytes, pyxrt.bo.cacheable, self.kernel.group_id(1))
        c.host = np.frombuffer(c.bo.map(), dtype=np.uint32)
        c.host[:] = self.template
        c.bo.sync(_TO)
        c._clone = True
        return c

    def close(self):
        names = ("host", "bo") if getattr(self, "_clone", False) else ("host", "kernel", "bo", "ctx")
        for name in names:
            if hasattr(self, name):
                delattr(self, name)

    def __del__(self):
        self.close()


class QMoEEngine:
    def __init__(self, w, max_context=2048, chunks=None, verbose=True, gpu=True):
        """chunks: a fixed number of cache chunks for every dispatch (a static
        design, for tests); default: the dynamic window -- each dispatch streams
        max(1, ceil(position / 32)) chunks, patched per step. gpu: the prompt
        prefill may use the iGPU (attention); False keeps it off the GPU."""
        if not L.supports(w.metadata):
            raise ValueError("the MoE engine supports Qwen3-30B-A3B shapes only")
        free = _free_ram()
        if free < NEEDED_RAM:
            raise MemoryError(f"the MoE engine pins ~15.4 GB of weights for the NPU and needs "
                              f"{NEEDED_RAM / 2**30:.0f} GB free RAM ({free / 2**30:.1f} GB free): "
                              f"close other models / applications first")
        set_current_device(from_name("npu", n_cols=4))
        self.w, self.md = w, w.metadata
        self.gpu = gpu
        self.broken = False             # set when an NPU run could not be finished cleanly
        self.context, self.max_chunks = max_context, max_context // qe.CHUNK
        self.chunks = chunks            # None: dynamic
        self.log = print if verbose else (lambda *a, **k: None)
        self.inv_freq = w.rope_inv_freq()
        self.routers = [w.router(i) for i in range(L.LAYERS)]
        self.post = [w.norm(i, "post") for i in range(L.LAYERS)]
        self.qk_gamma = [np.concatenate([w.norm(i, "q"), w.norm(i, "k")]).astype(bfloat16)
                         for i in range(L.LAYERS)]
        self.final_gamma = w.final_norm()
        t = time.perf_counter()
        self._alloc_weights()
        self.log(f"weights in NPU buffers: {time.perf_counter() - t:.1f} s")
        n = self.max_chunks
        # 49 cache layers: the dummy last one takes the zero attention's K/V
        self.cache = iron.zeros(qe.cache_elements(L.LAYERS + 1, n), dtype=bfloat16, device="npu")
        self.kv_a = iron.zeros(qe.KV_NEW, dtype=bfloat16, device="npu")
        self.kv_b = iron.zeros(qe.KV_NEW, dtype=bfloat16, device="npu")
        self.hidden = iron.zeros(L.HIDDEN, dtype=bfloat16, device="npu")
        self.kv = KVLayout(self.cache.data, qe, L.LAYERS, L.KV_ROWS // 128, 128, n)
        self._header = self.cache.data[:qe.HEADER_REGION]
        self.layer_elems = qe.layer_elements(n)
        t = time.perf_counter()
        self._patch = {}
        # One design for all 49 dispatches (the first runs its experts with zero
        # routing weights, the last a zero attention layer): a single hardware
        # context. With three variants the NPU switched contexts every token,
        # and the experts-only variant occasionally returned non-finite values
        # after a switch.
        self._prefill = None
        self.dynamic = window_plan(self.max_chunks, self.chunks)[0]
        self._patch[1, 1] = self._make_patch(1, 1)
        self.retries = 0
        self.log(f"designs compiled and patch words found: {time.perf_counter() - t:.1f} s")
        self.reset()
        # release the XRT objects in dependency order before interpreter
        # teardown (left to the garbage collector the process can crash at exit)
        import atexit
        import weakref
        ref = weakref.ref(self)
        atexit.register(lambda: ref() is not None and ref().close())
        # warm-up: a few throw-away dispatches (a fresh engine's first ones
        # are where the transient non-finite results showed up)
        self.set_position(0)
        for _ in range(3):
            self.dispatch(L.LAYERS, np.zeros(L.HIDDEN, bfloat16), np.zeros(48, np.float32), list(range(8)), 0)
        self.reset()

    # -- weights -----------------------------------------------------------------------------
    def _alloc_weights(self):
        """Pack to disk if needed (streaming, no NPU buffers yet), then read the
        packed files into the five NPU buffers."""
        self.params_off, self.attn_off, self.attn_bytes = L.attn_layout()
        files = pack_to_disk(self.w, self.log)
        sizes = [self.attn_bytes] + [L.EXPERT_BUFFER_BYTES] * L.EXPERT_BUFFERS
        bufs = []
        for f, n in zip(files, sizes):
            buf = iron.zeros(n, dtype=np.int8, device="npu")
            with open(f, "rb") as fh:
                if fh.readinto(memoryview(buf.data.view(np.uint8)).cast("B")) != n:
                    raise RuntimeError(f"{f} is short")
            buf._sync_to_device()
            bufs.append(buf)
        self.attn_w, self.expert_w = bufs[0], bufs[1:]

    # -- designs -------------------------------------------------------------------------------
    def _offsets(self, dispatch, experts_of_prev, variant):
        """Offsets per patch slot of `variant` for dispatch d (attention of
        layer d, experts of layer d-1)."""
        slots = qe.patch_slots(*variant)
        out = []
        runs = L.run_offsets(max(dispatch - 1, 0), experts_of_prev if dispatch > 0 else range(8))
        for name in slots:
            if name.startswith("params"):
                out.append(self.params_off[dispatch][int(name[6:])])
            elif name.startswith("run"):
                t, r = map(int, name[3:].split("."))
                out.append(runs[t][r])
            elif name.startswith("attn"):
                out.append(self.attn_off[dispatch][int(name[4:])])
            else:
                out.append(qe.HEADER_REGION + dispatch * self.layer_elems)
        return out

    def _make_patch(self, experts, attention):
        dynamic, counts = window_plan(self.max_chunks, self.chunks)
        kw = dict(attn_bytes=self.attn_bytes, expert_bytes=L.EXPERT_BUFFER_BYTES, experts=experts,
                  attention=attention, max_chunks=self.max_chunks, layers=L.LAYERS + 1,
                  kernels=qe.KERNEL_HASH, dynamic=int(dynamic))
        if not dynamic:
            kw["chunks"] = counts[0]
        base = self._offsets(1, list(range(8)), (experts, attention))
        eb = [2 if n == "cache" else 1 for n in qe.patch_slots(experts, attention)]
        return OffsetPatch(kw, base, eb, DefaultNPURuntime._device,
                           max_chunks=self.max_chunks if dynamic else None)

    # -- decoding ------------------------------------------------------------------------------
    def reset(self):
        self.cache.data.fill(0)
        self.cache._sync_to_device()

    def route(self, layer, h):
        """(experts [8], weights [8]) of `layer` for the hidden state h (BF16)."""
        x = rmsnorm(h.astype(np.float32), self.post[layer]).astype(bfloat16).astype(np.float32)
        logits = self.routers[layer] @ x
        p = np.exp(logits - logits.max())
        p /= p.sum()
        top = np.argsort(-p, kind="stable")[:L.TOPK]
        wts = p[top] / p[top].sum()
        return top, wts.astype(np.float32)

    def _write_header(self, h, routes, qk_gamma):
        a = self._header[:qe.PAIR]
        a[512:512 + L.HIDDEN] = h
        a[2560:2560 + 96] = np.asarray(routes, np.float32).view(bfloat16)
        a[2656:2656 + 256] = qk_gamma
        self.cache.buffer_object().sync(_TO, qe.HEADER_REGION * 2, 0)

    def set_position(self, position):
        """RoPE cos/sin and the position into both header copies."""
        limit = self.context if self.chunks is None else min(self.context, self.chunks * qe.CHUNK)
        if not 0 <= position < limit:
            raise ValueError(f"position {position} outside the streamed window")
        angle = np.float32(position) * self.inv_freq
        for copy in qe.HEADER_COPIES:
            hd = self._header[copy:]
            for base, values in ((0, np.cos(angle)), (192, np.sin(angle))):
                for i, part in enumerate(_split3(values)):
                    hd[base + i * 64:base + (i + 1) * 64] = part
            hd.view(np.uint16)[384] = position

    def dispatch(self, d, h, routes, picked, position):
        """Dispatch d (attention of layer d, experts of layer d-1 with `picked`
        and the per-group `routes`) on hidden h; returns (hidden, new K/V
        [4][2][128] or None) and stores the new K/V in the cache."""
        experts, attention = 1, 1
        h_in = np.array(h, copy=True)
        self._write_header(h, routes, self.qk_gamma[min(d, L.LAYERS - 1)])
        expert_buf = self.expert_w[(d - 1) // L.LAYERS_PER_BUFFER if d > 0 else 0]
        bos = [self.attn_w.buffer_object(), expert_buf.buffer_object(), self.cache.buffer_object(),
               self.kv_a.buffer_object(), self.kv_b.buffer_object(), self.hidden.buffer_object()]
        chunks = min(max(1, -(-position // qe.CHUNK)), self.max_chunks) if self.dynamic else None
        offsets = self._offsets(d, picked, (1, 1))
        # A dispatch occasionally returns an all non-finite hidden state, only in
        # a process that had created an engine before (XRT buffers / contexts
        # re-created); running it again with the same inputs gives the right
        # result. The cache is written only after a good result.
        for attempt in range(1 + RETRIES):
            self._patch[1, 1].run(offsets, bos, chunks)
            self.hidden.buffer_object().sync(_FROM)
            h = np.array(self.hidden.data, copy=True)
            bad = ~np.isfinite(h.astype(np.float32))
            if not bad.any():
                break
            self.retries += 1
        else:
            idx = np.nonzero(bad)[0]
            self.last_failure = dict(dispatch=d, position=position, bad=idx, h=h, input=h_in,
                                     picked=picked, routes=np.array(routes))
            raise RuntimeError(f"NPU dispatch {d} returned a non-finite hidden state "
                               f"{1 + RETRIES} times ({idx.size} values)")
        new = None
        if d < L.LAYERS:
            self.kv_a.buffer_object().sync(_FROM)
            self.kv_b.buffer_object().sync(_FROM)
            new = np.concatenate([self.kv_a.data.reshape(2, 2, 128), self.kv_b.data.reshape(2, 2, 128)])
            self._put_kv(d, position, new)
        return h, new

    def step(self, embedding, position):
        """One token through all 48 layers; returns the final-RMSNorm hidden (BF16)."""
        self.set_position(position)
        h = np.asarray(embedding).astype(bfloat16)
        routes = np.zeros(48, np.float32)
        picked = None
        self.routes = []
        for d in range(L.LAYERS + 1):
            h, _ = self.dispatch(d, h, routes, picked, position)
            if d < L.LAYERS:
                picked, wts = self.route(d, h)
                self.routes.append((picked, wts))
                routes = np.repeat(wts, L.EGROUPS)      # per group G = slot * 6 + j
        # the final RMSNorm on the CPU (the last dispatch is a regular one)
        return rmsnorm(h.astype(np.float32), self.final_gamma).astype(bfloat16)

    def layer_kv(self, layer):
        """KVLayout over one layer of the cache (read / put without touching others)."""
        return KVLayout(self.cache.data[self.layer_elems * layer:], qe, 1, 4, 128, self.max_chunks)

    def put_kv_batch(self, layer, start, keys, values):
        """keys / values [T, 4 heads, 128] of positions start.. into `layer`, then
        sync the chunks they touch (per pass one contiguous range)."""
        T = keys.shape[0]
        self.layer_kv(layer).write(start, np.asarray(keys).transpose(1, 0, 2)[None],
                                   np.asarray(values).transpose(1, 0, 2)[None])
        c0, c1 = start // qe.CHUNK, (start + T - 1) // qe.CHUNK
        base = qe.HEADER_REGION + layer * self.layer_elems
        for p in range(2):
            o = base + (p * self.max_chunks + c0) * 2 * qe.PAIR
            self.cache.buffer_object().sync(_TO, (c1 - c0 + 1) * 2 * qe.PAIR * 2, o * 2)

    def prefill(self, embeddings, start, cancel=None):
        """Prompt positions start.. in batches on the NPU (qmoe_prefill.py);
        returns the last token's final-RMSNorm hidden state. A cancelled
        prefill (cancel.Cancelled) leaves positions >= start undefined."""
        if self._prefill is None:
            from qmoe_prefill import MoEPrefill
            self._prefill = MoEPrefill(self)
        if start + len(embeddings) > self.context:
            raise ValueError("prompt exceeds the context window")
        return self._prefill.run(embeddings, start, cancel=cancel)

    def _put_kv(self, layer, position, new):
        """new [4 heads][K | V][128] of `layer` at `position`, then sync the chunk."""
        # a one-layer view of the cache (KVLayout.put writes every layer it covers)
        sub = KVLayout(self.cache.data[self.layer_elems * layer:], qe, 1, 4, 128, self.max_chunks)
        sub.put(position, new[None, :, 0], new[None, :, 1])
        c = position // qe.CHUNK
        base = qe.HEADER_REGION + layer * self.layer_elems
        for p in range(2):
            o = base + (p * self.max_chunks + c) * 2 * qe.PAIR
            self.cache.buffer_object().sync(_TO, 2 * qe.PAIR * 2, o * 2)

    def close(self):
        if getattr(self, "_prefill", None) is not None:
            self._prefill.close()
            self._prefill = None
        for p in getattr(self, "_patch", {}).values():
            p.close()

    def __del__(self):
        self.close()
