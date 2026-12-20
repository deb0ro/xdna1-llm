"""Host side of the Qwen3-30B-A3B prompt prefill (designs/qmoe_pf_engine.py):
activation quantization in the NPU kernels' format and the dense projection
dispatches. (Experts and the full prefill loop follow.)"""

import time
from pathlib import Path

import numpy as np
import pyxrt
from ml_dtypes import bfloat16

import aie.iron as iron

from designs import qmoe_layout as L
from designs import qmoe_pf_engine as pe
from pf_schedule import schedule
from qmoe_host import OffsetPatch, _FROM, _TO, hw_context, wait_run

G = 128
QMAX = 16383.0


def f32(a):
    """BF16 array -> FP32 (bit shift; ml_dtypes casts are slow)."""
    a = np.ascontiguousarray(a)
    return (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf(x):
    """FP32 values rounded to BF16 (round to nearest even), kept as FP32."""
    a = np.array(x, np.float32)                # a copy, rounded in place
    u = a.view(np.uint32)
    lsb = (u >> 16) & 1
    u += 0x7FFF
    u += lsb
    u &= 0xFFFF0000
    return a


def to_bf16(x):
    """FP32 -> BF16 array (round to nearest even)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).view(bfloat16)


def quantize_a16(x):
    """x [tokens, K] -> (xq int8 [tokens, K * 2], sx BF16 [tokens, 2 * K/128 * 8]) in the
    kernels' 15-bit layout (w4_quant with W4_A16): per 128-group v = rint(x * 16383
    / max|x|), h = (v + 128) >> 8, l = v - 256 h, stored per 16 values as h[16]
    then l[16]; the scale max/16383 as two BF16 parts, hi at g*8, mid at (K/128 + g)*8,
    each repeated eight times."""
    x = f32(x) if np.asarray(x).dtype == bfloat16 else bf(x)
    t, k = x.shape
    ng = k // G
    xg = x.reshape(t, ng, G)
    mx = np.abs(xg).max(axis=2)
    mx[~(mx > 0)] = 1.0
    xg *= (np.float32(QMAX) / mx)[:, :, None]
    v = np.rint(xg, out=xg).astype(np.int16)
    h = (v + 128) >> 8
    hl = np.empty((t, ng, 8, 2, 16), np.int8)
    hl[:, :, :, 0] = h.reshape(t, ng, 8, 16)
    hl[:, :, :, 1] = (v - (h << 8)).reshape(t, ng, 8, 16)
    s = (mx / np.float32(QMAX)).astype(np.float32)
    hi = to_bf16(s)
    mid = to_bf16(s - f32(hi))
    sx = np.concatenate([np.repeat(hi, 8, axis=1), np.repeat(mid, 8, axis=1)], axis=1)
    return hl.reshape(t, k * 2), sx


def dequantize_a16(xq, sx):
    """The values the NPU computes with (for checks)."""
    t = xq.shape[0]
    k = xq.shape[1] // 2
    ng = k // G
    hl = xq.reshape(t, ng, 8, 2, 16).astype(np.int32)
    v = (hl[:, :, :, 0] * 256 + hl[:, :, :, 1]).reshape(t, ng, G)
    s = sx[:, 0:ng * 8:8].astype(np.float32) + sx[:, ng * 8::8].astype(np.float32)
    return (v * s[:, :, None]).reshape(t, k).astype(np.float32)


def act_blocks(x, halves=1):
    """Activation blocks [tokens * halves, BLOCK]: per token and K-half its 2048
    values as BF16 (the tiles quantize them)."""
    t = x.shape[0]
    x = np.ascontiguousarray(x)
    if x.dtype == bfloat16:
        bits = x.view(np.uint16)
    elif x.dtype == np.float32 and not (x.view(np.uint32) & 0xFFFF).any():
        bits = (x.view(np.uint32) >> 16).astype(np.uint16)       # already BF16 values
    else:
        bits = to_bf16(x).view(np.uint16)
    blocks = np.zeros((t * halves, L.BLOCK_BYTES), np.uint8)
    blocks[:, :4096] = bits.reshape(t * halves, 2048).view(np.uint8)
    return blocks


class DensePrefill:
    """qkv and o_proj for batches of `tokens` tokens on the NPU."""

    def __init__(self, attn_w, attn_bytes, attn_off, device, tokens=32, share=None):
        """share: another DensePrefill whose hardware contexts to use."""
        self.attn_w, self.attn_off, self.tokens = attn_w, attn_off, tokens
        self.patch, self.acts, self.out = {}, {}, {}
        for kind in ("qkv", "o"):
            rows, halves, n, passes, ab = pe.geometry(kind, tokens)
            kw = dict(kind=kind, tokens=tokens, weight_bytes=attn_bytes, kernels=pe.KERNEL_HASH)
            self.patch[kind] = share.patch[kind].clone(device) if share else OffsetPatch(
                kw, self._offsets(kind, 1), [1] * L.GEMV_TILES, device, design=pe.qmoe_pf_dense)
            self.acts[kind] = iron.zeros(passes * ab * L.BLOCK_BYTES, dtype=np.int8, device="npu")
            self.out[kind] = iron.zeros(pe.out_elements(kind, tokens), dtype=bfloat16, device="npu")

    def _offsets(self, kind, layer):
        if kind == "qkv":
            return [self.attn_off[layer][t] for t in range(L.GEMV_TILES)]
        return [self.attn_off[layer][t] + L.QKV_ROWS[t] // 8 * L.BLOCK_BYTES for t in range(L.GEMV_TILES)]

    def run(self, kind, layer, x):
        """x [tokens, K] (K 2048 for qkv, 4096 for o) -> [tokens, rows] FP32-from-BF16,
        rows in the engine's slice order (qkv) / output order (o)."""
        run = self.start(kind, layer, x)
        wait_run(run)
        return self.finish(kind)

    def start(self, kind, layer, x):
        """Launch the projection of x (returns the XRT run; then finish(kind))."""
        rows, halves, n, passes, ab = pe.geometry(kind, self.tokens)
        a = self.acts[kind]
        a.data.view(np.uint8)[:] = act_blocks(x, halves).reshape(-1)
        a.buffer_object().sync(_TO)
        o = self.out[kind]
        return self.patch[kind].start(self._offsets(kind, layer), [self.attn_w.buffer_object(),
                                                                   a.buffer_object(), o.buffer_object()])

    def finish(self, kind):
        """The result of the launched projection (after its run completed)."""
        rows, halves, n, passes, ab = pe.geometry(kind, self.tokens)
        o = self.out[kind]
        o.buffer_object().sync(_FROM)
        data = f32(o.data)
        # [tile][pass][obj][8 tokens][64 rows] -> [tokens, rows]
        res, at = [], 0
        for t in range(L.GEMV_TILES):
            nobj = rows[t] // pe.ROWS_OBJ
            blk = data[at:at + passes * nobj * pe.OBJ_ELEMS].reshape(passes, nobj, pe.PF_T, pe.ROWS_OBJ)
            at += passes * nobj * pe.OBJ_ELEMS
            res.append(blk[:, :, :n].transpose(0, 2, 1, 3).reshape(passes * n, rows[t]))
        return np.concatenate(res, axis=1)

    def close(self):
        for p in self.patch.values():
            p.close()


class CountPatch:
    """A design on its own XRT context with patchable offsets and transfer
    sizes ("counts") per slot -- count slot i belongs to the fill / drain of
    offset slot i. Words are found by diffing builds: offsets moved by distinct
    amounts, counts lowered by one unit each (attributed to the nearest offset
    word of the same slot), and a check build with other offsets and mixed
    counts must equal the linear prediction."""

    def __init__(self, design, kw, off_base, off_eb, cnt_base, cnt_unit, cnt_probe, device):
        self.design = design
        n = len(off_base)
        base = np.asarray(off_base, np.int64)
        eb = np.asarray(off_eb, np.int64)
        cbase = np.asarray(cnt_base, np.int64)
        unit = np.asarray(cnt_unit, np.int64)
        moves = (np.arange(n) + 1) * 8448 // eb
        xclbin_path, a = self._compile(kw, base, cbase)
        _, b = self._compile(kw, base + moves, cbase)
        _, c = self._compile(kw, base, cbase - unit)
        probe = np.asarray(cnt_probe, np.int64)
        _, d = self._compile(kw, base + 3 * moves, probe)
        if not (a.shape == b.shape == c.shape == d.shape):
            raise RuntimeError("instruction length depends on offsets or counts")
        idx = np.nonzero(a != b)[0]
        delta = b[idx].astype(np.int64) - a[idx].astype(np.int64)
        words, slot_of = [], []
        for i in range(n):
            hit = idx[delta == moves[i] * eb[i]]
            if hit.size == 0:
                raise RuntimeError(f"offset slot {i} not found")
            words += hit.tolist()
            slot_of += [i] * hit.size
        if len(words) != idx.size:
            raise RuntimeError("words change with the offsets that are no offset")
        self.words, self.slot_of = np.array(words), np.array(slot_of)
        cidx = np.nonzero(a != c)[0]
        if np.intersect1d(cidx, self.words).size:
            raise RuntimeError("offset and count words overlap")
        owner = [int(self.slot_of[np.argmin(np.abs(self.words - w))]) for w in cidx]
        self.cwords, self.cslot = cidx, np.array(owner, np.int64)
        self.cdelta = a[cidx].astype(np.int64) - c[cidx].astype(np.int64)      # per unit
        pred = a.astype(np.int64).copy()
        pred[self.words] += 3 * (moves * eb)[self.slot_of]
        pred[self.cwords] += ((probe - cbase) // unit)[self.cslot] * self.cdelta
        if not np.array_equal(pred, d.astype(np.int64)):
            raise RuntimeError("offset / count words are not linear")
        self.base, self.eb, self.cbase, self.unit, self.template = base, eb, cbase, unit, a
        allw = np.concatenate([self.words, self.cwords])
        self._span = (int(allw.min()) // 16 * 16, min(a.size, (int(allw.max()) // 16 + 1) * 16))
        self.ctx, name = hw_context(device, xclbin_path)
        self.kernel = pyxrt.kernel(self.ctx, name)
        self.bo = pyxrt.bo(device, a.nbytes, pyxrt.bo.cacheable, self.kernel.group_id(1))
        self.host = np.frombuffer(self.bo.map(), dtype=np.uint32)
        self.host[:] = a
        self.bo.sync(_TO)
        self.nbytes = a.nbytes

    def clone(self, device):
        """Same context and kernel, own instruction buffer (see OffsetPatch.clone)."""
        import copy
        c = copy.copy(self)
        c.bo = pyxrt.bo(device, self.nbytes, pyxrt.bo.cacheable, self.kernel.group_id(1))
        c.host = np.frombuffer(c.bo.map(), dtype=np.uint32)
        c.host[:] = self.template
        c.bo.sync(_TO)
        c._clone = True
        return c

    def _compile(self, kw, offsets, counts):
        xclbin, insts = self.design.specialize(**kw, offsets=tuple(int(o) for o in offsets),
                                               counts=tuple(int(c) for c in counts)).compilable.compile()
        return xclbin, np.fromfile(insts, dtype=np.uint32)

    def run(self, offsets, counts, bos):
        wait_run(self.start(offsets, counts, bos))

    def start(self, offsets, counts, bos):
        v = self.template.astype(np.int64)
        d = ((np.asarray(offsets, np.int64) - self.base) * self.eb)[self.slot_of]
        self.host[self.words] = (v[self.words] + d).astype(np.uint32)
        k = ((np.asarray(counts, np.int64) - self.cbase) // self.unit)[self.cslot]
        self.host[self.cwords] = (v[self.cwords] + k * self.cdelta).astype(np.uint32)
        lo, hi = self._span
        self.bo.sync(_TO, (hi - lo) * 4, lo * 4)      # only the patched words' range
        return self.kernel(3, self.bo, self.nbytes, *bos)

    def close(self):
        names = ("host", "bo") if getattr(self, "_clone", False) else ("host", "kernel", "bo", "ctx")
        for name in names:
            if hasattr(self, name):
                delattr(self, name)


class ExpertPrefill:
    """The routed experts of one layer for a batch of tokens: each expert's
    tokens in slots of up to 4, spread over the seven tiles by load, up to 12
    slots per tile and dispatch; per slot and token the expert's output (its six
    groups summed in FP32 on the tile) comes back and the host adds the tokens'
    eight experts in FP32."""

    def __init__(self, expert_bytes, device, share=None):
        """share: another ExpertPrefill whose hardware context to use."""
        names = pe.expert_slots()
        self.names = names
        self.eb = [2 if n.startswith("d") else 1 for n in names]
        full = pe.PF_SLOTS * pe.SLOT_OBJS * pe.OBJ_ELEMS
        base, cbase, unit, probe = [], [], [], []
        rng = np.random.default_rng(1)
        for i, n in enumerate(names):
            if n.startswith("d"):
                base.append(pe.expert_out_offset(int(n[1:])))
                cbase.append(full)
                unit.append(pe.OBJ_ELEMS)
                probe.append(int(rng.integers(1, pe.PF_SLOTS + 1)) * pe.SLOT_OBJS * pe.OBJ_ELEMS)
            else:
                base.append(L.expert_offset(0, (i * 7) % L.EXPERTS)[1])
                cbase.append(pe.EXPERT_BLOCKS)
                unit.append(1)
                probe.append(int(rng.choice([pe.DUMMY_BLOCKS, 100, pe.EXPERT_BLOCKS])))
        kw = dict(expert_bytes=expert_bytes, kernels=pe.KERNEL_HASH)
        self.patch = share.patch.clone(device) if share else CountPatch(
            pe.qmoe_pf_experts, kw, base, self.eb, cbase, unit, probe, device)
        self.acts = iron.zeros(pe.expert_act_blocks() * L.BLOCK_BYTES, dtype=np.int8, device="npu")
        self.out = iron.zeros(pe.expert_out_elements(), dtype=bfloat16, device="npu")
        self.slot_index = {n: i for i, n in enumerate(names)}

    @staticmethod
    def plan(experts, weights):
        """Slots [(expert, token indices, weights)] for per-token picks
        experts [T, 8], weights [T, 8]."""
        by = {}
        for t in range(experts.shape[0]):
            for e, wt in zip(experts[t], weights[t]):
                by.setdefault(int(e), []).append((t, float(wt)))
        slots = []
        for e, lst in sorted(by.items()):
            for a in range(0, len(lst), pe.PF_TE):
                part = lst[a:a + pe.PF_TE]
                slots.append((e, [t for t, _ in part], [w for _, w in part]))
        return slots

    @staticmethod
    def assign(slots):
        """Dispatches: lists of 7 per-tile slot lists (<= 12 each), balanced by
        the cost of a slot (weight stream + token pairs)."""
        order = sorted(slots, key=lambda s: -len(s[1]))
        cap = pe.PF_SLOTS * L.GEMV_TILES
        out = []
        for a in range(0, len(order), cap):
            tiles, load = [[] for _ in range(L.GEMV_TILES)], [0.0] * L.GEMV_TILES
            for s in order[a:a + cap]:
                t = min((i for i in range(L.GEMV_TILES) if len(tiles[i]) < pe.PF_SLOTS), key=lambda i: load[i])
                tiles[t].append(s)
                load[t] += 1.0 + 0.6 * ((len(s[1]) + 1) // 2)
            out.append(tiles)
        return out

    def run(self, layer, buffer, x, experts, weights):
        """MoE output [T, 2048] FP32 for the normalized x [T, 2048] of `layer`
        (expert buffer object `buffer`)."""
        g = self.gen(layer, buffer, x, experts, weights)
        try:
            starter = next(g)
            while True:
                wait_run(starter())
                starter = g.send(None)
        except StopIteration as done:
            return done.value

    def gen(self, layer, buffer, x, experts, weights):
        """run() as a generator: yields a function that launches each dispatch
        (the caller launches it, waits for it and resumes); returns the MoE output."""
        T = x.shape[0]
        acts = act_blocks(x)                                   # [T, BLOCK]
        out = np.zeros((T, L.HIDDEN), np.float32)
        ab = self.acts.data.view(np.uint8).reshape(-1, L.BLOCK_BYTES)
        data = np.asarray(self.out.data)
        for tiles in self.assign(self.plan(experts, weights)):
            offsets = [0] * len(self.names)
            counts = [0] * len(self.names)
            for t in range(L.GEMV_TILES):
                slots = tiles[t] or [(0, [], [])]              # an empty tile still runs one slot
                base = pe.expert_act_base(t)
                ctl = np.zeros((pe.PF_SLOTS, pe.CTL), np.int32)
                for s in range(pe.PF_SLOTS):
                    i = self.slot_index[f"w{t}.{s}"]
                    if s < len(slots):
                        e, toks, wts = slots[s]
                        ctl[s, 0], ctl[s, 1] = len(toks), 1
                        ctl[s, 8:8 + len(wts)] = np.asarray(wts, np.float32).view(np.int32)
                        # (a slot's unused token blocks are loaded but never computed)
                        ab[base + 1 + s * pe.PF_TE: base + 1 + s * pe.PF_TE + len(toks)] = acts[toks]
                        offsets[i], counts[i] = L.expert_offset(layer, e)[1], pe.EXPERT_BLOCKS
                    else:
                        ctl[s, 2] = pe.DUMMY_BLOCKS
                        offsets[i], counts[i] = 0, pe.DUMMY_BLOCKS
                ab[base, :ctl.nbytes] = ctl.view(np.uint8).reshape(-1)
                i = self.slot_index[f"d{t}"]
                offsets[i] = pe.expert_out_offset(t)
                counts[i] = len(slots) * pe.SLOT_OBJS * pe.OBJ_ELEMS
                tiles[t] = slots
            self.acts.buffer_object().sync(_TO)
            bos = [buffer, self.acts.buffer_object(), self.out.buffer_object()]
            yield lambda: self.patch.start(offsets, counts, bos)
            for t in range(L.GEMV_TILES):
                ns = len(tiles[t])
                used = ns * pe.SLOT_OBJS * pe.OBJ_ELEMS
                o0 = pe.expert_out_offset(t)
                self.out.buffer_object().sync(_FROM, used * 2, o0 * 2)
                # [slot][d][token][128 rows] -> [slot][token][2048]
                region = f32(data[o0:o0 + used]).reshape(ns, 16, pe.PF_TE, 128).transpose(0, 2, 1, 3)
                region = region.reshape(ns, pe.PF_TE, L.HIDDEN)
                for s, (e, toks, _) in enumerate(tiles[t]):
                    if toks:                          # (a slot's tokens are distinct)
                        out[toks] += region[s, :len(toks)]
        return out

    def close(self):
        self.patch.close()


def _rmsnorm(x, gamma, eps=1e-6):
    x = np.asarray(x, np.float32)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * gamma


def _bf(x):
    return bf(x)


def _rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


class _Lane:
    """One batch's NPU resources: its own designs (instruction buffers) and I/O buffers."""

    def __init__(self, eng, tokens, dev, share=None):
        self.dense = DensePrefill(eng.attn_w, eng.attn_bytes, eng.attn_off, dev, tokens=tokens,
                                  share=share.dense if share else None)
        self.experts = ExpertPrefill(L.EXPERT_BUFFER_BYTES, dev, share=share.experts if share else None)
        # a new hardware context's first dispatch is not reliable: run each twice
        z = np.zeros((tokens, 2048), bfloat16)
        for _ in range(2):
            self.dense.run("qkv", 0, z)
            self.dense.run("o", 0, np.zeros((tokens, 4096), bfloat16))
            self.experts.run(0, eng.expert_w[0].buffer_object(), z,
                             np.tile(np.arange(8), (tokens, 1)), np.zeros((tokens, 8), np.float32))

    def close(self):
        self.dense.close()
        self.experts.close()


class MoEPrefill:
    """Prompt prefill of a QMoEEngine in batches of TOKENS tokens: per layer the
    qkv, o_proj and routed experts on the NPU (DensePrefill, ExpertPrefill);
    RMSNorms, qk-norm, RoPE, causal attention over the cache plus the batch and
    the router on the host in FP32; the new K/V go into the engine's cache.

    Two batches are in flight on two lanes: a batch is a generator that yields
    a launcher at every NPU dispatch. One dispatch runs at a time (two at once,
    on two hardware contexts, timed out); while it runs, the other batch's host
    work proceeds. Batch k attends to batch k-1's keys, so at each layer it
    waits until batch k-1 has stored that layer's K/V."""

    TOKENS = int(__import__("os").environ.get("XDNA_PF_TOKENS", "64"))   # tokens per batch
    LANES = int(__import__("os").environ.get("XDNA_PF_LANES", "2"))

    def __init__(self, eng):
        from aie.utils import DefaultNPURuntime
        self.eng = eng
        dev = DefaultNPURuntime._device
        # (the NPU holds only ~5 hardware contexts: the lanes share the first's)
        self.lanes = [_Lane(eng, self.TOKENS, dev)]
        self.lanes += [_Lane(eng, self.TOKENS, dev, share=self.lanes[0]) for _ in range(self.LANES - 1)]
        w = eng.w
        self.inv_freq = w.rope_inv_freq()
        self.norms = [{k: w.norm(i, k) for k in ("input", "post", "q", "k")} for i in range(L.LAYERS)]
        self.final = w.final_norm()
        # the batch's causal attention on the iGPU from GPU_ATTN_MIN positions on
        # (the CPU's grows with the context: 24 ms per layer at 2048 vs 8 ms)
        from concurrent.futures import ThreadPoolExecutor
        self._pool = ThreadPoolExecutor(1)
        from gpu_attention import for_placement
        self.gpu_attn = for_placement(getattr(eng, "gpu", True), Path(__file__).resolve().parents[1] / "cache",
                                      self.TOKENS, eng.context)

    GPU_ATTN_MIN = 256
    GPU_ASYNC = __import__("os").environ.get("XDNA_PF_GPU_ASYNC", "0") != "0"

    def run(self, embeddings, start, cancel=None):
        """Prefill positions start.. with the token embeddings [N, 2048]; returns
        the final-RMSNorm hidden state of the last token (BF16). cancel: see
        pf_schedule.schedule (positions >= start are then undefined)."""
        n = len(embeddings)
        # host copy of the K/V (FP32, per layer [KV, context, 128]) for the batches'
        # attention: the prefix from the engine's cache once, then each batch appends
        if not hasattr(self, "_hk"):
            shape = (L.LAYERS, L.KV_HEADS, self.eng.context, 128)
            self._hk, self._hv = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        if start:
            for layer in range(L.LAYERS):
                k, v = self.eng.layer_kv(layer).read(start)
                self._hk[layer, :, :start], self._hv[layer, :, :start] = k[0], v[0]
        results = {}
        progress = {}                                  # batch -> last layer whose K/V are stored
        self.timing = {"npu_wait": 0.0, "gpu_attention": 0.0, "dispatches": 0, "batches": 0}

        def make(i, lane):
            a = i * self.TOKENS
            chunk = np.asarray(embeddings[a:a + self.TOKENS], np.float32)
            return self._batch(lane, chunk, start + a, i, progress, results)

        nb = -(-n // self.TOKENS)
        try:
            schedule(nb, self.lanes, make, wait_run, timing=self.timing, cancel=cancel)
        except BaseException:
            if not self.timing["clean"]:
                self.eng.broken = True                 # an NPU run could not be finished
            raise
        return results[nb - 1]

    def _batch(self, lane, emb, start, idx, progress, results):
        T, B = len(emb), self.TOKENS
        eng = self.eng
        pos = np.arange(start, start + T)
        ang = pos[:, None].astype(np.float32) * self.inv_freq[None, :]
        cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        h = _bf(emb)
        pad = lambda x: np.concatenate([x, np.zeros((B - T,) + x.shape[1:], x.dtype)]) if T < B else x
        inv = np.argsort(L.qkv_row_order())
        for layer in range(L.LAYERS):
            nm = self.norms[layer]
            xin = pad(_rmsnorm(h, nm["input"]))           # (act_blocks rounds to BF16)
            yield lambda: lane.dense.start("qkv", layer, xin)
            qkv = lane.dense.finish("qkv")[:T][:, inv]                                  # [T, q|k|v]
            q = qkv[:, :L.Q_ROWS].reshape(T, L.Q_HEADS, 128)
            k = qkv[:, L.Q_ROWS:L.Q_ROWS + L.KV_ROWS].reshape(T, L.KV_HEADS, 128)
            v = _bf(qkv[:, L.Q_ROWS + L.KV_ROWS:].reshape(T, L.KV_HEADS, 128))
            q = _bf(_rope(_bf(_rmsnorm(q, nm["q"])), cos, sin))
            k = _bf(_rope(_bf(_rmsnorm(k, nm["k"])), cos, sin))
            while idx > 0 and progress.get(idx - 1, -1) < layer:
                yield None                             # the previous batch's K/V of this layer
            self._hk[layer, :, start:start + T] = k.transpose(1, 0, 2)
            self._hv[layer, :, start:start + T] = v.transpose(1, 0, 2)
            keys, vals = self._hk[layer, :, :start + T], self._hv[layer, :, :start + T]     # [KV, P, 128]
            eng.put_kv_batch(layer, start, k, v)
            progress[idx] = layer
            P = keys.shape[1]
            if self.gpu_attn is not None and P >= self.GPU_ATTN_MIN:
                # on the iGPU in a worker thread; meanwhile the scheduler runs the NPU
                # and the other batch's host work
                if self.GPU_ASYNC:
                    fut = self._pool.submit(self.gpu_attn.attend, q, keys, vals, pos)
                    yield fut
                    att = fut.result()
                else:
                    t = time.perf_counter()
                    att = self.gpu_attn.attend(q, keys, vals, pos)
                    self.timing["gpu_attention"] += time.perf_counter() - t
            else:
                att = self._cpu_attention(q, keys, vals, pos)
            ain = pad(att.reshape(T, -1))                # (act_blocks rounds to BF16)
            yield lambda: lane.dense.start("o", layer, ain)
            o = lane.dense.finish("o")[:T]
            h = _bf(h + o)                               # (o: BF16 values from the NPU)
            xp = _bf(_rmsnorm(h, nm["post"]))
            logits = xp @ eng.routers[layer].T                                       # [T, 128]
            pr = np.exp(logits - logits.max(axis=1, keepdims=True))
            pr /= pr.sum(axis=1, keepdims=True)
            top = np.argsort(-pr, axis=1, kind="stable")[:, :L.TOPK]
            wts = np.take_along_axis(pr, top, axis=1)
            wts = (wts / wts.sum(axis=1, keepdims=True)).astype(np.float32)
            buf = eng.expert_w[layer // L.LAYERS_PER_BUFFER].buffer_object()
            moe = yield from lane.experts.gen(layer, buf, xp, top, wts)
            h = _bf(h + _bf(moe))
        results[idx] = _rmsnorm(h[-1], self.final).astype(bfloat16)

    @staticmethod
    def _cpu_attention(q, keys, vals, pos):
        T, P = q.shape[0], keys.shape[1]
        att = np.empty((T, L.Q_HEADS, 128), np.float32)
        mask = np.arange(P)[None, :] > pos[:, None]                                   # [T, P]
        neg = np.where(mask, np.float32(-np.inf), np.float32(0))[:, None, :]            # [T, 1, P]
        for gi in range(L.KV_HEADS):
            qh = np.ascontiguousarray(q[:, gi * 8:(gi + 1) * 8]).reshape(T * 8, 128)
            s = (qh @ keys[gi].T).reshape(T, 8, P) * np.float32(1 / np.sqrt(128)) + neg
            s -= s.max(axis=2, keepdims=True)
            np.exp(s, out=s)
            s /= s.sum(axis=2, keepdims=True)
            att[:, gi * 8:(gi + 1) * 8] = (s.reshape(T * 8, P) @ vals[gi]).reshape(T, 8, 128)
        return att

    def close(self):
        self._pool.shutdown()
        for lane in reversed(self.lanes):              # the clones before the contexts' owner
            lane.close()
