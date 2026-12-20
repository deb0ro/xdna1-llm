"""Qwen3-Embedding-0.6B with its matrix products on the NPU (or the CPU).

The four weight products of every layer -- qkv (1024 -> 4096), o (2048 ->
1024), gate/up (1024 -> 6144) and down (3072 -> 1024) -- run as one GEMM each
over a batch of up to ROWS tokens: on the NPU through mlir-aie's whole-array
GEMM design (bf16 inputs, f32 accumulation and output, 16 cores; ~1.6 TFLOPS,
probe_gemm.py), or on the CPU with numpy on the same bf16-rounded operands, so
both give the same embeddings up to summation order. Everything else -- RMS
norms, qk-norm, RoPE, causal attention per text, SiLU, pooling -- runs on the
host in FP32 and are written straight into the next product's input buffer as
bf16: by the native module qembed_host (Rust, native/qembed_host: one pass per
operation in rayon threads, GIL released), else by numpy over row blocks in a
few threads (XDNA_EMBED_NATIVE=0 forces numpy).

Texts are packed into the batch rows back to back (positions restart at 0 for
every text, attention stays within the text); the embedding is the final-
normed hidden state of a text's last token (<|endoftext|>, appended by the
tokenizer), L2-normalized -- Qwen3-Embedding's last-token pooling.

    emb = QwenEmbed()                      # CPU path (queries, fallback)
    emb.attach_npu()                       # batches of >= NPU_MIN_TOKENS on the NPU
    vecs = emb.embed(["text one", "text two"])          # [2, 1024] float32
    emb.detach_npu()                       # e.g. before an NPU chat model loads
"""

import json
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "Qwen3-Embedding-0.6B"
MODEL_ID = "Qwen3-Embedding-0.6B@97b0c61/bf16"
LAYERS, HIDDEN, HEADS, KV_HEADS, HEAD_DIM, FFN = 28, 1024, 16, 8, 128, 3072
EPS, THETA = 1e-6, 1e6
ROWS = 2048                 # tokens per batch (the NPU GEMM designs' M)
MAX_TOKENS = 512            # longest text (longer ones are cut)
HOST_THREADS = int(os.environ.get("XDNA_EMBED_THREADS", "6"))
try:
    if os.environ.get("XDNA_EMBED_NATIVE", "1") == "0":
        raise ImportError("disabled")
    import qembed_host as native
    try:
        native.set_threads(HOST_THREADS)
    except ValueError:                      # (the global pool exists already)
        pass
except ImportError:
    native = None
NPU_MIN_TOKENS = 256        # fewer tokens (a query): the CPU (an NPU batch is always ROWS rows)
SLOTS = int(os.environ.get("XDNA_EMBED_SLOTS", "2"))   # batches in flight (host work of one while the NPU runs the other)
# (name, K, N) of the per-layer products
SHAPES = {"qkv": (HIDDEN, (HEADS + 2 * KV_HEADS) * HEAD_DIM), "o": (HEADS * HEAD_DIM, HIDDEN),
          "gu": (HIDDEN, 2 * FFN), "down": (FFN, HIDDEN)}
GEMM_TILE = dict(m=32, k=64, n=64, n_aie_cols=4, dtype_in_str="bf16", dtype_out_str="f32")
QN, KN = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM


def read_safetensors(path):
    """{name: float32 array} of a bf16/f32 safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            a, b = meta["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if meta["dtype"] == "BF16":
                arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
            elif meta["dtype"] == "F32":
                arr = np.frombuffer(raw, np.float32)
            else:
                raise ValueError(f"{name}: dtype {meta['dtype']}")
            out[name] = arr.reshape(meta["shape"])
    return out


def rmsnorm(x, w):
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)) * w


# -- GEMM backends: input(name) -> buffer to fill, run(layer, name, T) -> [T, N] f32 --------
class CPUGemm:
    """bf16(x) @ W in FP32 with numpy (multithreaded BLAS). W is kept as
    [N, K] (the checkpoint's layout): for a short input (a query, ~50 tokens)
    W @ x^T is 4-20x faster in OpenBLAS than x @ W with W as [K, N] (a query
    embedding 1.1 s -> ~0.1 s); for long batches the plain product is as fast."""
    device = "cpu"
    SHORT = 512                              # rows up to which W @ x^T is used

    def __init__(self, weights_t):
        self.wt = weights_t                  # (layer, name) -> f32 [N, K], bf16 values
        self.a = [{name: np.zeros((ROWS, K), bfloat16) for name, (K, _) in SHAPES.items()} for _ in range(SLOTS)]
        self.timing = {"run": 0.0}

    def kn(self):
        """The weights as [K, N] (for NPUGemm), made contiguous one at a time."""
        wt = self.wt

        class KN:
            def items(self):
                return ((key, np.ascontiguousarray(w.T)) for key, w in wt.items())
        return KN()

    def input(self, name, slot=0):
        return self.a[slot][name]

    def run(self, layer, name, T, slot=0):
        t = time.perf_counter()
        x, w = self.a[slot][name][:T].astype(np.float32), self.wt[layer, name]
        out = np.ascontiguousarray((w @ x.T).T) if T <= self.SHORT else x @ w.T
        self.timing["run"] += time.perf_counter() - t
        return out


class NPUGemm:
    """The same products on the NPU: one whole-array GEMM design per shape
    (four designs, four hardware contexts). The NPU's buffers count against
    Windows' video memory budget, which the iGPU's LLM nearly fills, so only
    one layer's weights per product live in an NPU buffer (~31 MB per slot
    instead of 0.88 GB for all 28 layers): each product's weights are copied
    in from host memory before it runs (~0.9 GB of memcpy per batch)."""
    device = "npu"

    def __init__(self, weights):
        import sys
        import aie.iron as iron
        from aie.iron.device import from_name
        from aie.utils.hostruntime import set_current_device
        sys.path.insert(0, str(Path(os.environ.get("IRON_ROOT", ROOT / "repos/midhatn__phoenix-sdr-dsp/third_party/mlir-aie"))
                               / "programming_examples/basic/matrix_multiplication/whole_array"))
        from whole_array import whole_array
        set_current_device(from_name("npu", n_cols=4))
        self._gemm = whole_array
        self.timing = {"weights": 0.0, "sync_in": 0.0, "run": 0.0, "read": 0.0}
        # host copies in bf16 (0.88 GB), the NPU buffers hold one layer's at a time
        self.host_w = {key: w.astype(bfloat16) for key, w in weights.items()}
        self.w = [{name: iron.zeros((K, N), dtype=bfloat16, device="npu") for name, (K, N) in SHAPES.items()}
                  for _ in range(SLOTS)]
        # one input / output buffer per product (q/k/v's input is never needed
        # again once o's is filled, etc.)
        # per slot (batch in flight) one input / output buffer per product
        self.a = [{name: iron.zeros((ROWS, K), dtype=bfloat16, device="npu") for name, (K, _) in SHAPES.items()}
                  for _ in range(SLOTS)]
        self.c = [{name: iron.zeros((ROWS, N), dtype=np.float32, device="npu") for name, (_, N) in SHAPES.items()}
                  for _ in range(SLOTS)]
        self.filled = [{name: ROWS for name in SHAPES} for _ in range(SLOTS)]
        self.npu = threading.Lock()                     # one NPU run at a time
        # build the designs and warm each hardware context (a new context's first
        # run is not reliable on this NPU)
        for name in SHAPES:
            self._load_weights(0, name, 0)
            for _ in range(2):
                self._run(name, 0)

    def _load_weights(self, layer, name, slot):
        t = self.w[slot][name]
        np.copyto(t.data.reshape(self.host_w[layer, name].shape), self.host_w[layer, name])
        t._sync_to_device()

    def _run(self, name, slot):
        K, N = SHAPES[name]
        self._gemm(self.a[slot][name], self.w[slot][name], self.c[slot][name], M=ROWS, K=K, N=N, **GEMM_TILE)

    def input(self, name, slot=0):
        return self.a[slot][name].data.reshape(ROWS, SHAPES[name][0])

    def run(self, layer, name, T, slot=0):
        K, N = SHAPES[name]
        if self.filled[slot][name] > T:                 # rows of an earlier, larger batch
            self.input(name, slot)[T:self.filled[slot][name]] = 0
        self.filled[slot][name] = T
        t0 = time.perf_counter()
        self._load_weights(layer, name, slot)
        t1 = time.perf_counter()
        self.a[slot][name]._sync_to_device()
        t2 = time.perf_counter()
        with self.npu:
            t2 = time.perf_counter()
            self._run(name, slot)
        t3 = time.perf_counter()
        out = self.c[slot][name].numpy().reshape(ROWS, N)[:T]
        tm = self.timing
        tm["weights"] += t1 - t0
        tm["sync_in"] += t2 - t1
        tm["run"] += t3 - t2
        tm["read"] += time.perf_counter() - t3
        return out


# -- the model ---------------------------------------------------------------------------
class QwenEmbed:
    def __init__(self, device="cpu", model_dir=MODEL_DIR):
        t = time.perf_counter()
        w = read_safetensors(Path(model_dir) / "model.safetensors")
        self.tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.emb = w.pop("embed_tokens.weight")                       # [vocab, 1024], bf16 values
        self.final = w.pop("norm.weight")
        self.norm = [{k: w[f"layers.{i}.{n}"] for k, n in (
            ("in", "input_layernorm.weight"), ("post", "post_attention_layernorm.weight"),
            ("q", "self_attn.q_norm.weight"), ("k", "self_attn.k_norm.weight"))} for i in range(LAYERS)]
        mats = {}
        for i in range(LAYERS):
            p = f"layers.{i}."
            mats[i, "qkv"] = np.concatenate([w[p + "self_attn.q_proj.weight"], w[p + "self_attn.k_proj.weight"],
                                             w[p + "self_attn.v_proj.weight"]])      # [N, K]
            mats[i, "o"] = np.ascontiguousarray(w[p + "self_attn.o_proj.weight"])
            mats[i, "gu"] = np.concatenate([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]])
            mats[i, "down"] = np.ascontiguousarray(w[p + "mlp.down_proj.weight"])
        del w
        self.cpu = CPUGemm(mats)              # FP32 copies of the bf16 weights (~1.8 GB)
        self.npu = None
        del mats
        self.inv_freq = 1.0 / THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float32) / HEAD_DIM)
        self.pool = ThreadPoolExecutor(HOST_THREADS)
        self.lock = threading.Lock()                       # one embed() call at a time
        self.stats = {"tokens": 0, "seconds": 0.0, "batches": 0}
        self.phases = {}                                   # host seconds per phase
        self.load_s = time.perf_counter() - t
        if device == "npu":
            self.attach_npu()

    @property
    def gemm(self):
        """The NPU backend when attached, else the CPU one (for timings)."""
        return self.npu or self.cpu

    def attach_npu(self):
        """Weights into NPU buffers and the four GEMM designs (four hardware
        contexts); raises if the NPU cannot take them."""
        if self.npu is None:
            with self.lock:
                self.npu = NPUGemm(self.cpu.kn())

    def detach_npu(self):
        """Stop using the NPU (the caller then frees its hardware contexts)."""
        with self.lock:
            self.npu = None

    def close(self):
        self.pool.shutdown()

    def tokenize(self, texts):
        out = []
        for t in texts:
            ids = self.tok.encode(t).ids                      # ends with <|endoftext|>
            if len(ids) > MAX_TOKENS:
                ids = ids[:MAX_TOKENS - 1] + [ids[-1]]
            out.append(ids)
        return out

    def embed(self, texts, use_npu=None):
        """L2-normalized embeddings [len(texts), 1024] float32; on the NPU when
        attached and there are at least NPU_MIN_TOKENS tokens (or use_npu)."""
        ids = self.tokenize(texts)
        out = np.zeros((len(texts), HIDDEN), np.float32)
        batches, batch, used = [], [], 0
        for i, s in enumerate(ids):                       # pack texts into batches of <= ROWS tokens
            if batch and used + len(s) > ROWS:
                batches.append(batch)
                batch, used = [], 0
            batch.append((i, s))
            used += len(s)
        if batch:
            batches.append(batch)
        with self.lock:
            t0 = time.perf_counter()
            if use_npu is None:
                use_npu = sum(len(s) for s in ids) >= NPU_MIN_TOKENS
            g = self.npu if use_npu and self.npu is not None else self.cpu
            self.last_device = g.device

            # SLOTS workers take batches in turn; each has its own buffers
            def worker(slot):
                for b in batches[slot::SLOTS]:
                    out[[j for j, _ in b]] = self._forward(g, [s for _, s in b], slot)
            with ThreadPoolExecutor(SLOTS) as ex:
                list(ex.map(worker, range(min(SLOTS, len(batches)))))
            self.stats["seconds"] += time.perf_counter() - t0
        return out

    def _par(self, fn, T, phase=None):
        """fn(a, b) over HOST_THREADS row blocks of [0, T)."""
        t = time.perf_counter()
        step = -(-T // HOST_THREADS)
        list(self.pool.map(lambda a: fn(a, min(a + step, T)), range(0, T, step)))
        if phase:
            self.phases[phase] = self.phases.get(phase, 0.0) + time.perf_counter() - t

    def _forward(self, g, seqs, slot=0):
        if native is not None:
            return self._forward_native(g, seqs, slot)
        if True:
            lens = [len(s) for s in seqs]
            starts = [int(x) for x in np.cumsum([0] + lens[:-1])]
            T = sum(lens)
            pos = np.concatenate([np.arange(n) for n in lens]).astype(np.float32)
            ang = pos[:, None] * self.inv_freq[None, :]                     # [T, 64]
            cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
            h = self.emb[np.concatenate(seqs)].astype(np.float32)          # [T, 1024]
            q = np.empty((T, HEADS, HEAD_DIM), np.float32)
            k = np.empty((T, KV_HEADS, HEAD_DIM), np.float32)
            for layer in range(LAYERS):
                nm = self.norm[layer]
                a_qkv, a_o, a_gu, a_down = (g.input(n, slot) for n in ("qkv", "o", "gu", "down"))

                def pre_attn(a, b):
                    np.copyto(a_qkv[a:b], rmsnorm(h[a:b], nm["in"]), casting="unsafe")
                self._par(pre_attn, T, "pre_attn")
                qkv = g.run(layer, "qkv", T, slot)

                def qk(a, b):
                    q[a:b] = _rope(rmsnorm(qkv[a:b, :QN].reshape(b - a, HEADS, HEAD_DIM), nm["q"]),
                                   cos[a:b], sin[a:b])
                    k[a:b] = _rope(rmsnorm(qkv[a:b, QN:QN + KN].reshape(b - a, KV_HEADS, HEAD_DIM), nm["k"]),
                                   cos[a:b], sin[a:b])
                self._par(qk, T, "qk")
                v = qkv[:, QN + KN:].reshape(T, KV_HEADS, HEAD_DIM)

                def attend(i):
                    s0, n = starts[i], lens[i]
                    att = _attention(q[s0:s0 + n], k[s0:s0 + n], v[s0:s0 + n])
                    np.copyto(a_o[s0:s0 + n], att.reshape(n, QN), casting="unsafe")
                ta = time.perf_counter()
                list(self.pool.map(attend, range(len(seqs))))
                self.phases["attention"] = self.phases.get("attention", 0.0) + time.perf_counter() - ta
                o = g.run(layer, "o", T, slot)

                def post_attn(a, b):
                    h[a:b] += o[a:b]
                    np.copyto(a_gu[a:b], rmsnorm(h[a:b], nm["post"]), casting="unsafe")
                self._par(post_attn, T, "post_attn")
                gu = g.run(layer, "gu", T, slot)

                def mlp(a, b):
                    x = gu[a:b, :FFN]
                    np.copyto(a_down[a:b], x * (0.5 + 0.5 * np.tanh(0.5 * x)) * gu[a:b, FFN:], casting="unsafe")
                self._par(mlp, T, "mlp")
                d = g.run(layer, "down", T, slot)
                self._par(lambda a, b: np.add(h[a:b], d[a:b], out=h[a:b]), T, "residual")
            last = rmsnorm(h[np.array(starts) + np.array(lens) - 1], self.final)
            out = last / np.linalg.norm(last, axis=1, keepdims=True)
            self.stats["tokens"] += T
            self.stats["batches"] += 1
            return out


def _forward_native(self, g, seqs, slot=0):
    lens = [len(s) for s in seqs]
    starts = [int(x) for x in np.cumsum([0] + lens[:-1])]
    T = sum(lens)
    pos = np.concatenate([np.arange(n) for n in lens]).astype(np.float32)
    ang = pos[:, None] * self.inv_freq[None, :]                             # [T, 64]
    cos, sin = np.ascontiguousarray(np.cos(ang)), np.ascontiguousarray(np.sin(ang))
    h = np.ascontiguousarray(self.emb[np.concatenate(seqs)], np.float32)    # [T, 1024]
    q = np.empty((T, QN), np.float32)
    k = np.empty((T, KN), np.float32)
    ins = {n: g.input(n, slot).view(np.uint16) for n in SHAPES}              # bf16 bits
    for layer in range(LAYERS):
        nm = self.norm[layer]
        native.rmsnorm_bf16(h, nm["in"], ins["qkv"])
        qkv = np.ascontiguousarray(g.run(layer, "qkv", T, slot))
        native.qk_norm_rope(qkv, nm["q"], nm["k"], cos, sin, q, k)
        native.attention_bf16(q, k, qkv, starts, lens, ins["o"])
        o = np.ascontiguousarray(g.run(layer, "o", T, slot))
        native.add_rmsnorm_bf16(h, o, nm["post"], ins["gu"])
        gu = np.ascontiguousarray(g.run(layer, "gu", T, slot))
        native.silu_mul_bf16(gu, ins["down"])
        native.add_inplace(h, np.ascontiguousarray(g.run(layer, "down", T, slot)))
    last = rmsnorm(h[np.array(starts) + np.array(lens) - 1], self.final)
    self.stats["tokens"] += T
    self.stats["batches"] += 1
    return last / np.linalg.norm(last, axis=1, keepdims=True)


QwenEmbed._forward_native = _forward_native


def _rope(x, cos, sin):
    half = HEAD_DIM // 2
    x1, x2 = x[..., :half], x[..., half:]
    out = np.empty_like(x)
    np.multiply(x1, cos, out=out[..., :half])
    out[..., :half] -= x2 * sin
    np.multiply(x2, cos, out=out[..., half:])
    out[..., half:] += x1 * sin
    return out


_MASKS = {}


def _mask(n):
    """[n, n] causal additive mask, repeated for the 2 query heads of a KV head: [2n, n]."""
    m = _MASKS.get(n)
    if m is None:
        m = np.triu(np.full((n, n), -np.inf, np.float32), 1)
        m = _MASKS[n] = np.concatenate([m, m])          # rows: head 0 positions, head 1 positions
    return m


def _attention(q, k, v):
    """Causal GQA attention of one text: q [n, 16, 128], k / v [n, 8, 128].
    Per KV head one product of its two query heads' rows ([2n, 128] x [128, n])."""
    n = q.shape[0]
    rep = HEADS // KV_HEADS
    qh = np.ascontiguousarray(q.reshape(n, KV_HEADS, rep, HEAD_DIM).transpose(1, 2, 0, 3)).reshape(KV_HEADS, rep * n, HEAD_DIM)
    qh *= np.float32(1 / np.sqrt(HEAD_DIM))
    kt = np.ascontiguousarray(k.transpose(1, 2, 0))                         # [8, 128, n]
    vh = np.ascontiguousarray(v.transpose(1, 0, 2))                         # [8, n, 128]
    s = np.matmul(qh, kt)                                                   # [8, 2n, n]
    s += _mask(n)
    s -= s.max(axis=-1, keepdims=True)
    np.exp(s, out=s)
    s *= 1.0 / s.sum(axis=-1, keepdims=True)
    o = np.matmul(s, vh)                                                    # [8, 2n, 128]
    return o.reshape(KV_HEADS, rep, n, HEAD_DIM).transpose(2, 0, 1, 3).reshape(n, HEADS, HEAD_DIM)
