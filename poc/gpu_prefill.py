"""Prompt prefill for SmolLM2 on the Radeon iGPU (ONNX Runtime + DirectML).

The NPU engine decodes one token per dispatch, so a long prompt costs
~10 ms per token there. The iGPU processes the whole prompt as matrix
products instead and hands the NPU exactly what it needs to continue: the
RoPE-rotated keys and the values of every layer and position, plus the final
normalized hidden state of the last prompt token (for the first LM-head call).

The graph is built directly from the checkpoint with onnx.helper (no torch).
Matrix products run in FP16 with FP16 weights resident on the GPU; the
residual stream, RMSNorms, RoPE and softmax stay in FP32 (SmolLM has large
activation outliers whose squares overflow FP16). With ``int4=True`` (GPTQ
checkpoints) the projections are MatMulNBits over the checkpoint's own int4
values and scales: the weights the NPU uses, at a quarter of the GPU memory.
"""

import threading
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


class _G:
    """Tiny graph builder: unique names, initializers, nodes."""

    def __init__(self):
        self.nodes, self.inits, self.n = [], [], 0

    def name(self, base):
        self.n += 1
        return f"{base}_{self.n}"

    def const(self, value, base="c", dtype=np.float32):
        n = self.name(base)
        self.inits.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), n))
        return n

    def op(self, op_type, inputs, base=None, **attrs):
        out = self.name(base or op_type.lower())
        self.nodes.append(helper.make_node(op_type, inputs, [out], **attrs))
        return out

    def op_n(self, op_type, inputs, n_out, **attrs):
        outs = [self.name(op_type.lower()) for _ in range(n_out)]
        self.nodes.append(helper.make_node(op_type, inputs, outs, **attrs))
        return outs


# Version of the prefill graph (build_model): part of the ONNX cache key, bump
# it whenever the graph it builds changes.
BUILDER_VERSION = 3


def build_model(w, path, with_past=False, int4=False):
    """with_past: attention also covers past_keys/past_values [L, KV, P, 64]
    (positions 0..P-1); cos/sin/mask then describe positions P..P+T-1.
    int4: projections as MatMulNBits from ``w.int4_projection`` (GPTQ)."""
    md = w.metadata
    H, KV, D = md["attention_heads"], md["kv_heads"], md["head_dim"]
    hidden, inter, L, eps = md["hidden_size"], md["intermediate_size"], md["layers"], md["rms_norm_eps"]
    g = _G()
    f32 = lambda n: np.asarray(w.raw(n), np.float32)
    w16 = lambda n: g.const(np.ascontiguousarray(f32(n).T), "w", np.float16)  # [in, out]
    eps_c, half = g.const([eps]), g.const([0.5])
    scale = g.const([1.0 / np.sqrt(D)])

    def rmsnorm(x, gamma_name):
        ms = g.op("ReduceMean", [g.op("Mul", [x, x])], axes=[-1], keepdims=1)
        inv = g.op("Reciprocal", [g.op("Sqrt", [g.op("Add", [ms, eps_c])])])
        return g.op("Mul", [g.op("Mul", [x, inv]), g.const(f32(gamma_name))])

    def w4(n):
        """MatMulNBits operands: uint4 (q + 8) [N, K/128, 64] and FP16 scales."""
        q, s = w.int4_projection(n)
        N, K = q.shape
        u = (q.astype(np.int16) + 8).astype(np.uint8).reshape(N, K // 128, 128)
        packed = (u[:, :, 0::2] | (u[:, :, 1::2] << 4)).astype(np.uint8)
        return (g.const(packed, "b", np.uint8), g.const(s.reshape(-1), "s", np.float16), N, K)

    def matmul16(x, wname):
        x16 = g.op("Cast", [x], to=TensorProto.FLOAT16)
        if isinstance(wname, tuple):
            b, s, N, K = wname
            y = g.op("MatMulNBits", [x16, b, s], domain="com.microsoft", K=K, N=N, bits=4,
                     block_size=128)
        else:
            y = g.op("MatMul", [x16, wname])
        return g.op("Cast", [y], to=TensorProto.FLOAT)

    if int4:
        w16 = w4  # noqa: F811

    def rope(x):  # x [heads, T, 64]; cos/sin [T, 32]
        x1, x2 = g.op_n("Split", [x, g.const([D // 2, D // 2], "s", np.int64)], 2, axis=-1)
        a = g.op("Sub", [g.op("Mul", [x1, "cos"]), g.op("Mul", [x2, "sin"])])
        b = g.op("Add", [g.op("Mul", [x2, "cos"]), g.op("Mul", [x1, "sin"])])
        return g.op("Concat", [a, b], axis=-1)

    def heads(x, n):  # [T, n*64] -> [n, T, 64]
        r = g.op("Reshape", [x, g.const([-1, n, D], "shape", np.int64)])
        return g.op("Transpose", [r], perm=[1, 0, 2])

    x = "x0"  # [T, hidden] token embeddings, gathered on the host
    ks, vs = [], []
    split_qkv = g.const([H * D, KV * D, KV * D], "s", np.int64)
    split_gu = g.const([inter, inter], "s", np.int64)
    for i in range(L):
        Lp = f"layer{i:02d}"
        h = rmsnorm(x, f"{Lp}.input_norm")
        qkv = g.op("Add", [matmul16(h, w16(f"{Lp}.qkv")), g.const(f32(f"{Lp}.qkv_bias"))])
        q, k, v = g.op_n("Split", [qkv, split_qkv], 3, axis=-1)
        q, k, v = rope(heads(q, H)), rope(heads(k, KV)), heads(v, KV)
        ks.append(g.op("Unsqueeze", [k, g.const([0], "ax", np.int64)]))
        vs.append(g.op("Unsqueeze", [v, g.const([0], "ax", np.int64)]))
        if with_past:
            li = g.const(i, "li", np.int64)
            k = g.op("Concat", [g.op("Gather", ["past_keys", li], axis=0), k], axis=1)
            v = g.op("Concat", [g.op("Gather", ["past_values", li], axis=0), v], axis=1)
        qg = g.op("Reshape", [q, g.const([KV, H // KV, -1, D], "shape", np.int64)])  # [KV,H/KV,T,64]
        kt = g.op("Unsqueeze", [g.op("Transpose", [k], perm=[0, 2, 1]), g.const([1], "ax", np.int64)])
        s = g.op("Add", [g.op("Mul", [g.op("MatMul", [qg, kt]), scale]), "mask"])  # [KV,3,T,T]
        p = g.op("Softmax", [s], axis=-1)
        att = g.op("MatMul", [p, g.op("Unsqueeze", [v, g.const([1], "ax", np.int64)])])  # [KV,3,T,64]
        att = g.op("Reshape", [att, g.const([H, -1, D], "shape", np.int64)])
        att = g.op("Reshape", [g.op("Transpose", [att], perm=[1, 0, 2]),
                               g.const([-1, H * D], "shape", np.int64)])
        x = g.op("Add", [x, matmul16(att, w16(f"{Lp}.o_proj"))])
        h = rmsnorm(x, f"{Lp}.post_attn_norm")
        gate, up = g.op_n("Split", [matmul16(h, w16(f"{Lp}.gate_up")), split_gu], 2, axis=-1)
        act = g.op("Mul", [g.op("Mul", [gate, g.op("Sigmoid", [gate])]), up])
        x = g.op("Add", [x, matmul16(act, w16(f"{Lp}.down_proj"))])
    last = g.op("Gather", [x, "last"], axis=0)  # [1, hidden]: last real (unpadded) token
    g.nodes.append(helper.make_node("Identity", [rmsnorm(last, "final_norm")], ["hidden_last"]))
    g.nodes.append(helper.make_node("Concat", ks, ["keys"], axis=0))    # [L, KV, T, 64]
    g.nodes.append(helper.make_node("Concat", vs, ["values"], axis=0))
    inputs = [helper.make_tensor_value_info("x0", TensorProto.FLOAT, ["T", hidden]),
              helper.make_tensor_value_info("cos", TensorProto.FLOAT, ["T", D // 2]),
              helper.make_tensor_value_info("sin", TensorProto.FLOAT, ["T", D // 2]),
              helper.make_tensor_value_info("mask", TensorProto.FLOAT, ["T", "S"]),
              helper.make_tensor_value_info("last", TensorProto.INT64, [1])]
    if with_past:
        inputs += [helper.make_tensor_value_info(n, TensorProto.FLOAT, [L, KV, "P", D])
                   for n in ("past_keys", "past_values")]
    graph = helper.make_graph(
        g.nodes, f"{md['model_family']}_prefill", inputs,
        [helper.make_tensor_value_info("hidden_last", TensorProto.FLOAT, [1, hidden]),
         helper.make_tensor_value_info("keys", TensorProto.FLOAT, [L, KV, "T", D]),
         helper.make_tensor_value_info("values", TensorProto.FLOAT, [L, KV, "T", D])],
        g.inits,
    )
    opsets = [helper.make_opsetid("", 17)] + ([helper.make_opsetid("com.microsoft", 1)] if int4 else [])
    model = helper.make_model(graph, opset_imports=opsets)
    model.ir_version = 9
    size = sum(t.ByteSize() for t in g.inits)
    if size < 1.8e9:
        onnx.checker.check_model(model)
        onnx.save(model, str(path))
    else:  # protobuf's 2 GB limit: weights go to an external data file
        onnx.save(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                  location=Path(path).name + ".data", size_threshold=1024)
        onnx.checker.check_model(str(path))


T_BUCKETS = (16, 64, 256)   # larger static T buckets hit a very slow DML path
P_BUCKETS = (64, 256, 1024)


def _bucket(n, buckets):
    for b in buckets:
        if n <= b:
            return b
    raise ValueError(f"{n} exceeds the largest bucket {buckets[-1]}")


class GPUPrefill:
    """DirectML only fuses a graph into one GPU submission when every shape is
    static, which cuts a ~100 ms per-node dispatch overhead to ~10 ms. The new
    tokens (T) and the past (P) are therefore padded to fixed buckets and the
    padding is masked out; a prompt without past gets an all-masked past, so a
    single graph serves every case.

    Each (T, P) session holds its own copy of the weights on the GPU, so only
    the buckets the context can reach are created (SmolLM at 1024: 9, Qwen at
    64: 2) -- by a background thread at start-up, since one costs ~0.7 s."""

    def __init__(self, weights, cache_dir, max_context=1024, p_buckets=None, t_buckets=None,
                 int4=False, sessions=None):
        """sessions: explicit (T, P) bucket pairs instead of all combinations of
        t_buckets x p_buckets (e.g. a small past bucket for short prompts only)."""
        import cache_id
        fam = f"{weights.metadata['model_family']}_{weights.metadata['layers']}l"
        if type(weights).__name__ == "GPTQWeights":
            fam += "_gptq4" if int4 else "_gptq"
        # keyed by the checkpoint, its reader and the graph builder (cache_id.py)
        ident = cache_id.key(BUILDER_VERSION, cache_id.checkpoint_id(weights.root),
                             cache_id.module_fingerprint(weights), int4)
        path = Path(cache_dir) / f"prefill_past_{fam}_{ident}.onnx"
        if not cache_id.valid(path):
            cache_id.publish(path, lambda p: build_model(weights, p, with_past=True, int4=int4),
                             checkpoint=str(weights.root))
        self.path = str(path)
        self.t_buckets = tuple(t_buckets or (b for b in T_BUCKETS if b <= max_context)) or (max_context,)
        # The largest past bucket must cover a past of max_context - 1 tokens.
        self.p_buckets = tuple(sorted(p_buckets or (
            {b for b in P_BUCKETS if b < max_context} | {max_context})))
        self.pairs = sorted(sessions or [(tb, pb) for pb in self.p_buckets for tb in self.t_buckets])
        if sessions:
            self.t_buckets = tuple(sorted({t for t, _ in self.pairs}))
            self.p_buckets = tuple(sorted({p for _, p in self.pairs}))
        self.sess = {}
        self._zeros = {}
        self._lock = threading.Lock()
        self.inv_freq = np.asarray(weights.rope_inv_freq(), np.float32)
        self.emb = weights.raw("token_embedding")
        self.provider = self._session(*self.pairs[0]).get_providers()[0]
        self._warm = threading.Thread(
            target=lambda: [self._session(*k) for k in self.pairs], daemon=True)
        self._warm.start()

    def _session(self, tb, pb):
        with self._lock:
            key = (tb, pb)
            if key not in self.sess:
                o = ort.SessionOptions()
                o.log_severity_level = 3
                o.add_free_dimension_override_by_name("T", tb)
                o.add_free_dimension_override_by_name("S", tb + pb)
                o.add_free_dimension_override_by_name("P", pb)
                self.sess[key] = ort.InferenceSession(
                    self.path, o, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
            return self.sess[key]

    def run(self, ids, past_keys=None, past_values=None):
        """Prefill ``ids`` in segments of at most the largest T bucket, each segment
        attending to everything before it. Same return value as ``_run``."""
        seg = self.t_buckets[-1]
        keys, values = [], []
        for a in range(0, len(ids), seg):
            h, k, v = self._run(ids[a:a + seg], past_keys, past_values)
            keys.append(k)
            values.append(v)
            past_keys = k if past_keys is None else np.concatenate([past_keys, k], axis=2)
            past_values = v if past_values is None else np.concatenate([past_values, v], axis=2)
        return h, np.concatenate(keys, axis=2), np.concatenate(values, axis=2)

    def _run(self, ids, past_keys=None, past_values=None):
        """Prefill ``ids`` at positions P..P+T-1, P = past length (0 without past).
        Returns (normed hidden of the last token, keys, values [L, KV, T, 64])."""
        T = len(ids)
        P = 0 if past_keys is None else past_keys.shape[2]
        tb = _bucket(T, self.t_buckets)
        pb = _bucket(max(P, 1), [p for t, p in self.pairs if t == tb])
        ang = np.arange(P, P + tb, dtype=np.float32)[:, None] * self.inv_freq[None]
        mask = np.full((tb, pb + tb), -1e9, np.float32)
        mask[:, :P] = 0.0
        mask[:, pb:] = np.triu(np.full((tb, tb), -1e9, np.float32), 1)
        x0 = np.zeros((tb, self.emb.shape[1]), np.float32)
        x0[:T] = self.emb[np.asarray(ids)]
        feeds = {"x0": x0, "cos": np.cos(ang), "sin": np.sin(ang), "mask": mask,
                 "last": np.array([T - 1], np.int64)}
        sess = self._session(tb, pb)
        L, KV, D = (sess.get_inputs()[5].shape[i] for i in (0, 1, 3))
        zero = self._zero_past(pb, (L, KV, pb, D)) if P == 0 else None
        if zero is not None:
            # No past: bind an all-zero past that stays on the GPU instead of
            # uploading 2 x L x KV x pb x D floats (150 MB for 3B at 2048) per call.
            b = sess.io_binding()
            for name, arr in feeds.items():
                b.bind_cpu_input(name, arr)
            b.bind_ortvalue_input("past_keys", zero)
            b.bind_ortvalue_input("past_values", zero)
            for out in ("hidden_last", "keys", "values"):
                b.bind_output(out)
            sess.run_with_iobinding(b)
            h, k, v = b.copy_outputs_to_cpu()
            return h[0], k[:, :, :T], v[:, :, :T]
        for name, arr in (("past_keys", past_keys), ("past_values", past_values)):
            buf = np.zeros((L, KV, pb, D), np.float32)
            if P:
                buf[:, :, :P] = arr
            feeds[name] = buf
        h, k, v = sess.run(None, feeds)
        return h[0], k[:, :, :T], v[:, :, :T]

    def _zero_past(self, pb, shape):
        """A GPU-resident zero past for bucket pb, or None (upload zeros per call)
        when the device allocation fails, e.g. with the GPU memory full."""
        if pb not in self._zeros:
            try:
                self._zeros[pb] = ort.OrtValue.ortvalue_from_numpy(
                    np.zeros(shape, np.float32), "dml" if "Dml" in self.provider else "cpu", 0)
            except Exception:  # noqa: BLE001 (ORT's message may not even decode)
                self._zeros[pb] = None
        return self._zeros[pb]


if __name__ == "__main__":
    # Compare against the FP32 CPU reference and time a few prompt lengths.
    from cpu_ref import CPUDecoder
    from hf_weights import HFWeights
    root = Path(__file__).resolve().parents[1]
    import sys
    w = HFWeights(root / "models" / (sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"))
    t = time.perf_counter()
    ctx = 64 if w.metadata["model_family"] == "qwen2" else 1024
    pf = GPUPrefill(w, root / "cache", max_context=ctx)
    print(f"provider {pf.provider}, build/load {time.perf_counter() - t:.1f}s")
    ids = list(np.random.default_rng(0).integers(100, 40000, 96 if ctx > 64 else 60))
    h, k, v = pf.run(ids)
    ref = CPUDecoder(w, context=128)
    for pos, tid in enumerate(ids):
        hr = ref.hidden_step(tid, pos)
    c = lambda a, b: float(a.ravel() @ b.ravel() / np.linalg.norm(a) / np.linalg.norm(b))
    print(f"cos hidden_last {c(h, hr):.5f}  keys {c(k, ref.k[:, :, :len(ids)]):.5f}  "
          f"values {c(v, ref.v[:, :, :len(ids)]):.5f}  argmax equal "
          f"{int(np.argmax(ref.logits(h))) == int(np.argmax(ref.logits(hr)))}")
    # with past: first 64 tokens as past, remaining 32 as new
    cut = len(ids) * 2 // 3
    _, k1, v1 = pf.run(ids[:cut])
    h2, k2, v2 = pf.run(ids[cut:], k1, v1)
    print(f"with past: cos hidden_last {c(h2, hr):.5f}  keys {c(k2, ref.k[:, :, cut:len(ids)]):.5f}")
    for T in (8, 32, 200)[: 3 if ctx > 64 else 1]:
        ids = list(np.random.default_rng(T).integers(100, 40000, T))
        pf.run(ids[:T], k1, v1)
        t = time.perf_counter()
        for _ in range(3):
            pf.run(ids[:T], k1, v1)
        print(f"with 64 past, T={T}: {(time.perf_counter() - t) / 3 * 1e3:.1f} ms")
    for T in (16, 32, 128, 256, 512, 1000) if ctx > 64 else (16, 32, 60):
        ids = list(np.random.default_rng(T).integers(100, 40000, T))
        pf.run(ids)
        t = time.perf_counter()
        for _ in range(3):
            pf.run(ids)
        dt = (time.perf_counter() - t) / 3
        print(f"T={T:5d}  {dt * 1e3:7.1f} ms  ({T / dt:6.0f} tok/s)")
