"""Causal attention of a prefill batch on the iGPU (DirectML), for the MoE
engine's prompt prefill (qmoe_prefill.py): the host's NumPy attention grows
with the context (a 64-token batch at 2048 positions: ~24 ms per layer on the
CPU).

Graph (FP32, no weights): per KV head g the 8 query heads' rows of all T
tokens against the P keys / values,

    S = Q[g] K[g]^T / sqrt(128) + bias,  A = softmax(S),  O[g] = A V[g]

with Q [KV, 8T, 128] (token-major within a head group), K / V [KV, P, 128]
and bias [T, P] (0 or -inf: causal mask and padding). DirectML fuses a graph
only with static shapes, so one session per power-of-two P bucket (the keys
padded, the padding masked).
"""

import os
import threading
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

KV, HPK, D = 4, 8, 128
BUILDER_VERSION = 1


def build_model(path):
    f = TensorProto.FLOAT
    nodes = [
        helper.make_node("Transpose", ["k"], ["kt"], perm=[0, 2, 1]),               # [KV, D, P]
        helper.make_node("MatMul", ["q", "kt"], ["s0"]),                           # [KV, 8T, P]
        helper.make_node("Mul", ["s0", "scale"], ["s1"]),
        helper.make_node("Shape", ["s1"], ["shp"]),
        helper.make_node("Shape", ["k"], ["kshape"]),
        helper.make_node("Slice", ["kshape", "one", "two"], ["pdim"]),               # [P]
        helper.make_node("Concat", ["grp", "pdim"], ["grp4"], axis=0),
        helper.make_node("Reshape", ["s1", "grp4"], ["s2"]),                         # [KV, T, 8, P]
        helper.make_node("Unsqueeze", ["bias", "ax"], ["b1"]),                       # [T, 1, P]
        helper.make_node("Add", ["s2", "b1"], ["s3"]),
        helper.make_node("Softmax", ["s3"], ["p0"], axis=-1),
        helper.make_node("Reshape", ["p0", "shp"], ["p1"]),                          # [KV, 8T, P]
        helper.make_node("MatMul", ["p1", "v"], ["out"]),                           # [KV, 8T, D]
    ]
    inits = [
        helper.make_tensor("scale", f, [], [1.0 / np.sqrt(D)]),
        helper.make_tensor("grp", TensorProto.INT64, [3], [KV, -1, HPK]),
        helper.make_tensor("one", TensorProto.INT64, [1], [1]),
        helper.make_tensor("two", TensorProto.INT64, [1], [2]),
        helper.make_tensor("ax", TensorProto.INT64, [1], [1]),
    ]
    graph = helper.make_graph(
        nodes, "prefill_attention",
        [helper.make_tensor_value_info("q", f, [KV, "Q", D]),
         helper.make_tensor_value_info("k", f, [KV, "P", D]),
         helper.make_tensor_value_info("v", f, [KV, "P", D]),
         helper.make_tensor_value_info("bias", f, ["T", "P"])],
        [helper.make_tensor_value_info("out", f, [KV, "Q", D])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def for_placement(allowed, cache_dir, tokens, max_positions):
    """The prefill's GPUAttention, or None (attention on the CPU) when the
    placement keeps the iGPU free (allowed False), XDNA_PF_GPU_ATTN=0, or
    DirectML is unavailable. No ONNX session is created unless it is used."""
    if not allowed or os.environ.get("XDNA_PF_GPU_ATTN", "1") == "0":
        return None
    try:
        ga = GPUAttention(cache_dir, tokens, max_positions)
    except Exception as e:                             # no DirectML: attention stays on the CPU
        print(f"GPU attention unavailable ({e}); using the CPU", flush=True)
        return None
    if ga.provider != "DmlExecutionProvider":
        print("GPU attention unavailable (no DirectML); using the CPU", flush=True)
        return None
    return ga


class GPUAttention:
    """attend(q [T, 32, 128], keys / values [KV, P, 128], positions [T]) ->
    [T, 32, 128] FP32, on the iGPU."""

    def __init__(self, cache_dir, tokens, max_positions=2048, min_bucket=128):
        import cache_id
        path = Path(cache_dir) / f"prefill_attention_v{BUILDER_VERSION}.onnx"
        if not cache_id.valid(path):
            cache_id.publish(path, build_model)
        self.path, self.tokens = str(path), tokens
        self.buckets = []
        b = min_bucket
        while b < max_positions:
            self.buckets.append(b)
            b *= 2
        self.buckets.append(max_positions)
        self._sess, self._lock = {}, threading.Lock()
        self.provider = self._session(self.buckets[0]).get_providers()[0]

    def _session(self, p):
        with self._lock:
            if p not in self._sess:
                o = ort.SessionOptions()
                o.log_severity_level = 3
                o.add_free_dimension_override_by_name("Q", HPK * self.tokens)
                o.add_free_dimension_override_by_name("T", self.tokens)
                o.add_free_dimension_override_by_name("P", p)
                self._sess[p] = ort.InferenceSession(
                    self.path, o, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
            return self._sess[p]

    def attend(self, q, keys, values, positions):
        T, B = q.shape[0], self.tokens
        P = keys.shape[1]
        bucket = next(b for b in self.buckets if b >= P)
        qg = np.zeros((KV, B, HPK, D), np.float32)
        qg[:, :T] = q.reshape(T, KV, HPK, D).transpose(1, 0, 2, 3)
        kp = np.zeros((KV, bucket, D), np.float32)
        vp = np.zeros((KV, bucket, D), np.float32)
        kp[:, :P], vp[:, :P] = keys, values
        pos = np.full(B, positions[-1], np.int64)
        pos[:T] = positions
        bias = np.where(np.arange(bucket)[None, :] > pos[:, None], np.float32(-np.inf), np.float32(0))
        out = self._session(bucket).run(["out"], {"q": qg.reshape(KV, B * HPK, D), "k": kp, "v": vp,
                                                  "bias": bias})[0]
        return out.reshape(KV, B, HPK, D)[:, :T].transpose(1, 0, 2, 3).reshape(T, KV * HPK, D)
