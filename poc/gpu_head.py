"""LM head (final projection to the 49,152-token vocabulary) on the iGPU.

The tied embedding matrix is kept resident on the Radeon 780M as an FP16
ONNX initializer and run through ONNX Runtime's DirectML provider. The graph
also returns the argmax, so greedy decoding only needs one int back.
"""

import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def build_model(lm_head, path):
    w = numpy_helper.from_array(np.ascontiguousarray(lm_head.T.astype(np.float16)), "W")
    nodes = [
        helper.make_node("Cast", ["hidden"], ["h16"], to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["h16", "W"], ["l16"]),
        helper.make_node("Cast", ["l16"], ["logits"], to=TensorProto.FLOAT),
        helper.make_node("ArgMax", ["l16"], ["token"], axis=1, keepdims=0),
    ]
    vocab, hidden = lm_head.shape
    graph = helper.make_graph(
        nodes, "lm_head",
        [helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, hidden])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, vocab]),
         helper.make_tensor_value_info("token", TensorProto.INT64, [1])],
        [w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))


def _cached(cache_dir, stem, ident, build):
    """ONNX file ``stem`` in ``cache_dir`` for the checkpoint ``ident``
    (cache_id.checkpoint_id), built atomically on first use."""
    import cache_id
    path = Path(cache_dir) / (f"{stem}_{cache_id.key(HEAD_BUILDER_VERSION, ident)}.onnx"
                              if ident else f"{stem}.onnx")
    if not cache_id.valid(path):
        cache_id.publish(path, build)
    return path


# Version of the head graphs: part of their cache key, bump it when they change.
HEAD_BUILDER_VERSION = 1


class GPUHead:
    def __init__(self, lm_head, cache_dir, ident=""):
        """ident: checkpoint identity for the cache key (cache_id.checkpoint_id)."""
        path = _cached(cache_dir, "lm_head_fp16", ident,
                       lambda p: build_model(np.asarray(lm_head, np.float32), p))
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(
            str(path), opts, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        self.provider = self.sess.get_providers()[0]

    def logits(self, normed):
        return self.sess.run(["logits"], {"hidden": np.asarray(normed, np.float32)[None]})[0][0]

    def argmax(self, normed):
        return int(self.sess.run(["token"], {"hidden": np.asarray(normed, np.float32)[None]})[0][0])


def build_int4_topk_model(lm_head, path, block=128, k_top=64):
    """int4 LM head (MatMulNBits, symmetric per 128-column block) + TopK."""
    n, k = lm_head.shape
    wb = np.asarray(lm_head, np.float32).reshape(n, k // block, block)
    s = (np.abs(wb).max(axis=2) / 7).astype(np.float32)
    s[s == 0] = 1
    q = (np.clip(np.rint(wb / s[:, :, None]), -8, 7) + 8).astype(np.uint8)
    q = (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).astype(np.uint8)
    nodes = [
        helper.make_node("Cast", ["hidden"], ["h16"], to=TensorProto.FLOAT16),
        helper.make_node("MatMulNBits", ["h16", "B", "S"], ["l16"], domain="com.microsoft",
                         K=k, N=n, bits=4, block_size=block),
        helper.make_node("TopK", ["l16", "kk"], ["vals", "idx"], axis=1),
    ]
    graph = helper.make_graph(
        nodes, "lm_head_int4_topk",
        [helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, k])],
        [helper.make_tensor_value_info("vals", TensorProto.FLOAT16, [1, k_top]),
         helper.make_tensor_value_info("idx", TensorProto.INT64, [1, k_top])],
        [numpy_helper.from_array(q, "B"), numpy_helper.from_array(s.reshape(-1).astype(np.float16), "S"),
         numpy_helper.from_array(np.array([k_top], np.int64), "kk")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17),
                                                    helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 9
    onnx.save(model, str(path))


class TwoStageHead:
    """LM head in two stages: int4 logits + top-64 on the iGPU (MatMulNBits,
    2.4 ms for Qwen2.5-1.5B's 151936 x 1536 head instead of 6-7 ms in FP16),
    then exact FP32 logits of those 64 candidates on the CPU. On real hidden
    states of Qwen2.5-1.5B the exact argmax was always among the int4 top-16,
    so the result equals the full head (bench_head2.py).

    ``logits`` returns (candidate token ids, their exact logits) -- sampling
    works on those 64, which also avoids sorting the whole vocabulary."""

    def __init__(self, lm_head, cache_dir, k_top=64, ident=""):
        path = _cached(cache_dir, f"lm_head_int4_top{k_top}", ident,
                       lambda p: build_int4_topk_model(lm_head, p, k_top=k_top))
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(
            str(path), opts, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        self.provider = self.sess.get_providers()[0]
        self.rows = np.ascontiguousarray(np.asarray(lm_head).astype(np.float16))  # CPU rescoring

    def logits(self, normed):
        h = np.asarray(normed, np.float32)
        idx = self.sess.run(["idx"], {"hidden": h[None]})[0][0]
        return idx, self.rows[idx].astype(np.float32) @ h

    def argmax(self, normed):
        idx, exact = self.logits(normed)
        return int(idx[int(np.argmax(exact))])


if __name__ == "__main__":
    from hf_weights import HFWeights
    root = Path(__file__).resolve().parents[1]
    w = HFWeights(root / "models" / "SmolLM2-135M-Instruct")
    W = np.asarray(w.raw("lm_head"), np.float32)
    head = GPUHead(W, root / "cache")
    print("provider:", head.provider)
    x = np.random.randn(576).astype(np.float32)
    ref = W @ x
    print("max rel err fp16 vs fp32:", float(np.abs(head.logits(x) - ref).max() / np.abs(ref).max()))
    print("argmax equal:", head.argmax(x) == int(np.argmax(ref)))
    for name, fn in [("gpu logits", head.logits), ("gpu argmax", head.argmax), ("cpu fp32", lambda v: W @ v)]:
        for _ in range(5):
            fn(x)
        t = time.perf_counter()
        for _ in range(100):
            fn(x)
        print(f"{name:11s} {(time.perf_counter() - t) * 10:.3f} ms")
