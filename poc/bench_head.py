"""LM head options on the iGPU (DirectML) for Qwen2.5 (151936 x hidden):
FP16 MatMul (current gpu_head.py) vs. MatMulNBits int8 / int4 (block 128),
plus the CPU cost of sampling from full logits."""

import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from gpu_head import GPUHead
from smol import SmolLM

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "cache" / "head_bench"


def nbits_model(w, bits, block, path):
    """MatMulNBits (com.microsoft): B [N, K/block, block*bits/8] uint8, scales
    [N * K/block], default zero point 2^(bits-1)."""
    n, k = w.shape
    wb = w.reshape(n, k // block, block)
    qmax = 2 ** (bits - 1) - 1
    s = (np.abs(wb).max(axis=2) / qmax).astype(np.float32)
    s[s == 0] = 1
    q = (np.clip(np.rint(wb / s[:, :, None]), -qmax - 1, qmax) + 2 ** (bits - 1)).astype(np.uint8)
    if bits == 4:
        q = (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).astype(np.uint8)
    nodes = [
        helper.make_node("Cast", ["hidden"], ["h16"], to=TensorProto.FLOAT16),
        helper.make_node("MatMulNBits", ["h16", "B", "S"], ["l16"], domain="com.microsoft",
                         K=k, N=n, bits=bits, block_size=block),
        helper.make_node("Cast", ["l16"], ["logits"], to=TensorProto.FLOAT),
        helper.make_node("ArgMax", ["l16"], ["token"], axis=1, keepdims=0),
    ]
    g = helper.make_graph(
        nodes, "lm_head_nbits",
        [helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, k])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, n]),
         helper.make_tensor_value_info("token", TensorProto.INT64, [1])],
        [numpy_helper.from_array(q, "B"), numpy_helper.from_array(s.reshape(-1).astype(np.float16), "S")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)])
    m.ir_version = 9
    onnx.save(m, str(path))


def timeit(fn, n=50):
    for _ in range(5):
        fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1e3


def main():
    from gptq_weights import GPTQWeights
    w = np.asarray(GPTQWeights(ROOT / "models" / "Qwen2.5-1.5B-Instruct-GPTQ-Int4").raw("lm_head"), np.float32)
    rng = np.random.default_rng(0)
    xs = [rng.standard_normal(w.shape[1]).astype(np.float32) * 2 for _ in range(32)]
    ref = [w @ x for x in xs]
    SCRATCH.mkdir(parents=True, exist_ok=True)
    head = GPUHead(w, SCRATCH / "fp16")
    print(f"fp16 MatMul ({head.provider}): logits {timeit(lambda: head.logits(xs[0])):.2f} ms, "
          f"argmax {timeit(lambda: head.argmax(xs[0])):.2f} ms")
    for bits in (8, 4):
        path = SCRATCH / f"lm_head_nbits{bits}.onnx"
        if not path.exists():
            nbits_model(w, bits, 128, path)
        o = ort.SessionOptions()
        o.log_severity_level = 3
        try:
            sess = ort.InferenceSession(str(path), o, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        except Exception as e:
            print(f"int{bits}: session failed: {str(e)[:120]}")
            continue
        run = lambda x, out: sess.run([out], {"hidden": x[None]})[0]
        agree = np.mean([int(run(x, "token")[0]) == int(np.argmax(r)) for x, r in zip(xs, ref)])
        err = max(float(np.abs(run(x, "logits")[0] - r).max() / np.abs(r).max()) for x, r in zip(xs, ref))
        print(f"MatMulNBits int{bits}: logits {timeit(lambda: run(xs[0], 'logits')):.2f} ms, "
              f"argmax {timeit(lambda: run(xs[0], 'token')):.2f} ms, argmax agree {agree:.0%}, "
              f"max rel err {err:.4f}")
    logits = ref[0].copy()
    seq = list(rng.integers(0, w.shape[0], 300))
    rng2 = np.random.default_rng(1)
    print(f"CPU sampling (penalty 1.1, T=0.7, top-p 0.9) over {w.shape[0]} logits: "
          f"{timeit(lambda: SmolLM._sample(logits.copy(), seq, 0.7, 0.9, 1.1, rng2), 20):.2f} ms")


if __name__ == "__main__":
    main()
