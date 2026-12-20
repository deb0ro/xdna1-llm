"""Two-stage LM head: int4 MatMulNBits + TopK on the iGPU, exact rescoring of
the candidates on the CPU. Recall of the exact argmax among the int4 top-K,
measured on real final hidden states of Qwen2.5-1.5B (GPU prefill of prompt
prefixes), and timing."""

import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer

from bench_head import timeit
from gpu_prefill import GPUPrefill
from gptq_weights import GPTQWeights
from sim_quant import PROMPTS
from validate_qwen import render

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "cache" / "head_bench"


def topk_model(w, block, k_top, path):
    n, k = w.shape
    wb = w.reshape(n, k // block, block)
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
    g = helper.make_graph(
        nodes, "lm_head_topk",
        [helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, k])],
        [helper.make_tensor_value_info("vals", TensorProto.FLOAT16, [1, k_top]),
         helper.make_tensor_value_info("idx", TensorProto.INT64, [1, k_top])],
        [numpy_helper.from_array(q, "B"), numpy_helper.from_array(s.reshape(-1).astype(np.float16), "S"),
         numpy_helper.from_array(np.array([k_top], np.int64), "kk")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)])
    m.ir_version = 9
    onnx.save(m, str(path))


def main():
    gw = GPTQWeights(ROOT / "models" / "Qwen2.5-1.5B-Instruct-GPTQ-Int4")
    w = np.asarray(gw.raw("lm_head"), np.float32)
    tok = Tokenizer.from_file(str(ROOT / "models" / "Qwen2.5-1.5B-Instruct" / "tokenizer.json"))
    pf = GPUPrefill(gw, ROOT / "cache", max_context=512, p_buckets=(512,), t_buckets=(64,))
    hs = []
    for p in PROMPTS + ["Tell me a short story about a fox.", "What is 17 times 23?"]:
        ids = tok.encode(render(p)).ids
        for cut in range(len(ids) - 12, len(ids) + 1, 2):
            h, _, _ = pf.run(ids[:cut])
            hs.append(np.asarray(h, np.float32))
    print(f"{len(hs)} real hidden states")
    exact = [int(np.argmax(w @ h)) for h in hs]
    SCRATCH.mkdir(parents=True, exist_ok=True)
    for block in (32, 128):
        path = SCRATCH / f"lm_head_int4_b{block}_top64.onnx"
        if not path.exists():
            topk_model(w, block, 64, path)
        o = ort.SessionOptions()
        o.log_severity_level = 3
        sess = ort.InferenceSession(str(path), o, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        tops = [sess.run(["idx"], {"hidden": h[None]})[0][0] for h in hs]
        rec = {k: np.mean([e in t[:k] for e, t in zip(exact, tops)]) for k in (1, 4, 16, 64)}
        # full two-stage decision: rescore the 64 candidates exactly
        chosen = [int(t[np.argmax(w[t] @ h)]) for t, h in zip(tops, hs)]
        t_gpu = timeit(lambda: sess.run(["idx"], {"hidden": hs[0][None]}))
        t_all = timeit(lambda: (lambda t: t[np.argmax(w[t] @ hs[0])])(sess.run(["idx"], {"hidden": hs[0][None]})[0][0]))
        print(f"int4 block {block:3d}: recall@1 {rec[1]:.0%} @4 {rec[4]:.0%} @16 {rec[16]:.0%} @64 {rec[64]:.0%} | "
              f"two-stage argmax == exact {np.mean(np.array(chosen) == np.array(exact)):.0%} | "
              f"GPU {t_gpu:.2f} ms, with CPU rescoring {t_all:.2f} ms")


if __name__ == "__main__":
    main()
