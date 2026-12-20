"""Compare the W4A8 NPU engine with CPU models position by position:
FP32, and the fake-quantized W4 g128 / A8 g128 simulation (sim_quant.py)."""

import numpy as np
from ml_dtypes import bfloat16
from pathlib import Path
from tokenizers import Tokenizer

from cpu_ref import CPUDecoder
from hf_weights import HFWeights
from validate_qwen import render

MODEL = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-1.5B-Instruct"


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    w = HFWeights(MODEL)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    ids = tok.encode(render("Why is the sky blue?")).ids[:12]
    fp = CPUDecoder(w, context=64)
    from debug_quant import Custom
    from gptq_weights import GPTQWeights
    gw = GPTQWeights(MODEL.parent / "Qwen2.5-1.5B-Instruct-GPTQ-Int4")
    qs = Custom(gw, act=128)          # GPTQ weights + int8 group activations on the CPU
    from npu_engine import Qwen15Engine
    eng = Qwen15Engine(gw, max_context=64, w4=True)
    emb = np.asarray(gw.raw("token_embedding")).astype(bfloat16)
    print(" pos  cos(npu,fp32) cos(sim,fp32) cos(npu,sim)")
    for pos, t in enumerate(ids):
        a = fp.hidden_step(t, pos)
        b = qs.hidden_step(t, pos)
        c = np.asarray(eng.step(emb[t], pos), np.float32)
        print(f" {pos:3d}  {cos(c, a):.4f}        {cos(b, a):.4f}        {cos(c, b):.4f}")


if __name__ == "__main__":
    main()
