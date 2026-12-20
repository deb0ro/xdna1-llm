"""Check the NPU engine against CPU references, position by position.

Teacher-forced: every path sees the same token sequence (the FP32
reference's own greedy continuation), so each position compares like with
like. Two references are used:

  fp32  plain FP32 NumPy decoder
  bf16  the same decoder rounding activations to BF16 where the NPU kernels
        do -- shows how much of the NPU/FP32 gap is BF16 itself
"""

import argparse
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

from cpu_ref import CPUDecoder
from hf_weights import HFWeights

MODEL = Path(__file__).resolve().parents[1] / "models" / "SmolLM2-135M-Instruct"


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--tokens", type=int, default=24)
    args = ap.parse_args()

    w = HFWeights(MODEL)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    ids = tok.encode(args.prompt).ids

    fp32, bf16 = CPUDecoder(w), CPUDecoder(w, bf16=True)
    seq, ref32, ref16 = list(ids), [], []
    for pos in range(len(ids) + args.tokens - 1):
        h = fp32.hidden_step(seq[pos], pos)
        ref32.append(h)
        ref16.append(bf16.hidden_step(seq[pos], pos))
        if pos >= len(ids) - 1:
            seq.append(int(np.argmax(fp32.logits(h))))
    print("FP32 greedy:", repr(tok.decode(seq[len(ids):])))

    from npu_engine import NPUDecoderEngine
    eng = NPUDecoderEngine(w)
    emb = np.asarray(w.raw("token_embedding")).astype(bfloat16)
    am = lambda h: int(np.argmax(fp32.logits(h)))
    stats = dict(npu32=0, npu16=0, b16_32=0)
    times = []
    print(" pos  cos(npu,fp32) cos(npu,bf16) cos(bf16,fp32)  argmax npu/bf16/fp32")
    for pos in range(len(ref32)):
        t0 = time.perf_counter()
        h = np.asarray(eng.step(emb[seq[pos]], pos), dtype=np.float32)
        times.append(time.perf_counter() - t0)
        a, b, c = am(h), am(ref16[pos]), am(ref32[pos])
        stats["npu32"] += a == c
        stats["npu16"] += a == b
        stats["b16_32"] += b == c
        print(f" {pos:3d}  {cos(h, ref32[pos]):.5f}       {cos(h, ref16[pos]):.5f}       "
              f"{cos(ref16[pos], ref32[pos]):.5f}         {a}/{b}/{c}")
    n = len(ref32)
    print(f"\nargmax agreement: npu~fp32 {stats['npu32']}/{n}, npu~bf16 {stats['npu16']}/{n}, "
          f"bf16~fp32 {stats['b16_32']}/{n}")
    print(f"first call {times[0]:.2f}s (incl. JIT/xclbin load), "
          f"steady median {np.median(times[1:]) * 1e3:.2f} ms/token")


if __name__ == "__main__":
    main()
