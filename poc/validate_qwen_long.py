"""Teacher-forced check of the long-context Qwen2.5-0.5B NPU engine.

A long chat prompt plus the FP32 reference's greedy continuation is fed
through the FP32 CPU reference and the NPU engine; top-1 agreement (with
hard misses: reference margin >= 0.5) and step latency are reported per
64-position chunk. With --gpu-head the NPU stops after the final RMSNorm and
the LM head runs on the iGPU (FP16, DirectML); the step time then includes it.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

from cpu_ref import CPUDecoder
from hf_weights import HFWeights
from validate_long import TEXT
from validate_qwen import render

MODEL = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-0.5B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--positions", type=int, help="default: the whole context")
    ap.add_argument("--gpu-head", action="store_true")
    args = ap.parse_args()
    w = HFWeights(MODEL)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    ids = tok.encode(render(TEXT * 8 + "\nSummarize this.")).ids[: args.context - 48]

    from npu_engine import QwenLongEngine
    t0 = time.perf_counter()
    eng = QwenLongEngine(w, max_context=args.context, npu_head=not args.gpu_head)
    eng.warmup()
    head = None
    if args.gpu_head:
        from gpu_head import GPUHead
        head = GPUHead(np.asarray(w.raw("lm_head"), np.float32),
                       Path(__file__).resolve().parents[1] / "cache" / "qwen2.5-0.5b")
        print("LM head on", head.provider)
    print(f"init + compile/load {len(eng.buckets)} buckets: {time.perf_counter() - t0:.1f}s")
    ref = CPUDecoder(w, context=args.context)
    emb = np.asarray(w.raw("token_embedding")).astype(bfloat16)
    seq, rows = list(ids), {}
    n_pos = args.positions or args.context
    for pos in range(n_pos):
        lr = ref.logits(ref.hidden_step(seq[pos], pos))
        t = time.perf_counter()
        ln = eng.step(emb[seq[pos]], pos)
        if head is not None:
            ln = head.logits(np.asarray(ln, np.float32))
        dt = time.perf_counter() - t
        want, got = int(np.argmax(lr)), int(np.argmax(ln))
        top2 = np.sort(lr)[-2:]
        if pos + 1 >= len(seq):
            seq.append(want)
        r = rows.setdefault(pos // 64, dict(agree=0, n=0, hard=0, ms=[], bucket=eng.bucket(pos)))
        r["agree"] += want == got
        r["hard"] += want != got and top2[1] - top2[0] >= 0.5
        r["n"] += 1
        r["ms"].append(dt * 1e3)
    print("\nchunk  positions   bucket  top-1 agree  hard  median ms/step")
    tot = hard = 0
    for c, r in rows.items():
        tot += r["agree"]
        hard += r["hard"]
        print(f"{c:5d}  {c * 64:4d}-{c * 64 + r['n'] - 1:4d}   {r['bucket']:6d}   {r['agree']:3d}/{r['n']:<3d}"
              f"      {r['hard']:3d}   {np.median(r['ms']):8.2f}")
    print(f"\ntotal top-1 agreement vs FP32 {tot}/{n_pos} = {tot / n_pos:.1%}, hard misses {hard}")
    print("continuation:", repr(tok.decode(seq[len(ids):])))


if __name__ == "__main__":
    main()
