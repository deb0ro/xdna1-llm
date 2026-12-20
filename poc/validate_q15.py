"""Teacher-forced check of the Qwen2.5-1.5B NPU engine against the FP32 CPU
reference (LM head in FP32 on the CPU, so only the NPU part is judged)."""

import argparse
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

from cpu_ref import CPUDecoder
from hf_weights import HFWeights
from validate_qwen import render

MODEL = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-1.5B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--positions", type=int, default=96)
    ap.add_argument("--w4", action="store_true", help="W4A8 engine (RTN int4 from the BF16 weights)")
    ap.add_argument("--gptq", action="store_true",
                    help="W4A8 engine with the official GPTQ-Int4 weights (reference stays FP32/BF16)")
    ap.add_argument("--3b", dest="three", action="store_true",
                    help="Qwen2.5-3B W4A8 (GPTQ-Int4); the reference is the dequantized GPTQ model in FP32")
    ap.add_argument("--gptq-ref", action="store_true",
                    help="with --gptq: the reference is the dequantized GPTQ model in FP32")
    ap.add_argument("--min-top1", type=float, help="gate: fail (exit 1) below this top-1 agreement")
    ap.add_argument("--min-mean-cos", type=float, help="gate: fail below this mean cosine")
    ap.add_argument("--max-hard", type=int, help="gate: fail above this many hard misses")
    ap.add_argument("--prompt", default="Explain in simple terms why the sky looks blue during the day.")
    args = ap.parse_args()
    if args.three:
        from gptq_weights import GPTQWeights
        model = MODEL.parent / "Qwen2.5-3B-Instruct-GPTQ-Int4"
        w = GPTQWeights(model)
    else:
        model, w = MODEL, HFWeights(MODEL)
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    ids = tok.encode(render(args.prompt)).ids
    from npu_engine import Qwen15Engine
    t0 = time.perf_counter()
    ew = w
    if args.three:
        args.w4 = True
    elif args.gptq:
        from gptq_weights import GPTQWeights
        ew = GPTQWeights(MODEL.parent / "Qwen2.5-1.5B-Instruct-GPTQ-Int4")
    eng = Qwen15Engine(ew, max_context=args.context, w4=args.w4 or args.gptq)
    print(f"pack + upload: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    eng.warmup()
    print(f"compile/load {len(eng.buckets)} buckets: {time.perf_counter() - t0:.1f}s")
    if args.gptq_ref:  # judge the NPU arithmetic only: FP32 math on the same GPTQ weights
        w = ew
    ref = CPUDecoder(w, context=args.context)
    emb = np.asarray(ew.raw("token_embedding")).astype(bfloat16)
    seq, agree, hard, times, cos = list(ids), 0, [], [], []
    for pos in range(args.positions):
        hr = ref.hidden_step(seq[pos], pos)
        t = time.perf_counter()
        hn = np.asarray(eng.step(emb[seq[pos]], pos), np.float32)
        times.append(time.perf_counter() - t)
        cos.append(float(hn @ hr / np.linalg.norm(hn) / np.linalg.norm(hr)))
        lr, ln = ref.logits(hr), ref.logits(hn)
        want, got = int(np.argmax(lr)), int(np.argmax(ln))
        top2 = np.sort(lr)[-2:]
        agree += want == got
        if want != got and top2[1] - top2[0] >= 0.5:
            hard.append((pos, round(float(top2[1] - top2[0]), 2)))
        if pos + 1 >= len(seq):
            seq.append(want)
    n = args.positions
    print("continuation:", repr(tok.decode(seq[len(ids):])))
    print(f"top-1 agreement vs FP32 {agree}/{n} = {agree / n:.1%}, hard misses {hard}, "
          f"min cos {min(cos):.5f}, mean cos {np.mean(cos):.5f}")
    print(f"NPU step median {np.median(times) * 1e3:.1f} ms "
          f"(first 32: {np.median(times[1:32]) * 1e3:.1f}, last 32: {np.median(times[-32:]) * 1e3:.1f})")
    if args.min_top1 is not None or args.min_mean_cos is not None or args.max_hard is not None:
        from gate import Gate
        gate = Gate("validate_q15")
        if args.min_top1 is not None:
            gate.check(f"top-1 >= {args.min_top1:.1%}", agree / n >= args.min_top1, f"{agree / n:.1%}")
        if args.min_mean_cos is not None:
            gate.check(f"mean cos >= {args.min_mean_cos}", np.mean(cos) >= args.min_mean_cos,
                       f"{np.mean(cos):.5f}")
        if args.max_hard is not None:
            gate.check(f"hard misses <= {args.max_hard}", len(hard) <= args.max_hard, str(len(hard)))
        gate.done()


if __name__ == "__main__":
    main()
