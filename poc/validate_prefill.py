"""GPU prefill + NPU decode vs. NPU-only prefill.

For each prompt the FP32 CPU reference produces a greedy continuation. Both
paths then fill the NPU cache with the prompt -- (A) NPU token by token, (B)
iGPU in one pass with the K/V handed to the NPU -- and the NPU decodes
teacher-forced along the reference continuation. Reported: prefill time and
top-1 agreement with the reference at every continuation position.

    python validate_prefill.py                       # SmolLM2-135M, context 1024
    python validate_prefill.py --model qwen2.5-0.5b  # Qwen2.5-0.5B, context 512
    python validate_prefill.py --model qwen2.5-1.5b  # Qwen2.5-1.5B, context 512
    python validate_prefill.py --model qwen2.5-3b-w4 # W4A8 3B (GPTQ), int4 GPU prefill
"""

import argparse
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

import chat_template
from cpu_ref import CPUDecoder
from gpu_prefill import GPUPrefill
from hf_weights import HFWeights
from smol import MODELS
from validate_long import TEXT

ROOT = Path(__file__).resolve().parents[1]
CONT = 32
PROMPTS = [
    "Why is the sky blue?",
    "Write a haiku about the ocean.",
    "List three uses of copper.",
    TEXT * 2 + "\nWhen did the Western Roman empire fall?",
    TEXT * 5 + "\nSummarize the history of Rome in two sentences.",
]
# ~1700 tokens, for the 2048-token contexts of the W4A8 Qwen engines (--long)
LONG = TEXT * 13 + "\nWhat were the three most important turning points in this history?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(MODELS), default="smollm2-135m")
    ap.add_argument("--long", action="store_true", help="only the ~1700-token prompt")
    args = ap.parse_args()
    prompts = [LONG] if args.long else PROMPTS
    spec = MODELS[args.model]
    if spec.get("gptq"):
        from gptq_weights import GPTQWeights
        w = GPTQWeights(ROOT / "models" / spec["dir"])
    else:
        w = HFWeights(ROOT / "models" / spec["dir"])
    tok = Tokenizer.from_file(str(ROOT / "models" / spec.get("tokenizer_dir", spec["dir"]) / "tokenizer.json"))
    ctx = spec["context"]
    if spec.get("gptq"):  # W4A8 engines; the reference is the dequantized checkpoint
        from npu_engine import Qwen15Engine
        eng = Qwen15Engine(w, max_context=ctx, w4=True)
    elif args.model == "qwen2.5-1.5b":
        from npu_engine import Qwen15Engine
        eng = Qwen15Engine(w, max_context=ctx)
    elif args.model == "qwen2.5-0.5b":
        from npu_engine import QwenLongEngine
        eng = QwenLongEngine(w, max_context=ctx)
    else:
        from npu_engine import NPULongEngine
        eng = NPULongEngine(w, max_context=ctx)
    eng.warmup()
    pf = GPUPrefill(w, ROOT / "cache", max_context=ctx, p_buckets=spec.get("prefill_p_buckets"),
                    t_buckets=spec.get("prefill_t_buckets"), int4=spec.get("prefill_int4", False))
    qwen = getattr(eng, "npu_head", False)  # engine returns logits (else the normed hidden)
    pf._warm.join()
    emb = np.asarray(w.raw("token_embedding")).astype(bfloat16)
    ref = CPUDecoder(w, context=ctx)

    # Both engines expose step(); SmolLM's returns the normed hidden state
    # (logits via the CPU LM head here), Qwen's returns logits directly.
    def logits_of(out):
        return np.asarray(out, np.float32) if qwen else ref.logits(np.asarray(out, np.float32))

    tot = {"npu": [0, 0.0], "gpu": [0, 0.0]}
    n_all = 0
    print(f"{'prompt':42s} {'tokens':>6s} | {'NPU prefill':>11s} {'agree':>6s} | {'GPU prefill':>11s} {'agree':>6s}")
    for p in prompts:
        ids = tok.encode(chat_template.render([{"role": "user", "content": p}], system=spec["system"]),
                         add_special_tokens=False).ids[: ctx - CONT]
        cont = []
        for pos, t in enumerate(ids):
            h = ref.hidden_step(t, pos)
        for j in range(CONT):
            cont.append(int(np.argmax(ref.logits(h))))
            h = ref.hidden_step(cont[-1], len(ids) + j)
        row = []
        for path in ("npu", "gpu"):
            eng.reset()
            t0 = time.perf_counter()
            if path == "npu":
                for pos, t in enumerate(ids):
                    out = eng.step(emb[t], pos)
            elif qwen:  # GPU up to the last prompt token, NPU runs that one with its LM head
                _, k, v = pf.run(ids[:-1])
                eng.write_kv(0, k, v)
                out = eng.step(emb[ids[-1]], len(ids) - 1)
            else:
                h, k, v = pf.run(ids)
                eng.write_kv(0, k, v)
                out = h
            dt = time.perf_counter() - t0
            agree = 0
            for j, want in enumerate(cont):
                agree += int(np.argmax(logits_of(out))) == want
                out = eng.step(emb[want], len(ids) + j)
            tot[path][0] += agree
            tot[path][1] += dt
            row.append((dt, agree))
        n_all += CONT
        print(f"{p[:40]!r:42s} {len(ids):6d} | {row[0][0] * 1e3:8.0f} ms {row[0][1]:3d}/{CONT} "
              f"| {row[1][0] * 1e3:8.0f} ms {row[1][1]:3d}/{CONT}")
    for path, (a, t) in tot.items():
        print(f"{path.upper()} prefill: total {t:.2f} s, continuation agreement {a}/{n_all} = {a / n_all:.1%}")


if __name__ == "__main__":
    main()
