"""Teacher-forced top-1 agreement of the Qwen2.5-0.5B NPU engine with the FP32
CPU reference on chat prompts (64-token context), plus step latency."""

import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

from cpu_ref import CPUDecoder
from hf_weights import HFWeights

MODEL = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-0.5B-Instruct"
PROMPTS = [
    "Why is the sky blue?",
    "Write a haiku about the ocean.",
    "List three uses of copper.",
    "Give me one tip for learning to program.",
]
NEAR_TIE = 0.5


def render(user):
    return ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
            f"assistant.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")


def main():
    w = HFWeights(MODEL)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    from npu_engine import QwenNPUEngine
    t0 = time.perf_counter()
    eng = QwenNPUEngine(w)
    print(f"pack + upload: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    eng.step(np.zeros(896, bfloat16), 0, logits=False)
    eng.step(np.zeros(896, bfloat16), 0, logits=True)
    print(f"compile/load both variants: {time.perf_counter() - t0:.1f}s")
    ref = CPUDecoder(w, context=64)
    emb = np.asarray(w.raw("token_embedding")).astype(bfloat16)
    total = agree = 0
    hard, t_pre, t_dec = [], [], []
    for p in PROMPTS:
        ids = tok.encode(render(p)).ids
        seq = list(ids)
        eng.reset()
        for pos in range(64):
            hr = ref.hidden_step(seq[pos], pos)
            last_prompt = pos < len(ids) - 1
            t = time.perf_counter()
            ln = eng.step(emb[seq[pos]], pos, logits=not last_prompt)
            (t_pre if last_prompt else t_dec).append(time.perf_counter() - t)
            if last_prompt:
                continue
            lr = ref.logits(hr)
            want, got = int(np.argmax(lr)), int(np.argmax(ln))
            top2 = np.sort(lr)[-2:]
            total += 1
            agree += want == got
            if want != got and top2[1] - top2[0] >= NEAR_TIE:
                hard.append((p[:25], pos, round(float(top2[1] - top2[0]), 3)))
            if pos + 1 < 64:
                seq.append(want)
        print(f"{p!r:45} -> {tok.decode(seq[len(ids):])[:80]!r}")
    print(f"\nteacher-forced top-1 agreement vs FP32: {agree}/{total} = {agree / total:.1%}; "
          f"hard misses (margin >= {NEAR_TIE}): {hard}")
    print(f"NPU step: prefill (no LM head) median {np.median(t_pre) * 1e3:.1f} ms, "
          f"decode (with LM head) median {np.median(t_dec) * 1e3:.1f} ms "
          f"-> {1 / np.median(t_dec):.1f} tok/s")


if __name__ == "__main__":
    main()
