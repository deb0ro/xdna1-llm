"""Teacher-forced top-1 agreement of the NPU engine on chat prompts.

Mirrors hawkpoint-npu-llm's engine gate: a CPU BF16-emulating reference
generates each answer greedily up to the 64-token context, the NPU engine is
teacher-forced on the same tokens, and every generated position's argmax is
compared. Disagreements where the reference's top-1/top-2 logit margin is
below NEAR_TIE are expected BF16 near-ties; larger ones are "hard misses".
"""

from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

import chat_template
from cpu_ref import CPUDecoder
from hf_weights import HFWeights

MODEL = Path(__file__).resolve().parents[1] / "models" / "SmolLM2-135M-Instruct"
PROMPTS = [
    "Explain in simple terms why the sky looks blue during the day.",
    "Write a haiku about the ocean.",
    "What is 12 times 7?",
    "List three uses of copper.",
    "Translate 'good morning' into French and Spanish.",
    "Give me one tip for learning to program.",
]
NEAR_TIE = 0.5
CONTEXT = 64


def main():
    w = HFWeights(MODEL)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    ref = CPUDecoder(w, context=CONTEXT, bf16=True)
    from npu_engine import NPUDecoderEngine
    eng = NPUDecoderEngine(w)
    emb = np.asarray(w.raw("token_embedding")).astype(bfloat16)

    total = agree = 0
    hard = []
    for p in PROMPTS:
        ids = tok.encode(chat_template.render([{"role": "user", "content": p}])).ids
        seq = list(ids)
        ref.reset()
        eng.reset()
        for pos in range(CONTEXT):
            hr = ref.hidden_step(seq[pos], pos)
            hn = np.asarray(eng.step(emb[seq[pos]], pos), np.float32)
            if pos < len(ids) - 1:
                continue
            lr, ln = ref.logits(hr), ref.logits(hn)
            top2 = np.sort(lr)[-2:]
            want, got = int(np.argmax(lr)), int(np.argmax(ln))
            total += 1
            agree += want == got
            if want != got and top2[1] - top2[0] >= NEAR_TIE:
                hard.append((p[:30], pos, float(top2[1] - top2[0])))
            if pos + 1 < CONTEXT:
                seq.append(want)
        print(f"{p[:50]!r:55} -> {tok.decode(seq[len(ids):])[:70]!r}")
    print(f"\nteacher-forced top-1 agreement: {agree}/{total} = {agree / total:.1%}")
    print(f"hard misses (ref margin >= {NEAR_TIE}): {len(hard)}")
    for h in hard:
        print("  ", h)


if __name__ == "__main__":
    main()
