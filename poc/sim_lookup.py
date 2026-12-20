"""Would speculative decoding with prompt-lookup drafts pay off? Generates
greedy answers on the NPU (NPU + iGPU), then replays each answer: at every
step, draft up to K tokens by matching the last n generated/prompt tokens
(n = 3, 2, 1) against the earlier context, and count how many drafts the
greedy answer confirms. Reports tokens per verification pass (an upper bound
for a multi-token engine: every pass also costs more than a plain step).

    python sim_lookup.py [qwen2.5-1.5b-w4] [--k 3]
"""

import argparse

from smol import SmolLM
from validate_long import TEXT

PROMPTS = {
    "chat": ["Why is the sky blue?", "Write a short poem about autumn.",
             "Give me three tips for learning to program.", "What is the capital of Australia?"],
    "rag": ["Here is a text:\n" + TEXT * 2 + "\nSummarize it in three sentences.",
            "Here is a text:\n" + TEXT * 2 + "\nList the key dates it mentions with what happened.",
            "Here is a text:\n" + TEXT * 2 + "\nQuote the sentence about the Republic."],
    "code": ["Write a Python function that checks whether a string is a palindrome, with docstring and tests.",
             "Fix this code:\nfor i in range(10)\n    print(i*i)\nand explain the fix."],
}


def draft(ctx, k):
    for n in (3, 2, 1):
        if len(ctx) <= n:
            continue
        key = ctx[-n:]
        for s in range(len(ctx) - n - 1, -1, -1):  # latest earlier occurrence
            if ctx[s:s + n] == key:
                return ctx[s + n:s + n + k]
    return []


def replay(prompt_ids, out_ids, k):
    ctx, i, passes = list(prompt_ids), 0, 0
    while i < len(out_ids):
        d = draft(ctx, k)
        acc = 0
        while acc < len(d) and i + acc < len(out_ids) and d[acc] == out_ids[i + acc]:
            acc += 1
        step = min(acc + 1, len(out_ids) - i)  # the verified drafts plus one new token
        ctx += out_ids[i:i + step]
        i += step
        passes += 1
    return len(out_ids) / passes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="qwen2.5-1.5b-w4")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()
    llm = SmolLM("npu+gpu", model=args.model)
    for kind, prompts in PROMPTS.items():
        rates = []
        for p in prompts:
            msgs = [{"role": "user", "content": p}]
            text, _ = llm.generate(msgs, max_new=200, repetition_penalty=1.0)
            prompt_ids = llm.fit_prompt(msgs, 64)
            out_ids = llm.encode(text)
            rates.append(replay(prompt_ids, out_ids, args.k))
        print(f"{kind:5s}: tokens per pass with prompt-lookup drafts (k={args.k}): "
              f"{' '.join(f'{r:.2f}' for r in rates)}  mean {sum(rates) / len(rates):.2f}", flush=True)


if __name__ == "__main__":
    main()
