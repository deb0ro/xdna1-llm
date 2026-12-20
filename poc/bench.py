"""Compare placements on identical greedy generations.

Each run starts from an empty K/V cache (no prefix reuse), so TTFT includes
the whole prompt prefill. Reports medians over --runs.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from smol import DEFAULT_MODEL, MODELS, PLACEMENTS, SmolLM

PROMPTS = [
    "Why is the sky blue?",
    "Write a haiku about the ocean.",
    "Give me one tip for learning to program.",
]


PREFILL_PHASES = ("gpu_prefill", "moe_prefill")


def per_unit(phase, st):
    """Denominator of a phase's time: prefilled prompt tokens for a prefill
    phase, else its number of calls (decoder steps, LM-head evaluations)."""
    if phase in PREFILL_PHASES:
        return max(1, st.prompt_tokens - st.cached_tokens)
    return max(1, st.counts.get(phase, 1))


def unit_name(phase):
    return "/prompt token" if phase in PREFILL_PHASES else "/call"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(MODELS), default=DEFAULT_MODEL)
    ap.add_argument("--placements", nargs="+", default=list(PLACEMENTS), choices=PLACEMENTS)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--report")
    args = ap.parse_args()

    results, texts = {}, {}
    for placement in args.placements:
        llm = SmolLM(placement, model=args.model)
        if llm.prefill is not None:
            llm.prefill._warm.join()
        llm.generate([{"role": "user", "content": "Hi"}], max_new=2)  # JIT / warm-up
        ttft, tps, phases, outs = [], [], {}, []
        for _ in range(args.runs):
            for p in PROMPTS:
                llm._cached = []  # force full prefill
                text, st = llm.generate([{"role": "user", "content": p}], max_new=args.max_new,
                                        temperature=0.0, repetition_penalty=1.0)
                ttft.append(st.ttft)
                tps.append(st.tok_s)
                for k, v in st.phases.items():
                    phases.setdefault(k, []).append(v / per_unit(k, st) * 1e3)
                outs.append(text)
        results[placement] = {
            "ttft_ms_median": float(np.median(ttft) * 1e3),
            "decode_tok_s_median": float(np.median(tps)),
            # prefill phases per prefilled prompt token, the others per call
            # (e.g. per decoder step); wall time of each phase
            "ms_per_unit": {f"{k} ({unit_name(k)})": float(np.median(v)) for k, v in phases.items()},
        }
        texts[placement] = outs[: len(PROMPTS)]
        r = results[placement]
        print(f"{placement:8s} TTFT {r['ttft_ms_median']:6.0f} ms   decode {r['decode_tok_s_median']:6.1f} tok/s   "
              + "  ".join(f"{k} {v:.2f} ms" for k, v in r["ms_per_unit"].items()), flush=True)
        del llm

    print("\nfirst-run outputs:")
    for i, p in enumerate(PROMPTS):
        print(f"\n### {p}")
        for pl in texts:
            print(f"  [{pl}] {texts[pl][i]!r}")
    report = args.report or str(Path(__file__).with_name(f"bench_{args.model}.json"))
    Path(report).write_text(json.dumps({"results": results, "outputs": texts}, indent=2))


if __name__ == "__main__":
    main()
