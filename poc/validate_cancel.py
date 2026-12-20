"""Gate of request cancellation on the NPU (ASTRA-005): a long prompt's
prefill and a decode are cancelled mid-way, and the engine must stop soon,
stay usable and keep a consistent K/V prefix.

  1. reference: prompt A, greedy, from an empty cache;
  2. prompt B (~1500 tokens, shares only the chat template with A) cancelled
     ``--after`` s into its prefill: Cancelled within --max-stop s, the engine
     not broken, the prefix cache back to what A and B share;
  3. prompt A again: the same tokens as the reference (only the shared prefix
     reused, the rest recomputed over B's leftover K/V);
  4. prompt B decoded and cancelled after a few tokens: the whole prompt stays
     cached, and B once more continues from it to the same text as an
     uninterrupted run of B.

    python validate_cancel.py [--model qwen3-30b-a3b] [--placement npu+gpu]
"""

import argparse
import threading
import time
from pathlib import Path

from cancel import Cancelled, CancelToken
from gate import Gate
from smol import SmolLM

ROOT = Path(__file__).resolve().parents[1]


def cancel_after(seconds):
    token = CancelToken()
    timer = threading.Timer(seconds, token.cancel, ["cancelled by the gate"])
    timer.start()
    return token, timer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-30b-a3b")
    ap.add_argument("--placement", default="npu+gpu")
    ap.add_argument("--after", type=float, default=4.0, help="cancel the prefill after this many s")
    ap.add_argument("--max-stop", type=float, default=3.0, help="allowed time from cancel to stop")
    a = ap.parse_args()
    gate = Gate("validate_cancel")
    llm = SmolLM(a.placement, model=a.model)
    gen = dict(max_new=24, temperature=0.0, repetition_penalty=1.0)
    prompt_a = [{"role": "user", "content": "Name three uses of a neural processing unit in a laptop."}]
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    ids = llm.encode(text)
    long_text = llm.tok.decode(ids[:1500])
    prompt_b = [{"role": "user", "content": "Summarize this in two sentences:\n\n" + long_text}]

    # warm-up: builds the batched prefill (its first call compiles and loads designs)
    llm.generate([{"role": "user", "content": llm.tok.decode(ids[:200])}], max_new=1)
    ref_a, st = llm.generate(prompt_a, **gen)
    print(f"reference A: {st.prompt_tokens} prompt tokens, {ref_a!r}", flush=True)

    # 2. cancel B's prefill
    token, timer = cancel_after(a.after)
    t0 = time.perf_counter()
    try:
        llm.generate(prompt_b, cancel=token, **gen)
        gate.check(f"prefill of B cancelled after {a.after} s", False, "it finished first: raise --after's prompt")
    except Cancelled:
        stop = time.perf_counter() - t0 - a.after
        gate.check(f"prefill of B stops within {a.max_stop} s of the cancel", stop <= a.max_stop, f"{stop:.2f} s")
    timer.cancel()
    gate.check("engine not broken after the cancel", not llm.broken)
    full_a = llm.fit_prompt(prompt_a, 24)
    full_b = llm.fit_prompt(prompt_b, 24)
    shared = next(i for i, (x, y) in enumerate(zip(full_a, full_b)) if x != y)
    gate.check("prefix cache back to what A and B share", len(llm._cached) <= shared,
               f"{len(llm._cached)} cached, {shared} shared")

    # 3. A again
    again_a, st = llm.generate(prompt_a, **gen)
    gate.check("A after the cancelled prefill = reference", again_a == ref_a,
               f"{st.cached_tokens} cached; {again_a!r}")

    # 4. B: an uninterrupted reference, then a cancelled decode and a continuation
    ref_b, st = llm.generate(prompt_b, **gen)
    print(f"reference B: {st.prompt_tokens} prompt tokens in {st.ttft:.1f} s, {ref_b!r}", flush=True)
    llm._cached = []                                         # B from scratch, decode cancelled
    pieces = []
    token = CancelToken()

    def on_text(d):
        pieces.append(d)
        if len(pieces) == 4:
            token.cancel("cancelled by the gate")
    try:
        llm.generate(prompt_b, cancel=token, on_text=on_text, **gen)
        gate.check("decode of B cancelled", False, "it finished first")
    except Cancelled:
        pass
    gate.check("engine not broken after the decode cancel", not llm.broken)
    gate.check("whole prompt of B cached after the decode cancel",
               llm._cached[:len(full_b)] == full_b, f"{len(llm._cached)} of {len(full_b)}")
    cont_b, st = llm.generate(prompt_b, **gen)
    gate.check("B after the cancelled decode = reference", cont_b == ref_b,
               f"{st.cached_tokens} cached, TTFT {st.ttft:.2f} s; {cont_b!r}")
    gate.done()


if __name__ == "__main__":
    main()
