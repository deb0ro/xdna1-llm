"""Interactive terminal chat with a model on the XDNA1 NPU (smol.MODELS).

    python chat.py                       # everything on the NPU, tokenizer/sampling on the CPU
    python chat.py --placement npu+gpu   # + LM head and long-prompt prefill on the iGPU (DirectML)
    python chat.py --placement cpu       # CPU-only reference
    python chat.py --prompt "Why is the sky blue?"

Commands in the chat: /reset, /stats, /exit
"""

import argparse
import sys

from smol import DEFAULT_MODEL, MODELS, PLACEMENTS, SmolLM


def fmt(stats):
    ph = ", ".join(f"{k} {v * 1e3:.0f} ms" for k, v in stats.phases.items())
    return (f"[{stats.new_tokens} tok, prompt {stats.prompt_tokens} "
            f"(cached {stats.cached_tokens}), TTFT {stats.ttft * 1e3:.0f} ms, "
            f"{stats.tok_s:.1f} tok/s | {ph}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(MODELS), default=DEFAULT_MODEL)
    ap.add_argument("--placement", choices=PLACEMENTS, default="npu+cpu")
    ap.add_argument("--prompt")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--context", type=int,
                    help="K/V window (default: the model's). NPU: chunk x power of two -- W4A8 Qwen "
                         "32..2048, Qwen2.5-1.5B 32..512, Qwen2.5-0.5B 64..512, SmolLM 64..1024; "
                         "CPU: any size up to 8192")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--no-gpu-prefill", action="store_true",
                    help="npu+gpu: prefill prompts on the NPU token by token")
    args = ap.parse_args()

    print(f"loading {args.model}, placement={args.placement} ...", flush=True)
    llm = SmolLM(args.placement, model=args.model, context=args.context,
                 gpu_prefill=not args.no_gpu_prefill)
    gen = dict(max_new=args.max_new, temperature=args.temperature, top_p=args.top_p,
               repetition_penalty=args.repetition_penalty, seed=args.seed,
               on_text=lambda t: print(t, end="", flush=True))
    llm.generate([{"role": "user", "content": "Hi"}], max_new=2)  # warm up / JIT
    print(f"context window: {llm.context} tokens")

    if args.prompt:
        _, st = llm.generate([{"role": "user", "content": args.prompt}], **gen)
        print("\n" + fmt(st))
        return

    history, last = [], None
    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user == "/exit":
            break
        if user == "/reset":
            history = []
            print("(history cleared)")
            continue
        if user == "/stats":
            print(fmt(last) if last else "(no generation yet)")
            continue
        history.append({"role": "user", "content": user})
        print("smol> ", end="", flush=True)
        text, last = llm.generate(history, **gen)
        history.append({"role": "assistant", "content": text})
        print("\n" + fmt(last), file=sys.stderr)


if __name__ == "__main__":
    main()
