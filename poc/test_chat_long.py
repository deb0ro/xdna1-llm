"""End-to-end multi-turn chat against a running server.py: a conversation
that grows past the model's context (2048 for the W4A8 Qwen models), checking
that every turn answers, the prompt prefix is reused (cached tokens), and old
turns are dropped once the context is full. Exits non-zero if a turn comes
back empty or over the context, the prefix is not reused while the dropped
turns stay the same, or nothing was ever dropped.

    python server.py &   then   python test_chat_long.py qwen2.5-3b-w4-xdna1
"""

import json
import sys
import time
import urllib.request

from gate import Gate
from validate_long import TEXT

URL = "http://127.0.0.1:8910/v1/chat/completions"


def ask(model, messages, max_tokens=48):
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    return d, time.perf_counter() - t


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-3b-w4-xdna1"
    messages = []
    questions = ["Here is a text about Rome:\n" + TEXT * 3 + "\nWho founded Rome according to legend?",
                 "When was the Republic established?",
                 "More context:\n" + TEXT * 3 + "\nName one Roman province mentioned.",
                 "And what river is Rome on?",
                 "Even more:\n" + TEXT * 4 + "\nSummarize everything in one sentence.",
                 "What was my first question?",
                 "Last part:\n" + TEXT * 4 + "\nWhat is the most important date in this text?",
                 "Thanks. What did we talk about?"]
    gate = Gate(f"test_chat_long {model}")
    prev_dropped, ever_dropped = None, False
    for i, q in enumerate(questions):
        messages.append({"role": "user", "content": q})
        d, dt = ask(model, messages)
        text = d["choices"][0]["message"]["content"]
        st = d.get("x_xdna1_stats", {})
        u = d["usage"]
        print(f"turn {i + 1}: prompt {u['prompt_tokens']:4d} (cached {st.get('cached_prompt_tokens')}), "
              f"dropped {st.get('dropped_messages')}, TTFT {st.get('ttft_ms')} ms, "
              f"{st.get('decode_tok_s')} tok/s, {dt:.1f} s | {text[:90]!r}", flush=True)
        messages.append({"role": "assistant", "content": text})
        dropped = st.get("dropped_messages") or 0
        ever_dropped |= dropped > 0 or bool(st.get("prompt_truncated"))
        gate.check(f"turn {i + 1} answers within the context",
                   bool(text.strip()) and u["prompt_tokens"] <= st.get("context_length", 0))
        if i > 0 and dropped == prev_dropped:   # same cut as the last turn: its prefix is reusable
            gate.check(f"turn {i + 1} reuses the cached prefix", (st.get("cached_prompt_tokens") or 0) > 0,
                       f"cached {st.get('cached_prompt_tokens')}")
        prev_dropped = dropped
    gate.check("old turns dropped once the context is full", ever_dropped)
    gate.done()


if __name__ == "__main__":
    main()
