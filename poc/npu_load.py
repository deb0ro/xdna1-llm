"""Continuous NPU generation load: prints one line per generation
(wall time, tok/s) for --seconds; writes --ready once warmed up."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smol import SmolLM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-1.5b-w4")
ap.add_argument("--placement", default="npu+cpu")
ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--ready")
a = ap.parse_args()

llm = SmolLM(a.placement, model=a.model)
if llm.prefill is not None:
    llm.prefill._warm.join()
llm.generate([{"role": "user", "content": "Hi"}], max_new=4)
if a.ready:
    Path(a.ready).write_text("ok")
msg = [{"role": "user", "content": "Write a long, detailed essay about the history of computing."}]
t0 = time.time()
while time.time() - t0 < a.seconds:
    llm._cached = []
    s = time.time()
    _, st = llm.generate(msg, max_new=128, temperature=0.0, repetition_penalty=1.0)
    print(f"{s - t0:7.1f} {time.time() - t0:7.1f}  {st.new_tokens:4d} tok  {st.tok_s:6.2f} tok/s", flush=True)
