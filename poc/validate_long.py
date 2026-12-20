"""Teacher-forced check of the long-context NPU engine beyond 64 positions.

A long chat prompt plus the reference's greedy continuation is fed through the
BF16-emulating CPU reference and the NPU long engine; hidden-state cosine and
top-1 agreement are reported per 64-position chunk, plus step latency per
bucket.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

import chat_template
from cpu_ref import CPUDecoder
from hf_weights import HFWeights

MODEL = Path(__file__).resolve().parents[1] / "models" / "SmolLM2-135M-Instruct"
TEXT = (
    "Rome was founded, according to legend, in 753 BC by Romulus and Remus. It grew from a small "
    "settlement on the Tiber into the capital of an empire that stretched from Britain to Egypt. "
    "The Roman Republic was established in 509 BC, and it was governed by elected magistrates and "
    "the Senate. Julius Caesar's rise to power ended the Republic, and his adopted heir Augustus "
    "became the first emperor in 27 BC. The empire reached its greatest extent under Trajan. "
    "In 395 AD it was divided into the Western and Eastern empires; the Western empire fell in 476. "
)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--positions", type=int, default=0, help="default: whole context")
    args = ap.parse_args()
    n_pos = args.positions or args.context

    w = HFWeights(MODEL)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    text = TEXT * 8
    ids = tok.encode(chat_template.render(
        [{"role": "user", "content": text + "\nSummarize this."}]), add_special_tokens=False).ids
    ids = ids[: max(8, n_pos - 40)]  # leave room for a greedy continuation

    ref = CPUDecoder(w, context=args.context, bf16=True)
    from npu_engine import NPULongEngine
    t0 = time.perf_counter()
    eng = NPULongEngine(w, max_context=args.context)
    eng.warmup()
    print(f"init + warmup of {len(eng.buckets)} buckets: {time.perf_counter() - t0:.1f}s")
    emb = np.asarray(w.raw("token_embedding")).astype(bfloat16)

    seq = list(ids)
    rows = {}
    for pos in range(n_pos):
        hr = ref.hidden_step(seq[pos], pos)
        t = time.perf_counter()
        hn = np.asarray(eng.step(emb[seq[pos]], pos), np.float32)
        dt = time.perf_counter() - t
        lr = ref.logits(hr)
        want, got = int(np.argmax(lr)), int(np.argmax(ref.logits(hn)))
        if pos + 1 >= len(seq):
            seq.append(want)
        r = rows.setdefault(pos // 64, dict(cos=[], agree=0, n=0, ms=[], bucket=eng.bucket(pos)))
        r["cos"].append(cos(hn, hr))
        r["agree"] += want == got
        r["n"] += 1
        r["ms"].append(dt * 1e3)
    print("\nchunk  positions   bucket  min cos  mean cos  top-1 agree  median ms/step")
    for c, r in rows.items():
        print(f"{c:5d}  {c * 64:4d}-{c * 64 + r['n'] - 1:4d}   {r['bucket']:6d}  {min(r['cos']):.4f}   "
              f"{np.mean(r['cos']):.4f}    {r['agree']:3d}/{r['n']:<3d}      {np.median(r['ms']):7.2f}")
    print("\ncontinuation:", repr(tok.decode(seq[len(ids):])))


if __name__ == "__main__":
    main()
