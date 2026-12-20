"""Qwen2.5-3B W4A8: is the NPU's gap to FP32 the arithmetic (int8 group
activations) or a design bug? Teacher-forced along the FP32 (dequantized
GPTQ) greedy sequence: FP32, the NumPy A8g128 simulation and the NPU engine,
each compared by hidden cosine and top-1 agreement. Decoders run one at a
time (each holds ~12 GB of FP32 weights).

    python sim_q3.py [--positions 64] [--no-npu]
"""

import argparse
import gc
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

from debug_quant import Custom
from gptq_weights import GPTQWeights
from validate_qwen import render

MODEL = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-3B-Instruct-GPTQ-Int4"


def run(dec, seq, n):
    dec.context = n
    dec.k = np.zeros((len(dec.layers), dec.KV, n, dec.D), np.float32)
    dec.v = np.zeros_like(dec.k)
    return [dec.hidden_step(seq[p], p) for p in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=64)
    ap.add_argument("--no-npu", action="store_true")
    ap.add_argument("--prompt", default="Explain in simple terms why the sky looks blue during the day.")
    args = ap.parse_args()
    w = GPTQWeights(MODEL)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    lm = np.asarray(w.raw("lm_head"), np.float32)
    ids = tok.encode(render(args.prompt)).ids
    n = args.positions
    dec = Custom(w)
    dec.context = n
    dec.k = np.zeros((len(dec.layers), dec.KV, n, dec.D), np.float32)
    dec.v = np.zeros_like(dec.k)
    seq, fp = list(ids), []
    for p in range(n):
        h = dec.hidden_step(seq[p], p)
        fp.append(h)
        if p + 1 >= len(seq):
            seq.append(int(np.argmax(lm @ h)))
    del dec
    gc.collect()
    want = [int(np.argmax(lm @ h)) for h in fp]
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

    def report(name, hs, other=None):
        got = [int(np.argmax(lm @ np.asarray(h, np.float32))) for h in hs]
        c = [cos(np.asarray(h, np.float32), r) for h, r in zip(hs, fp)]
        msg = (f"{name:10s} top-1 vs FP32 {np.mean(np.array(got) == np.array(want)):.1%}  "
               f"cos min {min(c):.4f} mean {np.mean(c):.4f} (worst pos {int(np.argmin(c))})")
        if other is not None:
            c2 = [cos(np.asarray(h, np.float32), o) for h, o in zip(hs, other)]
            msg += f" | vs A8 sim: cos min {min(c2):.4f} mean {np.mean(c2):.4f}"
        print(msg, flush=True)

    dec = Custom(w, act=128)
    a8 = run(dec, seq, n)
    del dec
    gc.collect()
    report("A8 sim", a8)
    if not args.no_npu:
        from npu_engine import Qwen15Engine
        eng = Qwen15Engine(w, max_context=512, w4=True)
        eng.warmup()
        emb = np.asarray(w.raw("token_embedding")).astype(bfloat16)
        npu = [np.asarray(eng.step(emb[seq[p]], p), np.float32) for p in range(n)]
        report("NPU", npu, a8)


if __name__ == "__main__":
    main()
