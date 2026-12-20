"""Is int16 activation quantization worth a new GEMV kernel? GPTQ W4 with
activations quantized per 128-group as int8 (max/127, the current NPU
kernel) or as int16 with a power-of-two scale (OpenFlowLM's gemv_q4 scheme:
s = 14 - floor(log2 max|x|), exact for elements within 2^7 of the group
maximum), against the dequantized checkpoint in FP32: teacher-forced top-1
and NLL of the FP32 greedy continuations. Decoders run one at a time.

    python sim_a16.py [qwen2.5-3b-w4] [--tokens 24]
"""

import argparse
import gc
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import sim_quant as sq
from debug_quant import Custom
from gptq_weights import GPTQWeights
from smol import MODELS
from validate_qwen import render

ROOT = Path(__file__).resolve().parents[1]
_int8 = sq.quant_act


def quant_a16(x, group):
    k = x.shape[-1]
    xg = np.asarray(x, np.float32).reshape(k // group, group)
    mx = np.abs(xg).max(axis=1, keepdims=True)
    mx[mx == 0] = 1
    s = 14 - np.floor(np.log2(mx))
    xi = np.clip(np.rint(xg * 2.0 ** s), -32767, 32767)
    return (xi * 2.0 ** -s).reshape(k).astype(np.float32)


def run(dec, refs, lm):
    agree = total = 0
    nll = []
    for ids, seq, _ in refs:
        n = len(seq)
        dec.context = n
        dec.k = np.zeros((len(dec.layers), dec.KV, n, dec.D), np.float32)
        dec.v = np.zeros_like(dec.k)
        for pos in range(n - 1):
            h = dec.hidden_step(seq[pos], pos)
            if pos < len(ids) - 1:
                continue
            logits = lm @ h
            agree += int(np.argmax(logits)) == seq[pos + 1]
            total += 1
            m = logits.max()
            nll.append(float(m + np.log(np.exp(logits - m).sum()) - logits[seq[pos + 1]]))
    return agree, total, float(np.mean(nll))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="qwen2.5-3b-w4")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--per-projection", action="store_true",
                    help="int8 on all projections but one, for each projection")
    args = ap.parse_args()
    spec = MODELS[args.model]
    w = GPTQWeights(ROOT / "models" / spec["dir"])
    tok = Tokenizer.from_file(str(ROOT / "models" / spec.get("tokenizer_dir", spec["dir"]) / "tokenizer.json"))
    lm = np.asarray(w.raw("lm_head"), np.float32)
    dec = Custom(w)
    refs = []
    for p in sq.PROMPTS[:5]:
        ids = tok.encode(render(p)).ids
        n = len(ids) + args.tokens
        dec.context = n
        dec.k = np.zeros((len(dec.layers), dec.KV, n, dec.D), np.float32)
        dec.v = np.zeros_like(dec.k)
        seq = list(ids)
        for pos in range(n - 1):
            h = dec.hidden_step(seq[pos], pos)
            if pos >= len(ids) - 1:
                seq.append(int(np.argmax(lm @ h)))
        refs.append((ids, seq, None))
    fp = run(dec, refs, lm)
    del dec
    gc.collect()
    print(f"{'FP32 (GPTQ dequantized)':26s} top-1 100% NLL {fp[2]:.4f}", flush=True)
    variants = [("A8 per 128 (NPU now)", _int8, sq.PROJECTIONS), ("A16 pow2 per 128", quant_a16, sq.PROJECTIONS)]
    if args.per_projection:  # int8 everywhere but one projection (kept exact ~ int16)
        variants = [(f"A8 except {k}", _int8, tuple(x for x in sq.PROJECTIONS if x != k))
                    for k in sq.PROJECTIONS]
    for name, fn, keys in variants:
        sq.quant_act = fn
        dec = Custom(w, act=128, keys=keys)
        a, t, nll = run(dec, refs, lm)
        print(f"{name:26s} top-1 {a}/{t} = {a / t:.1%} NLL {nll:.4f}", flush=True)
        del dec
        gc.collect()


if __name__ == "__main__":
    main()
