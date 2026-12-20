"""Quality simulation of W4A8 (and friends) for Qwen2.5 on the CPU, before
writing NPU kernels.

Weights are fake-quantized once (dequantized back to FP32), activations are
fake-quantized at every projection input -- numerically what an integer
kernel computes, up to FP32 rounding. Each variant is teacher-forced along
the FP32 model's greedy continuation of several chat prompts and scored by
top-1 agreement with FP32 and by the mean NLL of the FP32 tokens.

    python sim_quant.py --model Qwen2.5-1.5B-Instruct --variants w4g128 w4g128_a8g128
"""

import argparse
import time
from pathlib import Path

import numpy as np

from cpu_ref import CPUDecoder
from hf_weights import HFWeights
from validate_qwen import render

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = [
    "Explain in simple terms why the sky looks blue during the day.",
    "Write a haiku about the ocean.",
    "List three uses of copper.",
    "Give me one tip for learning to program.",
    "What is the difference between a virus and a bacterium?",
]
PROJECTIONS = ("qkv", "o", "gate_up", "down")


def quant_weight(w, bits, group):
    """Symmetric round-to-nearest; group=None means one scale per output row."""
    qmax = 2 ** (bits - 1) - 1
    rows, k = w.shape
    g = k if group is None else group
    wg = w.reshape(rows, k // g, g)
    scale = np.abs(wg).max(axis=2, keepdims=True) / qmax
    scale[scale == 0] = 1
    q = np.clip(np.rint(wg / scale), -qmax - 1, qmax)
    return (q * scale).reshape(rows, k).astype(np.float32)


def quant_act(x, group):
    """Dynamic symmetric int8 per token (group=None) or per K-group."""
    k = x.shape[-1]
    g = k if group is None else group
    xg = x.reshape(k // g, g)
    scale = np.abs(xg).max(axis=1, keepdims=True) / 127
    scale[scale == 0] = 1
    return (np.clip(np.rint(xg / scale), -127, 127) * scale).reshape(k).astype(np.float32)


VARIANTS = {
    # name: (weight bits, weight group, activation group or False for no act quant)
    "w8row": (8, None, False),
    "w4g128": (4, 128, False),
    "w4g128_a8tok": (4, 128, None),
    "w4g128_a8g128": (4, 128, 128),
    "w4g64_a8g64": (4, 64, 64),
    "w4g32_a8g32": (4, 32, 32),
    "w8row_a8g128": (8, None, 128),
}


class QuantDecoder(CPUDecoder):
    def __init__(self, w, variant, context):
        super().__init__(w, context=context)
        bits, group, act = VARIANTS[variant]
        self.act = act
        for layer in self.layers:
            for key in PROJECTIONS:
                layer[key] = quant_weight(layer[key], bits, group)

    def hidden_step(self, token, pos):
        if self.act is False:
            return super().hidden_step(token, pos)
        # Wrap the four projection matrices so every product quantizes its input.
        act = self.act
        saved = [dict(l) for l in self.layers]
        try:
            for layer in self.layers:
                for key in PROJECTIONS:
                    layer[key] = _QMat(layer[key], act)
            return super().hidden_step(token, pos)
        finally:
            for layer, orig in zip(self.layers, saved):
                layer.update(orig)


class _QMat:
    def __init__(self, m, group):
        self.m, self.group = m, group

    def __matmul__(self, x):
        return self.m @ quant_act(np.asarray(x, np.float32), self.group)


def run(w, tok, variant, refs, context):
    dec = CPUDecoder(w, context=context) if variant == "fp32" else QuantDecoder(w, variant, context)
    agree = total = 0
    nll = []
    for ids, cont in refs:
        dec.reset()
        seq = ids + cont
        for pos in range(len(seq) - 1):
            h = dec.hidden_step(seq[pos], pos)
            if pos < len(ids) - 1:
                continue
            logits = dec.logits(h)
            target = seq[pos + 1]
            agree += int(np.argmax(logits)) == target
            total += 1
            m = logits.max()
            nll.append(float(m + np.log(np.exp(logits - m).sum()) - logits[target]))
    return agree, total, float(np.mean(nll))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = ap.parse_args()
    w = HFWeights(ROOT / "models" / args.model)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "models" / args.model / "tokenizer.json"))
    ctx = 128
    # FP32 greedy continuations = the reference token sequences.
    ref = CPUDecoder(w, context=ctx)
    refs = []
    for p in PROMPTS:
        ids = tok.encode(render(p)).ids
        ref.reset()
        seq = list(ids)
        for pos in range(len(ids) + args.tokens - 1):
            h = ref.hidden_step(seq[pos], pos)
            if pos >= len(ids) - 1:
                seq.append(int(np.argmax(ref.logits(h))))
        refs.append((ids, seq[len(ids):]))
    print(f"{args.model}: {len(PROMPTS)} prompts x {args.tokens} FP32 greedy tokens")
    print(f"{'variant':16s} {'top-1 vs FP32':>14s} {'mean NLL':>9s}   time")
    for v in ["fp32"] + args.variants:
        t = time.perf_counter()
        a, n, nll = run(w, tok, v, refs, ctx)
        print(f"{v:16s} {a:5d}/{n:<4d} {a / n:6.1%} {nll:9.4f}   {time.perf_counter() - t:5.0f}s", flush=True)


if __name__ == "__main__":
    main()
