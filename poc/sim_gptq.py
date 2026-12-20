"""Quality of Qwen2.5-1.5B GPTQ-Int4 weights (+ int8 group activations, as
on the NPU) against the BF16 checkpoint in FP32: hidden cosine and teacher-
forced top-1 agreement / NLL along the FP32 model's greedy continuations."""

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import sim_quant as sq
from cpu_ref import CPUDecoder
from debug_quant import Custom
from gptq_weights import GPTQWeights
from hf_weights import HFWeights
from validate_qwen import render

ROOT = Path(__file__).resolve().parents[1] / "models"
PROMPTS = sq.PROMPTS[:4]
TOKENS = 20


def main():
    ref_w = HFWeights(ROOT / "Qwen2.5-1.5B-Instruct")
    gq_w = GPTQWeights(ROOT / "Qwen2.5-1.5B-Instruct-GPTQ-Int4")
    tok = Tokenizer.from_file(str(ROOT / "Qwen2.5-1.5B-Instruct" / "tokenizer.json"))
    fp = CPUDecoder(ref_w, context=128)
    refs = []
    for p in PROMPTS:
        ids = tok.encode(render(p)).ids
        fp.reset()
        seq, hs = list(ids), []
        for pos in range(len(ids) + TOKENS - 1):
            h = fp.hidden_step(seq[pos], pos)
            hs.append(h)
            if pos >= len(ids) - 1:
                seq.append(int(np.argmax(fp.logits(h))))
        refs.append((ids, seq, hs))
    lm = np.asarray(ref_w.raw("lm_head"), np.float32)
    # Decoders are built one at a time (each holds ~6 GB of FP32 weights for 1.5B).
    for name, make in (("GPTQ W4 (A16)", lambda: Custom(gq_w)),
                       ("GPTQ W4 + A8g128", lambda: Custom(gq_w, act=128)),
                       ("RTN W4g128 + A8g128", lambda: Custom(ref_w, wbits=4, act=128))):
        dec = make()
        agree = total = 0
        nll, cs = [], []
        for ids, seq, hs in refs:
            dec.context = 128
            dec.k = np.zeros((len(dec.layers), dec.KV, 128, dec.D), np.float32)
            dec.v = np.zeros_like(dec.k)
            for pos in range(len(seq) - 1):
                h = dec.hidden_step(seq[pos], pos)
                cs.append(float(h @ hs[pos] / np.linalg.norm(h) / np.linalg.norm(hs[pos])))
                if pos < len(ids) - 1:
                    continue
                logits = lm @ h
                agree += int(np.argmax(logits)) == seq[pos + 1]
                total += 1
                m = logits.max()
                nll.append(float(m + np.log(np.exp(logits - m).sum()) - logits[seq[pos + 1]]))
        print(f"{name:22s} top-1 {agree}/{total} = {agree / total:.1%}  NLL {np.mean(nll):.3f}  "
              f"cos min {min(cs):.3f} mean {np.mean(cs):.4f}", flush=True)
        del dec
        import gc
        gc.collect()
    # FP32 NLL of its own greedy tokens, for scale
    nll = []
    for ids, seq, hs in refs:
        for pos in range(len(ids) - 1, len(seq) - 1):
            logits = lm @ hs[pos]
            m = logits.max()
            nll.append(float(m + np.log(np.exp(logits - m).sum()) - logits[seq[pos + 1]]))
    print(f"{'FP32 (reference)':22s} top-1 100%  NLL {np.mean(nll):.3f}")


if __name__ == "__main__":
    main()
