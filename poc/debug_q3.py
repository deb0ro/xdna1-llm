"""Where does the Qwen2.5-3B NPU engine leave the A8 simulation? Engine and
NumPy A8g128 decoder truncated to the first L layers (the engine packs and
compiles an L-layer design), compared by hidden cosine per position.

    python debug_q3.py --layers 1 4 12 --positions 12
"""

import argparse
import copy
import gc
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

from debug_quant import Custom
from gptq_weights import GPTQWeights
from validate_qwen import render

MODEL = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-3B-Instruct-GPTQ-Int4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 4, 12, 24])
    ap.add_argument("--positions", type=int, default=12)
    ap.add_argument("--prompt", default="Explain in simple terms why the sky looks blue during the day.")
    ap.add_argument("--act", type=int, default=128, help="0 = FP32 activations in the simulation")
    args = ap.parse_args()
    w = GPTQWeights(MODEL)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    seq = tok.encode(render(args.prompt)).ids[:args.positions]
    n = len(seq)
    dec = Custom(w, act=args.act or None)
    all_layers = dec.layers
    sims = {}
    for L in args.layers:
        dec.layers = all_layers[:L]
        dec.context = n
        dec.k = np.zeros((L, dec.KV, n, dec.D), np.float32)
        dec.v = np.zeros_like(dec.k)
        sims[L] = [dec.hidden_step(seq[p], p) for p in range(n)]
    del dec, all_layers
    gc.collect()
    from npu_engine import Qwen15Engine
    from aie.utils import DefaultNPURuntime
    emb = np.asarray(w.raw("token_embedding")).astype(bfloat16)
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    for L in args.layers:
        wl = copy.copy(w)
        wl.metadata = dict(w.metadata, layers=L)
        eng = Qwen15Engine(wl, max_context=32 if n <= 32 else 64, w4=True)
        out = [np.asarray(eng.step(emb[seq[p]], p), np.float32) for p in range(n)]
        c = [cos(o, s) for o, s in zip(out, sims[L])]
        worst = int(np.argmin(c))
        d = out[worst] - sims[L][worst]
        top = np.argsort(-np.abs(d))[:4]
        print(f"L={L:2d} cos per position: {' '.join(f'{x:.4f}' for x in c)}", flush=True)
        print(f"      worst pos {worst}: largest diffs at dims {top.tolist()} "
              f"npu {out[worst][top].round(2).tolist()} sim {np.asarray(sims[L][worst])[top].round(2).tolist()}",
              flush=True)
        del eng
        DefaultNPURuntime.cleanup()
        gc.collect()


if __name__ == "__main__":
    main()
