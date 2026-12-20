"""Gate of the NPU embedding engine (qembed.py) on chunks of the project's own
documentation:

  - NPU vs the numpy CPU path on the same bf16 weights (cosine per text),
  - retrieval: the top-1 chunk of a few queries is the same with both engines,
  - throughput (tokens/s) and process CPU time per token of both engines.

    python validate_embed.py [--chunks 96]
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

import rag
from gate import Gate

ROOT = Path(__file__).resolve().parents[1]


def chunks(n):
    out = []
    for p in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        out += [t for t, _ in rag.chunk_segments(rag.read_document(p.name, p.read_bytes()))]
    return out[:n]


def timed(fn):
    t, c = time.perf_counter(), os.times()
    r = fn()
    c2 = os.times()
    return r, time.perf_counter() - t, (c2.user - c.user) + (c2.system - c.system)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=96)
    ap.add_argument("--no-llama", action="store_true", help=argparse.SUPPRESS)   # (older gate lists)
    a = ap.parse_args()
    from qembed import QwenEmbed
    gate = Gate("validate_embed")
    texts = chunks(a.chunks)
    queries = [rag.QUERY_PREFIX + q for q in (
        "How many TOPS does the NPU of the Ryzen 7 8845HS have?", "How fast does Qwen2.5-3B decode on the NPU?",
        "What is the steady-state throughput of one shim DMA stream?",
        "How many NPU dispatches does the MoE model need per token?")]

    npu = QwenEmbed("npu")
    print(f"NPU engine ready in {npu.load_s:.1f} s", flush=True)
    vn, wall, cpu = timed(lambda: npu.embed(texts))
    toks = npu.stats["tokens"]
    print(f"NPU: {len(texts)} chunks, {toks} tokens in {wall:.1f} s = {toks / wall:.0f} tok/s "
          f"(NPU GEMM {npu.npu.timing['run']:.1f} s, rest {wall - npu.npu.timing['run']:.1f} s; "
          f"process CPU {cpu:.1f} s = {cpu / wall:.1f} cores)", flush=True)
    qn = npu.embed(queries, use_npu=True)
    cpu_m = npu                                # the same weights on the CPU
    vc, wall_c, cpu_c = timed(lambda: cpu_m.embed(texts, use_npu=False))
    print(f"CPU numpy: {toks / wall_c:.0f} tok/s (process CPU {cpu_c / wall_c:.1f} cores)", flush=True)
    qc = cpu_m.embed(queries, use_npu=False)
    t = time.perf_counter()
    cpu_m.embed([queries[0]])
    print(f"one query on the CPU: {(time.perf_counter() - t) * 1e3:.0f} ms", flush=True)
    npu.close()
    cos = np.sum(vn * vc, axis=1)
    print(f"NPU vs CPU: cosine min {cos.min():.6f}, mean {cos.mean():.6f}", flush=True)
    gate.check("NPU embeddings match the CPU path (cosine >= 0.999)", cos.min() >= 0.999)
    gate.check("same top-1 chunk for every query",
               all(np.argmax(vn @ x) == np.argmax(vc @ y) for x, y in zip(qn, qc)))

    gate.done()


if __name__ == "__main__":
    main()
