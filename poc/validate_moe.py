"""The NPU MoE engine (qmoe_host.py) teacher-forced on the tokens of the FP32
reference saved by moe_ref.py: final hidden state (cosine), top-1 of the
LM head (FP32 on the CPU) against the reference argmax, how often the host
router picks the reference's experts, and the NPU time per token.

    python validate_moe.py [--ref ../cache/moe_ref.npz] [--positions 40]
                           [--min-top1 0.9 --min-mean-cos 0.99]
"""

import argparse
import time
from pathlib import Path

import numpy as np

from moe_ref import MODEL
from moe_weights import MoEWeights

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, default=ROOT / "cache" / "moe_ref.npz")
    ap.add_argument("--positions", type=int)
    ap.add_argument("--chunks", type=int, help="a fixed cache window in 32-position chunks (default: dynamic)")
    ap.add_argument("--context", type=int, default=2048,
                    help="engine window (64 and below: a static design, no dynamic window)")
    ap.add_argument("--prefill", action="store_true",
                    help="prefill the prompt on the NPU in batches (qmoe_prefill.py), then decode")
    ap.add_argument("--min-top1", type=float)
    ap.add_argument("--min-mean-cos", type=float)
    args = ap.parse_args()
    ref = np.load(args.ref)
    import cache_id
    if "checkpoint" not in ref.files or str(ref["checkpoint"]) != cache_id.checkpoint_id(MODEL):
        raise SystemExit(f"{args.ref} was not computed from this checkpoint "
                         f"({cache_id.checkpoint_id(MODEL)}); rerun moe_ref.py --save")
    print(f"reference: checkpoint {ref['checkpoint']}, commit {str(ref['commit'])[:10]}", flush=True)
    ids, want = ref["ids"], ref["argmax"]
    n = min(args.positions or len(ids), len(ids), (args.chunks or 64) * 32, args.context)
    start = int(ref["prompt_len"]) - 1
    w = MoEWeights(MODEL)
    from qmoe_host import QMoEEngine
    t0 = time.perf_counter()
    eng = QMoEEngine(w, max_context=args.context, chunks=args.chunks)
    print(f"engine ready in {time.perf_counter() - t0:.0f} s", flush=True)
    emb = w.embedding()
    lm = w.lm_head()
    agree = total = same = routes = 0
    cos, times, misses = [], [], []
    first = 0
    if args.prefill:
        eng.prefill(emb[ids[:2]].astype(np.float32), 0)     # builds the prefill designs
        eng.reset()
        p_len = start + 1
        t = time.perf_counter()
        h = np.asarray(eng.prefill(emb[ids[:p_len]].astype(np.float32), 0), np.float32)
        dt = time.perf_counter() - t
        print(f"prefill of {p_len} tokens: {dt:.2f} s ({dt / p_len * 1e3:.1f} ms/token)", flush=True)
        r = ref["hidden"][start]
        cos.append(float(h @ r / np.linalg.norm(h) / np.linalg.norm(r)))
        logits = np.concatenate([lm[a:a + 16384].astype(np.float32) @ h for a in range(0, lm.shape[0], 16384)])
        total += 1
        agree += int(np.argmax(logits)) == int(want[start])
        print(f"position {start:3d} (prefilled): cos {cos[-1]:.5f}", flush=True)
        first = p_len
    for pos in range(first, n):
        t = time.perf_counter()
        h = np.asarray(eng.step(emb[int(ids[pos])].astype(np.float32), pos), np.float32)
        times.append(time.perf_counter() - t)
        r = ref["hidden"][pos]
        cos.append(float(h @ r / np.linalg.norm(h) / np.linalg.norm(r)))
        for i, (e, _) in enumerate(eng.routes if pos >= first else []):
            same += set(np.asarray(e).tolist()) == set(ref["experts"][pos, i].tolist())
            routes += 1
        if pos >= start:
            logits = np.concatenate([lm[a:a + 16384].astype(np.float32) @ h for a in range(0, lm.shape[0], 16384)])
            got = int(np.argmax(logits))
            total += 1
            agree += got == int(want[pos])
            if got != int(want[pos]):
                misses.append((pos, round(float(ref["margin"][pos]), 2)))
        print(f"position {pos:3d}: cos {cos[-1]:.5f}, {times[-1] * 1e3:.0f} ms", flush=True)
    hard = [m for m in misses if m[1] >= 0.5]
    print(f"top-1 vs FP32 {agree}/{total} = {agree / max(total, 1):.1%}, hard misses {hard}, "
          f"mean cos {np.mean(cos):.5f}, min cos {min(cos):.5f}, same top-8 experts {same / max(routes, 1):.1%}, "
          f"step median {np.median(times[1:]) * 1e3:.0f} ms, dispatch retries {eng.retries}")
    eng.close()
    if args.min_top1 is not None or args.min_mean_cos is not None:
        from gate import Gate
        gate = Gate("validate_moe")
        if args.min_top1 is not None:
            gate.check(f"top-1 >= {args.min_top1:.0%}", agree / max(total, 1) >= args.min_top1)
        if args.min_mean_cos is not None:
            gate.check(f"mean cos >= {args.min_mean_cos}", np.mean(cos) >= args.min_mean_cos)
        gate.done()


if __name__ == "__main__":
    main()
