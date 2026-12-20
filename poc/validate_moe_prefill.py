"""Gate of the batched MoE prompt prefill (qmoe_prefill.py) against the
token-by-token NPU decode path (validated against FP32 by validate_moe.py).

One engine; the reference decodes the first N prompt tokens position by
position and keeps every position's final hidden state and every layer's K/V.
Then, each from an empty cache unless noted:

  - batch boundaries: prompts of 63/64/65, 127/128/129, 255/256/257 and N - 8
    tokens (several batches, the iGPU attention from 256 positions);
  - continuation: N - 8 tokens prefilled as 700 + the rest from position 700;
  - decode after the prefill: the last 8 positions token by token;
  - one lane against two (bit-identical), a repeated run (bit-identical);
  - attention on the CPU against the iGPU;
  - negative controls: a corrupted iGPU attention output and corrupted K/V of
    the second batch must FAIL the same comparison.

Checked: last hidden state (cosine, LM-head top-1), K/V of every layer,
finite values. The K/V criterion is statistical, per layer: the median
relative error over positions and the share of positions off by more than
25 %. Single positions legitimately differ a lot: where the router's scores
nearly tie, the two paths' rounding picks different experts for that token.
Against an FP32 CPU reference (debug_pf_kv_ref.py, 256 positions) both paths
are equally close -- mean cosine K 0.9995 / V 0.9977, ~3 % of positions per
layer off by > 25 %, each path at different positions -- and the prefill
against the decode path shows the same figures. A wrong batch (64 of 320
positions) moves the share to ~20 %; a scaled K (cosine unchanged) too.

    python validate_moe_prefill.py [--tokens 1900]
"""

import argparse
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from moe_ref import MODEL
from moe_weights import MoEWeights

ROOT = Path(__file__).resolve().parents[1]
H_COS = 0.995
KV_MEDIAN_REL, KV_OFF_REL, KV_OFF_SHARE = 0.15, 0.25, 0.06   # per layer (natural: <= 0.10, <= 0.048 = 3 of 63)


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def prompt_ids(n):
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    ids = tok.encode(text, add_special_tokens=False).ids
    while len(ids) < n:
        ids = ids + ids
    return np.asarray(ids[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=1900, help="reference length (<= 2048)")
    args = ap.parse_args()
    N = args.tokens
    P = N - 8                                         # the longest prefill; 8 positions decoded after it
    from gate import Gate
    from qmoe_host import QMoEEngine
    from designs import qmoe_layout as L
    gate = Gate("validate_moe_prefill")
    ids = prompt_ids(N)
    w = MoEWeights(MODEL)
    t0 = time.perf_counter()
    eng = QMoEEngine(w, max_context=2048, verbose=False)
    print(f"engine ready in {time.perf_counter() - t0:.0f} s", flush=True)
    emb = w.embedding()
    lm = w.lm_head()

    def top1(h):
        h = np.asarray(h, np.float32)
        return int(np.argmax(np.concatenate([lm[a:a + 16384].astype(np.float32) @ h
                                             for a in range(0, lm.shape[0], 16384)])))

    def x(a, b):
        return emb[ids[a:b]].astype(np.float32)

    # -- reference: token by token -------------------------------------------
    eng.reset()
    t = time.perf_counter()
    ref_h = np.zeros((N, L.HIDDEN), np.float32)
    for pos in range(N):
        ref_h[pos] = np.asarray(eng.step(x(pos, pos + 1)[0], pos), np.float32)
    ref_kv = [eng.layer_kv(layer).read(N) for layer in range(L.LAYERS)]
    ref_kv = [(np.asarray(k[0], np.float32), np.asarray(v[0], np.float32)) for k, v in ref_kv]
    print(f"reference: {N} positions token by token in {time.perf_counter() - t:.0f} s", flush=True)
    gate.check("reference finite", bool(np.isfinite(ref_h).all()))

    eng.prefill(x(0, 2), 0)                           # builds the prefill designs
    pf = eng._prefill
    lanes, gpu_attn = list(pf.lanes), pf.gpu_attn
    print(f"prefill: {len(lanes)} lanes, GPU attention {'on' if gpu_attn is not None else 'OFF'}", flush=True)
    gate.check("GPU attention available (npu+gpu prefill)", gpu_attn is not None)

    def prefill(segments):
        """Prefill [a, b) segments in order from an empty cache; returns the last
        hidden state, the K/V of positions 0..end and the wall time."""
        eng.reset()
        t = time.perf_counter()
        for a, b in segments:
            h = np.asarray(eng.prefill(x(a, b), a), np.float32)
        dt = time.perf_counter() - t
        end = segments[-1][1]
        kv = [eng.layer_kv(layer).read(end) for layer in range(L.LAYERS)]
        return h, [(np.asarray(k[0], np.float32), np.asarray(v[0], np.float32)) for k, v in kv], dt

    def compare(name, h, kv, end, expect_pass=True):
        """The prefill's state against the reference; returns whether it matched."""
        hc = cos(h, ref_h[end - 1])
        same_top = top1(h) == top1(ref_h[end - 1])
        med, off = [], []
        for (k, v), (rk, rv) in zip(kv, ref_kv):
            # relative error per position (worst head, K or V)
            e = np.maximum((np.linalg.norm(k - rk[:, :end], axis=-1) / (np.linalg.norm(rk[:, :end], axis=-1) + 1e-6)).max(0),
                           (np.linalg.norm(v - rv[:, :end], axis=-1) / (np.linalg.norm(rv[:, :end], axis=-1) + 1e-6)).max(0))
            med.append(float(np.median(e)))
            off.append(float((e > KV_OFF_REL).mean()))
        finite = bool(np.isfinite(h).all()) and all(np.isfinite(k).all() and np.isfinite(v).all() for k, v in kv)
        ok = (finite and hc >= H_COS and same_top and max(med) <= KV_MEDIAN_REL
              and max(off) <= KV_OFF_SHARE)
        print(f"  {name}: hidden cos {hc:.5f}, top-1 {'same' if same_top else 'DIFFERENT'}, K/V median rel. "
              f"error max {max(med):.3f} (layer {int(np.argmax(med))}), positions off > 25 % max "
              f"{max(off):.1%} (layer {int(np.argmax(off))}), finite {finite} -> {'match' if ok else 'MISMATCH'}",
              flush=True)
        if expect_pass:
            gate.check(f"{name} matches the decode path", ok)
        else:
            gate.check(f"{name} is detected", not ok)
        return ok

    # -- batch boundaries --------------------------------------------------------
    for n in (63, 64, 65, 127, 128, 129, 255, 256, 257, P):
        h, kv, dt = prefill([(0, n)])
        print(f"prefill {n} tokens: {dt:.1f} s ({dt / n * 1e3:.1f} ms/token), "
              f"{pf.timing['dispatches']} dispatches", flush=True)
        compare(f"prefill {n}", h, kv, n)
        if n == P:
            full_h, full_kv = h, kv
            # decode after the prefill: the cache must serve the decode path
            worst = 1.0
            for pos in range(P, N):
                hd = np.asarray(eng.step(x(pos, pos + 1)[0], pos), np.float32)
                worst = min(worst, cos(hd, ref_h[pos]))
            print(f"  decode {P}..{N - 1} after the prefill: worst cos {worst:.5f}", flush=True)
            gate.check("decode after the prefill matches", worst >= H_COS)

    # -- continuation from a non-zero position -----------------------------------
    h, kv, _ = prefill([(0, 700), (700, P)])
    compare(f"prefill 700 + {P - 700}", h, kv, P)

    # -- one lane against two; a repeated run --------------------------------------
    n = 300
    h2, kv2, _ = prefill([(0, n)])
    pf.lanes = lanes[:1]
    try:
        h1, kv1, _ = prefill([(0, n)])
    finally:
        pf.lanes = lanes
    same = np.array_equal(h1, h2) and all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                                          for a, b in zip(kv1, kv2))
    print(f"  1 lane vs {len(lanes)} lanes ({n} tokens): {'bit-identical' if same else 'DIFFERENT'}", flush=True)
    gate.check("one lane and two lanes are bit-identical", same)
    h3, kv3, _ = prefill([(0, n)])
    same = np.array_equal(h3, h2) and all(np.array_equal(a[0], b[0]) for a, b in zip(kv3, kv2))
    print(f"  repeated run: {'bit-identical' if same else 'DIFFERENT'}", flush=True)
    gate.check("a repeated prefill is bit-identical", same)

    # -- attention on the CPU against the iGPU ----------------------------------------
    pf.gpu_attn = None
    try:
        hc_, kvc, dt = prefill([(0, P)])
    finally:
        pf.gpu_attn = gpu_attn
    print(f"CPU attention: {dt / P * 1e3:.1f} ms/token", flush=True)
    compare("prefill with CPU attention", hc_, kvc, P)
    print(f"  CPU vs GPU attention: hidden cos {cos(hc_, full_h):.6f}", flush=True)

    # -- negative controls --------------------------------------------------------------
    if gpu_attn is not None:
        real, calls = gpu_attn.attend, [0]

        def bad_attend(q, keys, vals, pos):
            out = real(q, keys, vals, pos)
            calls[0] += 1
            return out * 0 if calls[0] == 5 else out     # one layer of one batch: zeros
        gpu_attn.attend = bad_attend
        try:
            h, kv, _ = prefill([(0, 320)])
        finally:
            gpu_attn.attend = real
        compare("corrupted GPU attention output", h, kv, 320, expect_pass=False)
    real_put = eng.put_kv_batch

    def bad_put(layer, start, k, v):
        if start == pf.TOKENS and layer == 20:            # the second batch's K of layer 20
            k = np.asarray(k) * 1.5
        return real_put(layer, start, k, v)
    eng.put_kv_batch = bad_put
    try:
        h, kv, _ = prefill([(0, 3 * pf.TOKENS)])
    finally:
        eng.put_kv_batch = real_put
    compare("corrupted K/V of the second batch", h, kv, 3 * pf.TOKENS, expect_pass=False)

    print(f"dispatch retries {eng.retries}")
    eng.close()
    gate.done()


if __name__ == "__main__":
    main()
