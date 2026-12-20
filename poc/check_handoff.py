"""GPU prefill -> NPU hand-off without a CPU reference (little memory): the
same prompt is filled into the NPU cache token by token on the NPU and in one
GPU prefill (write_kv); the next NPU steps must agree. Also a write_kv /
read_kv round trip on the engine's cache layout. Exits non-zero if the round
trip is not exact or the two last-token hidden states differ beyond BF16/FP16
precision (cos < 0.99).

    python check_handoff.py [qwen2.5-3b-w4]
"""

import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

import chat_template
from gate import Gate
from gpu_prefill import GPUPrefill
from gptq_weights import GPTQWeights
from npu_engine import Qwen15Engine
from smol import MODELS
from validate_long import TEXT

ROOT = Path(__file__).resolve().parents[1]
MIN_COS = 0.99


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-3b-w4"
    spec = MODELS[model]
    w = GPTQWeights(ROOT / "models" / spec["dir"])
    tok = Tokenizer.from_file(str(ROOT / "models" / spec.get("tokenizer_dir", spec["dir"]) / "tokenizer.json"))
    eng = Qwen15Engine(w, max_context=spec["context"], w4=True)
    rng = np.random.default_rng(0)
    L, KV, D = eng.layers, eng.ql.KV_HEADS, eng.ql.HEAD_DIM
    k = rng.standard_normal((L, KV, 77, D)).astype(bfloat16).astype(np.float32)
    v = rng.standard_normal((L, KV, 77, D)).astype(bfloat16).astype(np.float32)
    gate = Gate(f"check_handoff {model}")
    eng.reset()
    eng.write_kv(0, k, v)
    k2, v2 = eng.read_kv(77)
    gate.check("write_kv/read_kv round trip (77 positions)", np.array_equal(k, k2) and np.array_equal(v, v2))
    emb = np.asarray(w.raw("token_embedding")).astype(bfloat16)
    ids = tok.encode(chat_template.render([{"role": "user", "content": TEXT * 2 + "\nSummarize."}],
                                          system=spec["system"]), add_special_tokens=False).ids
    print(f"prompt {len(ids)} tokens")
    eng.reset()
    for pos, t in enumerate(ids[:-1]):
        eng.step(emb[t], pos)
    npu = [np.asarray(eng.step(emb[ids[-1]], len(ids) - 1), np.float32)]
    pf = GPUPrefill(w, ROOT / "cache", max_context=spec["context"], p_buckets=spec["prefill_p_buckets"],
                    t_buckets=spec["prefill_t_buckets"], int4=spec.get("prefill_int4", False),
                    sessions=spec.get("prefill_sessions"))
    pf._warm.join()
    eng.reset()
    _, keys, values = pf.run(ids[:-1])
    eng.write_kv(0, keys, values)
    gpu = [np.asarray(eng.step(emb[ids[-1]], len(ids) - 1), np.float32)]
    cos = float(npu[0] @ gpu[0] / np.linalg.norm(npu[0]) / np.linalg.norm(gpu[0]))
    gate.check("last-token hidden after NPU vs GPU prefill", cos >= MIN_COS, f"cos {cos:.5f}")
    gate.done()


if __name__ == "__main__":
    main()
