"""The MoE engine's dynamic KV window (template for 63 chunks, chunk count
patched per position) against a static design streaming the full 64-chunk
window, on the same random cache: the hidden state and the new K/V of the
attention dispatch must be bit-identical at chunk borders and at the
extrapolated full window. Exits non-zero on any difference.

    python test_moe_window.py
"""

import numpy as np
from ml_dtypes import bfloat16

from designs import qmoe_engine as qe
from designs import qmoe_layout as L
from gate import Gate
from moe_ref import MODEL
from moe_weights import MoEWeights
import qmoe_host


def main():
    w = MoEWeights(MODEL)
    eng = qmoe_host.QMoEEngine(w)                      # dynamic
    kw = dict(attn_bytes=eng.attn_bytes, expert_bytes=L.EXPERT_BUFFER_BYTES, experts=1, attention=1,
              chunks=eng.max_chunks, max_chunks=eng.max_chunks, layers=L.LAYERS + 1,
              kernels=qe.KERNEL_HASH, dynamic=0)
    base = eng._offsets(1, list(range(8)), (1, 1))
    eb = [2 if n == "cache" else 1 for n in qe.patch_slots(1, 1)]
    full = qmoe_host.OffsetPatch(kw, base, eb, qmoe_host.DefaultNPURuntime._device)
    rng = np.random.default_rng(0)
    region = eng.cache.data[qe.HEADER_REGION:qe.HEADER_REGION + eng.layer_elems]
    region[:] = (rng.standard_normal(region.size) * 0.5).astype(bfloat16)
    eng.cache._sync_to_device()
    h = (rng.standard_normal(L.HIDDEN) * 0.05).astype(bfloat16)
    gate = Gate("test_moe_window")
    bos = lambda: [eng.attn_w.buffer_object(), eng.expert_w[0].buffer_object(), eng.cache.buffer_object(),
                   eng.kv_a.buffer_object(), eng.kv_b.buffer_object(), eng.hidden.buffer_object()]
    for pos in (1, 31, 32, 33, 700, 2047):
        eng.set_position(pos)
        eng._write_header(h, np.zeros(48, np.float32), eng.qk_gamma[0])
        outs = []
        for patch, chunks in ((eng._patch[1, 1], min(max(1, -(-pos // 32)), 64)), (full, None)):
            patch.run(eng._offsets(0, None, (1, 1)), bos(), chunks)
            for t in (eng.hidden, eng.kv_a, eng.kv_b):
                t.buffer_object().sync(qmoe_host._FROM)
            outs.append([np.array(t.data, copy=True).view(np.uint16) for t in (eng.hidden, eng.kv_a, eng.kv_b)])
        diff = [n for n, a, b in zip(("hidden", "kv A", "kv B"), *outs) if not np.array_equal(a, b)]
        gate.check(f"position {pos:4d} ({min(max(1, -(-pos // 32)), 64)} chunks)", not diff,
                   f"differs in {', '.join(diff)}" if diff else "identical hidden and new K/V")
    full.close()
    eng.close()
    gate.done()


if __name__ == "__main__":
    main()
