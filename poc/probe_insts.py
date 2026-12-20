"""Which instruction words of the dynamic 3B design depend on the cache chunk
count, and how (dyn_window.py derives its patch from them)."""

import sys

import numpy as np

from designs import q3w7_engine as qe
from designs import q3w7_layout as ql
from dyn_window import _insts


def main():
    counts = [int(c) for c in sys.argv[1:]] or [64, 63, 62, 33, 32, 2, 1]
    kw = dict(layers=36, max_chunks=64, dynamic=1, mlp_groups=tuple(ql.MLP_GROUPS),
              kernels=qe.KERNEL_HASH)
    streams = {c: _insts(qe.q3w7_engine, kw, c)[1] for c in counts}
    base = streams[counts[0]]
    print("lengths", {c: s.size for c, s in streams.items()})
    idx = sorted(set().union(*[np.nonzero(s != base)[0] for s in streams.values() if s.size == base.size]))
    for i in idx:
        print(f"word {i:5d}: " + "  ".join(f"{c}:{streams[c][i]:#010x}" for c in counts))


if __name__ == "__main__":
    main()
