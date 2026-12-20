"""Hash of kernel sources for the JIT cache key.

IRON's JIT cache is keyed by the design and its compile-time arguments, not
by the contents of the kernel sources it compiles: a design whose kernels
changed would silently reuse the stale build. Designs take this hash as a
compile-time argument (``kernels``). Local headers (``#include "x.h"`` found
in kernels/) are followed, so a header change also changes the hash."""

import hashlib
import re
from pathlib import Path

KERNELS = Path(__file__).resolve().parents[1] / "kernels"
# Sources of the W4A8 engines (GEMV tiles and hub).
W4_SOURCES = ("q15w4_gemv.cc", "q15_hub_online.cc", "q15_common.h", "fp32_emulation.h", "q_fast.h")

_INCLUDE = re.compile(rb'^\s*#\s*include\s+"([^"]+)"', re.M)


def kernel_sources(*names):
    """``names`` in order, then every further local header they include
    (transitively)."""
    out, i = list(dict.fromkeys(names)), 0
    while i < len(out):
        for inc in _INCLUDE.findall((KERNELS / out[i]).read_bytes()):
            inc = inc.decode()
            if inc not in out and (KERNELS / inc).exists():
                out.append(inc)
        i += 1
    return out


def kernel_hash(*names, extra=""):
    # Only the contents, in order: the W4 designs (which list every header)
    # keep their existing keys.
    h = hashlib.sha256(extra.encode())
    for n in kernel_sources(*names):
        h.update((KERNELS / n).read_bytes())
    return h.hexdigest()[:16]
