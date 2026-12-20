"""One NPU design for every KV-cache window (instead of one per chunk bucket).

The decoder designs stream the cache in 32-position chunks; the number of
chunks is a compile-time size of the cache DMA, so the engines used to
compile five power-of-two "bucket" designs and pick the smallest that covers
the position (streaming up to twice the chunks needed, one hardware context
each). With ``dynamic=1`` the hub reads the chunk count at run time
(h_chunk_count, kernels/q15_hub_online.cc), and only the DMA remains: this
module compiles the design for the full window as a template, finds the
instruction words that encode the chunk count by compiling two more chunk
counts and diffing the instruction streams (checked to be linear in the count),
and runs the template through its own XRT kernel with those words patched per
step -- the technique OpenFlowLM's layer designs use ("driver-patched fills").
"""

from __future__ import annotations

import numpy as np
import pyxrt

_TO_DEVICE = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
_FROM_DEVICE = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE


class PatchError(RuntimeError):
    pass


def _insts(design, kwargs, chunks):
    xclbin, insts = design.specialize(**kwargs, chunks=chunks).compilable.compile()
    return xclbin, np.fromfile(insts, dtype=np.uint32)


def find_patch(design, kwargs, max_chunks):
    """(xclbin path, template instructions, word indices, per-chunk deltas) for
    the chunk-count words of `design` (compiled with chunks = max_chunks)."""
    # The template is compiled for max_chunks - 1: for the full window the
    # per-(layer, head) cache region is contiguous and the compiler merges the
    # DMA dimensions into a different descriptor encoding. Below it the
    # encoding is uniform -- the transfer length and the chunk dimension's wrap
    # (10 bits, 8 per chunk) grow linearly -- so max_chunks is extrapolated.
    if max_chunks < 4:
        raise PatchError("need at least four chunk counts to derive and check the patch")
    top = max_chunks - 1
    xclbin, base = _insts(design, kwargs, top)
    _, other = _insts(design, kwargs, top - 1)
    _, check = _insts(design, kwargs, 1)
    if not (base.shape == other.shape == check.shape):
        raise PatchError("instruction streams differ in length between chunk counts")
    idx = np.nonzero(base != other)[0]
    if idx.size == 0:
        raise PatchError("no chunk-dependent instruction words found")
    delta = base[idx].astype(np.int64) - other[idx].astype(np.int64)
    predicted = base.astype(np.int64).copy()
    predicted[idx] += (1 - top) * delta
    if not np.array_equal(predicted, check.astype(np.int64)):
        raise PatchError("chunk-dependent words are not linear in the chunk count")
    return xclbin, base, idx, delta, top


class PatchedKernel:
    """The template design on its own XRT hardware context and instruction
    buffer; ``run(chunks, tensors)`` patches the chunk count and dispatches."""

    def __init__(self, design, kwargs, max_chunks, device):
        xclbin_path, self._base, self._idx, self._delta, self._top = find_patch(
            design, kwargs, max_chunks)
        self.max_chunks = max_chunks
        self.words = self._idx.size
        xclbin = pyxrt.xclbin(str(xclbin_path))
        device.register_xclbin(xclbin)
        self._context = pyxrt.hw_context(device, xclbin.get_uuid())
        name = xclbin.get_kernels()[0].get_name()
        self._kernel = pyxrt.kernel(self._context, name)
        self._nbytes = self._base.nbytes
        self._bo = pyxrt.bo(device, self._nbytes, pyxrt.bo.cacheable, self._kernel.group_id(1))
        self._host = np.frombuffer(self._bo.map(), dtype=np.uint32)
        self._host[:] = self._base
        self._bo.sync(_TO_DEVICE)
        self._chunks = self._top
        # Release the XRT objects in dependency order before interpreter
        # teardown (left to the garbage collector the process segfaults at exit).
        import atexit
        import weakref
        ref = weakref.ref(self)
        atexit.register(lambda: ref() is not None and ref().close())

    def close(self):
        # the instruction view, then kernel and buffer, then the context they
        # belong to (attribute order would drop the context first)
        for name in ("_host", "_kernel", "_bo", "_context"):
            if hasattr(self, name):
                delattr(self, name)

    def __del__(self):
        self.close()

    def run(self, chunks, tensors, outputs=()):
        """Dispatch with `chunks` cache chunks; `tensors` are the design's
        runtime buffers in order (IRON XRT tensors), `outputs` those to read back."""
        if not 1 <= chunks <= self.max_chunks:
            raise ValueError(f"chunks {chunks} outside 1..{self.max_chunks}")
        if chunks != self._chunks:
            vals = self._base[self._idx].astype(np.int64) + (chunks - self._top) * self._delta
            self._host[self._idx] = vals.astype(np.uint32)
            self._bo.sync(_TO_DEVICE)
            self._chunks = chunks
        run = self._kernel(3, self._bo, self._nbytes, *[t.buffer_object() for t in tensors])
        state = run.wait()
        if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"NPU kernel returned {state}")
        for t in outputs:
            t.buffer_object().sync(_FROM_DEVICE)
