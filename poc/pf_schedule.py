"""Scheduler of the pipelined MoE prompt prefill (qmoe_prefill.MoEPrefill),
without hardware imports so its control flow is testable on the CPU.

A batch is a generator that yields
  - a launcher (callable -> run handle) when it needs the NPU,
  - a future (has .done()) while its attention runs on the iGPU,
  - None while it waits for the previous batch's K/V of a layer.
One NPU dispatch runs at a time (two at once on two hardware contexts timed
out); while it runs, the other batches' host work proceeds.
"""

import time
from collections import deque


def schedule(n, lanes, make, wait, timing=None, cancel=None):
    """Run batches 0..n-1, at most len(lanes) at once; make(i, lane) -> the
    batch generator. A lane goes to a new batch only once its previous batch
    has finished. wait(run) blocks until an NPU run has completed (raises on a
    failed run). cancel (a cancel.CancelToken) is checked before every round:
    a cancelled prefill stops like one that failed, after its run in flight.

    On an exception the dispatch in flight is waited for and every batch
    generator closed before the exception propagates; if that wait fails too,
    timing["clean"] is False (the NPU state is unknown)."""
    timing = timing if timing is not None else {}
    timing.setdefault("npu_wait", 0.0)
    timing.setdefault("dispatches", 0)
    timing["clean"] = True
    todo = deque(range(n))
    free = deque(lanes)
    runnable = deque()                 # (batch, lane, generator) with host work to do
    queue = deque()                    # (batch, lane, generator, launcher) waiting for the NPU
    gpu = []                           # (batch, lane, generator, future) on the iGPU
    inflight = None                    # (batch, lane, generator, run)
    blocked = []                       # this round's batches waiting for K/V
    live = 0

    def admit():
        nonlocal live
        while todo and free:
            i = todo.popleft()
            lane = free.popleft()
            runnable.append((i, lane, make(i, lane)))
            live += 1

    def launch():
        nonlocal inflight
        i, lane, g, launcher = queue.popleft()
        inflight = (i, lane, g, launcher())
        timing["dispatches"] += 1

    try:
        admit()
        while live:
            if cancel is not None:
                cancel.check()
            if inflight is None and queue:             # the NPU is free: oldest request first
                launch()
            for item in [x for x in gpu if x[3].done()]:
                gpu.remove(item)
                runnable.append(item[:3])
            blocked = []
            for _ in range(len(runnable)):             # host work while the NPU computes
                i, lane, g = runnable.popleft()
                try:
                    msg = next(g)
                except StopIteration:
                    live -= 1
                    free.append(lane)
                    timing["batches"] = timing.get("batches", 0) + 1
                    admit()
                    continue
                if msg is None:
                    blocked.append((i, lane, g))       # waits for the previous batch's K/V
                elif hasattr(msg, "done"):             # a future (iGPU attention)
                    gpu.append((i, lane, g, msg))
                else:
                    queue.append((i, lane, g, msg))
                    if inflight is None:
                        launch()
            runnable.extend(blocked)
            blocked = []
            if inflight is not None:
                i, lane, g, run = inflight
                t = time.perf_counter()
                wait(run)
                timing["npu_wait"] += time.perf_counter() - t
                inflight = None
                runnable.append((i, lane, g))
            elif gpu and not queue and len(blocked) == len(runnable):
                gpu[0][3].result()                     # nothing else to do: wait for the iGPU
    except BaseException:
        if inflight is not None:                       # never leave a run on buffers we hand back
            try:
                wait(inflight[3])
            except BaseException:
                timing["clean"] = False
        for item in gpu:
            try:
                item[3].result()
            except BaseException:
                pass
        for item in list(runnable) + blocked + list(queue) + gpu + ([inflight] if inflight else []):
            item[2].close()
        raise
