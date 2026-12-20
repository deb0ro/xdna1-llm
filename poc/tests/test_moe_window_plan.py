"""The MoE engine's window plan (qmoe_host.window_plan, EXT-020): every chunk
count a design is compiled with is a valid DMA size (>= 1), for every
context the NPU accepts. Needs the IRON packages, not the NPU."""

import pytest

pytest.importorskip("aie")
import qmoe_host  # noqa: E402
from smol import check_context  # noqa: E402


@pytest.mark.parametrize("context", [32, 64, 128, 256, 512, 1024, 2048])
def test_compile_counts_are_valid(context):
    assert check_context("qwen3-30b-a3b", "npu+gpu", context) == context
    dynamic, counts = qmoe_host.window_plan(context // 32)
    assert min(counts) >= 1
    assert dynamic == (context // 32 >= qmoe_host.DYNAMIC_MIN_CHUNKS)
    if dynamic:          # linearity needs three distinct counts
        assert len({counts[0], counts[2], counts[3]}) == 3


def test_fixed_window_is_static():
    assert qmoe_host.window_plan(64, fixed=2) == (False, [2, 2])


def test_offset_patch_refuses_a_too_small_dynamic_window(monkeypatch):
    calls = []
    monkeypatch.setattr(qmoe_host.OffsetPatch, "_compile", lambda self, kw, o: calls.append(kw))
    with pytest.raises(AssertionError):
        qmoe_host.OffsetPatch({}, [0], [1], None, max_chunks=2)
    assert calls == []
