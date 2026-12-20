"""Control flow of the runtime without hardware or model files:

- SmolLM.generate() on the CPU placement (ASTRA-001) with a fake decoder,
- the MoE prefill's GPU policy per placement (ASTRA-003),
- the prefill scheduler: lane ownership and cleanup after an exception
  (ASTRA-004),
- per-phase metrics (ASTRA-007),
- the server unloading an engine left in an unknown state."""

import numpy as np
import pytest

import gpu_attention
import pf_schedule
from smol import SmolLM, Stats

V = 300            # fake vocabulary: one id per character
EOS = V - 1


class FakeTok:
    class Enc:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self.Enc([ord(c) % (V - 1) for c in text])

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def token_to_id(self, s):
        return EOS


class FakeCPUDecoder:
    """Next token: 'A' after any token but 'A', then EOS."""

    def __init__(self):
        self.calls = []

    def reset(self):
        self.calls.append("reset")

    def hidden_step(self, token, pos):
        self.calls.append(pos)
        h = np.zeros(V, np.float32)
        h[EOS if token == ord("A") else ord("A")] = 1.0
        return h


def cpu_model():
    """A SmolLM on the CPU placement as __init__ leaves it, minus the checkpoint."""
    m = SmolLM.__new__(SmolLM)
    m.model, m.placement, m.system, m.think = "smollm2-135m", "cpu", None, False
    m.context = 64
    m.tok, m.eos = FakeTok(), {EOS}
    m.cpu = FakeCPUDecoder()
    m._lm_head = np.eye(V, dtype=np.float32)
    m.npu_head, m.gpu, m.prefill = False, None, None
    m._cached = []
    return m


@pytest.mark.parametrize("penalty", [1.0, 1.1])
def test_cpu_generate_raw_and_chat(penalty):
    m = cpu_model()
    text, st = m.generate("Hi there", max_new=4, repetition_penalty=penalty)
    assert text == "A" and st.finish_reason == "stop"
    assert "cpu_decoder" in st.phases and "npu_decoder" not in st.phases
    text, st = m.generate([{"role": "user", "content": "Hi"}], max_new=4, repetition_penalty=penalty)
    assert text == "A"
    assert m.devices == {"prefill": "cpu", "decoder": "cpu", "lm_head": "cpu"}
    assert not m.broken


def test_phase_counts():
    m = cpu_model()
    _, st = m.generate("Hello", max_new=4, repetition_penalty=1.0)
    # 4 prompt positions prefilled + 2 decode steps ("A", then EOS)
    assert st.counts["cpu_decoder"] == len("Hello") - 1 + 2
    assert st.counts["cpu_lm_head"] == 2


def test_bench_denominators():
    import bench
    st = Stats(prompt_tokens=100, cached_tokens=20)
    st.add("moe_prefill", 1.0)
    st.add("npu_decoder", 0.5)
    st.add("npu_decoder", 0.5)
    assert bench.per_unit("moe_prefill", st) == 80
    assert bench.per_unit("npu_decoder", st) == 2


# -- MoE prefill GPU policy ----------------------------------------------------
def test_gpu_attention_policy(monkeypatch, tmp_path):
    made = []

    class FakeGA:
        provider = "DmlExecutionProvider"

        def __init__(self, *a):
            made.append(a)
    monkeypatch.setattr(gpu_attention, "GPUAttention", FakeGA)
    monkeypatch.delenv("XDNA_PF_GPU_ATTN", raising=False)
    assert gpu_attention.for_placement(False, tmp_path, 64, 2048) is None      # npu+cpu
    assert made == []                                                          # no session built
    assert isinstance(gpu_attention.for_placement(True, tmp_path, 64, 2048), FakeGA)
    monkeypatch.setenv("XDNA_PF_GPU_ATTN", "0")
    assert gpu_attention.for_placement(True, tmp_path, 64, 2048) is None
    monkeypatch.delenv("XDNA_PF_GPU_ATTN")
    FakeGA.provider = "CPUExecutionProvider"                                   # no DirectML
    assert gpu_attention.for_placement(True, tmp_path, 64, 2048) is None


def test_smol_passes_placement_to_moe_engine():
    import inspect
    src = inspect.getsource(SmolLM.__init__)
    assert 'gpu=placement == "npu+gpu"' in src


# -- prefill scheduler -----------------------------------------------------------
class Run:
    def __init__(self, log, name):
        self.log, self.name = log, name


def fake_batch(i, lane, log, layers=3, fail_at=None, owner=None):
    """A batch generator: per layer one NPU dispatch; records lane use."""
    for layer in range(layers):
        if owner is not None:
            assert owner.setdefault(lane, i) == i, f"lane {lane} of batch {owner[lane]} given to {i}"
        if fail_at == layer:
            raise RuntimeError(f"host error in batch {i}")
        yield (lambda i=i, layer=layer: (log.append(("launch", i, layer)), Run(log, (i, layer)))[1])
    if owner is not None:
        del owner[lane]
    log.append(("done", i))


def test_schedule_runs_all_batches_one_dispatch_at_a_time():
    log, waited = [], []

    def wait(run):
        waited.append(run.name)
    owner = {}
    timing = {}
    pf_schedule.schedule(5, ["L0", "L1"], lambda i, lane: fake_batch(i, lane, log, owner=owner), wait, timing)
    launches = [e for e in log if e[0] == "launch"]
    assert len(launches) == 15 and len(waited) == 15
    assert [w for w in waited] == [e[1:] for e in launches]      # each launch waited before the next
    assert sorted(e[1] for e in log if e[0] == "done") == list(range(5))
    assert timing["dispatches"] == 15 and timing["batches"] == 5 and timing["clean"]


def test_schedule_reuses_a_lane_only_after_its_batch_finished():
    # batch 1 is short and finishes first: batch 2 must get batch 1's lane, not batch 0's
    log, owner = [], {}

    def make(i, lane):
        return fake_batch(i, lane, log, layers=1 if i == 1 else 4, owner=owner)
    pf_schedule.schedule(4, ["L0", "L1"], make, lambda run: None, {})
    assert sorted(e[1] for e in log if e[0] == "done") == [0, 1, 2, 3]


def test_schedule_waits_for_the_run_in_flight_on_error():
    log, waited, closed = [], [], []

    def make(i, lane):
        def gen():
            try:
                yield from fake_batch(i, lane, log, layers=3, fail_at=1 if i == 1 else None)
            finally:
                closed.append(i)
        return gen()

    def wait(run):
        waited.append(run.name)
    timing = {}
    with pytest.raises(RuntimeError, match="host error in batch 1"):
        pf_schedule.schedule(3, ["L0", "L1"], make, wait, timing)
    launched = [e[1:] for e in log if e[0] == "launch"]
    assert launched and set(launched) <= set(waited)              # nothing left running on the NPU
    assert sorted(set(closed)) == [0, 1]                          # every live batch closed
    assert timing["clean"]


def test_schedule_marks_unclean_when_the_cleanup_wait_fails():
    log = []

    def make(i, lane):
        return fake_batch(i, lane, log, layers=3, fail_at=1 if i == 1 else None)

    def wait(run):
        raise RuntimeError("NPU dispatch returned ERT_CMD_STATE_TIMEOUT")
    timing = {}
    with pytest.raises(RuntimeError):
        pf_schedule.schedule(2, ["L0", "L1"], make, wait, timing)
    assert timing["clean"] is False
