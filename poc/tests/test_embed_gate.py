"""The document embedder's use of the NPU (rag.Embedder + NPUGate) with a fake
QwenEmbed, the re-embedding of an index built by another embedder, and the
server's gate (NPU only while no NPU chat model is loaded). No NPU or model
files."""

import io
import json
import time

import numpy as np

import rag
import secure_store
import server
from server import Service
from test_rag import FakeEmbedder
from test_server import FakeLLM


class FakeQwen:
    """attach / detach / embed of qembed.QwenEmbed; records the device used."""

    def __init__(self, fail_attach=False, corrupt=False):
        self.npu, self.fail, self.calls, self.last_device = None, fail_attach, [], None
        self.corrupt = corrupt                       # NPU results all NaN (full video memory)
        self.inner = FakeEmbedder()

    def attach_npu(self):
        if self.fail:
            raise RuntimeError("no free hardware context")
        self.npu = object()

    def detach_npu(self):
        self.npu = None

    def embed(self, texts, use_npu=None):
        dev = "npu" if (use_npu is not False and self.npu is not None) else "cpu"
        self.calls.append((dev, len(texts)))
        self.last_device = dev
        out = self.inner.embed(texts)
        if dev == "npu" and self.corrupt:
            out[:] = np.nan
        return out

    def close(self):
        pass


def embedder(allowed=True, fail=False, corrupt=False):
    gate = rag.NPUGate(allowed=lambda: allowed[0] if isinstance(allowed, list) else allowed)
    e = rag.Embedder(gate=gate)
    e.model = FakeQwen(fail, corrupt)
    return e


def test_documents_on_the_npu_queries_on_the_cpu():
    e = embedder()
    out = e.embed(["a", "b"])
    e.embed(["q"], query=True)
    # canary reference on the CPU once, the documents + canary on the NPU, the query on the CPU
    assert e.model.calls == [("cpu", 1), ("npu", 3), ("cpu", 1)] and out.shape == (2, 1024)


def test_not_allowed_means_cpu_and_detach():
    flag = [True]
    e = embedder(flag)
    e.embed(["a"])
    flag[0] = False                                   # an NPU chat model got loaded
    e.embed(["b"])
    assert e.model.calls[-1] == ("cpu", 1) and e.model.npu is None
    flag[0] = True
    e.embed(["c"])
    assert e.model.calls[-1] == ("npu", 2)


def test_attach_failure_falls_back_to_cpu_until_released():
    e = embedder(fail=True)
    e.embed(["a"])
    e.embed(["b"])
    assert [d for d, _ in e.model.calls] == ["cpu", "cpu"] and "hardware context" in e.npu_error
    e.release_npu()
    assert e.npu_error is None


def test_wrong_npu_results_are_redone_on_the_cpu():
    e = embedder(corrupt=True)
    out = e.embed(["a", "b"])
    assert np.isfinite(out).all() and e.model.calls[-1] == ("cpu", 2)
    assert "invalid" in e.npu_error and e.model.npu is None
    e.embed(["c"])                                    # stays on the CPU until the next switch
    assert e.model.calls[-1] == ("cpu", 1)


def test_index_of_another_embedder_is_reembedded(tmp_path):
    old = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    doc = old.add("npu.md", "XDNA1 má 16 TOPS.\n\nShim DMA 7 GB/s.".encode())
    path = tmp_path / rag.DocStore.INDEX
    meta, chunks, emb = rag.unpack_index(secure_store.read_bytes(path))
    meta["embedder"] = "llama.cpp-q8"
    secure_store.write_bytes(path, rag.pack_index(meta, chunks, np.zeros_like(emb)))   # old vectors
    new = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    for _ in range(200):
        if new.list()[0]["status"] == "ready":
            break
        time.sleep(0.01)
    assert new.list()[0]["status"] == "ready"
    assert np.abs(new.emb).sum() > 0 and new.search("TOPS", k=1)[0]["doc"] == doc["id"]
    assert rag.unpack_index(secure_store.read_bytes(path))[0]["embedder"] == rag.EMBED_ID


def test_server_gate_follows_the_loaded_model():
    s = Service("npu+cpu", server.DEFAULT_MODEL, factory=FakeLLM)
    assert s.npu_gate.allowed()                        # nothing loaded yet
    s.load_initial()
    assert not s.npu_gate.allowed()                    # a chat model holds the NPU
    with s.lock:
        s._unload()
    assert s.npu_gate.allowed()
