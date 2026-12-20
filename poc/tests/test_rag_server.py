"""server.py's document endpoints and x_rag with a fake embedder: upload /
list / delete, bad uploads, excerpts put into the model's prompt, sources in
the response (also streamed), and the origin check on uploads. No NPU, GPU or
model files."""

import base64
import json
import threading
import time

import numpy as np
import pytest

import rag
import server
from server import Service, make_handler
from test_rag import FakeEmbedder, VecEmbedder
from test_server import DEFAULT, FakeLLM, chat, post

DOC = ("Projekt XDNA1 měří výkon NPU v Ryzen 7 8845HS: 16 TOPS.\n\n"
       "Zahrada: rajčata se sázejí v květnu.").encode()


@pytest.fixture
def rsvc(tmp_path):
    FakeLLM.script, FakeLLM.fail_load = ["Hel", "lo"], False
    s = Service("npu+cpu", server.DEFAULT_MODEL, factory=FakeLLM,
                docs=rag.DocStore(tmp_path / "rag", embedder=FakeEmbedder()))
    s.load_initial()
    yield s


def prompts(monkeypatch):
    """The prompts FakeLLM.generate gets (a list that fills as it runs)."""
    seen = []
    orig = FakeLLM.generate

    def spy(self, prompt, **kw):
        seen.append(prompt)
        return orig(self, prompt, **kw)
    monkeypatch.setattr(FakeLLM, "generate", spy)
    return seen


@pytest.fixture
def rsrv(rsvc):
    s = server.Server(("127.0.0.1", 0), make_handler(rsvc, None))
    port = s.server_address[1]
    s.RequestHandlerClass = make_handler(rsvc, None, None, [], ("127.0.0.1", port))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield port
    s.shutdown()
    s.server_close()


def get(port, path):
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path)
    r = c.getresponse()
    return r.status, json.loads(r.read())


def delete(port, path):
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("DELETE", path)
    r = c.getresponse()
    return r.status, json.loads(r.read())


def upload(port, name, data, **headers):
    return post(port, "/v1/x/docs", {"name": name, "data": base64.b64encode(data).decode()}, headers=headers)


def wait_ready(port, doc_id):
    for _ in range(100):
        st, out = get(port, "/v1/x/docs")
        d = next(d for d in out["data"] if d["id"] == doc_id)
        if d["status"] != "indexing":
            return d
        time.sleep(0.05)
    raise AssertionError("still indexing")


def test_upload_list_delete(rsrv):
    status, text, _ = upload(rsrv, "npu.md", DOC)
    assert status in (200, 202)
    doc = wait_ready(rsrv, json.loads(text)["id"])
    assert doc["status"] == "ready" and doc["chunks"] >= 1 and doc["name"] == "npu.md"
    assert delete(rsrv, f"/v1/x/docs/{doc['id']}")[0] == 200
    assert delete(rsrv, f"/v1/x/docs/{doc['id']}")[0] == 404
    assert get(rsrv, "/v1/x/docs")[1]["data"] == []


def test_bad_uploads(rsrv):
    assert post(rsrv, "/v1/x/docs", {"name": "a.md", "data": "%%%"})[0] == 400
    assert post(rsrv, "/v1/x/docs", {"name": "a.md"})[0] == 400
    assert upload(rsrv, "a.exe", b"MZ")[0] == 400
    status, text, _ = upload(rsrv, "a.pdf", b"not a pdf")        # accepted, fails while indexing
    assert wait_ready(rsrv, json.loads(text)["id"])["status"] == "error"


def test_foreign_origin_cannot_upload(rsrv):
    assert upload(rsrv, "a.md", DOC, Origin="http://evil.example")[0] == 403


def test_x_rag_on_an_npu_model(rsrv, monkeypatch):
    monkeypatch.setattr(rag, "GATE_SCORE", -1.0)        # (the fake embedder's scores are low)
    wait_ready(rsrv, json.loads(upload(rsrv, "npu.md", DOC)[1])["id"])
    seen = []
    orig = FakeLLM.generate

    def spy(self, prompt, **kw):
        seen.append(prompt)
        return orig(self, prompt, **kw)
    monkeypatch.setattr(FakeLLM, "generate", spy)
    status, text, _ = chat(rsrv, model=DEFAULT, x_rag=True,
                           messages=[{"role": "user", "content": "Kolik TOPS má NPU?"}])
    assert status == 200, text
    out = json.loads(text)
    assert out["x_xdna1_sources"][0]["name"] == "npu.md"
    last = seen[-1][-1]["content"]
    assert "Excerpts" in last and "16 TOPS" in last and last.endswith("Question: Kolik TOPS má NPU?")


def test_x_rag_streamed_carries_the_sources(rsrv, rsvc, monkeypatch):
    monkeypatch.setattr(rag, "GATE_SCORE", -1.0)
    wait_ready(rsrv, json.loads(upload(rsrv, "npu.md", DOC)[1])["id"])
    status, text, _ = post(rsrv, "/v1/chat/completions",
                           {"model": DEFAULT, "stream": True, "x_rag": True,
                            "messages": [{"role": "user", "content": "rajčata"}]})
    events = [json.loads(l[6:]) for l in text.split("\n") if l.startswith("data: {")]
    assert events[-1]["x_xdna1_sources"][0]["name"] == "npu.md"


def test_x_rag_validation(rsrv):
    assert chat(rsrv, model=DEFAULT, x_rag={"k": 0})[0] == 400
    assert chat(rsrv, model=DEFAULT, x_rag={"docs": "x"})[0] == 400
    status, text, _ = chat(rsrv, model=DEFAULT, x_rag=True)          # no documents: no excerpts
    assert status == 200 and json.loads(text)["x_xdna1_sources"] == []


def test_strict_gate_answers_without_a_model(rsrv, rsvc, monkeypatch):
    wait_ready(rsrv, json.loads(upload(rsrv, "npu.md", DOC)[1])["id"])
    monkeypatch.setattr(rag, "GATE_SCORE", 1.01)        # nothing passes
    monkeypatch.setattr(rag, "RELATED_SCORE", -1.0)     # (the fake embedder's scores are low)
    calls = []
    orig = FakeLLM.generate

    def spy(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)
    monkeypatch.setattr(FakeLLM, "generate", spy)
    status, text, _ = chat(rsrv, model=DEFAULT, x_rag={"strict": True},
                           messages=[{"role": "user", "content": "Jaké je hlavní město Austrálie?"}])
    out = json.loads(text)
    msg = out["choices"][0]["message"]["content"]
    assert status == 200 and "found nothing" in msg and "npu.md" in msg and out["x_xdna1_sources"] == []
    assert out["x_xdna1_grounded"] is False and out["x_xdna1_related"][0]["name"] == "npu.md"
    assert out["x_xdna1_stats"]["rag_gate"]["threshold"] == 1.01 and not calls
    status, text, _ = post(rsrv, "/v1/chat/completions",
                           {"model": DEFAULT, "stream": True, "x_rag": {"strict": True},
                            "stream_options": {"include_usage": True},
                            "messages": [{"role": "user", "content": "What is the capital of Australia?"}]})
    events = [l[6:] for l in text.split("\n") if l.startswith("data: ")]
    assert events[-1] == "[DONE]" and not calls                  # no model ran
    body = [json.loads(e) for e in events[:-1]]
    assert "found nothing" in body[1]["choices"][0]["delta"]["content"] and "usage" in body[-1]
    # gate off: the model answers
    status, text, _ = chat(rsrv, model=DEFAULT, x_rag={"gate": False})
    assert status == 200 and calls
    assert chat(rsrv, model=DEFAULT, x_rag={"gate": "no"})[0] == 400
    assert chat(rsrv, model=DEFAULT, x_rag={"strict": "yes"})[0] == 400


def test_failed_gate_lets_the_model_answer_marked_ungrounded(rsrv, rsvc, monkeypatch):
    wait_ready(rsrv, json.loads(upload(rsrv, "npu.md", DOC)[1])["id"])
    monkeypatch.setattr(rag, "GATE_SCORE", 1.01)        # nothing passes
    monkeypatch.setattr(rag, "RELATED_SCORE", -1.0)     # (the fake embedder's scores are low)
    seen = prompts(monkeypatch)
    status, text, _ = chat(rsrv, model=DEFAULT, x_rag=True,
                           messages=[{"role": "user", "content": "Jaké je hlavní město Austrálie?"}])
    out = json.loads(text)
    assert status == 200 and out["choices"][0]["message"]["content"] == "Hello"      # the model's answer
    assert out["x_xdna1_grounded"] is False and out["x_xdna1_sources"] == []
    assert out["x_xdna1_related"][0]["name"] == "npu.md" and "snippet" in out["x_xdna1_related"][0]
    assert seen[-1][-1]["content"] == "Jaké je hlavní město Austrálie?"               # no excerpts in it
    status, text, _ = post(rsrv, "/v1/chat/completions",
                           {"model": DEFAULT, "stream": True, "x_rag": True,
                            "messages": [{"role": "user", "content": "What is the capital of Australia?"}]})
    events = [json.loads(l[6:]) for l in text.split("\n") if l.startswith("data: {")]
    last = next(e for e in reversed(events) if "x_xdna1_stats" in e)
    assert last["x_xdna1_grounded"] is False and last["x_xdna1_related"][0]["name"] == "npu.md"
    assert seen[-1][-1]["content"] == "What is the capital of Australia?"


def test_grounded_answer_and_history_without_old_excerpts(rsrv, rsvc, monkeypatch):
    monkeypatch.setattr(rag, "GATE_SCORE", -1.0)
    wait_ready(rsrv, json.loads(upload(rsrv, "npu.md", DOC)[1])["id"])
    history = [{"role": "user", "content": "Kolik TOPS má NPU?"}, {"role": "assistant", "content": "16 TOPS [1]."},
               {"role": "user", "content": "A co rajčata?"}]
    seen = prompts(monkeypatch)
    status, text, _ = chat(rsrv, model=DEFAULT, x_rag=True, messages=history)
    assert status == 200 and json.loads(text)["x_xdna1_grounded"] is True
    sent = seen[-1]
    assert sent[:2] == history[:2]                                  # earlier turns as the client sent them
    assert "Excerpts" in sent[-1]["content"] and sent[-1]["content"].endswith("Question: A co rajčata?")


def test_oldest_turns_dropped_when_the_window_would_overflow(rsrv, rsvc, monkeypatch):
    monkeypatch.setattr(rag, "GATE_SCORE", -1.0)
    wait_ready(rsrv, json.loads(upload(rsrv, "npu.md", DOC)[1])["id"])
    long = "slovo " * 6000                                          # ~20k characters per turn
    history = [{"role": "system", "content": "Buď stručný."}]
    for i in range(4):
        history += [{"role": "user", "content": f"otázka {i} {long}"}, {"role": "assistant", "content": long}]
    history.append({"role": "user", "content": "Kolik TOPS má NPU?"})
    seen = prompts(monkeypatch)
    status, text, _ = chat(rsrv, model=DEFAULT, x_rag=True, messages=history, max_tokens=256)
    assert status == 200
    sent = seen[-1]
    window = rsvc.context_of(rsvc.ids[DEFAULT])
    assert sent[0]["content"] == "Buď stručný." and sent[-1]["content"].endswith("Question: Kolik TOPS má NPU?")
    assert len(sent) < len(history) and sum(len(m["content"]) for m in sent) / rag.CHARS_PER_TOKEN < window


def test_gate_with_no_documents(rsrv):
    status, text, _ = chat(rsrv, model=DEFAULT, x_rag=True,
                           messages=[{"role": "user", "content": "Kolik TOPS má NPU?"}])
    assert status == 200 and json.loads(text)["x_xdna1_grounded"] is False
    status, text, _ = chat(rsrv, model=DEFAULT, x_rag={"strict": True},
                           messages=[{"role": "user", "content": "Kolik TOPS má NPU?"}])
    assert status == 200 and "no uploaded documents" in json.loads(text)["choices"][0]["message"]["content"]



def test_gate_uses_the_best_dense_hit_not_the_first(rsvc, tmp_path):
    from test_rag import QUERY, ranked_store
    rsvc._docs = ranked_store(tmp_path / "ranked")
    for k in (1, 6):
        body = {"messages": [{"role": "user", "content": QUERY}], "x_rag": {"k": k}}
        meta, refusal = rsvc.with_documents(DEFAULT, body)
        assert refusal is None and "vykon.md" in {s["name"] for s in meta["x_xdna1_sources"]}
    body = {"messages": [{"role": "user", "content": "co roste na zahradě"}], "x_rag": {"k": 1, "strict": True}}
    rsvc._docs.embedder.embed = lambda texts, query=False: (
        np.eye(1, 1024, 5, dtype=np.float32).repeat(len(texts), 0) if query else VecEmbedder().embed(texts))
    meta, refusal = rsvc.with_documents(DEFAULT, body)
    assert meta["x_xdna1_sources"] == [] and refusal is not None and refusal[1]["best_score"] < rag.GATE_SCORE
