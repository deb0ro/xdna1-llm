"""Questions in another language than the documents: language detection, the
search with a translated question (only over the documents in its language);
the document step as part of the request (Stop, queue limit). Fakes only."""

import io
import json
import threading

import rag
import server
from test_cancel import in_thread
from test_rag import FakeEmbedder
from test_rag_server import rsrv, rsvc, upload, wait_ready  # noqa: F401 (fixtures)
from test_server import DEFAULT, FakeLLM, chat, post

CS = "Pračka má kapacitu sedm kilogramů suchého prádla a váží asi sto kilogramů.".encode()
EN = "Tighten the windshield wiper arm nut to twelve newton metres.".encode()


def test_language_of_documents_and_questions():
    assert rag.language(CS.decode()) == "cs" and rag.language(EN.decode()) == "en"
    assert rag.query_language("Jakým momentem se utahuje matice?") == "cs"
    assert rag.query_language("What torque for the nut?") == "en"


def store_with_both(tmp_path):
    s = rag.DocStore(tmp_path / "rag", embedder=FakeEmbedder())
    a, b = s.add("pracka.txt", CS), s.add("wiper.txt", EN)
    return s, a, b


def test_translation_searches_only_documents_in_its_language(tmp_path):
    s, a, b = store_with_both(tmp_path)
    assert s.languages() == {a["id"]: "cs", b["id"]: "en"}
    q = "Jakým momentem se utahuje matice stěrače?"
    plain = s.search(q, k=1)
    assert plain[0]["name"] == "pracka.txt"                     # nothing in common with the English text
    hits = s.search(q, k=1, translations={"en": "windshield wiper arm nut torque"})
    names = [h["name"] for h in hits]
    assert "wiper.txt" in names
    best = rag.best_hit(hits)
    assert best["name"] == "wiper.txt" and best["dense"] > plain[0]["dense"]   # the gate sees the better score


def test_documents_indexed_before_the_language_field_get_it_from_chunks(tmp_path):
    s, a, b = store_with_both(tmp_path)
    for d in s.docs:
        d.pop("lang")
    assert s.languages() == {a["id"]: "cs", b["id"]: "en"}


def test_empty_translations_change_nothing(tmp_path):
    s, _, _ = store_with_both(tmp_path)
    q = "Kolik váží pračka?"
    assert s.search(q, k=2) == s.search(q, k=2, translations={"en": None})


def test_a_translation_adds_only_chunks_it_finds_relevant(tmp_path):
    s, _, _ = store_with_both(tmp_path)
    q = "windshield wiper arm nut"
    hits = s.search(q, k=6, translations={"cs": "Jaká je cena vysavače?"})   # nothing like it in Czech
    assert [h["name"] for h in hits] == [h["name"] for h in s.search(q, k=6)]


def reference_search(s, query, k, docs, translations):
    """search() as it was before the searched rows were taken once (emb[idx]
    per query, a Python loop for the language mask): the same hits expected."""
    import numpy as np
    langs = s.languages(docs) if translations else {}
    idx = [i for i, c in enumerate(s.chunks) if docs is None or c["doc"] in docs]
    s.search(query, k=k, docs=docs)                     # builds the BM25 index
    queries = [(query, None)] + [(t, lang) for lang, t in (translations or {}).items() if t and t.strip()]
    vecs = s.embedder.embed([q for q, _ in queries], query=True)
    rankings, best, lex0 = [], np.full(len(idx), -np.inf), None
    for (q, lang), v in zip(queries, vecs):
        dense = s.emb[idx] @ v
        lex = s._bm25.scores(q)[idx]
        if lang is not None:
            mask = np.array([langs.get(s.chunks[i]["doc"]) == lang for i in idx])
            mask &= dense >= rag.GATE_SCORE
            dense, lex = np.where(mask, dense, -np.inf), np.where(mask, lex, 0.0)
        lex0 = lex if lex0 is None else lex0
        best = np.maximum(best, dense)
        rankings += [[i for i in np.argsort(-dense)[:50] if np.isfinite(dense[i])],
                     [i for i in np.argsort(-lex)[:50] if lex[i] > 0]]
    top = rag.fuse(rankings)[:k]
    first = int(np.argmax(best))
    if first not in top:
        top.append(first)
    return [(s.chunks[idx[j]]["name"], s.chunks[idx[j]]["loc"], round(float(best[j]), 4),
             round(float(lex0[j]), 3)) for j in top]


def test_search_takes_the_rows_once_with_the_same_hits(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "GATE_SCORE", -1.0)          # translations keep every chunk of their language
    s, a, b = store_with_both(tmp_path)
    c = s.add("pracka2.txt", "Myčka nádobí má dvanáct sad a program eko trvá tři hodiny.".encode())
    tr = {"en": "windshield wiper arm nut torque"}
    for docs in (None, {a["id"], b["id"]}, {b["id"], c["id"]}, {a["id"]}):
        for translations in (None, tr):
            q = "Jakým momentem se utahuje matice stěrače?"
            got = [(h["name"], h["loc"], h["dense"], h["lexical"])
                   for h in s.search(q, k=2, docs=docs, translations=translations)]
            assert got == reference_search(s, q, 2, docs, translations), (docs, translations)


def test_related_only_near_the_gate():
    hit = {"doc": "d", "name": "a.pdf", "loc": "p. 1", "text": "x", "dense": rag.RELATED_SCORE}
    assert rag.related(hit)[0]["name"] == "a.pdf"
    assert rag.related(dict(hit, dense=rag.RELATED_SCORE - 0.01)) == [] and rag.related(None) == []


# -- ASTRA-016: the document step is part of the request (cancel, queue limit) -----------
def blocked_search(rsvc, monkeypatch):
    go, inside = threading.Event(), threading.Event()
    real = rsvc.docs.search

    def search(*a, **kw):
        inside.set()
        go.wait(5)
        return real(*a, **kw)
    monkeypatch.setattr(rsvc.docs, "search", search)
    return go, inside


def test_stop_while_the_documents_are_searched(rsrv, rsvc, monkeypatch):  # noqa: F811
    monkeypatch.setattr(rag, "GATE_SCORE", -1.0)
    wait_ready(rsrv, json.loads(upload(rsrv, "pracka.txt", CS)[1])["id"])
    calls = []
    monkeypatch.setattr(FakeLLM, "generate", lambda self, *a, **kw: calls.append(1) or ("", "stop", {}, {}))
    go, inside = blocked_search(rsvc, monkeypatch)
    t, out = in_thread(post, rsrv, "/v1/chat/completions",
                       {"model": DEFAULT, "x_rag": True, "x_request_id": "r-1",
                        "messages": [{"role": "user", "content": "Kolik váží pračka?"}]})
    assert inside.wait(5) and "r-1" in rsvc._requests and rsvc.preparing == 1
    assert json.loads(post(rsrv, "/v1/x/cancel", {"id": "r-1"})[1]) == {"id": "r-1", "cancelled": True}
    go.set()
    t.join(5)
    assert out["r"][0] == 499 and "cancelled" in out["r"][1] and not calls
    assert rsvc.preparing == 0 and rsvc.waiting == 0 and "r-1" not in rsvc._requests


def test_the_queue_limit_holds_while_documents_are_searched(rsrv, rsvc, monkeypatch):  # noqa: F811
    monkeypatch.setattr(rag, "GATE_SCORE", -1.0)
    monkeypatch.setattr(server, "MAX_WAITING", 0)
    wait_ready(rsrv, json.loads(upload(rsrv, "pracka.txt", CS)[1])["id"])
    go, inside = blocked_search(rsvc, monkeypatch)
    body = {"model": DEFAULT, "x_rag": True, "messages": [{"role": "user", "content": "Kolik váží pračka?"}]}
    t, out = in_thread(post, rsrv, "/v1/chat/completions", body)
    assert inside.wait(5)
    status, text, _ = post(rsrv, "/v1/chat/completions", body)
    assert status == 503 and "too many" in text
    go.set()
    t.join(5)
    assert out["r"][0] == 200 and rsvc.preparing == 0
