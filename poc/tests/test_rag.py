"""rag.py without models: parsing (text, DOCX, PDF errors), chunking with
locations and overlap, BM25 + fusion, the store (add / dedupe / remove /
persistence / search) with a fake embedder, and the prompt."""

import io
import zipfile

import numpy as np
import pytest

import rag


class FakeEmbedder:
    """Bag-of-words hashing into 1024 dims: similar texts -> similar vectors."""

    def __init__(self):
        self.calls = 0

    def embed(self, texts, query=False):
        self.calls += 1
        v = np.zeros((len(texts), 1024), np.float32)
        for i, t in enumerate(texts):
            for w in rag.words(t):
                v[i, hash(w) % 1024] += 1
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def docx_bytes(paragraphs):
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="{w}"><w:body>{body}</w:body></w:document>')
    return buf.getvalue()


def test_read_text_docx_and_errors():
    assert rag.read_document("a.md", "Ahoj světe".encode()) == [("Ahoj světe", None)]
    assert rag.read_document("a.txt", "Žluťoučký".encode("cp1250"))[0][0] == "Žluťoučký"
    assert rag.read_document("a.docx", docx_bytes(["První", "Druhý"])) == [("První\nDruhý", None)]
    with pytest.raises(rag.DocumentError, match="unsupported"):
        rag.read_document("a.exe", b"MZ")
    with pytest.raises(rag.DocumentError, match="PDF"):
        rag.read_document("a.pdf", b"not a pdf")


def test_chunks_keep_locations_and_overlap():
    paras = [f"Odstavec {i} " + "slovo " * 40 for i in range(12)]
    text = "\n\n".join(paras)
    chunks = rag.chunk_segments([(text, None)], size=600, overlap=300)
    assert len(chunks) > 3 and all(len(t) <= 600 + 300 for t, _ in chunks)
    assert all(loc.startswith("lines ") for _, loc in chunks)
    # consecutive chunks share a paragraph (overlap) and every paragraph is covered
    assert any(p.split()[1] in chunks[1][0] for p in paras if p.split()[1] in chunks[0][0][-400:])
    assert all(any(p.strip() in t for t, _ in chunks) for p in paras)
    pages = rag.chunk_segments([("strana jedna", "p. 1"), ("strana dvě", "p. 2")])
    assert pages == [("strana jedna", "p. 1"), ("strana dvě", "p. 2")]
    long = rag.chunk_segments([("x" * 2500, None)], size=1000, overlap=0)
    assert [len(t) for t, _ in long] == [1000, 1000, 500]


def test_bm25_and_fusion():
    bm = rag.BM25(["NPU běží na 16 TOPS", "GPU prefill ROCm", "kočka a pes"])
    s = bm.scores("kolik TOPS má NPU")
    assert np.argmax(s) == 0 and s[2] == 0
    assert rag.fuse([[0, 1, 2], [2, 0]])[0] == 0


def test_store_add_search_remove_persist(tmp_path):
    emb = FakeEmbedder()
    store = rag.DocStore(tmp_path, embedder=emb)
    a = store.add("npu.md", ("Neural processing unit XDNA1 má výkon 16 TOPS.\n\n" * 3 +
                             "Shim DMA přenáší 7 GB/s na stream.").encode())
    b = store.add("zahrada.txt", "Rajčata se sázejí v květnu po zmrzlých.".encode())
    assert a["status"] == "ready" and b["status"] == "ready" and a["chunks"] >= 1
    assert store.add("copy.md", ("Neural processing unit XDNA1 má výkon 16 TOPS.\n\n" * 3 +
                                 "Shim DMA přenáší 7 GB/s na stream.").encode())["id"] == a["id"]   # dedupe
    hits = store.search("kolik TOPS má XDNA1", k=2)
    assert hits[0]["name"] == "npu.md" and hits[0]["n"] == 1
    assert store.search("rajčata květen", k=1)[0]["name"] == "zahrada.txt"
    bad = store.add("x.exe", b"MZ")
    assert bad["status"] == "error" and "unsupported" in bad["error"]
    again = rag.DocStore(tmp_path, embedder=emb)           # reloaded from disk
    assert {d["name"] for d in again.list() if d["status"] == "ready"} == {"npu.md", "zahrada.txt"}
    assert again.remove(a["id"]) and not again.remove("nope")
    assert all(h["name"] == "zahrada.txt" for h in again.search("TOPS", k=3))
    assert again.emb.shape[0] == len(again.chunks)


def test_prompt_puts_excerpts_into_the_last_user_message():
    hits = [{"n": 1, "doc": "d", "name": "a.pdf", "loc": "p. 2", "text": "Text A"},
            {"n": 2, "doc": "d", "name": "b.md", "loc": "lines 1-3", "text": "Text B " * 50}]
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"}, {"role": "user", "content": "Kolik?"}]
    out, used = rag.with_context(msgs, hits)
    assert used == 2 and out[:3] == msgs[:3] and out[0]["role"] == "system"
    assert "[1] a.pdf (p. 2):\nText A" in out[3]["content"] and out[3]["content"].endswith("Question: Kolik?")
    out, used = rag.with_context(msgs, hits, budget_chars=60)
    assert used == 1
    assert rag.with_context(msgs, []) == (msgs, 0)
    assert rag.sources(hits, used=1) == [{"n": 1, "doc": "d", "name": "a.pdf", "loc": "p. 2",
                                         "snippet": "Text A"}]



class VecEmbedder:
    """Fixed vectors: the relevant chunk ("šestnáct") dense 0.80 with no word in
    common with the query, the other one ("zahrada") dense 0.49 with all of them."""

    def embed(self, texts, query=False):
        v = np.zeros((len(texts), 1024), np.float32)
        for i, t in enumerate(texts):
            if "šestnáct" in t:
                v[i, 0], v[i, 1] = 0.8, 0.6
            elif "zahrada" in t:
                v[i, 0], v[i, 2] = 0.49, float(np.sqrt(1 - 0.49 ** 2))
            else:
                v[i, 0] = 1.0                                     # the query
        return v


QUERY = "kolik TOPS má NPU"


def ranked_store(tmp_path):
    store = rag.DocStore(tmp_path, embedder=VecEmbedder())
    store.add("vykon.md", "Akcelerátor zvládne šestnáct bilionů operací za sekundu.".encode())
    store.add("zahrada.md", f"zahrada: {QUERY}? To tady nikdo neví.".encode())
    return store


def test_best_dense_chunk_is_never_lost_by_rrf(tmp_path):
    store = ranked_store(tmp_path)
    for k in (1, 2):
        hits = store.search(QUERY, k=k)
        assert hits[0]["name"] == "zahrada.md"                   # RRF ranks the lexical match first
        best = rag.best_hit(hits)
        assert best["name"] == "vykon.md" and best["dense"] == pytest.approx(0.8, abs=1e-3)
        assert len(hits) == 2 and [h["n"] for h in hits] == [1, 2]
    assert rag.best_hit([]) is None
