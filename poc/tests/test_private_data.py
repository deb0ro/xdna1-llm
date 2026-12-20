"""The user's private data at rest: DPAPI
encryption (secure_store.py) of the RAG index, migration of a plain index of
an older version, an index another Windows user wrote, and PDF pages without
a text layer (scans) reported per document. Windows only (DPAPI)."""

import io
import json
import pathlib

import numpy as np
import pytest

import rag
import secure_store
from test_rag import FakeEmbedder

SECRET = "Heslo k trezoru je modrá-žirafa-42."


def test_round_trip_and_rejections(tmp_path):
    data = SECRET.encode()
    blob = secure_store.seal(data)
    assert data not in blob and secure_store.unseal(blob) == data
    p = tmp_path / "x.dpapi"
    secure_store.write_bytes(p, data)
    assert secure_store.read_bytes(p) == data and not (tmp_path / "x.dpapi.tmp").exists()
    bad = bytearray(blob)
    bad[-5] ^= 0xFF                                       # damaged
    with pytest.raises(secure_store.Unreadable):
        secure_store.unseal(bytes(bad))
    with pytest.raises(secure_store.Unreadable):
        secure_store.unseal(data)                         # a plain file is not ours


def all_bytes(root):
    return b"".join(p.read_bytes() for p in root.rglob("*") if p.is_file())


def test_index_files_hold_no_plain_text(tmp_path):
    store = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    store.add("trezor.md", f"Poznámky.\n\n{SECRET}".encode())
    raw = all_bytes(tmp_path)
    assert "modrá-žirafa".encode() not in raw and b"trezor.md" not in raw
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == [rag.DocStore.INDEX]
    again = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    assert again.load_error is None and again.search("trezor heslo", k=1)[0]["name"] == "trezor.md"


def test_plain_index_of_an_older_version_is_encrypted(tmp_path):
    emb = FakeEmbedder()
    text = f"Poznámky.\n\n{SECRET}"
    (tmp_path / "docs.json").write_text(json.dumps({"embedder": rag.EMBED_ID, "docs": [
        {"id": "d1", "name": "trezor.md", "sha256": "x", "bytes": len(text), "added": 0,
         "status": "ready", "chunks": 1, "done": 1, "error": None}]}), encoding="utf-8")
    (tmp_path / "chunks.jsonl").write_text(json.dumps(
        {"doc": "d1", "name": "trezor.md", "loc": "lines 1-3", "text": text}, ensure_ascii=False) + "\n",
        encoding="utf-8")
    np.save(tmp_path / "emb.npy", emb.embed([text]))
    store = rag.DocStore(tmp_path, embedder=emb)
    assert [d["name"] for d in store.list()] == ["trezor.md"]
    assert not any((tmp_path / n).exists() for n in rag.DocStore.PLAIN)
    assert "modrá-žirafa".encode() not in all_bytes(tmp_path)
    assert rag.DocStore(tmp_path, embedder=emb).search("heslo trezor", k=1)[0]["doc"] == "d1"


def test_three_file_index_of_an_older_version_becomes_one_file(tmp_path):
    store = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    store.add("a.md", b"Text A.")
    meta, chunks, emb = rag.unpack_index(secure_store.read_bytes(tmp_path / rag.DocStore.INDEX))
    (tmp_path / rag.DocStore.INDEX).unlink()
    f = {k: tmp_path / n for k, n in rag.DocStore.FILES.items()}
    secure_store.write_bytes(f["docs"], json.dumps(meta).encode())
    secure_store.write_bytes(f["chunks"], "".join(json.dumps(c) + "\n" for c in chunks).encode())
    buf = io.BytesIO()
    np.save(buf, emb)
    secure_store.write_bytes(f["emb"], buf.getvalue())
    again = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    assert again.load_error is None and [d["name"] for d in again.list()] == ["a.md"]
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == [rag.DocStore.INDEX]


def two_documents(tmp_path):
    store = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    a = store.add("a.md", "Pračka váží sto kilogramů.".encode())
    b = store.add("b.md", "Myčka má čtrnáct sad nádobí.".encode())
    return store, a, b


@pytest.mark.parametrize("fail", ["seal", "write", "replace"])
def test_an_interrupted_save_keeps_the_previous_index_whole(tmp_path, monkeypatch, fail):
    """ASTRA-018: a failure in any step of a save (here removing A) leaves
    the index before it, never texts of one version with vectors of another."""
    store, a, b = two_documents(tmp_path)
    before = rag.unpack_index(secure_store.read_bytes(tmp_path / rag.DocStore.INDEX))

    def boom(*args, **kw):
        raise OSError("disk gone")
    target = {"seal": (secure_store, "seal"), "write": (pathlib.Path, "write_bytes"),
              "replace": (secure_store.os, "replace")}[fail]
    with monkeypatch.context() as m:
        m.setattr(*target, boom)
        with pytest.raises(OSError):
            store.remove(a["id"])
    again = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    assert again.load_error is None and {d["name"] for d in again.list()} == {"a.md", "b.md"}
    assert again.chunks == before[1] and np.array_equal(again.emb, before[2])
    assert again.search("pračka kilogramy", k=1)[0]["name"] == "a.md"
    assert again.remove(a["id"]) and [d["name"] for d in rag.DocStore(tmp_path, embedder=FakeEmbedder()).list()] == ["b.md"]


@pytest.mark.parametrize("damage", ["row", "chunk", "count", "orphan"])
def test_an_index_whose_parts_disagree_is_set_aside(tmp_path, damage):
    store, a, b = two_documents(tmp_path)
    path = tmp_path / rag.DocStore.INDEX
    meta, chunks, emb = rag.unpack_index(secure_store.read_bytes(path))
    if damage == "row":                   # one vector too many (texts of one version, vectors of another)
        emb = np.concatenate([emb, emb[:1]])
    elif damage == "chunk":
        chunks = chunks[1:]
        emb = emb[1:]
    elif damage == "count":
        meta["docs"][0]["chunks"] += 1
    else:
        meta["docs"] = meta["docs"][1:]
    secure_store.write_bytes(path, rag.pack_index(meta, chunks, emb))
    again = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    assert again.list() == [] and again.search("pračka", k=1) == [] and "uploaded again" in again.load_error


def test_a_truncated_index_file_is_set_aside(tmp_path):
    two_documents(tmp_path)
    path = tmp_path / rag.DocStore.INDEX
    raw = secure_store.read_bytes(path)
    secure_store.write_bytes(path, raw[: len(raw) // 2])
    again = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    assert again.list() == [] and "uploaded again" in again.load_error


def test_empty_index_round_trip(tmp_path):
    store, a, b = two_documents(tmp_path)
    store.remove(a["id"]), store.remove(b["id"])
    again = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    assert again.load_error is None and again.list() == [] and again.emb.shape[0] == 0


def test_unreadable_index_is_set_aside_and_the_store_starts_empty(tmp_path):
    store = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    store.add("a.md", b"Text A.")
    # what another Windows user's index looks like to us: our header, foreign ciphertext
    (tmp_path / rag.DocStore.INDEX).write_bytes(secure_store.MAGIC + b"\x01\x00foreign")
    again = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    assert again.list() == [] and "uploaded again" in again.load_error
    aside = [p for p in tmp_path.iterdir() if p.name.startswith("unreadable-")]
    assert len(aside) == 1 and len(list(aside[0].iterdir())) == 1
    assert again.add("b.md", b"Text B.")["status"] == "ready"
    assert rag.DocStore(tmp_path, embedder=FakeEmbedder()).load_error is None


def test_pdf_pages_without_text_are_reported(tmp_path, monkeypatch):
    pages = [("Úvod. " * 20, "p. 1"), ("", "p. 2"), ("12", "p. 3"), ("Závěr. " * 20, "p. 4")]
    monkeypatch.setattr(rag, "read_document", lambda name, data: pages)
    store = rag.DocStore(tmp_path, embedder=FakeEmbedder())
    doc = store.add("sken.pdf", b"%PDF-")
    assert doc["status"] == "ready" and doc["blank_pages"] == [2, 3] and doc["pages"] == 4
    monkeypatch.undo()
    text = store.add("text.md", b"Jen text.")
    assert "blank_pages" not in text


def test_a_pdf_without_any_text_is_an_error():
    from pypdf import PdfWriter
    w = PdfWriter()
    w.add_blank_page(200, 200)
    buf = io.BytesIO()
    w.write(buf)
    with pytest.raises(rag.DocumentError, match="no text layer"):
        rag.read_document("scan.pdf", buf.getvalue())
