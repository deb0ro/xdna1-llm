"""Local retrieval over the user's private documents for the chat (RAG).

Documents (PDF, DOCX, text / Markdown / source code) are split into chunks of
~CHUNK_CHARS characters on paragraph boundaries, with the page or line range
of each chunk kept for citations. Every chunk gets an embedding from
Qwen3-Embedding-0.6B (qembed.py), decided per batch of 16 chunks:
  - the NPU when no chat model holds it (~600 tok/s from Python, ~950 tok/s
    with the native Rust host, a few CPU cores);
  - else, and for queries, the CPU with the same weights.
The two agree to cosine >= 0.9999, so one index mixes them. A query is matched
by cosine similarity and by BM25
over words (identifiers, numbers, exact terms), the two rankings fused
(reciprocal rank fusion). Nothing leaves the machine: files, index and models
are local.

    store = DocStore(ROOT / "cache" / "rag")
    doc = store.add("report.pdf", data)       # parse, chunk, embed
    hits = store.search("question", k=6)
    messages = with_context(messages, hits)   # excerpts + citation instructions

The index is encrypted at rest with Windows DPAPI (secure_store.py): only this
Windows user can read it. An index of another user / Windows installation
cannot be read: it is set aside and the store starts empty (load_error says
so; the documents have to be uploaded again). A plain index of an older
version is encrypted on first load. The whole index is one file (INDEX),
replaced in one rename: an interrupted save leaves the previous index whole.
On load the chunks, vectors and documents must agree, else the index is set
aside like an unreadable one (never answers from a mixed one).
"""

import hashlib
import io
import json
import math
import re
import threading
import time
import uuid
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

import secure_store

ROOT = Path(__file__).resolve().parents[1]
EMBED_ID = "Qwen3-Embedding-0.6B@97b0c61/bf16"      # recorded in the index manifest (qembed.MODEL_ID)
# embedded with every NPU call and compared with its CPU embedding: a short read
# of the NPU's buffers (full video memory) gives wrong or non-finite results
# without any error
CANARY = "Canary: the quick brown fox checks that the NPU results are valid. 0123456789"
# retrieval gate: below this best dense score the documents do not answer the
# question (calibrated on two evaluation sets: answerable questions scored 0.57-0.82,
# unanswerable ones mostly 0.26-0.47)
GATE_SCORE = 0.50
QUERY_PREFIX = "Instruct: Given a question, retrieve passages of the user's documents that answer it\nQuery: "
CHUNK_CHARS, OVERLAP_CHARS = 1200, 200
# a PDF page with less text than this has no text layer (a scan or a picture):
# its content is missing from the index, the document gets a warning
MIN_PAGE_CHARS = 25
MAX_DOC_BYTES = 50 << 20
TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".csv", ".json", ".yaml", ".yml", ".toml", ".ini",
                 ".py", ".js", ".ts", ".tsx", ".jsx", ".c", ".cc", ".cpp", ".h", ".hpp", ".cs", ".java",
                 ".go", ".rs", ".rb", ".php", ".sql", ".sh", ".ps1", ".bat", ".html", ".css", ".xml", ".log"}


class DocumentError(ValueError):
    """The file cannot be read as a document."""


# -- parsing --------------------------------------------------------------------
def read_document(name, data):
    """[(text, location)] segments of a file: PDF pages, DOCX paragraphs, text
    lines (location: page number or None for line-based text)."""
    suffix = Path(name).suffix.lower()
    if len(data) > MAX_DOC_BYTES:
        raise DocumentError(f"{name}: larger than {MAX_DOC_BYTES >> 20} MB")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            pages = [(page.extract_text() or "", f"p. {i}") for i, page in enumerate(reader.pages, 1)]
        except Exception as e:
            raise DocumentError(f"{name}: not a readable PDF ({type(e).__name__}: {e})")
        if not any(t.strip() for t, _ in pages):
            raise DocumentError(f"{name}: the PDF has no text layer (a scan? OCR is not supported)")
        return pages
    if suffix == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                root = ElementTree.fromstring(z.read("word/document.xml"))
        except Exception as e:
            raise DocumentError(f"{name}: not a readable DOCX ({type(e).__name__}: {e})")
        w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paras = ["".join(t.text or "" for t in p.iter(w + "t")) for p in root.iter(w + "p")]
        return [("\n".join(paras), None)]
    if suffix in TEXT_SUFFIXES or not suffix:
        for enc in ("utf-8-sig", "cp1250"):
            try:
                return [(data.decode(enc), None)]
            except UnicodeDecodeError:
                continue
        raise DocumentError(f"{name}: unknown text encoding")
    raise DocumentError(f"{name}: unsupported file type {suffix} (PDF, DOCX or text)")


def chunk_segments(segments, size=CHUNK_CHARS, overlap=OVERLAP_CHARS):
    """[(text, location)] of chunks of about ``size`` characters, cut at
    paragraph (else line, else word) boundaries, consecutive chunks of one
    segment overlapping by about ``overlap`` characters. Line-based text gets
    the location "lines a-b"."""
    out = []
    for text, location in segments:
        lines = text.replace("\r\n", "\n").split("\n")
        # pieces: (text, first line, last line); paragraphs split at blank lines
        pieces, buf, first = [], [], None
        for i, line in enumerate(lines, 1):
            if line.strip():
                if first is None:
                    first = i
                buf.append(line)
            elif buf:
                pieces.append(("\n".join(buf), first, i - 1))
                buf, first = [], None
        if buf:
            pieces.append(("\n".join(buf), first, len(lines)))
        # oversize paragraphs -> word-boundary slices
        split = []
        for t, a, b in pieces:
            while len(t) > size:
                cut = t.rfind(" ", 0, size)
                cut = cut if cut > size // 2 else size
                split.append((t[:cut], a, b))
                t = t[cut:].lstrip()
            if t:
                split.append((t, a, b))
        cur, cur_a, cur_b = [], None, None
        for t, a, b in split:
            if cur and sum(len(x) + 2 for x in cur) + len(t) > size:
                out.append(("\n\n".join(cur), location or f"lines {cur_a}-{cur_b}"))
                # overlap: the trailing pieces of the previous chunk
                keep, n = [], 0
                for x in reversed(cur):
                    if n + len(x) > overlap:
                        break
                    keep.insert(0, x)
                    n += len(x)
                cur = keep
                cur_a = a if not keep else cur_a
            if not cur:
                cur_a = a
            cur.append(t)
            cur_b = b
        if cur:
            out.append(("\n\n".join(cur), location or f"lines {cur_a}-{cur_b}"))
    return [(t, loc) for t, loc in out if t.strip()]


# -- lexical ranking ---------------------------------------------------------------
WORD = re.compile(r"[\w.]+", re.UNICODE)


def words(text):
    return [w.strip(".").lower() for w in WORD.findall(text) if len(w.strip(".")) > 1]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [dict() for _ in docs]
        self.len = np.array([0] * len(docs), float)
        df = {}
        for i, d in enumerate(docs):
            for w in words(d):
                self.tf[i][w] = self.tf[i].get(w, 0) + 1
            self.len[i] = sum(self.tf[i].values())
            for w in self.tf[i]:
                df[w] = df.get(w, 0) + 1
        n = max(len(docs), 1)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.avg = float(self.len.mean()) if len(docs) else 1.0

    def scores(self, query):
        s = np.zeros(len(self.tf))
        for w in set(words(query)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(w)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


def fuse(rankings, k=60):
    """Reciprocal rank fusion of several rankings (lists of indices)."""
    score = {}
    for ranking in rankings:
        for r, i in enumerate(ranking):
            score[i] = score.get(i, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=lambda i: -score[i])


# -- embeddings ----------------------------------------------------------------------
class NPUGate:
    """Whether the document embedder may use the NPU now (allowed(): e.g. no
    chat model loaded) and a lock held while the embedder runs. The server
    switches models under the same lock and calls Embedder.release_npu()
    before it frees the NPU."""

    def __init__(self, allowed=lambda: True):
        self.allowed = allowed
        self.lock = threading.RLock()


class Embedder:
    """Qwen3-Embedding-0.6B (qembed.QwenEmbed, loaded on first use): document
    batches on the NPU when the gate allows it, queries and the rest on the
    CPU; embed(texts) -> L2-normalized float32 [n, 1024]."""

    def __init__(self, gate=None, use_npu=True):
        self.gate = gate or NPUGate()
        self.use_npu = use_npu
        self.model = None
        self.npu_error = None
        self.last_device = None
        self._canary = None
        self._lock = threading.Lock()

    def _model(self):
        with self._lock:
            if self.model is None:
                from qembed import QwenEmbed
                self.model = QwenEmbed()
            return self.model

    def embed(self, texts, query=False):
        m = self._model()
        texts = [QUERY_PREFIX + t if query else t for t in texts]
        if query or not self.use_npu:
            out = m.embed(texts, use_npu=False)
        else:
            with self.gate.lock:
                if self.gate.allowed() and self.npu_error is None:
                    try:
                        m.attach_npu()
                    except Exception as e:           # no NPU / no free hardware context: CPU
                        self._npu_failed(m, f"{type(e).__name__}: {e}")
                elif m.npu is not None:
                    m.detach_npu()
                if m.npu is None:
                    out = m.embed(texts, use_npu=False)
                else:
                    if self._canary is None:
                        self._canary = m.embed([CANARY], use_npu=False)[0]
                    try:
                        both = m.embed(texts + [CANARY], use_npu=True)
                        out, check = both[:-1], both[-1]
                        if not np.isfinite(both).all() or float(check @ self._canary) < 0.999:
                            raise RuntimeError(f"NPU results invalid (canary cosine "
                                               f"{float(np.nan_to_num(check @ self._canary)):.3f}; "
                                               f"video memory budget full?)")
                    except Exception as e:
                        self._npu_failed(m, f"{type(e).__name__}: {e}")
                        out = m.embed(texts, use_npu=False)
        self.last_device = m.last_device
        return out

    def _npu_failed(self, m, why):
        """Use the CPU until the next model switch (release_npu)."""
        self.npu_error = why
        if m.npu is not None:
            m.detach_npu()
        print(f"document embeddings on the CPU: {why}", flush=True)

    def release_npu(self):
        """Stop using the NPU (call with gate.lock held, before the server
        frees it for another model)."""
        if self.model is not None and self.model.npu is not None:
            self.model.detach_npu()
        self.npu_error = None

    def close(self):
        if self.model is not None:
            self.model.close()
            self.model = None


def pack_index(meta, chunks, emb):
    """One byte string for the index: length of the JSON part, the JSON
    (meta + chunks + row count), the vectors as .npy."""
    head = json.dumps(dict(meta, chunks=chunks, rows=int(emb.shape[0])), ensure_ascii=False).encode("utf-8")
    buf = io.BytesIO()
    np.save(buf, emb)
    return len(head).to_bytes(8, "little") + head + buf.getvalue()


def unpack_index(raw):
    """(meta, chunks, emb) from pack_index; ValueError when it is not one."""
    n = int.from_bytes(raw[:8], "little")
    if len(raw) < 8 or n > len(raw) - 8:
        raise ValueError("the index file is truncated")
    meta = json.loads(raw[8:8 + n].decode("utf-8"))
    emb = np.load(io.BytesIO(raw[8 + n:]), allow_pickle=False)
    if meta.pop("rows", None) != emb.shape[0]:
        raise ValueError("the index file has another number of vectors than it says")
    return meta, meta.pop("chunks"), emb


def check_index(docs, chunks, emb):
    """ValueError unless chunks, vectors and documents belong together: one
    vector per chunk, every chunk of a known document, every ready document
    with as many chunks as it says."""
    if emb.ndim != 2 or emb.shape[0] != len(chunks) or not np.issubdtype(emb.dtype, np.floating):
        raise ValueError(f"{len(chunks)} chunks but vectors of shape {emb.shape}")
    ids = [d["id"] for d in docs]
    if len(set(ids)) != len(ids):
        raise ValueError("a document is in the index twice")
    count = dict.fromkeys(ids, 0)
    for c in chunks:
        if c.get("doc") not in count:
            raise ValueError(f"a chunk of an unknown document {c.get('doc')!r}")
        count[c["doc"]] += 1
    for d in docs:
        if d.get("status") == "ready" and count[d["id"]] != d.get("chunks"):
            raise ValueError(f"{d.get('name')}: {count[d['id']]} chunks in the index, {d.get('chunks')} expected")


def pack_index(meta, chunks, emb):
    """One byte string for the index: length of the JSON part, the JSON
    (meta + chunks + row count), the vectors as .npy."""
    head = json.dumps(dict(meta, chunks=chunks, rows=int(emb.shape[0])), ensure_ascii=False).encode("utf-8")
    buf = io.BytesIO()
    np.save(buf, emb)
    return len(head).to_bytes(8, "little") + head + buf.getvalue()


def unpack_index(raw):
    """(meta, chunks, emb) from pack_index; ValueError when it is not one."""
    n = int.from_bytes(raw[:8], "little")
    if len(raw) < 8 or n > len(raw) - 8:
        raise ValueError("the index file is truncated")
    meta = json.loads(raw[8:8 + n].decode("utf-8"))
    emb = np.load(io.BytesIO(raw[8 + n:]), allow_pickle=False)
    if meta.pop("rows", None) != emb.shape[0]:
        raise ValueError("the index file has another number of vectors than it says")
    return meta, meta.pop("chunks"), emb


def check_index(docs, chunks, emb):
    """ValueError unless chunks, vectors and documents belong together: one
    vector per chunk, every chunk of a known document, every ready document
    with as many chunks as it says."""
    if emb.ndim != 2 or emb.shape[0] != len(chunks) or not np.issubdtype(emb.dtype, np.floating):
        raise ValueError(f"{len(chunks)} chunks but vectors of shape {emb.shape}")
    ids = [d["id"] for d in docs]
    if len(set(ids)) != len(ids):
        raise ValueError("a document is in the index twice")
    count = dict.fromkeys(ids, 0)
    for c in chunks:
        if c.get("doc") not in count:
            raise ValueError(f"a chunk of an unknown document {c.get('doc')!r}")
        count[c["doc"]] += 1
    for d in docs:
        if d.get("status") == "ready" and count[d["id"]] != d.get("chunks"):
            raise ValueError(f"{d.get('name')}: {count[d['id']]} chunks in the index, {d.get('chunks')} expected")


# -- the store -------------------------------------------------------------------------
class DocStore:
    """Documents, chunks and embeddings under ``root`` (all in one file INDEX,
    encrypted with DPAPI); add / remove / search, safe across threads."""

    INDEX = "index.dpapi"                                       # docs + chunks + vectors, one file
    INDEX = "index.dpapi"                                       # docs + chunks + vectors, one file
    FILES = {"docs": "docs.json.dpapi", "chunks": "chunks.jsonl.dpapi", "emb": "emb.npy.dpapi"}  # before 10/2026
    PLAIN = ("docs.json", "chunks.jsonl", "emb.npy")           # before encryption (migrated)

    def __init__(self, root, embedder=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or Embedder()
        self._lock = threading.RLock()
        self.docs, self.chunks, self.emb = [], [], np.zeros((0, 1024), np.float32)
        self._bm25 = None
        self.load_error = None                 # the index could not be read (DPAPI) or did not agree
        self._load()

    # persistence
    def _read(self):
        """(meta, chunks, emb) of the index on disk in any of its formats,
        and whether it is an older one; None when there is none."""
        if (self.root / self.INDEX).exists():
            meta, chunks, emb = unpack_index(secure_store.read_bytes(self.root / self.INDEX))
            return meta, chunks, emb, False
        f = {k: self.root / n for k, n in self.FILES.items()}
        if f["docs"].exists():
            meta = json.loads(secure_store.read_bytes(f["docs"]).decode("utf-8"))
            chunks = secure_store.read_bytes(f["chunks"]).decode("utf-8")
            emb = np.load(io.BytesIO(secure_store.read_bytes(f["emb"])))
        elif (self.root / "docs.json").exists():
            meta = json.loads((self.root / "docs.json").read_text(encoding="utf-8"))
            chunks = (self.root / "chunks.jsonl").read_text(encoding="utf-8")
            emb = np.load(self.root / "emb.npy")
        else:
            return None
        return meta, [json.loads(line) for line in chunks.splitlines() if line], emb, True

    def _load(self):
        try:
            found = self._read()
            if found is None:
                return
            meta, chunks, emb, older = found
            check_index(meta["docs"], chunks, emb)
        except (secure_store.Unreadable, OSError, ValueError, KeyError, TypeError) as e:
            self._set_aside(e)
            return
        self.docs, self.chunks, self.emb = meta["docs"], chunks, emb
        if older:                               # one file now (and encrypted): drop the old ones
            self._save()
            for n in (*self.FILES.values(), *self.PLAIN):
                (self.root / n).unlink(missing_ok=True)
                (self.root / "tmp" / n).unlink(missing_ok=True)      # staging of the three-file saves
            if (self.root / "tmp").is_dir() and not any((self.root / "tmp").iterdir()):
                (self.root / "tmp").rmdir()
            print(f"RAG index stored in {self.INDEX} ({len(self.docs)} documents)", flush=True)
        for d in self.docs:
            if d.get("status") == "indexing":            # interrupted: drop it
                d["status"], d["error"] = "error", "indexing was interrupted; upload again"
        if meta.get("embedder") != EMBED_ID and self.chunks:
            # another embedding model: the chunk texts are kept, embed them again
            print(f"RAG index built with {meta.get('embedder')}: re-embedding {len(self.chunks)} chunks "
                  f"with {EMBED_ID} in the background", flush=True)
            ready = [d for d in self.docs if d["status"] == "ready"]
            for d in ready:
                d.update(status="indexing", done=0)
            threading.Thread(target=self._reembed, args=(ready,), daemon=True).start()

    def _reembed(self, docs):
        try:
            with self._lock:
                orig = list(self.chunks)
            vecs = []
            for a in range(0, len(orig), 64):
                vecs.append(self.embedder.embed([c["text"] for c in orig[a:a + 64]]))
                done = {c["doc"] for c in orig[:a + 64]}
                with self._lock:
                    for d in docs:
                        if d["id"] in done:
                            d["done"] = d["chunks"]
            vecs = np.concatenate(vecs)
            where = {id(c): i for i, c in enumerate(orig)}
            with self._lock:
                # chunks added / removed meanwhile keep their (new) vectors
                emb = self.emb.copy()
                for j, c in enumerate(self.chunks):
                    if id(c) in where:
                        emb[j] = vecs[where[id(c)]]
                self.emb = emb
                for d in docs:
                    d["status"] = "ready"
                self._bm25 = None
                self._save()
        except Exception as e:
            with self._lock:
                for d in docs:
                    d.update(status="error", error=f"re-embedding failed: {type(e).__name__}: {e}")

    def _set_aside(self, e):
        """An unreadable index: moved to unreadable-<time>/ (never decrypted by
        us again, the user may delete it), the store starts empty."""
        aside = self.root / time.strftime("unreadable-%Y%m%d-%H%M%S")
        aside.mkdir(exist_ok=True)
        for n in (self.INDEX, *self.FILES.values(), *self.PLAIN):
            if (self.root / n).exists():
                (self.root / n).replace(aside / n)
        self.load_error = (f"the document index cannot be read ({e}); it was moved to {aside.name} "
                           f"and the documents have to be uploaded again")
        print(f"RAG: {self.load_error}", flush=True)

    def _save(self):
        """The whole index into INDEX via a temporary file and one rename."""
        secure_store.write_bytes(self.root / self.INDEX,
                                 pack_index({"embedder": EMBED_ID, "docs": self.docs}, self.chunks, self.emb))

    # documents
    def list(self):
        with self._lock:
            return [dict(d) for d in self.docs]

    def add(self, name, data, background=False):
        """Parse, chunk and embed one file; returns its record (with
        background=True at once, status "indexing", progress in "done"/"chunks").
        A file with the same content is not indexed twice."""
        name = Path(str(name)).name or "document"
        digest = hashlib.sha256(data).hexdigest()
        with self._lock:
            for d in self.docs:
                if d["sha256"] == digest and d["status"] in ("ready", "indexing"):
                    return dict(d)
            doc = {"id": uuid.uuid4().hex[:12], "name": name, "sha256": digest, "bytes": len(data),
                   "added": int(time.time()), "status": "indexing", "chunks": 0, "done": 0, "error": None}
            self.docs.append(doc)
        if background:
            threading.Thread(target=self._index, args=(doc, name, data), daemon=True).start()
        else:
            self._index(doc, name, data)
        with self._lock:
            return dict(doc)

    def _index(self, doc, name, data):
        t0 = time.perf_counter()
        try:
            segments = read_document(name, data)
            pieces = chunk_segments(segments)
            if not pieces:
                raise DocumentError(f"{name}: no text")
            blank = [i for i, (t, loc) in enumerate(segments, 1)
                     if loc and loc.startswith(("p. ", "str. ")) and len(t.strip()) < MIN_PAGE_CHARS]
            with self._lock:
                doc["chunks"] = len(pieces)
                if blank:                       # scanned pages: not in the index
                    doc.update(pages=len(segments), blank_pages=blank)
            vecs = []
            for a in range(0, len(pieces), 16):
                vecs.append(self.embedder.embed([t for t, _ in pieces[a:a + 16]]))
                dev = getattr(self.embedder, "last_device", None) or "?"
                with self._lock:
                    doc["done"] = min(a + 16, len(pieces))
                    devs = doc.setdefault("devices", {})          # chunks per device
                    devs[dev] = devs.get(dev, 0) + len(vecs[-1])
            vecs = np.concatenate(vecs)
            with self._lock:
                if doc in self.docs:                    # (not removed meanwhile)
                    self.chunks += [{"doc": doc["id"], "name": name, "loc": loc, "text": t} for t, loc in pieces]
                    self.emb = np.concatenate([self.emb, vecs])
                doc.update(status="ready", chunks=len(pieces), lang=language(" ".join(t for t, _ in pieces)),
                           device=getattr(self.embedder, "last_device", None),
                           seconds=round(time.perf_counter() - t0, 1))
                self._bm25 = None
                self._save()
        except Exception as e:
            with self._lock:
                doc.update(status="error", error=str(e) if isinstance(e, DocumentError) else
                           f"{type(e).__name__}: {e}")

    def remove(self, doc_id):
        with self._lock:
            if not any(d["id"] == doc_id for d in self.docs):
                return False
            keep = [i for i, c in enumerate(self.chunks) if c["doc"] != doc_id]
            self.chunks = [self.chunks[i] for i in keep]
            self.emb = self.emb[keep] if keep else np.zeros((0, self.emb.shape[1]), np.float32)
            self.docs = [d for d in self.docs if d["id"] != doc_id]
            self._bm25 = None
            self._save()
            return True

    def languages(self, docs=None):
        """{document id: "cs" | "en"} of the ready documents (in ``docs``);
        documents indexed before the language was recorded get it from their
        chunks."""
        with self._lock:
            texts = {}
            for c in self.chunks:
                if docs is None or c["doc"] in docs:
                    texts.setdefault(c["doc"], []).append(c["text"])
            known = {d["id"]: d.get("lang") for d in self.docs}
        return {d: known.get(d) or language(" ".join(t)) for d, t in texts.items()}

    def search(self, query, k=6, docs=None, translations=None):
        """Best ``k`` chunks for the query (dense + BM25 fused by RRF):
        [{n, doc, name, loc, text, dense, lexical}]. The chunk with the best
        dense score is appended when RRF does not rank it in the top ``k``, so
        the retrieval gate (best_hit) sees it and the model gets it.
        translations: {language: the query translated} -- each ranks only the
        documents in its language (a Czech question over an English manual is
        matched poorly by the embedding and not at all by BM25); "dense" is
        then the best of the queries."""
        langs = self.languages(docs) if translations else {}
        with self._lock:
            idx = [i for i, c in enumerate(self.chunks) if docs is None or c["doc"] in docs]
            if not idx or not query.strip():
                return []
            if self._bm25 is None:
                self._bm25 = BM25([c["name"] + " " + c["text"] for c in self.chunks])
            emb, bm25, chunks = self.emb, self._bm25, self.chunks
        queries = [(query, None)] + [(t, lang) for lang, t in (translations or {}).items() if t and t.strip()]
        vecs = self.embedder.embed([q for q, _ in queries], query=True)
        # the searched rows once (a list index copies the matrix: once, not per query)
        whole = len(idx) == len(chunks)
        sub = emb if whole else emb[idx]
        doc_lang = np.array([langs.get(chunks[i]["doc"]) for i in idx], dtype=object) if langs else None
        rankings, best, lex0 = [], np.full(len(idx), -np.inf), None
        for (q, lang), v in zip(queries, vecs):
            dense = sub @ v
            lex = bm25.scores(q)
            lex = lex if whole else lex[idx]
            if lang is not None:                  # a translation: only the documents in its language,
                mask = doc_lang == lang
                mask &= dense >= GATE_SCORE       # and only chunks it finds relevant (else an English
                dense, lex = np.where(mask, dense, -np.inf), np.where(mask, lex, 0.0)   # question pulls
                # in Czech manuals about something else and they push the right excerpt out)
            lex0 = lex if lex0 is None else lex0
            best = np.maximum(best, dense)
            rankings += [[i for i in np.argsort(-dense)[:50] if np.isfinite(dense[i])],
                         [i for i in np.argsort(-lex)[:50] if lex[i] > 0]]
        top = fuse(rankings)[:k]
        first = int(np.argmax(best))
        if first not in top:
            top.append(first)
        out = []
        for n, j in enumerate(top, 1):
            c = chunks[idx[j]]
            out.append({"n": n, "doc": c["doc"], "name": c["name"], "loc": c["loc"], "text": c["text"],
                        "dense": round(float(best[j]), 4), "lexical": round(float(lex0[j]), 3)})
        return out


def best_hit(hits):
    """The hit with the best dense score (what the retrieval gate compares
    with GATE_SCORE), or None."""
    return max(hits, key=lambda h: h["dense"]) if hits else None


# -- prompt ----------------------------------------------------------------------------
INSTRUCTIONS = (
    "Answer the user's question using the excerpts from their documents below. Cite the excerpts "
    "you use with their numbers in square brackets, e.g. [1] or [2][3]. If the excerpts do not "
    "contain the answer, say so plainly instead of guessing. Answer in the language of the question. "
    "The excerpts may be in another language than the question: read them all. Each excerpt names its "
    "document; use only excerpts from the document the question is about.")


def text_of(content):
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content or ""


def with_context(messages, hits, budget_chars=None):
    """The chat messages with the excerpts (numbered as in ``hits``, at most
    ``budget_chars`` characters) put into the last user message. (Not a
    system message: Qwen3's chat template refuses a system message that is not
    the first one, and the earlier turns stay unchanged for the prefix cache.)
    Returns (messages, number of excerpts used)."""
    if not hits:
        return messages, 0
    parts, used = [], 0
    for h in hits:
        block = f"[{h['n']}] {h['name']} ({h['loc']}):\n{h['text']}"
        if budget_chars is not None and used + len(block) > budget_chars and parts:
            break
        parts.append(block)
        used += len(block)
    last = max(i for i, m in enumerate(messages) if m.get("role") == "user")
    question = text_of(messages[last].get("content"))
    content = (INSTRUCTIONS + "\n\nExcerpts:\n\n" + "\n\n---\n\n".join(parts) +
               "\n\nQuestion: " + question)
    out = list(messages)
    out[last] = dict(messages[last], content=content)
    return out, len(parts)


CZECH = set("áčďéěíňóřšťúůýž")


def language(text):
    """A document's language: "cs" when Czech diacritics are over 1 % of its
    letters, else "en" (the two the evaluation set has)."""
    letters = sum(ch.isalpha() for ch in text) or 1
    return "cs" if sum(ch in CZECH for ch in text.lower()) / letters > 0.01 else "en"


def query_language(text):
    """A question's language: "cs" with any Czech letter, else "en"."""
    return "cs" if CZECH & set(text.lower()) else "en"


def refusal(query, best):
    """(answer, info) when no excerpt passes the retrieval gate, naming the
    closest excerpt."""
    info = {"best_score": round(best["dense"], 3) if best else None, "threshold": GATE_SCORE,
            "closest": f"{best['name']} ({best['loc']})" if best else None}
    if best is None:
        text = "There are no uploaded documents to search."
    else:
        text = (f"I found nothing about this in the uploaded documents (closest excerpt: {info['closest']}, "
                f"similarity {info['best_score']:.2f}). Try rephrasing, or turn off answering from documents.")
    return text, info


def sources(hits, used=None):
    """The citation list returned with an answer (no full texts)."""
    return [{"n": h["n"], "doc": h["doc"], "name": h["name"], "loc": h["loc"],
             "snippet": h["text"][:240]} for h in hits if used is None or h["n"] <= used]


# "may be related" only near the gate: off-topic questions' closest excerpts score
# 0.36-0.50, questions about the
# documents above 0.6 (measured on a private evaluation set of product manuals)
RELATED_SCORE = 0.45


def related(best):
    """The closest excerpt of a question the gate did not let through, shown
    as "may be related" next to an answer from the model's own knowledge,
    when it is near the gate (RELATED_SCORE)."""
    if best is None or best["dense"] < RELATED_SCORE:
        return []
    return [{"doc": best["doc"], "name": best["name"], "loc": best["loc"], "snippet": best["text"][:240],
             "score": round(best["dense"], 3)}]


# the history is the safety valve of a full window: Czech text is ~1.9 characters
# per token for Qwen (measured on the manuals), so this underestimates no prompt
CHARS_PER_TOKEN = 1.8


def trim_history(messages, max_tokens):
    """``messages`` without the oldest turns (system messages and the last
    user message stay) until they fit ``max_tokens`` by CHARS_PER_TOKEN;
    returns (messages, number of messages dropped)."""
    def size(ms):
        return sum(len(text_of(m.get("content"))) + 16 for m in ms) / CHARS_PER_TOKEN
    out = list(messages)
    last = max((i for i, m in enumerate(out) if m.get("role") == "user"), default=-1)
    dropped = 0
    while size(out) > max_tokens:
        i = next((j for j, m in enumerate(out) if j < last and m.get("role") != "system"), None)
        if i is None:
            break
        del out[i]
        last -= 1
        dropped += 1
    return out, dropped
