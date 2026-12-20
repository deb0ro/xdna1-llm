"""OpenAI-compatible HTTP server for the XDNA1 NPU models.

    python server.py                              # http://127.0.0.1:8910/v1
    python server.py --model qwen2.5-3b-w4        # model loaded at start-up

Endpoints: GET /v1/models, GET /v1/models/{id}, POST /v1/chat/completions,
POST /v1/completions (both with "stream": true as server-sent events),
GET /health, GET /v1/x/system?since=<seq> (CPU/GPU/NPU/RAM load samples for
the chat's live charts, see sysmon.py), POST /v1/x/load {"model": id} (switch
models now, in the background; the chat page calls it when a model is
picked), and the chat page (ui/index.html) at GET /. Standard library only.
The HTTP server answers immediately; the start-up model loads in the
background and /health reports the state (loading / switching / generating /
ready / error).

Every model in smol.MODELS is offered (id "<model>-xdna1"). The NPU can hold
only one of them (and only one process can use it), so the server keeps one
model loaded and switches on demand: a request for the other model waits
while the current one is released (NPU hardware contexts, XRT buffers, GPU
sessions) and the requested one is loaded -- a few seconds once its NPU
designs are in the compile cache. Requests are served one at a time (at most
MAX_WAITING more wait, further ones get 503); /health and /v1/models answer
while a generation or a switch runs.

The models do not implement tool calling or structured output: requests
asking for it get 400 instead of a plain-text answer.

Documents (RAG, rag.py): GET /v1/x/docs lists the user's documents, POST
/v1/x/docs {"name", "data": base64} adds one (PDF, DOCX, text; indexed in the
background on the NPU when no chat model holds it, else on the CPU), DELETE /v1/x/docs/{id} removes it. A chat request
with "x_rag": true (or {"k": 6, "docs": [ids]}) gets the best-matching
excerpts put into its last user message with citation instructions, for any
model; the response carries "x_xdna1_sources" (numbered as cited) and
"x_xdna1_grounded": true. When no excerpt is similar enough (rag.GATE_SCORE),
the model answers from its own knowledge, marked "x_xdna1_grounded": false
with the closest excerpt in "x_xdna1_related"; with "strict": true in x_rag
the server instead answers at once that the documents do not cover the
question, without running a model ("gate": false in x_rag turns the gate off).

Cancelling (cancel.py): a request stops at the next safe point -- while it
waits for the model, between the MoE prefill's NPU dispatches (the one
started is finished), before each prompt token prefilled one by one and each
generated token -- when its client closes the connection (the chat's Stop
button) or on POST /v1/x/cancel {"id": x_request_id} (the request's optional
"x_request_id"; the client then gets status 499 or, once streaming, an SSE
error event of type "cancelled"). The prefix cache keeps the positions whose
K/V were computed.

Errors: invalid requests get a JSON 4xx before anything runs; a failure while
loading or generating gets a JSON 5xx, or -- once a stream has started -- an
SSE event {"error": {...}} and the stream ends without "data: [DONE]".

Browser access: responses carry no CORS permission unless the origin is
listed with --cors-origin, and requests from any other web origin (or with a
Host header other than this server's, i.e. DNS rebinding) are refused, so a
web page cannot drive the server through the browser. The chat page is
same-origin. Clients outside a browser send no Origin and are unaffected.
Any bearer token is accepted (or require one with --api-key). Bind to
localhost only unless you put it behind something that authenticates.
"""

import argparse
import base64
import binascii
import contextlib
import gc
import json
import math
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import rag
from cancel import CancelToken, Cancelled
from smol import DEFAULT_MODEL, MODELS, PLACEMENTS, PromptError, SmolLM, check_context, supported

MAX_BODY = 1 << 20
MAX_UPLOAD = 72 << 20     # POST /v1/x/docs: a 50 MB document in base64
RAG_K = 6
MAX_WAITING = 8           # generation requests queued behind the running one
READ_TIMEOUT = 30         # seconds a client may stall while sending a request
MAX_STOPS = 4
ROLES = ("system", "developer", "user", "assistant", "tool")
UI_PAGE = Path(__file__).with_name("ui") / "index.html"
DISCONNECT = (ConnectionError, TimeoutError)  # client gone (Stop button) or stalled
REQUEST_ID = re.compile(r"[A-Za-z0-9_.:-]{1,64}")   # x_request_id, for POST /v1/x/cancel


class StopFilter:
    """Streams text while holding back anything that could still turn into a
    stop sequence; reports when one has appeared (the earliest one wins)."""

    def __init__(self, stops):
        self.stops = [s for s in stops if s]
        self.pending = ""
        self.text = ""
        self.stopped = False

    def feed(self, delta):
        """Returns (text safe to emit now, stopped)."""
        self.pending += delta
        hits = [i for i in (self.pending.find(s) for s in self.stops) if i >= 0]
        if hits:
            i = min(hits)
            out, self.pending = self.pending[:i], ""
            self.text += out
            self.stopped = True
            return out, True
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(self.pending)), 0, -1):
                if self.pending.endswith(s[:k]):
                    hold = max(hold, k)
                    break
        out = self.pending[:len(self.pending) - hold]
        self.pending = self.pending[len(out):]
        self.text += out
        return out, False

    def flush(self):
        """The held-back tail once generation ended without a stop sequence."""
        out, self.pending = ("" if self.stopped else self.pending), ""
        self.text += out
        return out


class APIError(Exception):
    def __init__(self, status, message, kind="invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.kind = status, message, kind


def model_id(model):
    return f"{model}-xdna1"


# -- request validation ---------------------------------------------------------
def _number(body, key, default, lo, hi, lo_open=False):
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise APIError(400, f"{key} must be a number")
    if v < lo or v > hi or (lo_open and v == lo):
        raise APIError(400, f"{key} must be in {'(' if lo_open else '['}{lo}, {hi}]")
    return float(v)


def _integer(body, key, default, lo):
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise APIError(400, f"{key} must be an integer >= {lo}")
    return v


def message_text(content, where):
    """OpenAI content: a string, null, or a list of parts; the text parts are kept."""
    if content is None or isinstance(content, str):
        return content or ""
    if isinstance(content, list):
        out = []
        for part in content:
            if not isinstance(part, dict) or not isinstance(part.get("type"), str):
                raise APIError(400, f"{where}: content parts must be objects with a type")
            if part["type"] == "text":
                if not isinstance(part.get("text"), str):
                    raise APIError(400, f"{where}: a text part needs a string 'text'")
                out.append(part["text"])
            else:
                raise APIError(400, f"{where}: content part type {part['type']!r} is not supported")
        return "".join(out)
    raise APIError(400, f"{where}: content must be a string or a list of parts")


def unsupported(body, mid):
    """APIError(400) when a request asks for something the NPU models do not
    do (tool calling, structured output) rather than answering in plain text."""
    asked = []
    if body.get("tools") or body.get("functions"):
        asked.append("tools")
    if body.get("tool_choice") not in (None, "none", "auto"):
        asked.append("tool_choice")
    rf = body.get("response_format")
    if rf is not None and rf != {"type": "text"}:
        asked.append("response_format")
    msgs = body.get("messages")
    if isinstance(msgs, list) and any(isinstance(m, dict) and m.get("tool_calls") for m in msgs):
        asked.append("tool_calls in messages")
    if asked:
        raise APIError(400, f"{mid} does not support {', '.join(asked)} (no tool calling or "
                            f"structured output on the NPU models)", "unsupported_parameter")


def sse_error(err):
    return f"data: {json.dumps({'error': {'message': err.message, 'type': err.kind, 'code': err.kind}})}\n\n"


def parse_request(body, chat, default_id, ids):
    """Validated (model id, prompt, generation kwargs, stops, stream, include_usage)
    of a completion request; APIError(400/404) for anything malformed."""
    if not isinstance(body, dict):
        raise APIError(400, "the request body must be a JSON object")
    requested = body.get("model")
    if requested is None:
        requested = default_id
    if not isinstance(requested, str):
        raise APIError(400, "model must be a string")
    if requested not in ids:
        raise APIError(404, f"model {requested!r} not found", "model_not_found")
    unsupported(body, requested)
    if chat:
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise APIError(400, "messages must be a non-empty list")
        prompt = []
        for i, m in enumerate(msgs):
            if not isinstance(m, dict):
                raise APIError(400, f"messages[{i}] must be an object")
            role = m.get("role")
            if role not in ROLES:
                raise APIError(400, f"messages[{i}].role must be one of {', '.join(ROLES)}")
            prompt.append({"role": "system" if role == "developer" else role,
                           "content": message_text(m.get("content"), f"messages[{i}]")})
    else:
        prompt = body.get("prompt")
        if isinstance(prompt, list) and len(prompt) == 1:
            prompt = prompt[0]
        if not isinstance(prompt, str):
            raise APIError(400, "prompt must be a string (or a list of one string)")
        if not prompt:
            raise APIError(400, "prompt must not be empty")
    max_new = body.get("max_completion_tokens")
    if max_new is None:
        max_new = body.get("max_tokens")
    max_new = _integer({"max_tokens": max_new}, "max_tokens", 512, 1)
    temperature = _number(body, "temperature", 0.0, 0, 2)
    top_p = _number(body, "top_p", 1.0, 0, 1, lo_open=True)
    # extension; OpenAI's presence/frequency penalties are not implemented
    penalty = _number(body, "repetition_penalty", 1.0 if temperature == 0 else 1.1, 0, 10, lo_open=True)
    seed = _integer(body, "seed", None, 0)
    stops = body.get("stop")
    if stops is None:
        stops = []
    elif isinstance(stops, str):
        stops = [stops]
    if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops) or len(stops) > MAX_STOPS:
        raise APIError(400, f"stop must be a string or a list of at most {MAX_STOPS} strings")
    stream = body.get("stream", False)
    if stream is None:
        stream = False
    if not isinstance(stream, bool):
        raise APIError(400, "stream must be a boolean")
    options = body.get("stream_options")
    if options is None:
        options = {}
    if not isinstance(options, dict) or not isinstance(options.get("include_usage", False), bool):
        raise APIError(400, "stream_options must be an object with a boolean include_usage")
    gen = dict(max_new=max_new, temperature=temperature, top_p=top_p, seed=seed,
               repetition_penalty=penalty)
    return requested, prompt, gen, stops, stream, bool(options.get("include_usage"))


class Service:
    def __init__(self, placement, model, context=None, factory=SmolLM, docs=None):
        """factory(placement, model=, context=) builds a model (tests pass a fake)."""
        self.placement, self.factory = placement, factory
        self._docs = docs                   # rag.DocStore, created on first use
        self._docs_lock = threading.Lock()
        # the document embedder may use the NPU while no chat model holds it
        self.npu_gate = rag.NPUGate(allowed=self._npu_free)
        # an unsupported model / placement / window fails here, before the server starts
        checked = check_context(model, placement, context)
        self.context_override = {model: checked} if context is not None else {}
        # only the models this placement can run are offered
        self.ids = {model_id(m): m for m in MODELS if supported(m, placement)}
        self._id_of = {m: mid for mid, m in self.ids.items()}
        self.default_id = model_id(model)
        self.llm = None
        # What is loaded, published as one immutable dict: readers (health,
        # model cards) never look at self.llm, which changes during a switch.
        self.loaded = None
        self.lock = threading.Lock()
        self._queue = threading.Lock()
        self.waiting = 0
        self.preparing = 0                  # x_rag requests searching the documents (before the queue)
        self._requests = {}                 # x_request_id -> CancelToken (waiting or running)
        self.created = int(time.time())
        self.instance = uuid.uuid4().hex[:12]  # new after a restart
        self.switches = 0
        self.state, self.target, self.error = "loading", self.default_id, None

    def load_initial(self):
        """Load the start-up model (run in a background thread)."""
        with self.lock:
            try:
                self._load(self.ids[self.default_id])
                self.state = "ready"
            except Exception as e:  # keep serving /health with the reason
                self.state, self.error = "error", f"{type(e).__name__}: {e}"
                raise

    def _npu_free(self):
        """May the document embedder use the NPU? Not while a chat model holds it."""
        return self.llm is None

    @property
    def docs(self):
        with self._docs_lock:
            if self._docs is None:
                self._docs = rag.DocStore(Path(__file__).resolve().parents[1] / "cache" / "rag",
                                          embedder=rag.Embedder(gate=self.npu_gate))
            return self._docs

    def with_documents(self, mid, body, cancel=None):
        """For a chat request with "x_rag": the excerpts that match its last
        user message put into it (body changed in place; the earlier messages
        stay as the client sent them, so old excerpts never pile up, and the
        oldest turns are dropped when the window would overflow). Returns
        (fields for the response or None without x_rag, refusal):
        x_xdna1_sources, x_xdna1_grounded and, when no excerpt passes the
        retrieval gate, x_xdna1_related (the closest one): the model then
        answers from its own knowledge, or with "strict": true in x_rag (the
        chat's "only from documents") refusal is the answer to give without a
        model. cancel (a CancelToken) is checked around the search, which counts
        against the queue limit."""
        opts = body.pop("x_rag", None)
        if not opts:
            return None, None
        with self._queue:
            if self.waiting + self.preparing >= MAX_WAITING + 1:
                raise APIError(503, "too many requests waiting", "server_busy")
            self.preparing += 1
        try:
            return self._with_documents(mid, body, opts, cancel)
        finally:
            with self._queue:
                self.preparing -= 1

    def _with_documents(self, mid, body, opts, cancel):
        check = cancel.check if cancel is not None else (lambda: None)
        if opts is True:
            opts = {}
        if not isinstance(opts, dict):
            raise APIError(400, "x_rag must be true or an object {k, docs}")
        k = opts.get("k", RAG_K)
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 20:
            raise APIError(400, "x_rag.k must be an integer 1..20")
        only = opts.get("docs")
        if only is not None and (not isinstance(only, list) or not all(isinstance(d, str) for d in only)):
            raise APIError(400, "x_rag.docs must be a list of document ids")
        gate = opts.get("gate", True)
        if not isinstance(gate, bool):
            raise APIError(400, "x_rag.gate must be a boolean")
        strict = opts.get("strict", False)
        if not isinstance(strict, bool):
            raise APIError(400, "x_rag.strict must be a boolean")
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not any(isinstance(m, dict) and m.get("role") == "user" for m in msgs):
            raise APIError(400, "x_rag needs a user message")
        query = rag.text_of(next(m for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "user")
                            .get("content"))
        scope = set(only) if only is not None else None
        check()
        try:
            hits = self.docs.search(query, k=k, docs=scope)
        except Cancelled:
            raise
        except Exception as e:
            raise APIError(503, f"document search unavailable: {type(e).__name__}: {e}", "server_error")
        best = rag.best_hit(hits)          # not hits[0]: RRF may rank a lexical match first
        model = self.ids.get(mid, "")
        if gate and (best is None or best["dense"] < rag.GATE_SCORE):
            if strict:
                return {"x_xdna1_sources": [], "x_xdna1_grounded": False,
                        "x_xdna1_related": rag.related(best)}, rag.refusal(query, best)
            hits = []                       # the model answers from its own knowledge, marked so
        check()
        # an NPU model's window is small: excerpts up to ~40 % of it (~3 characters per token)
        budget = int(self.context_of(model) * 3 * 0.4)
        msgs, used = rag.with_context(msgs, hits, budget)
        reserve = body.get("max_tokens") if isinstance(body.get("max_tokens"), int) else 1024
        body["messages"], dropped = rag.trim_history(msgs, self.context_of(model) - reserve - 64)
        if dropped:
            print(f"x_rag: {dropped} oldest messages dropped to fit the window", flush=True)
        if not hits:
            return {"x_xdna1_sources": [], "x_xdna1_grounded": False, "x_xdna1_related": rag.related(best)}, None
        return {"x_xdna1_sources": rag.sources(hits, used), "x_xdna1_grounded": True}, None

    def context_of(self, model):
        return check_context(model, self.placement, self.context_override.get(model))

    @property
    def model_id(self):
        snap = self.loaded
        return snap["id"] if snap else None

    def _unload(self):
        """Release the loaded model and its NPU hardware contexts (caller holds
        the lock). The document embedder lets go of the NPU first (it attaches
        again when allowed)."""
        print(f"unloading {self.llm.model} ...", flush=True)
        with self.npu_gate.lock:
            llm, self.llm, self.loaded = self.llm, None, None
            del llm
            if self._docs is not None and hasattr(self._docs.embedder, "release_npu"):
                self._docs.embedder.release_npu()
            gc.collect()
            try:
                import aie.utils
                aie.utils.DefaultNPURuntime.cleanup()  # release every cached NPU hw context
            except ImportError:
                pass
            gc.collect()

    def _load(self, model):
        """Load ``model`` (caller holds the lock), releasing the current one first."""
        if self.llm is not None and self.llm.model == model:
            return
        # refuse an unsupported combination before releasing the current model
        check_context(model, self.placement, self.context_override.get(model))
        with self.npu_gate.lock:            # the embedder stays off the NPU during a switch
            self._load_locked(model)

    def _load_locked(self, model):
        t = time.perf_counter()
        if self.llm is not None:
            self._unload()
            self.switches += 1
        print(f"loading {model} ({self.placement}) ...", flush=True)
        llm = self.factory(self.placement, model=model, context=self.context_override.get(model))
        if getattr(llm, "prefill", None) is not None:
            llm.prefill._warm.join()
        llm.generate([{"role": "user", "content": "Hi"}], max_new=2)
        self.llm = llm
        self.loaded = {"id": self._id_of[model], "model": model, "context": llm.context}
        print(f"{self._id_of[model]} ready (context {llm.context}) in {time.perf_counter() - t:.1f}s",
              flush=True)

    def load_async(self, mid):
        """Switch to ``mid`` in a background thread (after any running
        generation). Returns False if it is already loaded."""
        if not isinstance(mid, str) or mid not in self.ids:
            raise APIError(404, f"model {mid!r} not found", "model_not_found")
        self.target = mid
        if self.model_id == mid and not self.lock.locked():
            return False

        def work():
            with self.lock:
                if self.target != mid or self.model_id == mid:
                    return  # superseded by a later pick, or already there
                self.state = "switching"
                try:
                    self._load(self.ids[mid])
                    self.error = None
                except Exception as e:
                    self.error = f"{type(e).__name__}: {e}"
                    print(f"loading {mid} failed: {self.error}", flush=True)
                finally:
                    self.state = "ready" if self.llm is not None else "error"

        threading.Thread(target=work, daemon=True).start()
        return True

    def model_card(self, mid):
        snap = self.loaded
        loaded = snap is not None and snap["id"] == mid
        return {"id": mid, "object": "model", "created": self.created, "owned_by": "local",
                "x_loaded": loaded, "x_placement": self.placement,
                "context_length": snap["context"] if loaded else self.context_of(self.ids[mid])}

    def health(self):
        snap = self.loaded
        return {"instance": self.instance,
                "status": "error" if self.state == "error" else ("ok" if snap else "loading"),
                "state": self.state, "busy": self.lock.locked(), "waiting": self.waiting,
                "loaded_model": snap["id"] if snap else None, "target_model": self.target,
                "error": self.error}

    def register(self, rid, token):
        """Make the request ``rid`` cancellable by POST /v1/x/cancel."""
        with self._queue:
            if rid in self._requests:
                raise APIError(409, f"a request with x_request_id {rid!r} is already running")
            self._requests[rid] = token

    def unregister(self, rid):
        with self._queue:
            self._requests.pop(rid, None)

    def cancel(self, rid):
        """Cancel the waiting or running request ``rid``; False if unknown."""
        with self._queue:
            token = self._requests.get(rid)
        if token is None:
            return False
        token.cancel("cancelled by request")
        return True

    @contextlib.contextmanager
    def _locked(self, cancel):
        """The model lock; a request cancelled while it waits leaves the queue."""
        if cancel is None:
            with self.lock:
                yield
            return
        cancel.acquire(self.lock)
        try:
            yield
        finally:
            self.lock.release()

    def run(self, mid, prompt, gen, stops, on_delta, cancel=None):
        """Generate with model ``mid`` under the NPU lock (switching models if
        needed); on_delta(text) gets each safe text piece. Returns (text,
        finish_reason, usage, stats), all taken from the model that ran.
        cancel: a cancel.CancelToken (cancel.Cancelled when it fires: while
        waiting, between prefill dispatches or before the next token)."""
        with self._queue:
            if self.waiting >= MAX_WAITING + 1:
                raise APIError(503, "too many requests waiting for the NPU", "server_busy")
            self.waiting += 1
        try:
            return self._run_locked(mid, prompt, gen, stops, on_delta, cancel)
        finally:
            with self._queue:
                self.waiting -= 1

    def _run_locked(self, mid, prompt, gen, stops, on_delta, cancel=None):
        filt = StopFilter(stops)

        def on_text(delta):
            out, stopped = filt.feed(delta)
            if out:
                on_delta(out)
            return stopped

        with self._locked(cancel):
            t = time.perf_counter()
            switched = self.llm is None or self.model_id != mid
            self.target = mid
            try:
                if switched:
                    self.state = "switching"
                    try:
                        self._load(self.ids[mid])
                    except Exception as e:
                        self.error = f"loading {mid} failed: {type(e).__name__}: {e}"
                        raise
                    self.error = None
                load_s = time.perf_counter() - t
                self.state = "generating"
                try:
                    if cancel is not None:
                        _, st = self.llm.generate(prompt, on_text=on_text, cancel=cancel, **gen)
                    else:
                        _, st = self.llm.generate(prompt, on_text=on_text, **gen)
                except PromptError as e:
                    raise APIError(400, str(e))
                except DISCONNECT:
                    # cancelled or the client gone: the work stopped at a safe
                    # point, unless an NPU run could not be finished
                    if getattr(self.llm, "broken", False):
                        self.error = "NPU run left unfinished after a cancel (model unloaded)"
                        self._unload()
                    raise
                except Exception as e:
                    self.error = f"generation failed: {type(e).__name__}: {e}"
                    if getattr(self.llm, "broken", False):
                        # the NPU engine is in an unknown state: drop it, the next
                        # request loads the model again
                        self.error += " (model unloaded; it reloads on the next request)"
                        self._unload()
                    raise
                snap = self.loaded     # the model that just ran (still under the lock)
                devices = getattr(self.llm, "devices", None)
            finally:
                self.state = "ready" if self.llm is not None else "error"
        tail = filt.flush()
        if tail:
            on_delta(tail)
        finish = st.finish_reason
        # device_ms: wall time per sequential phase (names say the devices; their
        # sum is the generation time); phase_calls: calls per phase; detail:
        # breakdown of a hybrid phase (overlapping, not a split of its wall time)
        detail = {name: {k: (round(v * 1e3, 1) if isinstance(v, float) else v)
                         for k, v in d.items() if k != "clean"}
                  for name, d in getattr(st, "detail", {}).items()}
        stats = {"device_ms": {k: round(v * 1e3, 1) for k, v in st.phases.items()},
                 "phase_calls": dict(getattr(st, "counts", {})), "phase_detail_ms": detail,
                 "devices": devices,
                 "ttft_ms": round(st.ttft * 1e3, 1), "decode_tok_s": round(st.tok_s, 1),
                 "cached_prompt_tokens": st.cached_tokens, "placement": self.placement,
                 "context_length": snap["context"], "dropped_messages": st.dropped_messages,
                 "prompt_truncated": st.prompt_truncated}
        if switched:
            stats["model_switch_s"] = round(load_s, 1)
        usage = {"prompt_tokens": st.prompt_tokens, "completion_tokens": st.new_tokens,
                 "total_tokens": st.prompt_tokens + st.new_tokens,
                 "prompt_tokens_details": {"cached_tokens": st.cached_tokens}}
        return filt.text, finish, usage, stats


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # Browsers drop idle keep-alive connections (and the chat's Stop button
        # drops a stream); only log errors that are not a vanished client.
        import sys
        if isinstance(sys.exc_info()[1], DISCONNECT):
            return
        super().handle_error(request, client_address)


def _loopback(host):
    return host in ("127.0.0.1", "localhost", "::1") or host.startswith("127.")


def make_handler(svc, api_key, mon=None, cors_origins=(), bind=("127.0.0.1", 8910)):
    cors_origins = frozenset(o.rstrip("/") for o in cors_origins)
    host, port = bind
    # Host headers accepted when bound to loopback (defence against DNS rebinding)
    hosts = None if not _loopback(host) else {
        f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]", host)}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "xdna1-smollm/0.2"
        timeout = READ_TIMEOUT

        def log_message(self, fmt, *args):
            print(f"[{self.log_date_time_string()}] {self.address_string()} {fmt % args}", flush=True)

        # -- plumbing ----------------------------------------------------------
        def _cors(self):
            origin = self.headers.get("Origin")
            if origin and origin.rstrip("/") in cors_origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")

        def _json(self, status, obj):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self._cors()
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _page(self):
            data = UI_PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _error(self, e):
            self._json(e.status, {"error": {"message": e.message, "type": e.kind, "code": e.kind}})

        def _guard(self):
            """Refuse foreign Host headers and browser requests from other origins."""
            if hosts is not None and self.headers.get("Host", "") not in hosts:
                raise APIError(403, "unexpected Host header", "forbidden")
            origin = self.headers.get("Origin")
            if origin and origin != "null" and origin.rstrip("/") in cors_origins:
                return
            if origin and origin != f"http://{self.headers.get('Host', '')}":
                raise APIError(403, f"origin {origin} is not allowed (see --cors-origin)", "forbidden")

        def _auth(self):
            if api_key and self.headers.get("Authorization", "") != f"Bearer {api_key}":
                raise APIError(401, "invalid API key", "authentication_error")

        def _read_json(self, limit=MAX_BODY):
            """The request body as JSON; framing errors close the connection
            (the unread body must not be taken for the next request)."""
            if self.headers.get("Transfer-Encoding"):
                raise APIError(501, "chunked request bodies are not supported; send Content-Length")
            raw = self.headers.get("Content-Length")
            if raw is None:
                raw = "0"
            if not re.fullmatch(r"\d{1,9}", raw.strip()):
                raise APIError(400, "invalid Content-Length")
            n = int(raw)
            if n > limit:
                raise APIError(413, "request body too large")
            data = self.rfile.read(n) if n else b""
            if len(data) != n:
                raise APIError(400, "request body shorter than Content-Length")
            try:
                return json.loads(data or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise APIError(400, "body is not valid JSON")

        def do_OPTIONS(self):
            origin = self.headers.get("Origin", "")
            if origin.rstrip("/") not in cors_origins:
                self.close_connection = True
                return self._error(APIError(403, "origin not allowed", "forbidden"))
            self.send_response(204)
            self._cors()
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            url = urlsplit(self.path)
            path = url.path.rstrip("/")
            try:
                self._guard()
                if path in ("", "/index.html"):
                    return self._page()
                if path in ("/health", "/v1/health"):
                    return self._json(200, svc.health())
                if path == "/v1/x/system":
                    since = parse_qs(url.query).get("since", ["0"])[-1] or "0"
                    if not re.fullmatch(r"\d{1,15}", since):
                        raise APIError(400, "since must be a non-negative integer")
                    return self._json(200, mon.since(int(since)) if mon else
                                      {"instance": svc.instance, "seq": 0, "samples": [],
                                       "error": "disabled"})
                self._auth()
                if path == "/v1/x/docs":
                    return self._json(200, {"object": "list", "data": svc.docs.list(),
                                            "index_error": svc.docs.load_error})
                if path == "/v1/models":
                    return self._json(200, {"object": "list",
                                            "data": [svc.model_card(m) for m in svc.ids]})
                if path.startswith("/v1/models/") and path[len("/v1/models/"):] in svc.ids:
                    return self._json(200, svc.model_card(path[len("/v1/models/"):]))
                raise APIError(404, f"unknown path {path}", "not_found")
            except APIError as e:
                self._error(e)
            except DISCONNECT:
                raise
            except Exception as e:
                self._error(APIError(500, f"{type(e).__name__}: {e}", "server_error"))

        def do_DELETE(self):
            path = urlsplit(self.path).path.rstrip("/")
            try:
                self._guard()
                self._auth()
                if not path.startswith("/v1/x/docs/"):
                    raise APIError(404, f"unknown path {path}", "not_found")
                if not svc.docs.remove(path[len("/v1/x/docs/"):]):
                    raise APIError(404, "no such document", "not_found")
                return self._json(200, {"deleted": path[len("/v1/x/docs/"):]})
            except APIError as e:
                self._error(e)
            except DISCONNECT:
                raise
            except Exception as e:
                self._error(APIError(500, f"{type(e).__name__}: {e}", "server_error"))

        def _upload(self, body):
            if not isinstance(body, dict) or not isinstance(body.get("name"), str) or \
                    not isinstance(body.get("data"), str):
                raise APIError(400, "expected {\"name\": file name, \"data\": base64 content}")
            try:
                data = base64.b64decode(body["data"], validate=True)
            except (binascii.Error, ValueError):
                raise APIError(400, "data is not valid base64")
            suffix = Path(body["name"]).suffix.lower()
            if suffix not in (".pdf", ".docx") and suffix and suffix not in rag.TEXT_SUFFIXES:
                raise APIError(400, f"unsupported file type {suffix} (PDF, DOCX or text)")
            doc = svc.docs.add(body["name"], data, background=True)
            return self._json(202 if doc["status"] == "indexing" else 200, doc)

        def do_POST(self):
            path = urlsplit(self.path).path.rstrip("/")
            try:
                try:
                    self._guard()
                    self._auth()
                    if path not in ("/v1/chat/completions", "/v1/completions", "/v1/x/load", "/v1/x/docs",
                                    "/v1/x/cancel"):
                        raise APIError(404, f"unknown path {path}", "not_found")
                    body = self._read_json(MAX_UPLOAD if path == "/v1/x/docs" else MAX_BODY)
                except APIError:
                    self.close_connection = True   # the body may be unread
                    raise
                if path == "/v1/x/docs":
                    return self._upload(body)
                if path == "/v1/x/cancel":
                    rid = body.get("id") if isinstance(body, dict) else None
                    if not isinstance(rid, str) or not REQUEST_ID.fullmatch(rid):
                        raise APIError(400, "expected {\"id\": the request's x_request_id}")
                    return self._json(200, {"id": rid, "cancelled": svc.cancel(rid)})
                if path == "/v1/x/load":
                    if not isinstance(body, dict):
                        raise APIError(400, "the request body must be a JSON object")
                    started = svc.load_async(body.get("model"))
                    return self._json(202 if started else 200,
                                      {"model": body.get("model"), "switching": started})
                chat = path.endswith("chat/completions")
                rid = body.pop("x_request_id", None) if isinstance(body, dict) else None
                if rid is not None and (not isinstance(rid, str) or not REQUEST_ID.fullmatch(rid)):
                    raise APIError(400, "x_request_id must be 1-64 characters A-Z a-z 0-9 _ . : -")
                cancel = CancelToken(self.connection)
                if rid is not None:                 # before the documents: Stop works while they are searched
                    svc.register(rid, cancel)
            except APIError as e:
                return self._error(e)
            except DISCONNECT:
                raise
            except Exception as e:
                self.close_connection = True
                return self._error(APIError(500, f"{type(e).__name__}: {e}", "server_error"))
            try:
                try:
                    target = body.get("model") if isinstance(body, dict) else None
                    if target is None:
                        target = svc.model_id or svc.default_id
                    meta = refusal = None
                    if chat and isinstance(body, dict) and isinstance(target, str) and target in svc.ids:
                        meta, refusal = svc.with_documents(target, body, cancel)
                    if refusal is not None:
                        stream = body.get("stream") is True
                        usage = isinstance(body.get("stream_options"), dict) and                             body["stream_options"].get("include_usage") is True
                        return self._refuse(target, refusal, stream, usage, meta)
                    mid, prompt, gen, stops, stream, include_usage = parse_request(
                        body, chat, svc.model_id or svc.default_id, svc.ids)
                except Cancelled as e:
                    return self._cancelled(e, cancel, [])
                except APIError as e:
                    return self._error(e)
                except DISCONNECT:
                    raise
                except Exception as e:
                    self.close_connection = True
                    return self._error(APIError(500, f"{type(e).__name__}: {e}", "server_error"))
                if stream:
                    self._stream(mid, prompt, gen, stops, chat, include_usage, meta, cancel)
                else:
                    self._complete(mid, prompt, gen, stops, chat, meta, cancel)
            finally:
                if rid is not None:
                    svc.unregister(rid)

        # -- completions -------------------------------------------------------
        def _refuse(self, mid, refusal, stream, include_usage, meta=None):
            """The retrieval gate's answer, as a normal (streamed) chat completion."""
            text, info = refusal
            cid, _, created = self._ids(True)
            stats = {"device_ms": {}, "phase_calls": {}, "phase_detail_ms": {}, "devices": None,
                     "ttft_ms": 0.0, "decode_tok_s": 0.0, "rag_gate": info}
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            if not stream:
                return self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": mid,
                                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                                     "finish_reason": "stop", "logprobs": None}],
                                        "usage": usage, "x_xdna1_stats": stats, "x_xdna1_sources": [],
                                        **(meta or {})})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def event(choices, **extra):
                chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": mid,
                         "choices": choices, **extra}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            event([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
            event([{"index": 0, "delta": {"content": text}, "finish_reason": None}])
            event([{"index": 0, "delta": {}, "finish_reason": "stop"}], x_xdna1_stats=stats,
                  **{"x_xdna1_sources": [], **(meta or {})})
            if include_usage:
                event([], usage=usage)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _ids(self, chat):
            return (f"chatcmpl-{uuid.uuid4().hex[:24]}" if chat else f"cmpl-{uuid.uuid4().hex[:24]}",
                    "chat.completion" if chat else "text_completion", int(time.time()))

        def _cancelled(self, e, cancel, started):
            """End a cancelled request: nothing more if the client is gone, else
            status 499 (before the response started) or an SSE error event."""
            self.close_connection = True
            if cancel is None or not cancel.explicit:
                return
            err = APIError(499, f"request cancelled ({e})", "cancelled")
            try:
                if started:
                    self.wfile.write(sse_error(err).encode())
                    self.wfile.flush()
                else:
                    self._error(err)
            except DISCONNECT:
                pass

        def _complete(self, mid, prompt, gen, stops, chat, meta=None, cancel=None):
            cid, obj, created = self._ids(chat)
            try:
                text, finish, usage, stats = svc.run(mid, prompt, gen, stops, lambda d: None, cancel)
            except Cancelled as e:
                return self._cancelled(e, cancel, False)
            except APIError as e:
                return self._error(e)
            except Exception as e:
                return self._error(APIError(500, f"{type(e).__name__}: {e}", "server_error"))
            choice = ({"index": 0, "message": {"role": "assistant", "content": text},
                       "finish_reason": finish, "logprobs": None} if chat else
                      {"index": 0, "text": text, "finish_reason": finish, "logprobs": None})
            out = {"id": cid, "object": obj, "created": created, "model": mid,
                   "choices": [choice], "usage": usage, "x_xdna1_stats": stats}
            out.update(meta or {})
            self._json(200, out)

        def _stream(self, mid, prompt, gen, stops, chat, include_usage, meta=None, cancel=None):
            """SSE. The response starts with the first text (or the end): a
            failure before it -- loading, a bad prompt -- still gets a plain
            JSON error status; after it, an SSE error event."""
            cid, _, created = self._ids(chat)
            obj = "chat.completion.chunk" if chat else "text_completion"
            started = []

            def start():
                if started:
                    return
                started.append(True)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Accel-Buffering", "no")
                self._cors()
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                if chat:
                    send(piece(first=True))

            def event(obj_):
                self.wfile.write(f"data: {json.dumps(obj_)}\n\n".encode())
                self.wfile.flush()

            def send(choices, **extra):
                chunk = {"id": cid, "object": obj, "created": created, "model": mid,
                         "choices": choices, **extra}
                if include_usage and "usage" not in extra:
                    chunk["usage"] = None
                event(chunk)

            def piece(delta=None, finish=None, first=False):
                if chat:
                    d = {"role": "assistant", "content": ""} if first else (
                        {"content": delta} if delta is not None else {})
                    return [{"index": 0, "delta": d, "finish_reason": finish, "logprobs": None}]
                return [{"index": 0, "text": delta or "", "finish_reason": finish, "logprobs": None}]

            def on_delta(d):
                start()
                send(piece(d))

            try:
                _, finish, usage, stats = svc.run(mid, prompt, gen, stops, on_delta, cancel)
                start()
                send(piece(finish=finish), x_xdna1_stats=stats, **(meta or {}))
                if include_usage:
                    send([], usage=usage)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except Cancelled as e:
                self._cancelled(e, cancel, started)
            except DISCONNECT:
                # Client went away (e.g. the chat's Stop button): the write inside
                # on_delta raised out of generate(), which ends the generation.
                self.close_connection = True
            except Exception as e:
                err = e if isinstance(e, APIError) else APIError(500, f"{type(e).__name__}: {e}",
                                                                 "server_error")
                if not started:
                    self.close_connection = True
                    return self._error(err)
                try:
                    event({"error": {"message": err.message, "type": err.kind, "code": err.kind}})
                except DISCONNECT:
                    pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8910)
    ap.add_argument("--model", choices=tuple(MODELS), default=DEFAULT_MODEL,
                    help="model loaded at start-up; the others load on first request")
    ap.add_argument("--placement", choices=PLACEMENTS, default="npu+cpu",
                    help="npu+cpu: everything on the NPU, tokenizer/sampling on the CPU (default); "
                         "npu+gpu: LM head and long-prompt prefill on the iGPU via DirectML; "
                         "cpu: NumPy reference")
    ap.add_argument("--context", type=int,
                    help="context of the start-up model (default: the model's). NPU: chunk x power of "
                         "two -- W4A8 Qwen 32..2048, Qwen2.5-1.5B 32..512, Qwen2.5-0.5B 64..512, "
                         "SmolLM 64..1024; CPU: up to 8192")
    ap.add_argument("--api-key", help="require this bearer token")
    ap.add_argument("--cors-origin", action="append", default=[], metavar="ORIGIN",
                    help="web origin allowed to call the API from a browser, e.g. "
                         "http://localhost:3000 (repeatable; default: none but the chat page)")
    args = ap.parse_args()

    try:
        svc = Service(args.placement, args.model, args.context)
    except ValueError as e:
        ap.error(str(e))
    from sysmon import SystemMonitor
    mon = SystemMonitor(busy=svc.lock.locked)
    srv = Server((args.host, args.port),
                 make_handler(svc, args.api_key, mon, args.cors_origin, (args.host, args.port)))
    threading.Thread(target=svc.load_initial, daemon=True).start()
    print(f"serving {', '.join(svc.ids)} on http://{args.host}:{args.port}/v1 "
          f"(chat page: http://{args.host}:{args.port}/; loading {svc.default_id})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
