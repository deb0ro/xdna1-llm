"""server.py against a fake model over real sockets: request validation, HTTP
framing, origin checks, stop sequences, SSE errors and a model switch racing
a finished generation. No NPU, GPU or model files."""

import http.client
import json
import socket
import threading
import time
from pathlib import Path

import pytest

import server
from server import APIError, Service, StopFilter, make_handler, parse_request
from smol import PromptError, Stats, check_context

IDS = {server.model_id(m): m for m in server.MODELS}
DEFAULT = server.model_id(server.DEFAULT_MODEL)


class FakeLLM:
    """Emits ``script`` (text deltas; an Exception instance is raised there),
    then ends with EOS."""
    script = ["Hel", "lo", " world"]
    fail_load = False

    def __init__(self, placement, model, context=None):
        if FakeLLM.fail_load:
            raise RuntimeError("device lost")
        self.model, self.prefill = model, None
        self.context = check_context(model, placement, context)

    def generate(self, prompt, on_text=None, max_new=64, **_):
        st = Stats(prompt_tokens=3)
        if prompt == "":
            raise PromptError("the prompt is empty (no tokens)")
        st.finish_reason = "stop"
        for piece in self.script[:max_new]:
            if isinstance(piece, Exception):
                raise piece
            st.new_tokens += 1
            if on_text and on_text(piece):
                break
        return "".join(p for p in self.script if isinstance(p, str)), st


@pytest.fixture
def svc():
    FakeLLM.script, FakeLLM.fail_load = ["Hel", "lo", " world"], False
    s = Service("npu+cpu", server.DEFAULT_MODEL, factory=FakeLLM)
    s.load_initial()
    return s


@pytest.fixture
def srv(svc):
    s = server.Server(("127.0.0.1", 0), make_handler(svc, None))
    port = s.server_address[1]
    s.RequestHandlerClass = make_handler(svc, None, None, ["http://allowed.example"], ("127.0.0.1", port))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield port
    s.shutdown()
    s.server_close()


def post(port, path, body, headers=None, raw=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = raw if raw is not None else json.dumps(body).encode()
    c.request("POST", path, data, {"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    return r.status, r.read().decode(), r


def chat(port, **body):
    return post(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], **body})


# -- stop sequences ---------------------------------------------------------------
def test_stop_filter_earliest_stop_wins():
    for stops in (["b", "a"], ["a", "b"]):
        f = StopFilter(stops)
        assert f.feed("ab") == ("", True)


def test_stop_filter_across_deltas_and_overlap():
    f = StopFilter(["abc", "bcd"])
    assert f.feed("xab") == ("x", False)
    assert f.feed("cd") == ("", True)
    assert f.text == "x"


def test_stop_filter_flush_after_eos_keeps_partial_prefix():
    f = StopFilter(["hello"])
    assert f.feed("hel") == ("", False)
    assert f.flush() == "hel"
    assert f.text == "hel"


# -- validation -------------------------------------------------------------------
@pytest.mark.parametrize("body", [
    [], "x", {"messages": []}, {"messages": [1]}, {"messages": [{"role": "robot", "content": "x"}]},
    {"messages": [{"role": "user", "content": 7}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
    {"messages": [{"role": "user", "content": "x"}], "temperature": "oops"},
    {"messages": [{"role": "user", "content": "x"}], "temperature": float("nan")},
    {"messages": [{"role": "user", "content": "x"}], "temperature": 3},
    {"messages": [{"role": "user", "content": "x"}], "top_p": 0},
    {"messages": [{"role": "user", "content": "x"}], "max_tokens": 0},
    {"messages": [{"role": "user", "content": "x"}], "max_tokens": True},
    {"messages": [{"role": "user", "content": "x"}], "max_tokens": 2.5},
    {"messages": [{"role": "user", "content": "x"}], "stop": 7},
    {"messages": [{"role": "user", "content": "x"}], "stop": ["a", "b", "c", "d", "e"]},
    {"messages": [{"role": "user", "content": "x"}], "seed": -1},
    {"messages": [{"role": "user", "content": "x"}], "repetition_penalty": 0},
    {"messages": [{"role": "user", "content": "x"}], "stream": "yes"},
    {"messages": [{"role": "user", "content": "x"}], "stream_options": []},
    {"messages": [{"role": "user", "content": "x"}], "model": 5},
])
def test_invalid_chat_requests_are_400(body):
    with pytest.raises(APIError) as e:
        parse_request(body, True, DEFAULT, IDS)
    assert e.value.status == 400


def test_unknown_model_is_404():
    with pytest.raises(APIError) as e:
        parse_request({"model": "nope", "messages": [{"role": "user", "content": "x"}]}, True, DEFAULT, IDS)
    assert e.value.status == 404


@pytest.mark.parametrize("body", [{"prompt": ""}, {"prompt": 5}, {"prompt": ["a", "b"]}])
def test_invalid_completion_prompts_are_400(body):
    with pytest.raises(APIError):
        parse_request(body, False, DEFAULT, IDS)


def test_valid_request_defaults_and_nulls():
    mid, prompt, gen, stops, stream, usage = parse_request(
        {"messages": [{"role": "developer", "content": [{"type": "text", "text": "be brief"}]},
                      {"role": "user", "content": None}],
         "temperature": None, "top_p": None, "max_tokens": None, "stop": None, "stream": None},
        True, DEFAULT, IDS)
    assert mid == DEFAULT and stops == [] and stream is False and usage is False
    assert prompt == [{"role": "system", "content": "be brief"}, {"role": "user", "content": ""}]
    assert gen == dict(max_new=512, temperature=0.0, top_p=1.0, seed=None, repetition_penalty=1.0)


def test_context_validation():
    assert check_context("qwen2.5-3b-w4", "npu+gpu", None) == 2048
    assert check_context("qwen2.5-3b-w4", "npu+gpu", 256) == 256
    assert check_context("smollm2-135m", "cpu", 100) == 100
    for model, ctx in (("qwen2.5-3b-w4", 0), ("qwen2.5-3b-w4", -32), ("qwen2.5-3b-w4", 96),
                       ("qwen2.5-3b-w4", 4096), ("qwen2.5-0.5b", 1024), ("smollm2-135m", 32)):
        with pytest.raises(ValueError):
            check_context(model, "npu+gpu", ctx)
    with pytest.raises(ValueError):
        Service("npu+cpu", "qwen2.5-3b-w4", context=4096, factory=FakeLLM)


# -- HTTP -------------------------------------------------------------------------
def test_chat_completion(srv):
    status, text, _ = chat(srv, stop=["wor"])
    d = json.loads(text)
    assert status == 200 and d["choices"][0]["message"]["content"] == "Hello "
    assert d["model"] == DEFAULT and d["x_xdna1_stats"]["context_length"] == 2048


def test_http_errors_are_json(srv):
    for body, want in (([], 400), ({"messages": [{"role": "user", "content": "x"}], "temperature": "oops"}, 400)):
        status, text, _ = post(srv, "/v1/chat/completions", body)
        assert status == want and "error" in json.loads(text)
    status, text, _ = post(srv, "/v1/completions", None, raw=b"{not json")
    assert status == 400


def raw_request(port, data, wait=0.5):
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.sendall(data)
    time.sleep(wait)
    out = b""
    try:
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            out += chunk
    except socket.timeout:
        out += b"<still open>"
    s.close()
    return out


@pytest.mark.parametrize("length", ["-1", "nope", "99999999999", str(server.MAX_BODY + 1)])
def test_bad_content_length_is_refused_and_closed(srv, length):
    body = b'{"messages": [{"role": "user", "content": "x"}]}'
    head = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{srv}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {length}\r\n\r\n").encode()
    out = raw_request(srv, head + body)
    assert out.split(b" ")[1] in (b"400", b"413")
    assert b"<still open>" not in out and out.count(b"HTTP/1.1") == 1


def test_unread_body_is_not_taken_as_next_request(srv, svc):
    """A 401 before the body is read closes the connection."""
    handler = make_handler(svc, "secret", None, (), ("127.0.0.1", srv))
    s = server.Server(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        port = s.server_address[1]
        s.RequestHandlerClass = make_handler(svc, "secret", None, (), ("127.0.0.1", port))
        smuggled = f"GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode()
        head = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                f"Content-Length: {len(smuggled)}\r\n\r\n").encode()
        out = raw_request(port, head + smuggled)
        assert out.startswith(b"HTTP/1.1 401") and out.count(b"HTTP/1.1") == 1
    finally:
        s.shutdown()
        s.server_close()


def test_stalled_body_times_out(svc, monkeypatch):
    monkeypatch.setattr(server, "READ_TIMEOUT", 1)
    s = server.Server(("127.0.0.1", 0), make_handler(svc, None))
    port = s.server_address[1]
    s.RequestHandlerClass = make_handler(svc, None, None, (), ("127.0.0.1", port))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        c = socket.create_connection(("127.0.0.1", port), timeout=15)
        c.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                   "Content-Length: 100\r\n\r\n{").encode())
        t = time.perf_counter()
        assert c.recv(100) == b""     # the server gives up and closes
        assert time.perf_counter() - t < 6
        c.close()
    finally:
        s.shutdown()
        s.server_close()


def test_chunked_body_is_refused(srv):
    head = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{srv}\r\n"
            "Transfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n").encode()
    out = raw_request(srv, head)
    assert out.startswith(b"HTTP/1.1 501") and out.count(b"HTTP/1.1") == 1


def test_bad_since_is_400(srv):
    c = http.client.HTTPConnection("127.0.0.1", srv, timeout=5)
    c.request("GET", "/v1/x/system?since=abc")
    assert c.getresponse().status == 400


# -- origins ----------------------------------------------------------------------
def test_foreign_origin_is_refused(srv):
    status, _, r = post(
        srv, "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]},
        {"Origin": "https://evil.example", "Content-Type": "text/plain"})
    assert status == 403 and r.getheader("Access-Control-Allow-Origin") is None
    c = http.client.HTTPConnection("127.0.0.1", srv, timeout=5)
    c.request("OPTIONS", "/v1/chat/completions", headers={"Origin": "https://evil.example"})
    r = c.getresponse()
    assert r.status == 403 and r.getheader("Access-Control-Allow-Origin") is None


def test_same_origin_and_allowed_origin(srv):
    status, _, r = post(srv, "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]},
                        {"Origin": f"http://127.0.0.1:{srv}"})
    assert status == 200 and r.getheader("Access-Control-Allow-Origin") is None
    status, _, r = post(srv, "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]},
                        {"Origin": "http://allowed.example"})
    assert status == 200 and r.getheader("Access-Control-Allow-Origin") == "http://allowed.example"


def test_foreign_host_header_is_refused(srv):
    out = raw_request(srv, b"GET /health HTTP/1.1\r\nHost: attacker.example:8910\r\nConnection: close\r\n\r\n")
    assert out.startswith(b"HTTP/1.1 403")


# -- streaming and failures -------------------------------------------------------
def sse(port, **body):
    status, text, r = chat(port, stream=True, **body)
    events = [line[6:] for line in text.split("\n") if line.startswith("data: ")]
    return status, events, r


def test_stream_matches_non_stream_on_eos_with_held_prefix(srv):
    FakeLLM.script = ["Hel", "lo wo"]            # ends (EOS) inside a possible stop "world"
    status, events, _ = sse(srv, stop=["world"])
    assert status == 200 and events[-1] == "[DONE]"
    streamed = "".join(json.loads(e)["choices"][0]["delta"].get("content", "")
                       for e in events[:-1] if json.loads(e)["choices"])
    _, text, _ = chat(srv, stop=["world"])
    assert streamed == json.loads(text)["choices"][0]["message"]["content"] == "Hello wo"


def test_load_failure_is_json_5xx_even_for_streams(svc, srv):
    FakeLLM.fail_load = True
    other = next(m for m in IDS if m != svc.model_id)
    for stream in (False, True):
        status, text, _ = chat(srv, model=other, stream=stream)
        assert status == 500 and "device lost" in json.loads(text)["error"]["message"]
    assert svc.health()["state"] == "error"
    FakeLLM.fail_load = False
    status, _, _ = chat(srv, model=other)             # recovers on the next request
    assert status == 200 and svc.health()["state"] == "ready"


def test_failure_mid_stream_sends_error_event_without_done(srv, svc):
    FakeLLM.script = ["Hel", RuntimeError("NPU timeout")]
    status, events, _ = sse(srv)
    assert status == 200 and "[DONE]" not in events
    assert "NPU timeout" in json.loads(events[-1])["error"]["message"]
    assert svc.health()["state"] == "ready" and "NPU timeout" in svc.health()["error"]


def test_engine_in_unknown_state_is_unloaded_and_reloaded(srv, svc):
    """A generation that leaves the NPU engine broken drops the model; the next
    request loads it again instead of reusing the engine."""
    class Broken(Exception):
        pass

    def fail(*a, **k):
        svc.llm.broken = True
        raise Broken("NPU dispatch returned ERT_CMD_STATE_TIMEOUT")
    first = svc.llm
    first.generate = fail
    status, text, _ = chat(srv)
    assert status == 500 and "ERT_CMD_STATE_TIMEOUT" in json.loads(text)["error"]["message"]
    assert svc.llm is None and svc.health()["state"] == "error"
    assert "reloads on the next request" in svc.health()["error"]
    status, _, _ = chat(srv)
    assert status == 200 and svc.llm is not None and svc.llm is not first


def test_stats_report_devices_and_phase_calls(srv, svc):
    svc.llm.devices = {"prefill": "npu+cpu", "decoder": "npu", "lm_head": "cpu"}
    status, text, _ = chat(srv)
    body = json.loads(text)
    stats = body["x_xdna1_stats"]
    assert stats["devices"]["prefill"] == "npu+cpu"
    assert "phase_calls" in stats and "phase_detail_ms" in stats


def test_empty_prompt_is_400(srv):
    status, text, _ = post(srv, "/v1/completions", {"prompt": [""]})
    assert status == 400


def test_prompt_error_from_model_is_400(srv):
    """A prompt that tokenizes to nothing (PromptError) is a client error."""
    svc_run = Service("npu+cpu", server.DEFAULT_MODEL, factory=FakeLLM)
    svc_run.load_initial()
    with pytest.raises(APIError) as e:
        svc_run.run(DEFAULT, "", {}, [], lambda d: None)
    assert e.value.status == 400


# -- concurrency ------------------------------------------------------------------
def test_switch_right_after_generation_keeps_the_response_consistent(svc):
    """A model switch that grabs the lock the moment a generation releases it
    must not break that generation's response (EXT-002)."""
    other = next(m for m in IDS if m != svc.model_id)
    released = threading.Event()
    real = svc.lock

    class Barrier:
        def __enter__(self):
            return real.__enter__()

        def __exit__(self, *a):
            real.__exit__(*a)
            released.set()
            svc._load(IDS[other])        # the next holder switches before run() builds its stats
            return False

        def locked(self):
            return real.locked()

    svc.lock = Barrier()
    _, _, _, stats = svc.run(DEFAULT, [{"role": "user", "content": "x"}], {}, [], lambda d: None)
    svc.lock = real
    assert released.is_set() and svc.model_id == other
    assert stats["context_length"] == 2048


def test_model_card_during_switch(svc):
    svc.llm = None                      # mid-switch: nothing loaded yet
    cards = [svc.model_card(m) for m in IDS]
    assert all("context_length" in c for c in cards)


def test_queue_limit(svc, monkeypatch):
    monkeypatch.setattr(server, "MAX_WAITING", 0)
    svc.waiting = 1
    with pytest.raises(APIError) as e:
        svc.run(DEFAULT, [{"role": "user", "content": "x"}], {}, [], lambda d: None)
    assert e.value.status == 503


# -- model / placement / context preflight (EXT-014, EXT-019) ---------------------------------
def test_service_rejects_zero_and_false_context():
    for bad in (0, False, -32, 96):
        with pytest.raises(ValueError):
            Service("npu+cpu", server.DEFAULT_MODEL, context=bad, factory=FakeLLM)


def test_moe_is_not_offered_or_loaded_on_the_cpu():
    with pytest.raises(ValueError, match="NPU only"):
        Service("cpu", "qwen3-30b-a3b", factory=FakeLLM)
    svc = Service("cpu", server.DEFAULT_MODEL, factory=FakeLLM)
    assert server.model_id("qwen3-30b-a3b") not in svc.ids
    assert server.model_id("qwen3-30b-a3b") in Service("npu+cpu", server.DEFAULT_MODEL, factory=FakeLLM).ids


def test_smol_rejects_moe_on_cpu_before_loading(monkeypatch):
    import smol
    monkeypatch.setattr(smol, "ROOT", Path("/nonexistent"))   # no weights may be touched
    with pytest.raises(ValueError, match="NPU only"):
        smol.SmolLM("cpu", model="qwen3-30b-a3b")


def test_unsupported_load_keeps_the_current_model(svc):
    before = svc.model_id
    svc.placement = "cpu"                       # as if the running placement cannot run it
    with pytest.raises(ValueError):
        svc._load("qwen3-30b-a3b")
    assert svc.model_id == before and svc.llm is not None
