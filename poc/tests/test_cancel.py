"""Cancelling requests (ASTRA-005) without hardware: the token and the
closed-connection probe, the MoE prefill scheduler stopping between
dispatches, SmolLM.generate keeping exactly the computed K/V prefix, and the
server cancelling a request that waits for the model, one that is still
reading its prompt (client gone) and one that is streaming (POST
/v1/x/cancel)."""

import json
import socket
import threading
import time

import pytest

import pf_schedule
import server
from cancel import Cancelled, CancelToken, client_gone
from server import Service, make_handler
from smol import Stats
from test_runtime_paths import cpu_model, fake_batch
from test_server import DEFAULT, FakeLLM, post


class AfterN:
    """A token that fires at its n-th check."""

    def __init__(self, n):
        self.n, self.k = n, 0

    def check(self):
        self.k += 1
        if self.k >= self.n:
            raise Cancelled("test")


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            return False
        time.sleep(0.01)
    return True


# -- the token ---------------------------------------------------------------------
def test_client_gone_sees_only_a_closed_peer():
    a, b = socket.socketpair()
    try:
        assert not client_gone(a)                       # connected, nothing sent
        b.sendall(b"GET")                               # a pipelined request: still there
        assert not client_gone(a)
        a.recv(3)
        b.close()
        assert client_gone(a)
    finally:
        a.close()


def test_token_cancels_and_leaves_the_lock_queue():
    t = CancelToken()
    t.check()                                           # not cancelled: nothing happens
    lock = threading.Lock()
    lock.acquire()
    threading.Timer(0.1, t.cancel, ["cancelled by request"]).start()
    with pytest.raises(Cancelled, match="by request"):
        t.acquire(lock, poll=0.02)
    assert t.explicit and isinstance(Cancelled(), ConnectionError)
    lock.release()
    a, b = socket.socketpair()
    gone = CancelToken(sock=a)
    assert not gone.cancelled
    b.close()
    time.sleep(0.06)                                    # (probed at most every 50 ms)
    assert gone.cancelled and not gone.explicit and gone.reason == "client disconnected"
    a.close()


# -- MoE prefill scheduler ---------------------------------------------------------------
def test_schedule_stops_between_dispatches_after_the_run_in_flight():
    log, waited, closed = [], [], []

    def make(i, lane):
        def gen():
            try:
                yield from fake_batch(i, lane, log, layers=4)
            finally:
                closed.append(i)
        return gen()

    def wait(run):
        waited.append(run.name)
    timing = {}
    with pytest.raises(Cancelled):
        pf_schedule.schedule(4, ["L0", "L1"], make, wait, timing, cancel=AfterN(4))
    launched = [e[1:] for e in log if e[0] == "launch"]
    assert launched and set(launched) <= set(waited)    # the dispatch in flight finished
    assert len(launched) < 16 and sorted(set(closed)) == [0, 1] and timing["clean"]


# -- SmolLM.generate: the prefix cache after a cancel ------------------------------------
def test_cancel_in_the_prompt_keeps_the_prefilled_prefix():
    m = cpu_model()
    ids = m.encode("Hello")
    with pytest.raises(Cancelled):
        m.generate("Hello", max_new=4, repetition_penalty=1.0, cancel=AfterN(3))
    # checks: start, position 0, position 1 (fires) -> only position 0 computed
    assert m._cached == ids[:1]
    m.cpu.calls.clear()
    text, st = m.generate("Hello", max_new=4, repetition_penalty=1.0)
    assert text == "A" and st.cached_tokens == 1 and m.cpu.calls[0] == 1   # resumes after it


def test_cancel_while_decoding_keeps_the_prompt():
    m = cpu_model()
    ids = m.encode("Hello")
    with pytest.raises(Cancelled):
        # start + 4 prompt positions + first decode step, fires before the second
        m.generate("Hello", max_new=4, repetition_penalty=1.0, cancel=AfterN(7))
    assert m._cached == ids                             # every prompt position computed
    _, st = m.generate("Hello", max_new=4, repetition_penalty=1.0)
    assert st.cached_tokens == len(ids) - 1


def test_cancel_before_anything_keeps_the_old_prefix():
    m = cpu_model()
    m.generate("Hello", max_new=4, repetition_penalty=1.0)
    before = list(m._cached)
    with pytest.raises(Cancelled):
        m.generate("Help me", max_new=4, repetition_penalty=1.0, cancel=AfterN(1))
    assert m._cached == before[:3]                      # the shared "Hel" is still valid


# -- the server -------------------------------------------------------------------------
class SlowLLM(FakeLLM):
    """A prompt that takes ``prefill_steps`` x 10 ms, then one piece per 20 ms;
    checks the cancel token at each step like SmolLM does."""
    prefill_steps, pieces = 0, 20
    started = None
    reason = None
    emitted = 0

    def generate(self, prompt, on_text=None, max_new=64, cancel=None, **_):
        cls = type(self)
        cls.started.set()
        st = Stats(prompt_tokens=3)
        try:
            for _ in range(cls.prefill_steps):
                if cancel is not None:
                    cancel.check()
                time.sleep(0.01)
            for i in range(cls.pieces):
                if cancel is not None:
                    cancel.check()
                time.sleep(0.02)
                cls.emitted += 1
                st.new_tokens += 1
                if on_text and on_text(f"t{i} "):
                    break
        except Cancelled as e:
            cls.reason = str(e)
            raise
        st.finish_reason = "length"
        return "", st


@pytest.fixture
def slow():
    SlowLLM.prefill_steps, SlowLLM.pieces = 0, 20
    SlowLLM.started = threading.Event()
    FakeLLM.script, FakeLLM.fail_load = ["Hel", "lo"], False
    s = Service("npu+cpu", server.DEFAULT_MODEL, factory=SlowLLM)
    s.load_initial()                                    # (runs a warm-up generate)
    SlowLLM.started, SlowLLM.reason, SlowLLM.emitted = threading.Event(), None, 0
    srv = server.Server(("127.0.0.1", 0), make_handler(s, None))
    port = srv.server_address[1]
    srv.RequestHandlerClass = make_handler(s, None, None, [], ("127.0.0.1", port))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield s, port
    srv.shutdown()
    srv.server_close()


def in_thread(fn, *args, **kw):
    out = {}
    t = threading.Thread(target=lambda: out.update(r=fn(*args, **kw)), daemon=True)
    t.start()
    return t, out


def chat_body(**kw):
    return {"model": DEFAULT, "messages": [{"role": "user", "content": "hi"}], **kw}


def test_cancel_while_waiting_for_the_model(slow):
    svc, port = slow
    svc.lock.acquire()                                  # another request holds the model
    try:
        t, out = in_thread(post, port, "/v1/chat/completions", chat_body(x_request_id="q-1"))
        assert wait_for(lambda: "q-1" in svc._requests and svc.waiting == 1)
        status, text, _ = post(port, "/v1/x/cancel", {"id": "q-1"})
        assert status == 200 and json.loads(text) == {"id": "q-1", "cancelled": True}
        t.join(3)
        assert not t.is_alive() and out["r"][0] == 499 and "cancelled" in out["r"][1]
        assert svc.waiting == 0 and "q-1" not in svc._requests and not SlowLLM.started.is_set()
    finally:
        svc.lock.release()


def test_client_gone_during_the_prompt_frees_the_model(slow):
    svc, port = slow
    SlowLLM.prefill_steps = 1000                        # ~10 s of "prefill"
    body = json.dumps(chat_body(stream=True)).encode()
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n"
              b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % (port, len(body)) + body)
    assert SlowLLM.started.wait(3)
    t0 = time.monotonic()
    s.close()                                           # the Stop button aborts the fetch
    assert wait_for(lambda: SlowLLM.reason is not None, 3)
    assert SlowLLM.reason == "client disconnected" and time.monotonic() - t0 < 1.0
    assert wait_for(lambda: not svc.lock.locked(), 2)   # the next request does not wait
    SlowLLM.prefill_steps = 0
    status, text, _ = post(port, "/v1/chat/completions", chat_body(max_tokens=2))
    assert status == 200, text


def test_cancel_by_id_ends_a_stream_with_an_error_event(slow):
    svc, port = slow
    SlowLLM.pieces = 500                                # ~10 s of tokens
    t, out = in_thread(post, port, "/v1/chat/completions", chat_body(stream=True, x_request_id="s-1"))
    assert wait_for(lambda: SlowLLM.emitted >= 3)
    assert json.loads(post(port, "/v1/x/cancel", {"id": "s-1"})[1])["cancelled"]
    t.join(3)
    status, text, _ = out["r"]
    assert status == 200 and '"type": "cancelled"' in text and "[DONE]" not in text
    assert SlowLLM.reason == "cancelled by request" and SlowLLM.emitted < 50
    assert json.loads(post(port, "/v1/x/cancel", {"id": "s-1"})[1])["cancelled"] is False   # gone


def test_cancel_ids_are_validated(slow):
    svc, port = slow
    assert post(port, "/v1/x/cancel", {"id": "a b"})[0] == 400
    assert post(port, "/v1/x/cancel", {})[0] == 400
    assert post(port, "/v1/chat/completions", chat_body(x_request_id=7))[0] == 400
    svc.lock.acquire()
    try:
        t, out = in_thread(post, port, "/v1/chat/completions", chat_body(x_request_id="dup"))
        assert wait_for(lambda: "dup" in svc._requests)
        assert post(port, "/v1/chat/completions", chat_body(x_request_id="dup"))[0] == 409
        post(port, "/v1/x/cancel", {"id": "dup"})
        t.join(3)
    finally:
        svc.lock.release()


