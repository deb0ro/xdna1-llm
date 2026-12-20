"""Cancelling a running request (ASTRA-005).

A CancelToken goes with a request from the HTTP handler down to the safe
points of the work: waiting for the model lock, every decoded token, every
prompt token prefilled one by one, and the MoE prefill scheduler between NPU
dispatches (a dispatch already started is always finished first). It is
cancelled explicitly (POST /v1/x/cancel with the request's x_request_id) or
when the client's connection is found closed (the chat's Stop button aborts
the fetch); check() then raises Cancelled.
"""

import select
import socket
import threading
import time


class Cancelled(ConnectionAbortedError):
    """The request was cancelled; str() says why. (A ConnectionError, so code
    that already treats a vanished client as the end of a request does the
    same here.)"""


def client_gone(sock):
    """True when the peer has closed ``sock`` (readable with nothing to read).
    The request body is read before the work starts, so anything readable is
    either the close or a pipelined request (still connected)."""
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        if not readable:
            return False
        return sock.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):            # reset, or the socket is closed here
        return True


class CancelToken:
    """cancel(reason) from any thread; cancelled / check() at safe points.
    With ``sock`` the connection is probed at most every ``interval`` s."""

    def __init__(self, sock=None, interval=0.05):
        self._event = threading.Event()
        self.reason = None
        self.sock, self.interval, self._next = sock, interval, 0.0

    def cancel(self, reason="cancelled"):
        if not self._event.is_set():
            self.reason = reason
            self._event.set()

    @property
    def cancelled(self):
        if not self._event.is_set() and self.sock is not None:
            now = time.monotonic()
            if now >= self._next:
                self._next = now + self.interval
                if client_gone(self.sock):
                    self.cancel("client disconnected")
        return self._event.is_set()

    @property
    def explicit(self):
        """Cancelled by request (the client may still read the answer)."""
        return self._event.is_set() and self.reason != "client disconnected"

    def check(self):
        if self.cancelled:
            raise Cancelled(self.reason)

    def acquire(self, lock, poll=0.1):
        """lock.acquire(), giving up with Cancelled when the request is
        cancelled while it waits."""
        while not lock.acquire(timeout=poll):
            self.check()
        if self.cancelled:
            lock.release()
            raise Cancelled(self.reason)
