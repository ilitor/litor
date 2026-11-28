from __future__ import annotations

import errno
import http.client
import json
import re
import socket
import ssl
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

FIRST_CONNECT_S = 12.0
RETRY_CONNECT_S = 30.0
CONNECT_LIMITS = (FIRST_CONNECT_S, RETRY_CONNECT_S)
RETRY_GAP_S = 2.0
STALL_S = 60.0
GIVE_UP_S = 300.0
WAIT_LINE_AFTER_S = 5.0
WAIT_LINE_EVERY_S = 10.0
HOST_MEMORY_S = 600.0
REFUSED_NOTE_S = 6 * 3600.0
REFUSED_NOTE_NAME = "refused-hosts.json"
RETRY_HTTP = (408, 429, 500, 502, 503, 504)

WORDS = {
    "waiting": "Waiting for {host} to answer ({seconds} s so far)",
    "no_answer": "{host} did not answer within {seconds} seconds, so {what} could not be downloaded.",
    "offline": "This computer could not connect to {host} (it looks offline), so {what} could not be downloaded.",
    "again": "{host} did not answer a moment ago either, so {what} could not be downloaded.",
    "next": ("Check that this computer can open https://{host}, then run the same command again: what is already downloaded is kept. "
             "Models that are already on this computer still start without the internet."),
    "stalled": "No data arrived for {minutes} minutes, so the download of {what} stopped at {percent}%.",
    "stalled_next": "Run the same command again: it continues where it stopped.",
    "update_no_answer": ("{host} did not answer within {seconds} seconds, so the update check could not run. Check that this computer can open "
                         "https://{host}, then try again. Litor keeps working with what is installed."),

    "update_offline": "this computer could not connect to {host} (it looks offline), so the update check could not run. Litor keeps working with what is installed.",
    "update_again": "{host} did not answer a moment ago, so the update check was not tried again. Litor keeps working with what is installed.",
}

WAITING_RE = re.compile(r"^\s*Waiting for (?P<host>\S+) to answer \((?P<seconds>\d+) s so far\)")

def what_words(label: str | None, name: str | None = None) -> str:
    low = (label or "").lower()
    if not label:
        return "the model files"
    if "vision" in low or "picture" in low or "mmproj" in low:
        return "the picture reader"
    if "llama.cpp" in low:
        return "the tools that prepare models"
    if low.startswith(("the ", "a ")):
        return label
    if "engine" in low:
        return "the " + label
    return label

def host_of(url: str) -> str:
    try:
        return (urllib.parse.urlsplit(url).hostname or "").lower() or url
    except ValueError:
        return url

def kind(exc: BaseException | None) -> str:
    if exc is None:
        return "other"
    if isinstance(exc, urllib.error.HTTPError):
        return "http_retry" if exc.code in RETRY_HTTP else "http"
    from litor_ctl import tls
    if tls.is_certificate_error(exc):
        return "cert"
    seen = 0
    while isinstance(exc, urllib.error.URLError) and isinstance(getattr(exc, "reason", None), BaseException) and seen < 4:
        exc = exc.reason
        seen += 1
    if isinstance(exc, urllib.error.URLError):
        return "no_answer" if "timed out" in str(exc.reason).lower() else "other"
    if isinstance(exc, socket.gaierror) or isinstance(exc, ConnectionRefusedError):
        return "offline"
    if isinstance(exc, OSError) and exc.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN):
        return "offline"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "no_answer"
    if isinstance(exc, ssl.SSLError) and "timed out" in str(exc).lower():
        return "no_answer"
    if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, http.client.HTTPException)):
        return "retry"
    return "other"

class NetFailure(OSError):

    def __init__(self, host: str, kind_: str, cause: BaseException | None = None, seconds: float = 0.0):
        self.host, self.kind, self.cause, self.seconds = host, kind_, cause, seconds
        super().__init__(self.headline("the download"))

    def headline(self, what: str) -> str:
        key = {"offline": "offline", "again": "again"}.get(self.kind, "no_answer")
        return WORDS[key].format(host=self.host, what=what, seconds=max(1, int(round(self.seconds))))

    def next_step(self) -> str:
        return WORDS["next"].format(host=self.host)

    def detail(self) -> str:
        c = self.cause
        return f"{type(c).__name__}: {getattr(c, 'reason', c)}" if c is not None else ""

HOSTS = HostMemory()

def refused(exc: BaseException | None) -> bool:
    seen = 0
    while isinstance(exc, urllib.error.URLError) and isinstance(getattr(exc, "reason", None), BaseException) and seen < 4:
        exc = exc.reason
        seen += 1
    return isinstance(exc, ConnectionRefusedError)

REFUSALS = RefusalNote()

def _bounded_getaddrinfo(host: str, port: int, limit: float) -> list:
    box: dict = {}

    def look() -> None:
        try:
            box["infos"] = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        except BaseException as exc:
            box["error"] = exc
    t = threading.Thread(target=look, daemon=True, name=f"dns-{host}")
    t.start()
    t.join(limit)
    if t.is_alive():
        raise TimeoutError(f"no answer to the name lookup of {host} within {limit:.0f} s")
    if "error" in box:
        raise box["error"]
    return box["infos"]

def _numeric(timeout) -> float | None:
    return float(timeout) if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and timeout > 0 else None

class BoundedHTTPConnection(_Bounded, http.client.HTTPConnection):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._bounded_init()

class BoundedHTTPSConnection(_Bounded, http.client.HTTPSConnection):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._bounded_init()

def _handlers(stall: float):
    http_cls = type("StallHTTPConnection", (BoundedHTTPConnection,), {"stall": stall})
    https_cls = type("StallHTTPSConnection", (BoundedHTTPSConnection,), {"stall": stall})

    class Http(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(http_cls, req)

    class Https(urllib.request.HTTPSHandler):
        def https_open(self, req):
            kw = {"context": self._context}
            if sys.version_info < (3, 12) and hasattr(self, "_check_hostname"):
                kw["check_hostname"] = self._check_hostname
            return self.do_open(https_cls, req, **kw)
    return Http, Https

def build_opener(*handlers, stall: float | None = None) -> urllib.request.OpenerDirector:
    http_h, https_h = _handlers(STALL_S if stall is None else stall)
    return urllib.request.build_opener(http_h, https_h, *handlers)

_OPENER: urllib.request.OpenerDirector | None = None
_OPENER_LOCK = threading.Lock()

def urlopen(request, timeout=None):
    global _OPENER
    with _OPENER_LOCK:
        if _OPENER is None:
            _OPENER = build_opener()
        opener = _OPENER
    if timeout is None:
        return opener.open(request)
    return opener.open(request, timeout=timeout)

