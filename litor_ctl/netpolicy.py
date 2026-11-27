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
GIVE_UP_S = 300.0
WAIT_LINE_AFTER_S = 5.0
WAIT_LINE_EVERY_S = 10.0
HOST_MEMORY_S = 600.0
REFUSED_NOTE_S = 6 * 3600.0
REFUSED_NOTE_NAME = "refused-hosts.json"
RETRY_HTTP = (408, 429, 500, 502, 503, 504)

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

HOSTS = HostMemory()

def refused(exc: BaseException | None) -> bool:
    seen = 0
    while isinstance(exc, urllib.error.URLError) and isinstance(getattr(exc, "reason", None), BaseException) and seen < 4:
        exc = exc.reason
        seen += 1
    return isinstance(exc, ConnectionRefusedError)

REFUSALS = RefusalNote()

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

