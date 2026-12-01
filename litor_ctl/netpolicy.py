from __future__ import annotations

import errno
import http.client
import json
import re
import socket
import ssl
import sys
import threading
import time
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

class HostMemory:

    def __init__(self, clock: Callable[[], float] = time.monotonic, keep: float | None = None):
        self._clock, self._keep = clock, keep
        self._failed: dict[str, float] = {}
        self._lock = threading.Lock()

    def remember(self, host: str) -> None:
        with self._lock:
            self._failed[host] = self._clock()

    def forget(self, host: str | None = None) -> None:
        with self._lock:
            if host is None:
                self._failed.clear()
            else:
                self._failed.pop(host, None)

    def failed_recently(self, host: str) -> bool:
        keep = HOST_MEMORY_S if self._keep is None else self._keep
        with self._lock:
            at = self._failed.get(host)
            if at is None:
                return False
            if self._clock() - at >= keep:
                self._failed.pop(host, None)
                return False
            return True

HOSTS = HostMemory()

def refused(exc: BaseException | None) -> bool:
    seen = 0
    while isinstance(exc, urllib.error.URLError) and isinstance(getattr(exc, "reason", None), BaseException) and seen < 4:
        exc = exc.reason
        seen += 1
    return isinstance(exc, ConnectionRefusedError)

class RefusalNote:

    def __init__(self, path: Path | None = None, clock: Callable[[], float] = time.time, keep: float | None = None):
        self._path, self._clock, self._keep = path, clock, keep
        self._lock = threading.Lock()

    def path(self) -> Path:
        if self._path is not None:
            return Path(self._path)
        from litor_ctl import paths
        return paths.state_base() / "net" / REFUSED_NOTE_NAME

    def _load(self) -> dict[str, float]:
        try:
            data = json.loads(self.path().read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(k): float(v) for k, v in data.items() if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)}

    def _save(self, data: dict[str, float]) -> None:
        try:
            p = self.path()
            if not data:
                p.unlink(missing_ok=True)
                return
            p.parent.mkdir(parents=True, exist_ok=True)
            from litor_ctl import atomic
            atomic.write_text(p, json.dumps(data, sort_keys=True))
        except OSError:
            pass

    def refused_recently(self, key: str) -> bool:
        keep = REFUSED_NOTE_S if self._keep is None else self._keep
        with self._lock:
            at = self._load().get(key)
            return at is not None and 0 <= self._clock() - at < keep

    def remember(self, key: str) -> None:
        keep = REFUSED_NOTE_S if self._keep is None else self._keep
        with self._lock:
            now = self._clock()
            data = {k: v for k, v in self._load().items() if 0 <= now - v < keep}
            data[key] = now
            self._save(data)

    def forget(self, key: str) -> None:
        with self._lock:
            try:
                if not self.path().is_file():
                    return
            except OSError:
                return
            data = self._load()
            if key in data:
                data.pop(key)
                self._save(data)

REFUSALS = RefusalNote()

class WaitLine:

    def __init__(self, host: str, say: Callable[[str], None] | None, after: float | None = None, every: float | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.host, self.say, self.clock = host, say, clock
        self.after = WAIT_LINE_AFTER_S if after is None else after
        self.every = WAIT_LINE_EVERY_S if every is None else every
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.said = 0

    def _run(self) -> None:
        start = self.clock()
        if self._stop.wait(self.after):
            return
        while not self._stop.is_set():
            try:
                self.say(WORDS["waiting"].format(host=self.host, seconds=int(self.clock() - start)))
                self.said += 1
            except Exception:
                pass
            if self._stop.wait(self.every):
                return

    def __enter__(self) -> "WaitLine":
        if self.say is not None:
            self._thread = threading.Thread(target=self._run, daemon=True, name=f"wait-{self.host}")
            self._thread.start()
        return self

    def __exit__(self, *exc) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1.0)
        return False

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

def create_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None, *args, **kwargs):
    limit = _numeric(timeout)
    if limit is None:
        return socket.create_connection(address, timeout, source_address)
    deadline = time.monotonic() + limit
    host, port = address[0], address[1]
    infos = _bounded_getaddrinfo(host, port, limit)
    last: BaseException | None = None
    for af, socktype, proto, _canon, sa in infos:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        try:
            sock = socket.create_connection(sa[:2], left, source_address)
            sock.settimeout(max(0.05, deadline - time.monotonic()))
            return sock
        except OSError as exc:
            last = exc
    if last is not None and not isinstance(last, (TimeoutError, socket.timeout)):
        raise last
    raise TimeoutError(f"{host} did not accept a connection within {limit:.0f} s")

class _Bounded:
    stall: float = STALL_S

    def _bounded_init(self) -> None:
        self._create_connection = create_connection
        self._deadline = None

    def connect(self):
        limit = _numeric(self.timeout)
        self._deadline = time.monotonic() + limit if limit else None
        super().connect()
        if self._deadline is not None and self.sock is not None:
            self.sock.settimeout(max(0.05, self._deadline - time.monotonic()))

    def getresponse(self):
        sock = self.sock
        response = super().getresponse()
        if self._deadline is not None and sock is not None:
            try:
                sock.settimeout(self.stall)
            except OSError:
                pass
        return response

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

def open_url(open_fn: Callable, request, *, host: str | None = None, say: Callable[[str], None] | None = None,
             memory: HostMemory | None = None, limits: Iterable[float] | None = None, gap: float | None = None,
             sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic, check_memory: bool = True,
             wait_after: float | None = None, wait_every: float | None = None, automatic: bool = False,
             refusals: RefusalNote | None = None):
    url = getattr(request, "full_url", request)
    host = host or host_of(str(url))
    try:
        key = (urllib.parse.urlsplit(str(url)).netloc or host).lower()
    except ValueError:
        key = host
    memory = HOSTS if memory is None else memory
    if check_memory and memory.failed_recently(key):
        raise NetFailure(host, "again")
    refusals = REFUSALS if refusals is None else refusals
    if automatic and refusals.refused_recently(key):
        raise NetFailure(host, "offline")
    limits = tuple(CONNECT_LIMITS if limits is None else limits)

    full = len(limits) >= len(CONNECT_LIMITS) and all(a >= b for a, b in zip(limits, CONNECT_LIMITS))
    gap = RETRY_GAP_S if gap is None else gap
    start = clock()
    with WaitLine(host, say, wait_after, wait_every, clock):
        for i, limit in enumerate(limits):
            last = i + 1 >= len(limits)
            try:
                answer = open_fn(request, timeout=limit)
            except urllib.error.HTTPError as exc:
                if exc.code in RETRY_HTTP and not last:
                    try:
                        exc.close()
                    except Exception:
                        pass
                    sleep(gap)
                    continue
                refusals.forget(key)
                raise
            except (OSError, http.client.HTTPException) as exc:
                k = kind(exc)
                if k in ("no_answer", "retry") and not last:
                    sleep(gap)
                    continue
                if k in ("no_answer", "retry"):
                    if full:
                        memory.remember(key)
                    raise NetFailure(host, "no_answer", exc, clock() - start) from None
                if k == "offline":
                    if refused(exc):
                        refusals.remember(key)
                    raise NetFailure(host, "offline", exc, clock() - start) from None
                raise
            refusals.forget(key)
            return answer
    raise NetFailure(host, "no_answer", None, clock() - start)

class StallClock:

    def __init__(self, give_up: float | None = None, clock: Callable[[], float] = time.monotonic):
        self.give_up = GIVE_UP_S if give_up is None else give_up
        self.clock = clock
        self.have = -1
        self.since = clock()

    def progress(self, have: int) -> None:
        if have > self.have:
            self.have, self.since = have, self.clock()

    def idle(self) -> float:
        return self.clock() - self.since

    def expired(self) -> bool:
        return self.idle() >= self.give_up

    def words(self, what: str, have: int, total: int) -> tuple[str, str]:
        pct = int(100 * have // total) if total else 0
        return (WORDS["stalled"].format(minutes=max(1, int(self.give_up // 60)), what=what, percent=pct), WORDS["stalled_next"])
