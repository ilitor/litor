from __future__ import annotations

import hashlib
import http.client
import ipaddress
import os
import re
import shutil
import threading
import time
import email.utils
import datetime as _dt
import errno
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from litor_ctl import netpolicy
from litor_ctl import tls

tls.install()

CHUNK = 1 << 20
WAITED_S = 0.002

_DEST_ERRNOS = {e for e in (errno.ENOSPC, getattr(errno, "EDQUOT", None), errno.EROFS, errno.EACCES, errno.EPERM) if e is not None}
_DEST_OPEN_ERRORS = (PermissionError, IsADirectoryError, NotADirectoryError, FileNotFoundError)

def _destination(exc: BaseException) -> BaseException:
    exc.litor_destination = True
    return exc

NO_ROOM_WORDS = {
    "full": "The drive that holds {folder} is full, so {what} stopped downloading after {got} of {size}. It needs about {need} more there{free}. "
            "Free up space on that drive, then try again; {kept}.",
    "free": " ({free} is free now)",
    "quota": "Your storage quota on the drive that holds {folder} is used up, so {what} stopped downloading after {got} of {size}. It needs about "
             "{need} more there. Delete files you no longer need, or ask whoever looks after this computer for a larger quota, then try again; "
             "{kept}.",
    "read_only": "The drive that holds {folder} can only be read right now, not written, so {what} could not be saved there. Restart the computer "
                 "and try again; if the drive stays read-only, check it for errors. {kept_cap}.",
    "kept": "the part already downloaded is kept and the next try continues from there",
    "none_kept": "nothing was saved yet",
}

def _size_words(n: int) -> str:
    if n <= 0:
        return "0 MB"
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{max(1, round(n / 1e6))} MB"

def _no_room_kind(exc: BaseException) -> str | None:
    if not isinstance(exc, OSError):
        return None
    if exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) in (112, 39):
        return "full"
    if getattr(errno, "EDQUOT", None) is not None and exc.errno == errno.EDQUOT:
        return "quota"
    if exc.errno == errno.EROFS:
        return "read_only"
    return None

def no_room_words(exc: BaseException, partial: Path, got: int, size: int, what: str, location: str = "") -> str | None:
    kind = _no_room_kind(exc)
    if kind is None:
        return None
    folder = str(Path(partial).parent)
    if not what or what == "the download":
        name = urllib.parse.urlparse(location).path.rsplit("/", 1)[-1] if location else ""
        what = f"the file {name}" if name else "the download"
    free = ""
    if kind == "full":
        try:
            free = NO_ROOM_WORDS["free"].format(free=_size_words(shutil.disk_usage(folder).free))
        except (OSError, ValueError):
            free = ""
    kept = NO_ROOM_WORDS["kept" if got > 0 else "none_kept"]
    said = NO_ROOM_WORDS[kind].format(folder=folder, what=what, got=_size_words(got), size=_size_words(size),
                                      need=_size_words(max(0, size - got)), free=free, kept=kept, kept_cap=kept[:1].upper() + kept[1:])
    return f"{said}\n({type(exc).__name__}: {exc})"

SMALL_LIMIT = 8 << 20
ENV_ALLOW_HTTP = "LITOR_UPDATE_ALLOW_HTTP"

class TransferError(RuntimeError):

    def __init__(self, message: str, *, resumable: bool = False):
        super().__init__(message)
        self.resumable = resumable

class ChecksumMismatch(TransferError):
    pass

class Unreachable(TransferError):

    def __init__(self, failure: "netpolicy.NetFailure", what: str = "the download", resumable: bool = False):
        super().__init__(failure.headline(what) + " " + failure.next_step(), resumable=resumable)
        self.failure, self.what = failure, what

class Interrupted(TransferError):
    pass

class Cancelled(TransferError):

    def __init__(self, message: str = "cancelled"):
        super().__init__(message, resumable=True)

def _is_loopback(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False

def kind_of(source: str) -> str:
    parsed = urllib.parse.urlparse(source)
    if len(parsed.scheme) == 1:
        return "path"
    if parsed.scheme in ("http", "https", "file"):
        return parsed.scheme
    if parsed.scheme:
        raise TransferError(f"the update source scheme {parsed.scheme!r} is not supported (https, a loopback http, file or a folder)")
    return "path"

def check_url_policy(url: str, environ=None) -> None:
    environ = os.environ if environ is None else environ
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https":
        return
    if parsed.scheme == "http":
        if _is_loopback(parsed.hostname or "") or environ.get(ENV_ALLOW_HTTP) == "1":
            return
        raise TransferError(f"{url} is plain http; updates are fetched over https (a loopback address is the only exception)")
    raise TransferError(f"{url} is not an https address")

def _local_path(source: str) -> Path:
    if source.startswith("file:"):
        parsed = urllib.parse.urlparse(source)
        path = urllib.request.url2pathname(parsed.path)
        if os.name == "nt" and path.startswith(("/", "\\")) and len(path) > 2 and path[2] == ":":
            path = path[1:]
        return Path(path)
    return Path(source)

def base_of(source: str) -> str:
    kind = kind_of(source)
    if kind in ("http", "https"):
        return source.rsplit("/", 1)[0] + "/"
    path = _local_path(source)
    return str(path.parent if path.suffix else path)

def resolve_ref(base: str, ref: str, environ=None) -> str:
    if not isinstance(ref, str) or not ref or "\0" in ref or "\\" in ref:
        raise TransferError(f"the feed contains an unusable file reference {ref!r}")
    parsed = urllib.parse.urlparse(ref)
    kind = kind_of(base)
    if parsed.scheme:
        if kind in ("path", "file"):
            raise TransferError(f"the local feed refers to a remote address ({ref}); a local feed may only name files inside its own folder")
        check_url_policy(ref, environ)
        return ref
    if ref.startswith("/") or ".." in ref.split("/"):
        raise TransferError(f"the feed reference {ref!r} leaves the feed's own location")
    if kind in ("http", "https"):
        return urllib.parse.urljoin(base if base.endswith("/") else base + "/", ref)
    root = _local_path(base).resolve()
    target = (root / ref).resolve()
    if root != target and root not in target.parents:
        raise TransferError(f"the feed reference {ref!r} leaves the feed's own folder")
    return str(target)

class _PolicyRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url_policy(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)

_opener = netpolicy.build_opener(_PolicyRedirects)
_USER_AGENT = "litor-updater/1"

_SERVER_DATE: list = []

def server_date():
    return _SERVER_DATE[-1] if _SERVER_DATE else None

def _remember_date(response) -> None:
    try:
        parsed = email.utils.parsedate_to_datetime(response.headers.get("Date") or "")
        if parsed is not None:
            _SERVER_DATE[:] = [parsed if parsed.tzinfo else parsed.replace(tzinfo=_dt.timezone.utc)]
    except (TypeError, ValueError):
        pass

FIRST_TRY_SECONDS = 12.0

def _open_small(request, timeout: float, limit: int) -> bytes:
    with _opener.open(request, timeout=timeout) as response:
        _remember_date(response)
        return response.read(limit + 1)

def read_small(location: str, *, limit: int = SMALL_LIMIT, timeout: float = 30, say=None, automatic: bool = False) -> bytes:
    kind = kind_of(location)
    _SERVER_DATE.clear()
    try:
        if kind in ("http", "https"):
            check_url_policy(location)
            request = urllib.request.Request(location, headers={"User-Agent": _USER_AGENT, "Cache-Control": "no-cache"})
            try:
                def attempt(req, timeout):
                    _SERVER_DATE.clear()
                    return _open_small(req, timeout, limit)
                data = netpolicy.open_url(attempt, request, limits=(min(timeout, FIRST_TRY_SECONDS), timeout), say=say,
                                        automatic=automatic)
            except netpolicy.NetFailure as failure:
                raise Unreachable(failure, "the update feed") from None
        else:
            path = _local_path(location)
            if path.stat().st_size > limit:
                raise TransferError(f"{location} is larger than {limit} bytes")
            data = path.read_bytes()
    except TransferError:
        raise
    except urllib.error.HTTPError as exc:
        raise TransferError(f"the update server answered {exc.code} for {location}") from None
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        reason = getattr(exc, "reason", exc)
        hint = ""
        if tls.is_certificate_error(exc):
            raise TransferError(tls.explain(tls.host_of(location))) from None
        raise TransferError(f"could not read {location} ({type(exc).__name__}: {reason}){hint}") from None
    if len(data) > limit:
        raise TransferError(f"{location} is larger than {limit} bytes")
    return data

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()

def download(location: str, partial: Path, *, size: int, sha256: str,
             progress: Callable[[int, int], None] | None = None,
             cancel: threading.Event | None = None, timeout: float = 60, what: str | None = None,
             say: Callable[[str], None] | None = None) -> Path:
    partial = Path(partial)
    partial.parent.mkdir(parents=True, exist_ok=True)
    have = partial.stat().st_size if partial.exists() else 0
    if have > size:
        partial.unlink()
        have = 0
    if have < size:
        what = what or "the download"
        clock = netpolicy.StallClock()
        first = True
        while True:
            have = partial.stat().st_size if partial.exists() else 0
            clock.progress(have)
            try:
                _transfer(location, partial, have, size, progress, cancel, timeout, first=first, what=what, say=say)
                got = partial.stat().st_size if partial.exists() else 0
                if got >= size or kind_of(location) not in ("http", "https") or got <= have:
                    break

            except Unreachable:
                if first:
                    raise
            except Interrupted:
                pass
            first = False
            now = partial.stat().st_size if partial.exists() else 0
            clock.progress(now)
            if clock.expired():
                words = clock.words(what, now, size)
                raise TransferError(f"{words[0]} {words[1]}", resumable=True) from None
            if (cancel or threading.Event()).wait(netpolicy.RETRY_GAP_S):
                raise Cancelled()
    elif progress:
        progress(size, size)
    final = partial.stat().st_size
    if final != size:
        raise TransferError(f"{location} delivered {final} of {size} bytes; the partial file is kept and the next try resumes it",
                            resumable=True)
    if sha256_file(partial) != sha256.lower():
        partial.unlink(missing_ok=True)
        raise ChecksumMismatch(f"{location} does not match the SHA-256 in the signed feed; the download was deleted")
    return partial

def _opener_for(stall: float):
    return _opener if stall == netpolicy.STALL_S else netpolicy.build_opener(_PolicyRedirects, stall=stall)

def _transfer(location, partial: Path, have: int, size: int, progress, cancel, timeout, *, first: bool = True, what: str = "the download",
              say=None) -> None:
    kind = kind_of(location)
    done = have
    try:
        if kind in ("http", "https"):
            check_url_policy(location)
            headers = {"User-Agent": _USER_AGENT}
            if have:
                headers["Range"] = f"bytes={have}-"
            request = urllib.request.Request(location, headers=headers)
            opener = _opener_for(float(timeout or netpolicy.STALL_S))
            try:
                answer = netpolicy.open_url(opener.open, request, say=say, check_memory=first)
            except netpolicy.NetFailure as failure:
                raise Unreachable(failure, what, resumable=True) from None
            with answer as response:
                if have and not _resumes_at(response, have, size):
                    if response.status == 206:
                        partial.unlink(missing_ok=True)
                        return _transfer(location, partial, 0, size, progress, cancel, timeout, first=first, what=what, say=say)
                    have = done = 0
                _copy(response, partial, "wb" if not have else "ab", done, size, progress, cancel)
        else:
            path = _local_path(location)
            try:
                opened = path.open("rb")
            except (FileNotFoundError, NotADirectoryError, IsADirectoryError, PermissionError) as exc:

                got = partial.stat().st_size if partial.exists() else 0
                raise TransferError(f"the download of {location} was interrupted after {got} of {size} bytes "
                                    f"({type(exc).__name__}: {exc}); the partial file is kept and the next try resumes it",
                                    resumable=True) from None
            with opened as source:
                source.seek(have)
                _copy(source, partial, "ab" if have else "wb", have, size, progress, cancel)
    except (Cancelled, Unreachable):
        raise
    except urllib.error.HTTPError as exc:
        if exc.code == 416:
            partial.unlink(missing_ok=True)
            raise TransferError(f"the server could not resume {location}; the partial file was removed, try again",
                                resumable=False) from None
        raise TransferError(f"the update server answered {exc.code} for {location}") from None
    except (urllib.error.URLError, OSError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
        if tls.is_certificate_error(exc):
            raise TransferError(tls.explain(tls.host_of(location)), resumable=True) from None
        got = partial.stat().st_size if partial.exists() else 0
        reason = getattr(exc, "reason", exc)
        said = (f"the download of {location} was interrupted after {got} of {size} bytes "
                f"({type(exc).__name__}: {reason}); the partial file is kept and the next try resumes it")
        if getattr(exc, "litor_destination", False):
            said = no_room_words(exc, partial, got, size, what, location) or said
            raise TransferError(said, resumable=True) from None
        raise Interrupted(said, resumable=True) from None

_CONTENT_RANGE = re.compile(r"\s*bytes (\d+)-(\d+)/(\d+|\*)\s*$")

def _resumes_at(response, have: int, size: int) -> bool:
    if response.status != 206:
        return False
    m = _CONTENT_RANGE.match(response.headers.get("Content-Range") or "")
    return bool(m) and int(m.group(1)) == have and (m.group(3) == "*" or int(m.group(3)) == size)

def _copy(source, partial: Path, mode: str, done: int, size: int, progress, cancel) -> None:
    read = getattr(source, "read1", None) or source.read
    try:
        opened = partial.open(mode)
    except _DEST_OPEN_ERRORS as exc:
        raise _destination(exc)
    except OSError as exc:
        if exc.errno in _DEST_ERRNOS or _no_room_kind(exc):
            raise _destination(exc)
        raise

    def put(out, data) -> None:
        try:
            out.write(data)
        except OSError as exc:
            if exc.errno in _DEST_ERRNOS:
                _destination(exc)
            raise

    source_failed = False
    try:
        with opened as out:
            while True:
                if cancel is not None and cancel.is_set():
                    out.flush()
                    raise Cancelled()
                gathered = bytearray()
                end = False
                try:
                    while len(gathered) < CHUNK:
                        began = time.monotonic()
                        piece = read(CHUNK - len(gathered))
                        if not piece:
                            end = True
                            break
                        gathered += piece
                        if time.monotonic() - began > WAITED_S:
                            break
                except BaseException:
                    source_failed = True
                    put(out, gathered)
                    raise
                if gathered:
                    if done + len(gathered) > size:
                        raise TransferError("the server sent more bytes than the feed says; the download was stopped")
                    put(out, gathered)
                    done += len(gathered)
                    if progress:
                        progress(done, size)
                if end:
                    break
            out.flush()
    except OSError as exc:
        if not source_failed and exc.errno in _DEST_ERRNOS:
            _destination(exc)
        raise
