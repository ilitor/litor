from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

MARKER_PREFIX = "last-run-"
JOURNAL_WAIT_S = 5

OOMD_WORDS = ("[litor] Last time, this computer's memory guard (systemd-oomd) ended Litor: it stops a program when memory has "
              "been under strain for 20 seconds, and loading a large model can do that. Litor now frees memory before the load and pauses it for a few seconds when memory gets tight. "
              "If it happens again: close other programs (a web browser uses a lot of memory) and start again, "
              "or start Litor from a text console or over ssh, which the memory guard does not watch.")
UNCLEAN_WORDS = ("[litor] Last time, Litor did not end normally (the window was closed hard, the power went off, or the computer ran out of memory). "
                 "Your files are fine and this start goes on as usual. If it stops again while loading, close other programs and start again.")

def wants(argv=None) -> bool:
    args = list(sys.argv[1:] if argv is None else argv)
    for i, a in enumerate(args):
        if a == "--engine" and i + 1 < len(args):
            return args[i + 1] == "litor"
        if a == "--engine=litor":
            return True
    return False

def marker_path(profile: str | None = None, state_base: Path | None = None) -> Path:
    if state_base is None:
        from litor_ctl import paths
        state_base = paths.state_base()
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in (profile or "server"))[:80]
    return Path(state_base) / f"{MARKER_PREFIX}{safe}.json"

def _token(pid: int) -> str | None:
    try:
        from litor_ctl import procs
        return procs.start_token(pid)
    except Exception:
        return None

def _gone(marker: dict) -> bool:
    pid = marker.get("pid")
    if type(pid) is not int or pid <= 0:
        return True
    token = _token(pid)
    return token is None or token != marker.get("token")

def oomd_killed_since(epoch: float, run=subprocess.run) -> bool:
    try:
        done = run(["journalctl", "--user", "--no-pager", "-q", "-o", "cat", "--since", f"@{int(epoch) - 5}"],
                   capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=JOURNAL_WAIT_S, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0 and any("systemd-oomd killed" in line for line in (done.stdout or "").splitlines())

def previous_end_words(marker: dict | None, *, journal=oomd_killed_since) -> str:
    if not isinstance(marker, dict) or not _gone(marker):
        return ""
    started = marker.get("started")
    if isinstance(started, (int, float)) and journal(float(started)):
        return OOMD_WORDS
    return UNCLEAN_WORDS

def begin(profile: str | None = None, *, state_base: Path | None = None, say=None, journal=oomd_killed_since) -> Path | None:
    try:
        if not sys.platform.startswith("linux") or os.environ.get("LITOR_LASTRUN") == "0":
            return None
        path = marker_path(profile, state_base)
        old = None
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = None
        if isinstance(old, dict) and not _gone(old):
            return None
        words = previous_end_words(old, journal=journal)
        if words:
            (say or (lambda text: print(text, flush=True)))(words)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"pid": os.getpid(), "token": _token(os.getpid()), "started": time.time(), "profile": profile}), encoding="utf-8")
        os.replace(tmp, path)
        return path
    except Exception:
        return None

def end(path: Path | None) -> None:
    if path is None:
        return
    try:
        marker = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(marker, dict) and marker.get("pid") == os.getpid():
            Path(path).unlink(missing_ok=True)
    except (OSError, ValueError):
        pass
