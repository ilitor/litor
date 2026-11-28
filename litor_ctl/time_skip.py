from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from litor_ctl import atomic

SCHEMA_VERSION = 1

PHASES = ("queued", "checkpointing", "generating", "checking", "decision", "completed")
TERMINAL = ("completed", "cancelled", "failed", "interrupted", "needs_user_review")

STATES = PHASES + TERMINAL

CHECK_OUTCOMES = ("passed", "failed", "unknown", "error")

DEFAULT_MAX_ATTEMPTS = 2

class TimeSkipError(RuntimeError):
    pass

@dataclass(frozen=True)
class CheckSpec:

    id: str
    command: str | None = None

    file: str | None = None

    sha256: str | None = None
    kind: str = "deterministic"
    description: str = ""
    timeout_s: float = 300.0

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "CheckSpec":
        if not isinstance(raw, dict) or not raw.get("id"):
            raise TimeSkipError("each check needs an id")
        kind = raw.get("kind", "deterministic")
        if kind not in ("deterministic", "advice"):
            raise TimeSkipError(f"check {raw['id']}: kind must be 'deterministic' or 'advice'")
        if not raw.get("command") and not raw.get("file"):
            raise TimeSkipError(f"check {raw['id']}: needs a command or a file")
        return CheckSpec(
            id=str(raw["id"]),
            command=raw.get("command"),
            file=raw.get("file"),
            sha256=raw.get("sha256"),
            kind=kind,
            description=str(raw.get("description") or ""),
            timeout_s=float(raw.get("timeout_s") or 300.0),
        )

@dataclass
class CheckResult:
    id: str
    kind: str
    outcome: str
    detail: str = ""
    exit_code: int | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""
    sha256: str | None = None
    duration_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in ("", None) or k in ("id", "kind", "outcome")}

CMD_NOT_FOUND = 9009

_CMD_OPERATORS = set("&|<>^%")

def _shell_could_not_run(command: str, returncode: int, env: dict[str, str]) -> bool:
    if os.name != "nt":
        return returncode in (126, 127)
    if returncode == CMD_NOT_FOUND:
        return True
    if returncode != 1:
        return False
    text = command.strip()
    if not text or _CMD_OPERATORS & set(text):
        return False
    if text.startswith('"'):
        program = text[1:].split('"', 1)[0]
    else:
        program = text.split(None, 1)[0]
    if program.lower() in _CMD_BUILTINS:
        return False
    return shutil.which(program, path=env.get("PATH") or env.get("Path")) is None

def _run_shell(command: str, cwd: str, timeout: float, env: dict[str, str]) -> "subprocess.CompletedProcess[str]":
    if os.name != "nt":
        return subprocess.run(command, shell=True, cwd=cwd, capture_output=True, text=True, errors="replace",
                              timeout=timeout, env=env)
    with subprocess.Popen(command, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, errors="replace", env=env) as process:
        try:
            out, err = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
            process.communicate()
            raise
        return subprocess.CompletedProcess(command, process.returncode, out, err)

def summarise(results: Sequence[CheckResult]) -> dict[str, Any]:
    counts = {k: 0 for k in CHECK_OUTCOMES}
    for r in results:
        counts[r.outcome] = counts.get(r.outcome, 0) + 1
    return {"total": len(results), **counts}

def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()

def inventory(root: Path, ignore: Iterable[str] = (".git", "__pycache__", ".litor")) -> list[dict[str, Any]]:
    skip = set(ignore)
    out: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.is_symlink():
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            rel = p.relative_to(root).as_posix()
            out.append({"path": rel, "bytes": st.st_size, "sha256": sha256_file(p)})
    return out

def inventory_digest(items: Sequence[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(f"{it['path']}\0{it['bytes']}\0{it['sha256']}\n".encode())
    return h.hexdigest()

def copy_tree(src: Path, dst: Path, ignore: Iterable[str] = (".git", "__pycache__", ".litor")) -> None:
    skip = set(ignore)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if d not in skip]
        rel = Path(dirpath).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in filenames:
            s = Path(dirpath) / name
            if s.is_symlink():
                continue
            shutil.copy2(s, dst / rel / name, follow_symlinks=False)

class _Cancelled(Exception):
    pass

def _exists_in(items: Sequence[dict[str, Any]], path: str) -> bool:
    return any(i["path"] == path for i in items)

def _same_in(items: Sequence[dict[str, Any]], other: dict[str, Any]) -> bool:
    for i in items:
        if i["path"] == other["path"]:
            return i["sha256"] == other["sha256"] and i["bytes"] == other["bytes"]
    return False

def _first_difference(before: Sequence[dict[str, Any]], after: Sequence[dict[str, Any]]) -> str | None:
    b = {i["path"]: i["sha256"] for i in before}
    a = {i["path"]: i["sha256"] for i in after}
    for path in sorted(set(b) | set(a)):
        if b.get(path) != a.get(path):
            return path
    return None

class TimeSkipStore:

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[dict[str, Any]]:
        out = []
        for d in sorted(self.root.iterdir()):
            f = d / "run.json"
            if f.is_file():
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                out.append({k: data.get(k) for k in
                            ("id", "state", "workspace", "prompt", "started_at", "finished_at", "decision")})
        return out

    def get(self, run_id: str) -> dict[str, Any]:
        return TimeSkipRun.load(self.root, run_id)

    def load_checks(self, workspace: Path) -> list[CheckSpec]:
        path = Path(workspace) / ".litor" / "checks.json"
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw.get("checks") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise TimeSkipError(f"{path}: expected a list of checks")
        return [CheckSpec.from_dict(i) for i in items]
