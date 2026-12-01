from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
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

_CMD_BUILTINS = frozenset((
    "assoc call cd chdir cls copy date del dir echo endlocal erase exit for ftype goto if md mkdir mklink "
    "move path pause popd prompt pushd rd rem ren rename rmdir set setlocal shift start time title type "
    "ver verify vol").split())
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

def run_check(spec: CheckSpec, workdir: Path, env: dict[str, str] | None = None) -> CheckResult:
    started = time.time()
    if spec.command:
        try:
            proc = _run_shell(spec.command, str(workdir), spec.timeout_s, {**os.environ, **(env or {})})
        except subprocess.TimeoutExpired:
            return CheckResult(spec.id, spec.kind, "unknown",
                               detail=f"timed out after {spec.timeout_s:.0f}s",
                               duration_ms=int((time.time() - started) * 1000))
        except OSError as e:
            return CheckResult(spec.id, spec.kind, "unknown", detail=f"could not run: {e}")
        tail = lambda s: (s or "")[-2000:]
        if _shell_could_not_run(spec.command, proc.returncode, {**os.environ, **(env or {})}):

            return CheckResult(spec.id, spec.kind, "unknown",
                               detail=f"the check's command could not be run (shell exit "
                                      f"{proc.returncode}): {spec.command}",
                               exit_code=proc.returncode, stderr_tail=tail(proc.stderr),
                               duration_ms=int((time.time() - started) * 1000))
        outcome = "passed" if proc.returncode == 0 else "failed"
        return CheckResult(spec.id, spec.kind, outcome, exit_code=proc.returncode,
                           stdout_tail=tail(proc.stdout), stderr_tail=tail(proc.stderr),
                           duration_ms=int((time.time() - started) * 1000))

    target = workdir / spec.file
    if not target.exists():
        return CheckResult(spec.id, spec.kind, "failed", detail=f"{spec.file} is missing")
    digest = sha256_file(target)
    if spec.sha256 and digest != spec.sha256:
        return CheckResult(spec.id, spec.kind, "failed",
                           detail=f"{spec.file} digest {digest[:12]} does not match the expected "
                                  f"{spec.sha256[:12]}", sha256=digest)
    return CheckResult(spec.id, spec.kind, "passed", sha256=digest,
                       duration_ms=int((time.time() - started) * 1000))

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

@dataclass
class Checkpoint:
    id: str
    label: str
    path: str
    digest: str
    inventory: list[dict[str, Any]] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    parent: str | None = None
    created_at: float = field(default_factory=time.time)

@dataclass
class Attempt:
    index: int
    prompt: str
    path: str
    checkpoint: str | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)
    decision: str | None = None
    reason: str = ""
    created_at: float = field(default_factory=time.time)

class TimeSkipRun:

    def __init__(self, root: Path, workspace: Path, prompt: str,
                 checks: Sequence[CheckSpec], max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                 run_id: str | None = None, clock: Callable[[], float] = time.time) -> None:
        self.id = run_id or uuid.uuid4().hex
        self.root = root / self.id
        self.workspace = Path(workspace)
        self.prompt = prompt
        self.checks = list(checks)
        self.max_attempts = max(0, int(max_attempts))
        self.clock = clock
        self.state = "queued"
        self.started_at = self.clock()
        self.finished_at: float | None = None
        self.checkpoints: list[Checkpoint] = []
        self.attempts: list[Attempt] = []
        self.selected_checkpoint: str | None = None
        self.events: list[dict[str, Any]] = []
        self.error: str | None = None
        self.decision: dict[str, Any] | None = None
        self._cancel_requested = False
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def state_file(self) -> Path:
        return self.root / "run.json"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "workspace": str(self.workspace),
            "prompt": self.prompt,
            "state": self.state,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "max_attempts": self.max_attempts,
            "checks": [c.__dict__ for c in self.checks],
            "checkpoints": [c.__dict__ for c in self.checkpoints],
            "attempts": [a.__dict__ for a in self.attempts],
            "selected_checkpoint": self.selected_checkpoint,
            "events": self.events,
            "error": self.error,
            "decision": self.decision,
            "cancel_requested": self._cancel_requested,
        }

    def save(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        atomic.replace(tmp, self.state_file)

    @staticmethod
    def load(root: Path, run_id: str) -> dict[str, Any]:
        p = Path(root) / run_id / "run.json"
        if not p.exists():
            raise TimeSkipError(f"no Time-skip run {run_id}")
        return json.loads(p.read_text(encoding="utf-8"))

    def request_cancel(self) -> None:
        self._cancel_requested = True
        self.save()

    def _check_cancel(self) -> None:
        if self._cancel_requested:
            raise _Cancelled()

    def _enter(self, state: str, **extra: Any) -> None:
        if state not in STATES:
            raise TimeSkipError(f"unknown state {state!r}")
        self.state = state
        self.events.append({"seq": len(self.events), "at": self.clock(), "state": state, **extra})
        self.save()

    def checkpoint(self, label: str, source: Path | None = None, parent: str | None = None) -> Checkpoint:
        src = Path(source or (self.workspace if label == "baseline" else self.workspace))

        cp_id = f"cp{len(self.checkpoints) + 1}-{label}"
        dest = self.root / "checkpoints" / cp_id
        copy_tree(src, dest)
        items = inventory(dest)
        cp = Checkpoint(id=cp_id, label=label, path=str(dest), digest=inventory_digest(items),
                        inventory=items, parent=parent)
        self.checkpoints.append(cp)
        self.save()
        return cp

    def run(self, revise: Callable[[Path, str, int], str | None]) -> dict[str, Any]:
        try:
            self._enter("checkpointing")

            baseline_dir = self.root / "baseline"
            copy_tree(self.workspace, baseline_dir)
            baseline = self.checkpoint("baseline", source=baseline_dir)
            self.selected_checkpoint = baseline.id
            self._check_cancel()

            baseline.checks = [r.to_dict() for r in self._run_checks(baseline_dir)]
            self.save()
            self._check_cancel()

            for index in range(1, self.max_attempts + 1):
                self._check_cancel()
                self._enter("generating", attempt=index)
                attempt_dir = self.root / "candidates" / f"attempt{index}"
                copy_tree(self._source_of(self.selected_checkpoint), attempt_dir)
                note = revise(attempt_dir, self.prompt, index)
                attempt = Attempt(index=index, prompt=self.prompt, path=str(attempt_dir),
                                  checkpoint=self.selected_checkpoint,
                                  checks=[])
                if note:
                    attempt.reason = note
                self.attempts.append(attempt)
                self.save()
                self._check_cancel()

                self._enter("checking", attempt=index)
                attempt.checks = [r.to_dict() for r in self._run_checks(attempt_dir)]
                self.save()
                self._check_cancel()

                self._enter("decision", attempt=index)
                verdict, reason = self._decide(self._checks_of(self.selected_checkpoint), attempt.checks)
                attempt.decision = verdict
                attempt.reason = reason
                if verdict == "keep":
                    kept = self.checkpoint(f"attempt{index}", source=attempt_dir,
                                           parent=self.selected_checkpoint)
                    kept.checks = attempt.checks
                    self.selected_checkpoint = kept.id
                self.save()

            self.decision = self._final_decision()
            self._enter("completed")
            self.finished_at = self.clock()
            self.save()
            return self.to_dict()

        except _Cancelled:
            self.finished_at = self.clock()
            self.state = "cancelled"
            self.events.append({"seq": len(self.events), "at": self.clock(), "state": "cancelled"})
            self.save()
            return self.to_dict()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.finished_at = self.clock()
            self.state = "failed"
            self.events.append({"seq": len(self.events), "at": self.clock(), "state": "failed",
                                "error": self.error})
            self.save()
            return self.to_dict()

    def _source_of(self, checkpoint_id: str | None) -> Path:
        if checkpoint_id is None:
            raise TimeSkipError("no checkpoint is selected")
        for cp in self.checkpoints:
            if cp.id == checkpoint_id:
                return Path(cp.path)
        raise TimeSkipError(f"checkpoint {checkpoint_id} is not in this run")

    def _checks_of(self, checkpoint_id: str | None) -> dict[str, dict[str, Any]]:
        for cp in self.checkpoints:
            if cp.id == checkpoint_id:
                return {c["id"]: c for c in cp.checks}
        return {}

    def _run_checks(self, workdir: Path) -> list[CheckResult]:
        return [run_check(spec, workdir) for spec in self.checks]

    def _decide(self, previous: dict[str, dict[str, Any]],
                candidate: Sequence[dict[str, Any]]) -> tuple[str, str]:
        det = [c for c in candidate if c.get("kind") == "deterministic"]
        if not det:
            return "inconclusive", "no deterministic checks were declared, so nothing can justify a change"

        regressed = [c["id"] for c in det
                     if c["outcome"] == "failed" and previous.get(c["id"], {}).get("outcome") == "passed"]
        if regressed:
            return "reject", f"previously passing check(s) now fail: {', '.join(regressed)}"

        hard_failed = [c["id"] for c in det if c["outcome"] == "failed"]
        if hard_failed:
            return "reject", f"deterministic check(s) failed: {', '.join(hard_failed)}"

        unevaluated = [c["id"] for c in det if c["outcome"] in ("unknown", "error")]
        if unevaluated:
            return "inconclusive", f"check(s) could not be evaluated: {', '.join(unevaluated)}"

        improved = [c["id"] for c in det
                    if c["outcome"] == "passed" and previous.get(c["id"], {}).get("outcome") != "passed"]
        if not improved:
            return "inconclusive", ("every deterministic check already passed and none changed, so "
                                    "the evidence does not show an intended improvement")
        return "keep", f"every deterministic check passed; newly passing: {', '.join(improved)}"

    def _final_decision(self) -> dict[str, Any]:
        baseline = next((c for c in self.checkpoints if c.label == "baseline"), None)
        kept = next((c for c in self.checkpoints if c.id == self.selected_checkpoint), None)
        base_checks = {c["id"]: c["outcome"] for c in (baseline.checks if baseline else [])}
        kept_checks = {c["id"]: c["outcome"] for c in (kept.checks if kept else [])}
        regressions = sorted(k for k, v in base_checks.items()
                             if v == "passed" and kept_checks.get(k) == "failed")
        improvements = sorted(k for k, v in kept_checks.items()
                              if v == "passed" and base_checks.get(k) != "passed")
        if not self.attempts:
            outcome = "inconclusive"
            why = "no revision was attempted"
        elif any(a.decision == "reject" for a in self.attempts) and not improvements:
            outcome = "inconclusive"
            why = "every candidate was rejected; the retained version is the baseline"
        elif improvements and not regressions:
            outcome = "accepted"
            why = f"improved: {', '.join(improvements)}"
        elif improvements and regressions:
            outcome = "conflict"
            why = f"improved {', '.join(improvements)} but regressed {', '.join(regressions)}"
        else:
            outcome = "inconclusive"
            why = "no check changed outcome; the evidence does not justify a change"
        return {
            "outcome": outcome,
            "reason": why,
            "retained": self.selected_checkpoint,
            "baseline": baseline.id if baseline else None,
            "improvements": improvements,
            "regressions": regressions,
            "attempts": [{"index": a.index, "decision": a.decision, "reason": a.reason} for a in self.attempts],
            "checks": {"baseline": base_checks, "retained": kept_checks},
            "needs_user_review": outcome in ("inconclusive", "conflict"),
        }

    def apply(self, destination: Path | None = None, dry_run: bool = False,
              attempt: int | None = None) -> dict[str, Any]:
        dest = Path(destination or self.workspace)
        if attempt is None:
            kept = self._source_of(self.selected_checkpoint)
        else:
            chosen = next((a for a in self.attempts if a.index == attempt), None)
            if chosen is None or not Path(chosen.path).is_dir():
                raise TimeSkipError(f"this run has no revision attempt {attempt} to apply")
            kept = Path(chosen.path)
        baseline = next((c for c in self.checkpoints if c.label == "baseline"), None)
        if baseline is None:
            raise TimeSkipError("this run has no baseline to compare the destination against")

        current = inventory(dest)
        if inventory_digest(current) != baseline.digest:
            changed = _first_difference(baseline.inventory, current)
            return {"applied": False, "conflict": True,
                    "reason": "the destination changed since the run started; refusing to overwrite it",
                    "changed_path": changed}

        applied = [it["path"] for it in inventory(kept) if not _same_in(baseline.inventory, it)]
        removed = [it["path"] for it in baseline.inventory if not _exists_in(inventory(kept), it["path"])]
        if dry_run:
            return {"applied": False, "dry_run": True, "would_write": applied, "would_remove": removed}

        rollback = self.root / "rollback"
        copy_tree(dest, rollback)
        try:
            for rel in removed:
                target = dest / rel
                if target.exists():
                    target.unlink()
            for dirpath, _dirnames, filenames in os.walk(kept):
                rel = Path(dirpath).relative_to(kept)
                (dest / rel).mkdir(parents=True, exist_ok=True)
                for name in filenames:
                    shutil.copy2(Path(dirpath) / name, dest / rel / name, follow_symlinks=False)
        except Exception as e:
            copy_tree(rollback, dest)
            return {"applied": False, "rolled_back": True,
                    "reason": f"apply failed and was rolled back: {type(e).__name__}: {e}"}
        return {"applied": True, "wrote": applied, "removed": removed,
                "rollback": str(rollback),
                "checkpoint": self.selected_checkpoint if attempt is None else f"attempt{attempt}"}

    def restore_original(self, destination: Path | None = None) -> dict[str, Any]:
        dest = Path(destination or self.workspace)
        baseline = next((c for c in self.checkpoints if c.label == "baseline"), None)
        if baseline is None:
            raise TimeSkipError("this run has no baseline to restore")
        copy_tree(Path(baseline.path), dest)
        self.selected_checkpoint = baseline.id
        self.decision = self._final_decision() if self.decision else None
        self.save()
        return {"restored": True, "checkpoint": baseline.id}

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
