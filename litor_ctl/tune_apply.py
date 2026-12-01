from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from litor_ctl import user_args
from litor_ctl import atomic as _atomic_mod

SCHEMA_VERSION = 1

class ApplyError(RuntimeError):

    def __init__(self, message: str, code: int = 6) -> None:
        super().__init__(message)
        self.code = code

def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()

def _atomic_write(path: Path, payload: bytes) -> None:
    descriptor, temp = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        _atomic_mod.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)

def args_to_argv(args: dict[str, Any]) -> list[str]:
    from litor_ctl.tuning import flag_argv
    out: list[str] = []
    for flag in sorted(args):
        value = args[flag]
        if value is None or value is False:
            continue
        if value is True:
            out.append(flag)
            continue
        out.extend(flag_argv(flag, value))
    return out

def find_config_files(root: Path, *, limit: int = 200) -> list[Path]:
    out: list[Path] = []
    for path in sorted(Path(root).rglob("litor-*.json")):
        if len(out) >= limit:
            break
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("args"), list):
            out.append(path)
    return out

def apply_args_to_config(config: dict[str, Any], argv: Sequence[str]) -> dict[str, Any]:
    candidate = json.loads(json.dumps(config))
    existing = list(candidate.get("args") or [])

    wanted: dict[str, list[str]] = {}
    i = 0
    while i < len(argv):
        flag = argv[i]
        value = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else None
        wanted[flag] = [flag] if value is None else [flag, value]
        i += 2 if value is not None else 1

    stripped: list[str] = []
    i = 0
    while i < len(existing):
        item = str(existing[i])
        if item in wanted:
            i += 2 if (i + 1 < len(existing) and not str(existing[i + 1]).startswith("--")) else 1
            continue
        stripped.append(existing[i])
        i += 1

    for flag in sorted(wanted):
        stripped.extend(wanted[flag])
    candidate["args"] = stripped

    if candidate.get(user_args.WRITTEN_KEY) is not None or candidate.get(user_args.USER_KEY):
        mine = user_args.capture(config)
        mine = user_args.flat([g for g in user_args.groups(mine) if user_args.flag_of(g) not in wanted])
        user_args.stamp(candidate, mine)
        if user_args.WRITTEN_KEY not in config:
            candidate.pop(user_args.WRITTEN_KEY, None)
    return candidate

@dataclass
class ApplyPlan:

    job_id: str
    config_path: Path
    before_args: list[str]
    after_args: list[str]
    added: list[str]
    removed: list[str]
    before_sha256: str
    after_sha256: str
    report_sha256: str
    reasons: list[str]

    @property
    def applicable(self) -> bool:
        return not self.reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "config_path": str(self.config_path),
            "before_args": self.before_args,
            "after_args": self.after_args,
            "added": self.added,
            "removed": self.removed,
            "before_sha256": self.before_sha256,
            "after_sha256": self.after_sha256,
            "report_sha256": self.report_sha256,
            "applicable": self.applicable,
            "reasons": self.reasons,
        }

def _diff(before: Sequence[str], after: Sequence[str]) -> tuple[list[str], list[str]]:
    def pairs(items: Sequence[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        i = 0
        while i < len(items):
            item = str(items[i])
            if item.startswith("--") and i + 1 < len(items) and not str(items[i + 1]).startswith("--"):
                out[item] = str(items[i + 1])
                i += 2
            else:
                out[item] = ""
                i += 1
        return out

    b, a = pairs(before), pairs(after)
    added = [f"{k} {v}".strip() for k, v in sorted(a.items()) if b.get(k) != v]
    removed = [f"{k} {v}".strip() for k, v in sorted(b.items()) if a.get(k) != v]
    return added, removed

def review_apply(*, job: dict[str, Any], config_path: Path,
                 current_identity: dict[str, Any] | None,
                 report_sha256: str | None = None) -> ApplyPlan:
    reasons: list[str] = []
    report = job.get("report") or {}
    job_id = str(job.get("id") or "")

    if job.get("state") != "completed":
        reasons.append(f"the sweep is {job.get('state')}, not completed; its result is not final")
    if not report.get("recommendation_available") or not report.get("recommendation"):
        reasons.append("the sweep recommended no change: " + str(report.get("reason") or "no reason recorded"))
    if report.get("drift_material"):
        drift = report.get("drift") or {}
        reasons.append(
            f"the machine drifted by {float(drift.get('relative', 0)) * 100:+.1f}% during the sweep, "
            "so the comparison does not support a change")
    if not config_path.exists():
        reasons.append(f"no run configuration at {config_path}")
        return ApplyPlan(job_id, config_path, [], [], [], [], "", "", "", reasons)

    source = config_path.read_bytes()
    before = json.loads(source.decode("utf-8"))
    before_args = [str(x) for x in (before.get("args") or [])]

    rec = report.get("recommendation") or {}
    argv = args_to_argv(rec.get("args") or {})
    if not argv:
        reasons.append("the recommendation carries no flags, so there is nothing to apply")

    candidate = apply_args_to_config(before, argv)
    after_args = [str(x) for x in candidate["args"]]
    added, removed = _diff(before_args, after_args)
    if not added and not removed:
        reasons.append("the configuration already carries this recommendation; nothing would change")

    if report_sha256 is not None and report_sha256 != _report_digest(job):
        reasons.append("the sweep report changed after review; review it again")

    if current_identity is not None:
        from litor_ctl import tune_history
        recorded = report.get("identity") or {}
        if not recorded:
            reasons.append("the sweep recorded no artifact identity, so it cannot be matched to what "
                           "is installed now")
        else:
            differences = tune_history.incomparable_reasons(recorded, current_identity)
            if differences:
                reasons.append("the sweep was measured against a different configuration: "
                               + ", ".join(differences))

    after_bytes = (json.dumps(candidate, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    return ApplyPlan(
        job_id=job_id, config_path=config_path, before_args=before_args, after_args=after_args,
        added=added, removed=removed, before_sha256=_sha256(source), after_sha256=_sha256(after_bytes),
        report_sha256=_report_digest(job), reasons=reasons)

def _report_digest(job: dict[str, Any]) -> str:
    body = json.dumps(job.get("report") or {}, sort_keys=True, separators=(",", ":"))
    return _sha256(body.encode("utf-8"))

def _application_dir(root: Path) -> Path:
    d = Path(root) / "applications"
    d.mkdir(parents=True, exist_ok=True)
    return d

def apply_recommendation(*, job: dict[str, Any], config_path: Path,
                         current_identity: dict[str, Any] | None,
                         state_dir: Path,
                         verify: Callable[[dict[str, Any]], int] | None = None,
                         expected_report_sha256: str | None = None) -> dict[str, Any]:
    plan = review_apply(job=job, config_path=config_path, current_identity=current_identity,
                        report_sha256=expected_report_sha256)
    if not plan.applicable:
        raise ApplyError("; ".join(plan.reasons))

    before = json.loads(config_path.read_text(encoding="utf-8"))
    candidate = apply_args_to_config(before, args_to_argv(
        (job.get("report") or {}).get("recommendation", {}).get("args") or {}))

    verified_tokens: int | None = None
    if verify is not None:
        try:
            tokens = verify(candidate)
        except Exception as exc:
            raise ApplyError(
                f"the candidate configuration failed verification ({type(exc).__name__}: {exc}); "
                "the run configuration is unchanged") from None
        if type(tokens) is not int or tokens < 1:
            raise ApplyError("the candidate configuration generated no tokens; the run "
                             "configuration is unchanged")
        verified_tokens = int(tokens)

    if _sha256(config_path.read_bytes()) != plan.before_sha256:
        raise ApplyError("the run configuration changed during verification; nothing was written")

    application_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{plan.job_id[:12]}"
    directory = _application_dir(state_dir) / application_id
    if directory.exists():
        raise ApplyError(f"an application record already exists at {directory}")
    directory.mkdir(parents=True)
    shutil.copy2(config_path, directory / "before.json")
    (directory / "candidate.json").write_bytes(
        (json.dumps(candidate, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))

    _atomic_write(config_path, (json.dumps(candidate, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))

    record = {
        "schema_version": SCHEMA_VERSION,
        "kind": "litor.tuning.application",
        "application_id": application_id,
        "job_id": plan.job_id,
        "applied_at": time.time(),
        "config_path": str(config_path),
        "before_sha256": plan.before_sha256,
        "after_sha256": plan.after_sha256,
        "report_sha256": plan.report_sha256,
        "added": plan.added,
        "removed": plan.removed,
        "verified_tokens": verified_tokens,
        "rolled_back": False,
    }
    (directory / "application.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return {"application": record, "directory": str(directory), "plan": plan.to_dict()}

def rollback(*, application_id: str, state_dir: Path) -> dict[str, Any]:
    directory = _application_dir(state_dir) / application_id
    record_path = directory / "application.json"
    if not record_path.exists():
        raise ApplyError(f"no application record at {record_path}", 404)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("rolled_back"):
        raise ApplyError("this application has already been rolled back")
    before = directory / "before.json"
    if not before.exists():
        raise ApplyError(f"the previous configuration was not retained at {before}")
    target = Path(record["config_path"])
    if not target.exists():
        raise ApplyError(f"the run configuration is gone: {target}")
    current = _sha256(target.read_bytes())
    if current != record["after_sha256"]:
        raise ApplyError(
            "the run configuration changed after this apply, so restoring would discard a newer "
            "change; nothing was written", 409)
    _atomic_write(target, before.read_bytes())
    record["rolled_back"] = True
    record["rolled_back_at"] = time.time()
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return {"application": record, "restored": str(target)}
