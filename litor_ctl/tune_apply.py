from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from litor_ctl import user_args
from litor_ctl import atomic as _atomic_mod

SCHEMA_VERSION = 1

def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()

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

def _report_digest(job: dict[str, Any]) -> str:
    body = json.dumps(job.get("report") or {}, sort_keys=True, separators=(",", ":"))
    return _sha256(body.encode("utf-8"))

def _application_dir(root: Path) -> Path:
    d = Path(root) / "applications"
    d.mkdir(parents=True, exist_ok=True)
    return d

