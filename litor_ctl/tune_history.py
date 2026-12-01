from __future__ import annotations

import hashlib
import json
import os
from litor_ctl import sysinfo
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

FULL = "sha256-full"
SAMPLED = "sha256-sampled-head-tail-mid"

SAMPLE_BYTES = 4 << 20

def file_identity(path: Path, *, full: bool = False) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False, "method": None, "digest": None, "bytes": None}
    size = p.stat().st_size
    h = hashlib.sha256()
    if full:
        method = FULL
        with p.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    else:
        method = SAMPLED
        h.update(str(size).encode())
        with p.open("rb") as fh:
            regions = []
            if size <= 3 * SAMPLE_BYTES:
                regions.append((0, size))
            else:
                regions = [(0, SAMPLE_BYTES),
                           (size // 2, SAMPLE_BYTES),
                           (size - SAMPLE_BYTES, SAMPLE_BYTES)]
            for offset, length in regions:
                fh.seek(offset)
                h.update(fh.read(length))
    return {"path": str(p), "exists": True, "method": method, "digest": h.hexdigest(),
            "bytes": size}

def machine_identity() -> dict[str, Any]:
    return {
        "system": sysinfo.system(),
        "release": sysinfo.release(),
        "machine": sysinfo.machine(),
        "processor": sysinfo.processor(),
        "cpu_count": os.cpu_count(),
    }

def comparison_key(*, engine: dict[str, Any], model: dict[str, Any], backend: str,
                   workload: dict[str, Any], context: int | None,
                   machine: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "engine_digest": engine.get("digest"),
        "engine_bytes": engine.get("bytes"),
        "model_digest": model.get("digest"),
        "model_bytes": model.get("bytes"),
        "digest_method": model.get("method"),
        "backend": backend,
        "workload": dict(sorted(workload.items())),
        "context": context,
        "machine": dict(sorted((machine or machine_identity()).items())),
    }

def incomparable_reasons(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if a.get("engine_digest") != b.get("engine_digest"):
        reasons.append("a different engine build")
    if a.get("model_digest") != b.get("model_digest"):
        reasons.append("different model bytes")
    a_method, b_method = a.get("digest_method"), b.get("digest_method")
    if a_method != b_method:
        reasons.append(f"the identity was computed differently ({a_method} vs {b_method})")
    if a.get("backend") != b.get("backend"):
        reasons.append(f"a different backend ({a.get('backend')} vs {b.get('backend')})")
    if a.get("workload") != b.get("workload"):
        reasons.append("a different workload")
    if a.get("context") != b.get("context"):
        reasons.append(f"a different context ({a.get('context')} vs {b.get('context')})")
    if a.get("machine") != b.get("machine"):
        reasons.append("a different machine or driver")
    return reasons

@dataclass
class HistoryRecord:

    id: str
    recorded_at: float
    key: dict[str, Any]
    outcome: str
    recommendation_args: dict[str, str] = field(default_factory=dict)
    median: float | None = None
    baseline_median: float | None = None
    metric: str = "tokens_per_s"
    trials_run: int = 0
    combinations_total: int = 0
    engine_path: str = ""
    model_path: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

class HistoryStore:

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def index(self) -> Path:
        return self.root / "history.jsonl"

    def record(self, *, key: dict[str, Any], outcome: str, recommendation_args: dict[str, str] | None = None,
               median: float | None = None, baseline_median: float | None = None,
               metric: str = "tokens_per_s", trials_run: int = 0, combinations_total: int = 0,
               engine_path: str = "", model_path: str = "", note: str = "") -> HistoryRecord:
        rec = HistoryRecord(
            id=uuid.uuid4().hex, recorded_at=time.time(), key=key, outcome=outcome,
            recommendation_args=dict(recommendation_args or {}), median=median,
            baseline_median=baseline_median, metric=metric, trials_run=trials_run,
            combinations_total=combinations_total, engine_path=engine_path, model_path=model_path,
            note=note)
        with self.index.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"schema_version": SCHEMA_VERSION, **rec.to_dict()},
                                sort_keys=True) + "\n")
        return rec

    def records(self) -> list[HistoryRecord]:
        if not self.index.exists():
            return []
        out: list[HistoryRecord] = []
        for line in self.index.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if data.get("schema_version") != SCHEMA_VERSION:
                continue
            data.pop("schema_version", None)
            try:
                out.append(HistoryRecord(**data))
            except TypeError:
                continue
        return out

    def comparable(self, key: dict[str, Any]) -> tuple[list[HistoryRecord], list[dict[str, Any]]]:
        usable: list[HistoryRecord] = []
        unusable: list[dict[str, Any]] = []
        for rec in self.records():
            reasons = incomparable_reasons(rec.key, key)
            if reasons:
                unusable.append({"id": rec.id, "recorded_at": rec.recorded_at, "reasons": reasons,
                                 "outcome": rec.outcome})
            else:
                usable.append(rec)
        return usable, unusable

def summarise_history(store: HistoryStore, key: dict[str, Any]) -> dict[str, Any]:
    usable, unusable = store.comparable(key)
    return {
        "comparable_records": len(usable),
        "incomparable_records": len(unusable),
        "incomparable": unusable[-8:],
        "note": ("earlier sweeps on this exact engine, model, workload, context and machine"
                 if usable else
                 "no earlier sweep is comparable to this one"),
    }
