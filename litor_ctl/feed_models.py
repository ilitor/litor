from __future__ import annotations

import base64
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from litor_ctl import feed as feedmod, shape_engine

_log = logging.getLogger("litor.feed")

CACHE_NAME = "feed-models.json"
ENV_OFF = "LITOR_FEED_MODELS"
FETCH_TIMEOUT = 5.0

UNAVAILABLE_ENGINE = "needs a newer Litor engine: update Litor to use it"
UNAVAILABLE_UNKNOWN = "this Litor version doesn't know this model yet: update Litor to use it"

UNAVAILABLE_POLICY = "warn_allow"

def unavailable_reason(family: str) -> str:
    return UNAVAILABLE_ENGINE if family in feedmod.MODEL_FAMILIES_INSTALLABLE else UNAVAILABLE_UNKNOWN

def cache_file(root: str | os.PathLike | None = None) -> Path:
    from litor_ctl import engine_component, updater
    return updater.updates_dir(Path(root) if root else engine_component.components_dir()) / CACHE_NAME

@dataclass
class Loaded:
    models: tuple = ()
    dropped: tuple = ()
    via: str = "none"
    sequence: int | None = None
    notes: list = field(default_factory=list)

class _ByQuant(str):

    def __new__(cls, table: dict):
        obj = super().__new__(cls, next(iter(table.values()), ""))
        obj.table = dict(table)
        return obj

    def format(self, *args, **kw):
        return self.table[kw["q"]]

def _template(names: list[str]) -> str | None:
    if len(names) == 1:
        return names[0] if not re.search(r"[{}]", names[0]) else None
    if len(names) > 9 or any(re.search(r"[{}]", n) for n in names):
        return None
    first = names[0]
    if "-00001-of-" not in first:
        return None
    tpl = first.replace("-00001-of-", "-0000{i}-of-")
    return tpl if [tpl.format(i=i) for i in range(1, len(names) + 1)] == names else None

def _engine_tuple(version: str) -> tuple | None:
    if not version:
        return None
    key = feedmod.version_key(version)
    return key if key[3] else key[:3]

def _endpoint(setup) -> str:
    repo = next(iter(setup.HF_REVISIONS))
    return setup.hf(repo).split(f"/{repo}/resolve/")[0]

def _urlbase(repo: str, revision: str, endpoint: str) -> str:
    return f"{endpoint}/{repo}/resolve/{revision}/"

@dataclass
class Applied:
    registered: list = field(default_factory=list)
    unavailable: dict = field(default_factory=dict)
    skipped: list = field(default_factory=list)

def _skip(result: Applied, model, why: str) -> None:
    line = f"The update feed's model {model.id!r} is left out: {why}"
    result.skipped.append(line)
    _log.warning(line)

def _taken_tags(setup) -> list[str]:
    tags = [d.get("tag", "") for d in (*setup.FAMILIES.values(), *setup.OWN_PATH_FAMILIES.values())]
    return [t for t in tags if t]

class _Unsupported(Exception):
    pass

def _check_pins(setup, model) -> dict:
    pins: dict = {}
    for quant in model.quants:
        for f in quant.files:
            pins[f.name] = (f.size, f.sha256)
    if model.mmproj is not None:
        pins[model.mmproj.name] = (model.mmproj.size, model.mmproj.sha256)
        for repo_pins in setup.REPO_PINS.values():
            known = repo_pins.get(model.mmproj.name)
            if known and tuple(known) != pins[model.mmproj.name]:
                raise _Unsupported("its picture reader file has the name of another model's, with other bytes")
    return pins

def _pin_repo(setup, model, pins: dict) -> str:
    setup.REV_PINS.setdefault((model.repo, model.revision), {}).update(pins)
    setup.HF_REVISIONS.setdefault(model.repo, model.revision)
    return _urlbase(model.repo, model.revision, _endpoint(setup))

def _licence(model) -> str:
    return f"{model.licence}: {model.licence_url}"

def _dirs(model) -> set[str]:
    return {f.repo_path.rpartition("/")[0] for q in model.quants for f in q.files}

def _mac_entries(model, keys: dict) -> None:
    try:
        from litor_ctl import mac_fit
    except Exception:
        return
    if any(len(q.files) > 2 for q in model.quants):
        return
    for q in model.quants:
        key = keys[q.name]
        mac_fit.MAC_MODELS[key] = {"shard1_gb": round(q.download_bytes / 1e9, 1), "tested": False, "family": model.id, "shards": len(q.files), "no_mtp": model.drafter == "none"}
        mac_fit.MAC_ABOUT[key] = q.about or f"{q.name} quantization"
    if model.id not in mac_fit.FEED_FAMILIES:
        mac_fit.FEED_FAMILIES.append(model.id)

