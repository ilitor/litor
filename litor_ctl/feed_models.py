from __future__ import annotations

import base64
import json
import logging
import os
import re
import tempfile
from pathlib import Path

from litor_ctl import feed as feedmod, shape_engine

_log = logging.getLogger("litor.feed")

CACHE_NAME = "feed-models.json"
ENV_OFF = "LITOR_FEED_MODELS"
FETCH_TIMEOUT = 5.0

UNAVAILABLE_ENGINE = "needs a newer Litor engine: update Litor to use it"
UNAVAILABLE_UNKNOWN = "this Litor version doesn't know this model yet: update Litor to use it"

UNAVAILABLE_POLICY = "warn_allow"

def cache_file(root: str | os.PathLike | None = None) -> Path:
    from litor_ctl import engine_component, updater
    return updater.updates_dir(Path(root) if root else engine_component.components_dir()) / CACHE_NAME

class _ByQuant(str):

    def __new__(cls, table: dict):
        obj = super().__new__(cls, next(iter(table.values()), ""))
        obj.table = dict(table)
        return obj

    def format(self, *args, **kw):
        return self.table[kw["q"]]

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

