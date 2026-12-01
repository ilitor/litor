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

def remember(feed: feedmod.Feed, root: str | os.PathLike | None = None) -> None:
    try:
        path = cache_file(root)
        if not feed.models:
            if path.is_file():
                path.unlink()
            return
        if not feed.signature:
            return
        doc = {"schema_version": 1, "sequence": feed.sequence, "channel": feed.channel, "source": feed.source,
               "payload": base64.b64encode(feed.raw).decode("ascii"), "signature": base64.b64encode(feed.signature).decode("ascii")}
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp = tempfile.mkstemp(prefix=".feed-models-", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(doc, stream)
            os.replace(temp, path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    except OSError as exc:
        _log.warning("the model list of the update feed could not be kept for offline use: %s", exc)

def _read_cache(root, trusted: dict) -> feedmod.Feed | None:
    from litor_ctl import signing
    try:
        doc = json.loads(cache_file(root).read_text(encoding="utf-8"))
        payload = base64.b64decode(doc["payload"], validate=True)
        signature = base64.b64decode(doc["signature"], validate=True)
        key_id = signing.verify_bytes(trusted, payload, json.loads(signature.decode("utf-8-sig")))
        return feedmod.parse(payload, source="cache", key_id=key_id)
    except (OSError, ValueError, KeyError, TypeError, signing.SignatureError, feedmod.FeedError):
        return None

@dataclass
class Loaded:
    models: tuple = ()
    dropped: tuple = ()
    via: str = "none"
    sequence: int | None = None
    notes: list = field(default_factory=list)

def load(source: str | None = None, *, fetch: bool = True, root=None, trusted: dict | None = None, timeout: float = FETCH_TIMEOUT,
         say=None) -> Loaded:
    if os.environ.get(ENV_OFF, "").strip() == "0":
        return Loaded()
    from litor_ctl import signing
    try:
        trusted = trusted if trusted is not None else signing.load_trusted_keys()
    except Exception:
        return Loaded()
    if not trusted:
        return Loaded()
    cached = _read_cache(root, trusted)
    if fetch and source:
        try:
            got = feedmod.fetch(source, trusted, timeout=timeout, channel="stable", last_sequence=cached.sequence if cached else None,
                                say=say)
        except feedmod.FeedError as exc:
            _log.info("the update feed's model list could not be refreshed: %s", exc)
        except Exception as exc:
            _log.info("the update feed's model list could not be refreshed: %s", exc)
        else:
            remember(got, root)
            return Loaded(models=got.models, dropped=got.models_dropped, via="feed", sequence=got.sequence)
    if cached is not None and cached.models:
        return Loaded(models=cached.models, dropped=cached.models_dropped, via="cache", sequence=cached.sequence)
    return Loaded()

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

def apply(setup, models, engine_families=None) -> Applied:
    result = Applied()
    if not models:
        return result
    done_before = getattr(setup, "FEED_MODELS", None)
    if done_before is None:
        done_before = setup.FEED_MODELS = {}
        setup.FEED_UNAVAILABLE = {}
    for model in models:
        if model.id in done_before:
            if model.id not in setup.FEED_UNAVAILABLE:
                result.registered.append(model.id)
            continue
        if model.id in setup.FAMILIES or model.id in setup.OWN_PATH_FAMILIES:
            _skip(result, model, "its id is the name of a built-in model")
            continue
        tag = model.id + "-"
        if any(t.startswith(tag) or tag.startswith(t) for t in _taken_tags(setup)):
            _skip(result, model, "its name would be mistaken for a built-in model's files")
            continue
        shape = model.shape
        known = model.family in feedmod.MODEL_FAMILIES_INSTALLABLE or shape is not None

        runs = known and (shape is not None or engine_families is None or model.family in engine_families)
        if not runs:
            allowed = known and UNAVAILABLE_POLICY == "warn_allow"
            reason = unavailable_reason(model.family)
            _log.info("feed model %s: family %s is not run by the installed engine (%s); policy %s", model.id, model.family,
                      "unknown to this Control" if not known else "engine families " + ",".join(sorted(engine_families or ())), UNAVAILABLE_POLICY)
            setup.FEED_UNAVAILABLE[model.id] = {"title": model.title, "by": model.by, "family": model.family, "reason": reason, "allowed": allowed}
            result.unavailable[model.id] = setup.FEED_UNAVAILABLE[model.id]
            if not allowed:
                done_before[model.id] = model
                continue
        try:
            (_own_path if model.family == "qwen35moe" else _flash_next)(setup, model)
        except _Unsupported as exc:
            _skip(result, model, str(exc))
            continue
        done_before[model.id] = model
        result.registered.append(model.id)
    return result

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

def _flash_next(setup, model) -> None:
    template = setup.FAMILIES.get("unsloth") or {}
    names_by_quant = {q.name: [f.name for f in q.files] for q in model.quants}
    files = {}
    for qname, names in names_by_quant.items():
        tpl = _template(names)
        if tpl is None:
            raise _Unsupported(f"the files of {qname} are not a single file or numbered parts 00001-of-0000N")
        files[qname] = tpl
    pins = _check_pins(setup, model)
    base = _pin_repo(setup, model, pins)
    folders = {q.name: (q.files[0].repo_path.rpartition("/")[0] + "/" if q.files[0].repo_path.rpartition("/")[0] else "") for q in model.quants}
    keys = {}
    for q in model.quants:
        key = q.name if q.name not in setup.MODELS and q.name not in keys.values() else f"{q.name}-{model.id}"
        if key in setup.MODELS or key in keys.values():
            raise _Unsupported(f"the size name {q.name} clashes with a built-in size")
        keys[q.name] = key
    fam = {"title": model.title, "by": model.by, "about": model.about, "hf": _ByQuant({q: base + folders[q] for q in files}),
           "file": _ByQuant(files), "shards": 2, "tag": model.id + "-", "name": model.id, "vision": bool(model.pictures),
           "pack_args": list(template.get("pack_args", ["--compat-bf16"])), "sha256": dict(pins), "license": _licence(model), "feed": True,
           "drafter": model.drafter}
    if model.mmproj is not None:
        fam.update(mmproj_hf=base + (model.mmproj.repo_path.rpartition("/")[0] + "/" if "/" in model.mmproj.repo_path else ""),
                   mmproj=model.mmproj.name, mmproj_sha256=(model.mmproj.size, model.mmproj.sha256))
    else:
        fam.update(vision=False)
    engine = _engine_tuple(model.min_engine)

    for q in model.quants:
        gb = round(q.download_bytes / 1e9, 1)
        entry = {"about": q.about or f"{q.name} quantization", "download_gb": gb, "ram_gb": q.ram_gb,
                 "arena_gb": q.arena_gb or round(gb * 0.93, 1), "families": (model.id,), "shards": len(q.files),
                 "file": files[q.name], "quant": q.name, "vision": bool(model.pictures)}
        entry["budget"] = True

        if engine:
            entry["engine"] = engine
        setup.MODELS[keys[q.name]] = entry
    if model.shape:
        fam["shape"] = model.shape
        for key in keys.values():
            setup.MODELS[key].pop("engine", None)
    setup.FAMILIES[model.id] = fam
    _mac_entries(model, keys)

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

def _own_path(setup, model) -> None:
    if any(len(q.files) != 1 for q in model.quants):
        raise _Unsupported("this install path takes one file for each size")
    if len(_dirs(model)) != 1:
        raise _Unsupported("this install path takes all sizes from one folder of the repository")
    if model.mmproj is not None and model.mmproj.repo_path.rpartition("/")[0] != next(iter(_dirs(model))):
        raise _Unsupported("the picture reader is not in the folder of the model files")
    names = {q.name: q.files[0].name for q in model.quants}
    pins = _check_pins(setup, model)
    base = _pin_repo(setup, model, pins)
    folder = next(iter(_dirs(model)))
    base = base + (folder + "/" if folder else "")
    fam = {"title": model.title, "by": model.by, "arch": "qwen35moe", "about": model.about, "hf": base, "file": _ByQuant(names), "tag": model.id + "-",
           "mmproj_hf": base, "mmproj": model.mmproj.name if model.mmproj else "", "name": model.id, "license": _licence(model),
           "models": {q.name: {"about": q.about or f"{q.name} quantization", "ram_gb": q.ram_gb} for q in model.quants},
           "sha256": dict(pins), "kv_bytes_per_token": model.kv_bytes_per_token, "mtp": model.mtp_drafts,
           "vision": bool(model.pictures), "state_gb": model.state_gb, "feed": True}
    setup.OWN_PATH_FAMILIES[model.id] = fam
