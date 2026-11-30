from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any

from litor_ctl import tune_knobs, tune_machine
from litor_ctl import atomic as _atomic_mod

SCHEMA = "litor.preset/1"
RECHECK_SET = "recheck/1"
DEFAULT_LAST_OK_DAYS = 90

class PresetError(ValueError):
    pass

def preset_dir() -> Path:
    explicit = os.environ.get("LITOR_PRESET_DIR")
    if explicit:
        return Path(explicit).expanduser()
    from litor_ctl import profiles
    return profiles.profile_dir().parent / "presets"

def _atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        _atomic_mod.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def _write_json(path: Path, obj: Any) -> None:
    _atomic(path, (json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))

def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default

def _path(pid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", pid):
        raise PresetError("that is not a preset id")
    return preset_dir() / f"{pid}.json"

_QUANT = re.compile(r"(UD-Q\d_K_\w+|IQ\d_[A-Z]+|Q\d_K_[A-Z]+|Q\d_K|Q\d_\d|Q\d|BF16|F16)", re.I)

def choices_from_config(cfg: dict[str, Any], *, use: str = "chat") -> dict[str, Any]:
    args = [str(a) for a in cfg.get("args") or []]

    def val(flag: str) -> str | None:
        for i, a in enumerate(args):
            if a == flag and i + 1 < len(args) and not args[i + 1].startswith("--"):
                return args[i + 1]
        return None

    ctx = val("--max-context")
    native = val("--native") or val("--model") or ""
    quant = (_QUANT.search(Path(native).name) or _QUANT.search(str(cfg.get("model_name") or "")))
    profile = cfg.get("ui_resource_profile")
    reserve = cfg.get("vram_reserve_mib")
    room = profile == "work"
    return {
        "model": str(cfg.get("model_name") or Path(native).stem or "model"),
        "quant": quant.group(1).upper() if quant else None,
        "model_file": native,
        "context": int(ctx) if ctx and ctx.isdigit() else None,
        "kv": val("--kv") or "int8",
        "vision": bool(cfg.get("ui_vision_enabled")) or "--vision" in args,
        "goal": "room" if room else "speed",
        "reserve_mib": int(reserve) if isinstance(reserve, (int, float)) else 0,
        "use": use,
        "family": "qwen36" if (val("--mtp") or "").isdigit() else "flash-next",
    }

def default_name(choices: dict[str, Any]) -> str:
    ctx = choices.get("context")
    ctx_s = f"{ctx // 1024}K" if ctx else "?"
    label = choices.get("quant") or choices.get("model") or "Model"
    wish = "Work" if choices.get("goal") == "room" else "Full speed"
    return f"{label} {ctx_s} – {wish}"

def slot_key(choices: dict[str, Any], model_digest: str | None) -> str:
    return tune_machine.stable_hash({"m": model_digest, "ctx": choices.get("context"), "kv": choices.get("kv"),
                                     "v": bool(choices.get("vision")), "g": choices.get("goal")})

def current_identity(cfg: dict[str, Any], *, exe: str | None = None, pcie: str | None = None) -> dict[str, Any]:
    from litor_ctl import engine_component
    args = [str(a) for a in cfg.get("args") or []]
    files = [a for a in args if a.lower().endswith(".gguf")]
    native = None
    for i, a in enumerate(args):
        if a == "--native" and i + 1 < len(args):
            native = args[i + 1]
    first = native or (files[0] if files else None)
    engine_path = exe
    if engine_path is None:
        try:
            ref = cfg.get("exe")
            engine_path = engine_component.expand(ref, cfg, full=False) if ref else None
        except Exception:
            engine_path = cfg.get("exe")
    return {"hardware": tune_machine.hardware_identity(pcie=pcie),
            "engine": tune_machine.engine_identity(engine_path) if engine_path else {},
            "model": tune_machine.model_identity([first]) if first and Path(first).is_file() else {}}

def _index() -> dict[str, Any]:
    idx = _read_json(preset_dir() / "active.json", {})
    return idx if isinstance(idx, dict) else {}

def _save_index(idx: dict[str, Any]) -> None:
    _write_json(preset_dir() / "active.json", idx)

def load(pid: str) -> dict[str, Any]:
    data = _read_json(_path(pid), None)
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise PresetError("that preset does not exist")
    return data

def find(ref: str) -> dict[str, Any]:
    items = list_presets()
    exact = [p for p in items if p["id"] == ref]
    if exact:
        return exact[0]
    by_prefix = [p for p in items if len(ref) >= 4 and p["id"].startswith(ref)]
    by_name = [p for p in items if p["name"].lower() == ref.lower()]
    found = by_name or by_prefix
    if not found:
        raise PresetError(f"no preset called '{ref}'")
    if len(found) > 1:
        raise PresetError(f"'{ref}' matches {len(found)} presets; use the id")
    return found[0]

def list_presets(*, model: str | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    d = preset_dir()
    if not d.is_dir():
        return out
    idx = _index()
    active_ids = {v.get("active") for v in idx.values() if isinstance(v, dict)}
    for f in sorted(d.glob("*.json")):
        if f.name == "active.json":
            continue
        data = _read_json(f, None)
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            continue
        if model and model.lower() not in json.dumps(data.get("choices", {})).lower():
            continue
        data["active"] = data.get("id") in active_ids
        out.append(data)
    out.sort(key=lambda p: p.get("created_epoch", 0), reverse=True)
    return out

def _name_taken(name: str, exclude: str | None = None) -> bool:
    return any(p["name"].lower() == name.lower() and p["id"] != exclude for p in list_presets())

def _unique_name(name: str) -> str:
    if not _name_taken(name):
        return name
    n = 2
    while _name_taken(f"{name} ({n})"):
        n += 1
    return f"{name} ({n})"

def activate_preset(ref: str) -> dict[str, Any]:
    p = find(ref)
    idx = _index()
    entry = idx.get(p["slot"]) if isinstance(idx.get(p["slot"]), dict) else {"active": None, "history": []}
    if entry.get("active") == p["id"]:
        return p
    if entry.get("active"):
        entry.setdefault("history", []).append(entry["active"])
        entry["history"] = entry["history"][-20:]
    p["previous"] = entry.get("active")
    entry["active"] = p["id"]
    idx[p["slot"]] = entry
    _write_json(_path(p["id"]), {k: v for k, v in p.items() if k != "active"})
    _save_index(idx)
    p["active"] = True
    return p

def deactivate_slot(slot: str) -> None:
    idx = _index()
    entry = idx.get(slot)
    if isinstance(entry, dict) and entry.get("active"):
        entry.setdefault("history", []).append(entry["active"])
        entry["active"] = None
        _save_index(idx)

def undo(slot_or_ref: str) -> dict[str, Any] | None:
    idx = _index()
    slot = slot_or_ref if slot_or_ref in idx else None
    if slot is None:
        slot = find(slot_or_ref)["slot"]
    entry = idx.get(slot)
    if not isinstance(entry, dict) or not entry.get("history") and entry.get("active") is None:
        raise PresetError("there is nothing to undo")
    hist = entry.get("history") or []
    if not hist:
        entry["active"] = None
        _save_index(idx)
        return None
    prev = hist.pop()
    entry["history"] = hist
    entry["active"] = prev if _path(prev).exists() else None
    _save_index(idx)
    return load(entry["active"]) if entry["active"] else None

def rename(ref: str, name: str) -> dict[str, Any]:
    name = name.strip()
    if not name or len(name) > 80 or re.search(r"[\r\n\0]", name):
        raise PresetError("choose a name of 1 to 80 characters")
    p = find(ref)
    if _name_taken(name, p["id"]):
        raise PresetError("another preset already has that name")
    p["name"] = name
    p.pop("active", None)
    _write_json(_path(p["id"]), p)
    return find(p["id"])

def delete(ref: str) -> None:
    p = find(ref)
    idx = _index()
    for slot, entry in list(idx.items()):
        if not isinstance(entry, dict):
            continue
        entry["history"] = [h for h in entry.get("history", []) if h != p["id"]]
        if entry.get("active") == p["id"]:
            entry["active"] = entry["history"].pop() if entry["history"] else None
    _save_index(idx)
    try:
        _path(p["id"]).unlink()
    except OSError:
        pass

def export_preset(ref: str) -> dict[str, Any]:
    p = find(ref)
    p.pop("active", None)
    return p

def import_preset(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise PresetError("that file is not a Litor preset")

    problems, _outside = tune_knobs.check_setting_parts((data.get("settings") or {}).get("args") or {},
                                                        (data.get("settings") or {}).get("env") or {},
                                                        tune_knobs.Context(context_tokens=(data.get("choices") or {}).get("context") or 32768))
    if problems:
        raise PresetError("the preset has settings outside the safe rules: " + "; ".join(problems))
    data = dict(data)
    data["id"] = uuid.uuid4().hex
    data["name"] = _unique_name(str(data.get("name") or "Imported preset"))
    data["previous"] = None
    data.pop("active", None)
    _write_json(_path(data["id"]), data)
    return find(data["id"])

def notice(preset: dict[str, Any]) -> str:
    a = preset.get("answers") or {}
    if a.get("default_repeatable") is False and a.get("class", "exact") in tune_knobs.ANSWER_NOTICE_UNSTEADY:
        return tune_knobs.ANSWER_NOTICE_UNSTEADY[a.get("class", "exact")]
    return tune_knobs.ANSWER_NOTICE.get(a.get("class", "exact"), "")

def start_requests(cfg: dict[str, Any]) -> int:
    n = cfg.get("parallel")
    if isinstance(n, int) and not isinstance(n, bool) and n >= 1:
        return n
    args = [str(a) for a in cfg.get("args") or []]
    for flag in ("--batch", "--slots"):
        if flag in args and args.index(flag) + 1 < len(args) and args[args.index(flag) + 1].isdigit():
            return int(args[args.index(flag) + 1])
    return 1

def _tuned_for_load(preset: dict[str, Any], cfg: dict[str, Any]) -> int | None:
    n = (preset.get("choices") or {}).get("concurrency")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 1 and start_requests(cfg) < 2 else None

def history_path() -> Path:
    return preset_dir() / "history.jsonl"

def record_trials(trials: list[dict[str, Any]], *, hw_hash: str, model_digest: str | None, engine_sha: str | None) -> None:
    rows = []
    for t in trials:
        args = {}
        a = t.get("args") or []
        rows.append({"at": t.get("at"), "hw": hw_hash, "model": model_digest, "engine": engine_sha, "label": t.get("label"),
                     "sig": " ".join(str(x) for x in a) + "|" + json.dumps(t.get("env") or {}, sort_keys=True),
                     "status": t.get("status"), "reason": t.get("reason"), "decode_tok_s": t.get("decode_tok_s"),
                     "pp_tok_s": t.get("pp_tok_s"), "rss_peak_mib": t.get("rss_peak_mib")})
    if not rows:
        return
    p = history_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

def bad_signatures(*, hw_hash: str, model_digest: str | None, engine_sha: str | None) -> set[str]:
    bad: set[str] = set()
    passed: set[str] = set()
    try:
        for line in history_path().read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("hw") == hw_hash and r.get("model") == model_digest and r.get("engine") == engine_sha:
                if r.get("status") in ("UNSUPPORTED", "OOM"):
                    bad.add(r.get("label") or "")
                elif r.get("status") == "PASS":
                    passed.add(r.get("label") or "")
    except (OSError, ValueError):
        pass
    return bad - passed
