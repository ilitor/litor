from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path

from litor_ctl import discovery
from litor_ctl.doctor import inspect as inspect_components
from litor_ctl.gguf_preflight import inspect_metadata, real_model_file
from litor_ctl.profiles import ProfileError

ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = re.compile(r"[a-z0-9](?:[a-z0-9_-]|\.(?!\.)){0,127}\Z")
MAX_CONFIG_BYTES = 1024 * 1024
MAX_CONFIGS = 128
MAX_IMPORT_SHARDS = 128
SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf\Z", re.I)
SUPPORTED_SELECTIONS = frozenset({"qwen/Q2_0", "qwen/IQ2_XS", "qwen/IQ3_XXS", "qwen/IQ3_S",
                                   "swift/IQ2_XS", "swift/IQ3_XXS", "swift/IQ3_S", "coder/IQ1_M",
                                   "unsloth/UD-IQ4_XS", "unsloth/UD-Q4_K_XL", "unsloth/UD-Q5_K_XL", "unsloth/UD-Q6_K_XL",

                                   "unsloth/UD-IQ1_M", "unsloth/UD-Q2_0", "unsloth/UD-IQ2_XS", "unsloth/UD-Q2_K_XL", "unsloth/UD-IQ3_XXS",
                                   "unsloth/UD-Q3_K_XL", "unsloth/UD-IQ4_XS-v31",
                                   "unsloth/Q8_0", "gyro/Gyro-S", "gyro/Gyro-M"})

def settings_path() -> Path:
    return discovery.own_settings_file()

def remembered_installs() -> list[Path]:
    return discovery._installs_in(discovery._read_json(settings_path()))

def _has_configs(directory: Path) -> bool:
    try:
        return directory.is_dir() and bool(_paths(directory))
    except (ProfileError, OSError):
        return False

def resolve_install(override: str | None = None) -> tuple[Path, str]:
    raw = override or os.environ.get("LITOR_INSTALL_DIR")
    if raw is not None:
        path = Path(raw).expanduser()
        if not path.is_absolute() or not path.is_dir():
            raise ProfileError("install directory must be an existing absolute directory", 5)
        return path.resolve(), "explicit"
    return discovery.find_install(here=ROOT)

def all_installs(override: str | None = None) -> list[tuple[Path, str]]:
    directory, source = resolve_install(override)
    if source == "explicit":
        return [(directory, source)]
    found = [(p.path, p.source) for p in discovery.places(here=ROOT)]
    return found or [(directory, source)]

def install_dir(override: str | None = None) -> Path:
    return resolve_install(override)[0]

def _model_id(path: Path) -> str | None:
    if not path.name.startswith("litor-") or not path.name.endswith(".json") or \
            path.name.endswith(".shared-settings.json"):
        return None
    value = path.name[len("litor-"):-len(".json")]
    return value if MODEL_ID.fullmatch(value) else None

def _paths(directory: Path) -> list[tuple[str, Path]]:
    try:
        entries = [(name, path) for path in directory.iterdir() if (name := _model_id(path)) is not None]
    except OSError:
        raise ProfileError("cannot read installed model directory", 5) from None
    if len(entries) > MAX_CONFIGS:
        raise ProfileError("more than 128 model configs need inspection", 5)
    return sorted(entries, key=lambda item: item[0])

def _read(path: Path) -> tuple[bytes, dict]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        if stat.S_ISLNK(path.lstat().st_mode):
            raise ProfileError("run config must not be a symlink", 5)
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode) or details.st_size > MAX_CONFIG_BYTES:
                raise ProfileError("run config must be a regular file under 1 MiB", 5)
            raw = stream.read(MAX_CONFIG_BYTES + 1)
        if len(raw) > MAX_CONFIG_BYTES:
            raise ProfileError("run config exceeds 1 MiB", 5)
        value = json.loads(raw.decode("utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as exc:
        if isinstance(exc, ProfileError):
            raise
        raise ProfileError("run config is unreadable or invalid JSON", 5) from None
    if not isinstance(value, dict) or not isinstance(value.get("exe"), str) or not value["exe"] or \
            not isinstance(value.get("tokenizer"), str) or not value["tokenizer"] or \
            not isinstance(value.get("args"), list) or \
            not all(isinstance(arg, str) for arg in value["args"]):
        raise ProfileError("run config lacks engine, tokenizer or string arguments", 5)
    return raw, value

def _short(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return "".join(char if char.isprintable() and char not in "\x1b\x7f" else " " for char in value)[:120]

def _arg(args: list[str], flag: str) -> str | None:
    try:
        index = args.index(flag)
        return args[index + 1] if index + 1 < len(args) else None
    except ValueError:
        return None

def _missing_parts(report: dict) -> list[dict]:
    found = []
    for item in report.get("components", []):
        if item.get("required") and item.get("status") in ("missing", "invalid"):
            where = item.get("path")
            found.append({"part": _short(item.get("name")), "file": _short(os.path.basename(str(where).rstrip("/\\"))) if where else None,
                          "status": item["status"]})
    return found[:12]

def _summary(model_id: str, path: Path, raw: bytes, cfg: dict, report: dict) -> dict:
    context = _arg(cfg["args"], "--max-context")
    context_tokens = int(context) if isinstance(context, str) and 1 <= len(context) <= 8 and \
        context.isascii() and context.isdecimal() and 1 <= int(context) <= 16_777_216 else None
    backend = cfg.get("backend")
    return {"id": model_id, "name": _short(cfg.get("model_name")) or model_id,
            "source_config": str(path), "source_sha256": hashlib.sha256(raw).hexdigest(),
            "backend": _short(backend) if backend is not None else None,
            "context_tokens": context_tokens,
            "component_status": "present" if report["ok"] else "missing_or_invalid",
            "issue_codes": [item.get("code") for item in report["issues"]][:32],
            "missing": _missing_parts(report),
            "execution_compatibility": "unverified"}

def _inspect_one(model_id: str, path: Path) -> tuple[dict, dict]:
    raw, cfg = _read(path)
    from litor_ctl import retired
    if retired.config_reason(cfg) or retired.config_file_reason(path):

        report = {"ok": False, "issues": []}
        summary = _summary(model_id, path, raw, cfg, report)
        summary.update(component_status="retired", retired="deepseek", name=retired.title(cfg, path), retired_line=retired.row_line(cfg),
                       refusal=retired.refusal(cfg, retired.title(cfg, path)), execution_compatibility="retired")
        return summary, report
    try:
        report = inspect_components(path)
        after, _ = _read(path)
    except (OSError, ValueError):
        raise ProfileError("run config changed or became invalid during inspection", 6) from None
    if after != raw:
        raise ProfileError("run config changed during inspection; retry", 6)
    return _summary(model_id, path, raw, cfg, report), report

def list_installed(override: str | None = None) -> dict:
    directory, source = resolve_install(override)
    places = all_installs(override)
    models = []
    for place, place_source in places:
        try:
            entries = _paths(place) if place.is_dir() else []
        except ProfileError as exc:
            models.append({"id": place.name, "install_dir": str(place), "component_status": "invalid", "error": str(exc),
                           "execution_compatibility": "unverified"})
            continue
        for model_id, path in entries:
            if any(m.get("id") == model_id for m in models):
                continue
            try:
                summary, _ = _inspect_one(model_id, path)
            except ProfileError as exc:
                summary = {"id": model_id, "source_config": str(path), "component_status": "invalid",
                           "error": str(exc), "execution_compatibility": "unverified"}
            summary["install_dir"] = str(place)
            summary["install_dir_source"] = place_source
            models.append(summary)
    return {"scope": "local_run_configs", "install_dir": str(directory), "install_dir_source": source,
            "install_dirs": [str(p) for p, _ in places],
            "models": models,
            "model_count": len(models), "discovery_limit": MAX_CONFIGS}

def inspect(model_id: str, override: str | None = None) -> dict:
    if not isinstance(model_id, str) or not MODEL_ID.fullmatch(model_id):
        raise ProfileError("model ID must be a setup config name without a path")
    directory, path = None, None
    for place, _src in all_installs(override):
        try:
            choices = dict(_paths(place)) if place.is_dir() else {}
        except ProfileError:
            continue
        if model_id in choices:
            directory, path = place, choices[model_id]
            break
    if path is None:
        raise ProfileError(f"model {model_id!r} is not configured in this installation", 5)
    summary, report = _inspect_one(model_id, path)
    return {"scope": "local_run_config", "install_dir": str(directory), "model": summary,
            "components": report}

def _gguf_header(path: Path) -> dict:
    real = real_model_file(path)
    try:
        descriptor = os.open(real, os.O_RDONLY)
        with os.fdopen(descriptor, "rb") as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode) or details.st_size < 8:
                raise ProfileError("GGUF shard is not a nonempty regular file", 5)
            header = stream.read(8)
    except OSError:
        raise ProfileError("GGUF shard is unreadable", 5) from None
    if header[:4] != b"GGUF":
        raise ProfileError("file does not begin with a GGUF header", 5)
    version = int.from_bytes(header[4:8], "little")
    if version not in (2, 3):
        raise ProfileError("GGUF header version is not recognized", 5)
    return {"name": path.name, "path": str(path), "bytes": details.st_size,
            "gguf_version": version}

def _candidate_selection(shards: list[Path]) -> dict | None:
    fingerprint_file = ROOT / "data" / "gguf_fingerprints.json"
    try:
        if fingerprint_file.stat().st_size > 128 * 1024:
            raise ProfileError("model fingerprint catalog exceeds 128 KiB", 5)
        catalog = json.loads(fingerprint_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        raise ProfileError("model fingerprint catalog is unavailable", 5) from None
    names = {item.name for item in shards}
    for selection in sorted(SUPPORTED_SELECTIONS):
        row = catalog.get(selection) if isinstance(catalog, dict) else None
        expected = row.get("files") if isinstance(row, dict) else None
        if isinstance(expected, list) and expected and names == {Path(name).name for name in expected}:
            family, model = selection.split("/", 1)
            expected_experts = row.get("expert_bytes")
            return {"family": family, "model": model, "basis": "known_shard_names_only",
                    "expected_expert_types": sorted(expected_experts) if isinstance(expected_experts, dict) else [],
                    "expected_tensor_count": row.get("tensors") if type(row.get("tensors")) is int else None,
                    "setup_args_hint": ["--family", family, "--model", model,
                                        "--gguf-dir", str(shards[0].parent)]}
    return None

def _candidate_by_header(shards: list[Path], tensors: int, payload: int, experts: set[str]) -> dict | None:
    try:
        catalog = json.loads((ROOT / "data" / "gguf_fingerprints.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    for selection in sorted(SUPPORTED_SELECTIONS):
        row = catalog.get(selection) if isinstance(catalog, dict) else None
        if not isinstance(row, dict) or row.get("tensors") != tensors or row.get("bytes") != payload:
            continue
        expected = row.get("expert_bytes")
        if not isinstance(expected, dict) or set(expected) != experts:
            continue
        family, model = selection.split("/", 1)
        return {"family": family, "model": model, "basis": "header_size_and_tensors",
                "expected_expert_types": sorted(expected), "expected_tensor_count": tensors,
                "setup_args_hint": ["--family", family, "--model", model, "--gguf-dir", str(shards[0].parent)]}
    return None

def _qwen36_candidate(shards: list[Path], issues: list[str], notes: list[str]) -> dict | None:
    from litor_ctl import gguf_preflight, q36_types
    types: dict[str, int] = {}
    try:
        for item in shards:
            types.update(gguf_preflight.tensor_types(item))
    except ProfileError as exc:
        issues.append(f"{shards[0].name}: {exc}")
        return None
    if q36_types.problems(types) or len(shards) != 1:
        issues.append("unsupported_or_missing_architecture")
        return None
    model, published = q36_types.size_for(shards[0].name, types)
    if not published:
        notes.append(f"These files are not exactly a build Litor has tested; they have the layout of {q36_types.FAMILY} "
                     f"{model}, so Litor uses them as that model. Check a few answers before you rely on them.")
    from tools.gguf_reader import GGML_TYPES
    experts = sorted({GGML_TYPES.get(t, str(t)) for n, t in types.items() if n.endswith("_exps.weight")})
    return {"family": q36_types.FAMILY, "model": model, "basis": "qwen35moe_engine_types" if not published else "published_file_name",
            "expected_expert_types": experts, "expected_tensor_count": len(types),
            "setup_args_hint": ["--family", q36_types.FAMILY, "--model", model, "--gguf-dir", str(shards[0].parent)]}

def known_set_by_header(first_shard: Any) -> str | None:
    try:
        path = Path(first_shard)
        match = SHARD.match(path.name)
        if match:
            total = int(match.group(3))
            if not 1 <= total <= MAX_IMPORT_SHARDS:
                return None
            shards = [path.with_name(f"{match.group(1)}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]
            if not all(p.is_file() for p in shards):
                return None
        else:
            shards = [path]
        tensors = payload = 0
        experts: set[str] = set()
        for number, item in enumerate(shards):
            inspected = inspect_metadata(item)

            if inspected["architecture"] != "qwen4exp" and (number == 0 or inspected["architecture"] is not None):
                return None
            experts.update(inspected["expert_tensor_types"])
            tensors += inspected["tensor_count_scanned"]
            payload += int(inspected.get("payload_bytes_required") or 0)
        found = _candidate_by_header(shards, tensors, payload, experts)
        return f"{found['family']}/{found['model']}" if found else None
    except Exception:
        return None

def _candidate_by_layout(shards: list[Path], tensors: int, payload: int, experts: set[str]) -> dict | None:
    try:
        catalog = json.loads((ROOT / "data" / "gguf_fingerprints.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    best = None
    for selection in sorted(SUPPORTED_SELECTIONS):
        row = catalog.get(selection) if isinstance(catalog, dict) else None
        if not isinstance(row, dict) or row.get("tensors") != tensors or not isinstance(row.get("expert_bytes"), dict):
            continue
        have = set(row["expert_bytes"])
        union = have | experts
        score = (len(have & experts) / len(union)) if union else 0.0
        key = (-score, abs(int(row.get("bytes") or 0) - payload), selection)
        if score > 0 and (best is None or key < best[0]):
            best = (key, selection, have)
    if best is None:
        return None
    family, model = best[1].split("/", 1)
    return {"family": family, "model": model, "basis": "same_layout_other_build",
            "expected_expert_types": sorted(best[2] | experts), "expected_tensor_count": tensors,
            "setup_args_hint": ["--family", family, "--model", model, "--gguf-dir", str(shards[0].parent)]}

def _already_set_up(shards: list[Path], candidate: dict | None) -> dict | None:
    if not shards or candidate is None:
        return None
    first = shards[0]
    cfg = discovery.run_config_for(first, discovery.places(here=ROOT))
    beside = discovery.prepared_beside(first, discovery.remembered_data_dirs())
    if cfg is None and not any(beside.get(k) for k in ("pack", "mtp", "mmproj")):
        return {"config": None, "data_dir": str(beside["data_dir"]) if beside.get("data_dir") else None, "pack": None, "mtp": None, "mmproj": None}
    return {"config": str(cfg) if cfg else None, **{k: (str(v) if v else None) for k, v in beside.items()}}

ISSUE_WORDS = {
    "multiple_model_groups": "the folder holds more than one model",
    "incomplete_or_invalid_shard_set": "some parts of the model are missing",
    "unrecognized_or_unsupported_model_variant": "this is not a model size Litor knows",
    "unsupported_or_missing_architecture": "this model type is not supported by the Litor engine (add it as a Custom model API with llama-server instead)",
    "unsupported_or_incomplete_tokenizer_metadata": "the file has no usable tokenizer",
    "missing_or_unexpected_expert_quantization": "its quantization is not one Litor knows",
}

_REASON_WORDS = (
    ("not a nonempty regular file", "the file is empty or is not a file"),
    ("unreadable", "the file cannot be read (is it open in another program, or on a drive that is gone?)"),
    ("could not be read", "the file cannot be read (is it open in another program, or on a drive that is gone?)"),
    ("is missing", "the file is not there"),
    ("link to a file that is not there", "this is a shortcut to a file that is not there any more"),
    ("does not begin with a gguf header", "this is not a GGUF model file"),
    ("header version", "this GGUF is from a format Litor does not read"),
    ("requires gguf v3", "this GGUF is in an old format (version 2); Litor reads version 3"),
    ("metadata is truncated", "the file is cut short (a download or copy that did not finish)"),
    ("payload is shorter", "the file is shorter than its own header says (a download or copy that did not finish)"),
    ("exceeds the bounded inspection limit", "its header is larger than Litor reads"),
    ("too large to inspect", "its header is larger than Litor reads"),
    ("unsupported encoding or shape", "it stores weights in a format Litor does not read"),
    ("unsupported array type", "its header uses a type Litor does not read"),
    ("unsupported value type", "its header uses a type Litor does not read"),
    ("byte ranges overlap", "its header is damaged"),
    ("unsupported_architecture", "this model type is not supported by the Litor engine (add it as a Custom model API with llama-server instead)"),
    ("symlink", "this is a shortcut (symbolic link) that cannot be followed"),
)

def plain_issue(code: str) -> str:
    code = str(code)
    if code in ISSUE_WORDS:
        return ISSUE_WORDS[code]
    name, sep, reason = code.partition(": ")
    if not (sep and name.lower().endswith(".gguf")):
        name, reason = "", code
    low = reason.lower()
    words = next((w for key, w in _REASON_WORDS if key in low), reason.replace("_", " "))
    return f"{name}: {words}" if name else words

def missing_words(missing: list | None) -> str:
    names = [str(n) for n in missing or []]
    if not names:
        return ""
    if len(names) == 1:
        return f"{names[0]} is missing"
    if len(names) == 2:
        return f"{names[0]} and {names[1]} are missing"
    return f"{names[0]}, {names[1]} and {len(names) - 2} more files are missing"

def problem_words(issues: list, limit: int = 3, missing: list | None = None) -> str:
    codes = [str(x) for x in issues or []]
    named = missing_words(missing)
    if named:
        codes = [x for x in codes if x != "incomplete_or_invalid_shard_set"]
    if "multiple_model_groups" in codes:
        codes = [x for x in codes if x != "unrecognized_or_unsupported_model_variant"]
    by_reason: dict[str, list[str]] = {}
    for code in codes:
        words = plain_issue(code)
        name, sep, reason = words.partition(": ")
        if sep and name.lower().endswith(".gguf"):
            by_reason.setdefault(reason, []).append(name)
        else:
            by_reason.setdefault(words, [])
    parts = [named] if named else []
    for reason, names in by_reason.items():
        if not names:
            parts.append(reason)
        elif len(names) <= 2:
            parts.append(f"{' and '.join(names)}: {reason}")
        else:
            parts.append(f"{names[0]}, {names[1]} and {len(names) - 2} more files: {reason}")
    if len(parts) > limit:
        parts = parts[:limit] + [f"and {len(parts) - limit} more problem" + ("s" if len(parts) - limit > 1 else "")]
    return "; ".join(parts)

UNSUPPORTED_MODEL_TYPE = ("This model type isn't supported by the Litor engine. "
                          "Add it as a Custom model API (llama-server) instead.")

PINNED_PROJECTORS = {"mmproj-qwen3.8-flash-next-bf16.gguf": 907543008, "mmproj-f16.gguf": 899283584}
OUR_PROJECTOR_TYPES = {"qwen3vl_merger"}

def _assess_projector(path: Path) -> dict:
    try:
        size = path.stat().st_size
    except OSError:
        size = -1
    row = {"name": path.name, "status": "unreadable", "pinned": PINNED_PROJECTORS.get(path.name.lower()) == size}
    try:
        info = inspect_metadata(path)
    except ProfileError:
        row["plain"] = f"{path.name} could not be read as a picture reader, so it is not used."
        return row
    row["architecture"], row["projector_type"] = info["architecture"], info.get("projector_type")
    if info["architecture"] != "clip":
        row["status"] = "not_a_projector"
        row["plain"] = f"{path.name} is not a picture reader (mmproj) file, so it is not used."
    elif info.get("projector_type") not in OUR_PROJECTOR_TYPES:
        row["status"] = "unsupported"
        row["plain"] = (f"{path.name} reads pictures for a different kind of model. "
                        "Litor cannot use it; add that model as a Custom model API (llama-server) instead.")
    elif row["pinned"]:
        row["status"] = "ok"
        row["plain"] = f"{path.name} is the picture reader Litor uses for this model family; pictures will work."
    else:
        row["status"] = "other_name"
        row["plain"] = (f"{path.name} is a picture reader of the right kind but not the file Litor checks; "
                        "Litor uses the official one (mmproj-Qwen3.8-Flash-Next-BF16.gguf) and "
                        "downloads it when it is not in the folder.")
    return row

MAX_LISTED = 5000
MAX_TREE_DIRS = 300
TREE_DEPTH = 3
SKIP_DIRS = frozenset({"packs", "mtp", "engine", "node_modules", "windows", "program files", "program files (x86)",
                       "$recycle.bin", "system volume information", "appdata"})

DRAFT_LAYER = re.compile(r"mtp[-_][a-z0-9_.-]*\.gguf")

def _list_gguf(folder: Path) -> tuple[list[Path], list[str], bool]:
    shards: list[Path] = []
    readers: list[str] = []
    cut = False
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                low = entry.name.lower()
                if not low.endswith(".gguf"):
                    continue
                try:
                    is_file = entry.is_file() or entry.is_symlink()
                except OSError:
                    is_file = False
                if not is_file:
                    continue
                if low.startswith("mmproj"):
                    readers.append(entry.name)
                    continue
                if DRAFT_LAYER.fullmatch(low):
                    continue
                if len(shards) >= MAX_LISTED:
                    cut = True
                    break
                shards.append(Path(entry.path))
    except OSError:
        raise ProfileError("cannot inspect GGUF directory", 5) from None
    return shards, readers, cut

def _folders_with_models(root: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    queue = [(root, 0)]
    while queue and len(seen) < MAX_TREE_DIRS:
        folder, depth = queue.pop(0)
        try:
            key = os.path.normcase(os.path.realpath(folder))
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        try:
            with os.scandir(folder) as scan:
                entries = sorted(scan, key=lambda e: e.name.lower())
        except OSError:
            continue
        if any(e.name.lower().endswith(".gguf") and not e.name.lower().startswith("mmproj") for e in entries):
            found.append(folder)
            continue
        if depth >= TREE_DEPTH:
            continue
        for e in entries:
            try:
                if e.is_dir() and not e.name.startswith(".") and e.name.lower() not in SKIP_DIRS:
                    queue.append((Path(e.path), depth + 1))
            except OSError:
                continue
    return found

def _split_groups(shards: list[Path]) -> dict:
    groups: dict = {}
    for item in shards:
        match = SHARD.fullmatch(item.name)
        key = (match.group(1), int(match.group(3))) if match else (item.name, 1)
        groups.setdefault(key, []).append(item)
    return groups

def _known(members: list[Path]) -> dict | None:
    try:
        return _candidate_selection(sorted(members, key=lambda item: item.name))
    except ProfileError:
        return None

def _holds(groups_by_place: list) -> list[dict]:
    rows = []
    for place, members_by_key in groups_by_place:
        for key in sorted(members_by_key):
            members = sorted(members_by_key[key], key=lambda item: item.name)
            sel = _known(members)
            rows.append({"file": members[0].name, "files": len(members), "folder": str(place),
                         "family": sel["family"] if sel else None, "model": sel["model"] if sel else None})
    return rows

def absolute(picked: str) -> str:
    return os.path.abspath(os.path.expanduser(str(picked)))

def import_target(picked: str, plan: dict) -> str:
    picked = absolute(picked)
    try:
        if Path(picked).is_file():
            return picked
    except OSError:
        pass
    return plan.get("model_dir") or picked

def own_path_problem(picked: str) -> tuple[str, str] | None:
    path = Path(absolute(picked))
    kind = "file" if path.name.lower().endswith(".gguf") else "folder"
    try:
        if not path.exists():
            if path.is_symlink():
                return (f"This {kind} is a shortcut to something that is not there any more: {path}.",
                        "Point it at the real folder, or at the .gguf file itself. Nothing was downloaded or changed.")
            return (f"This {kind} does not exist: {path}.",
                    "Check the spelling, and that the drive or folder is connected (in Docker or a virtual machine it has to be shared with it). "
                    "Nothing was downloaded or changed.")
        if path.is_dir():
            has_files = any(entry.name.lower().endswith(".gguf") for entry in os.scandir(path))
            if not has_files and not _folders_with_models(path):
                return (f"There are no .gguf model files in {path}, nor in the folders inside it.",
                        "Point it at the folder that holds the model's .gguf files (names like ...-00001-of-00002.gguf), or at one of the files. "
                        "Nothing was downloaded or changed.")
    except OSError:
        return None
    return None

def plan_import(raw_path: str) -> dict:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        raise ProfileError("model import path must be absolute")
    try:
        details = path.stat()
    except OSError:
        raise ProfileError("model import path does not exist (or is a link to something that is gone)", 5) from None
    from litor_ctl import retired
    if retired.folder_reason(path):
        raise ProfileError(retired.own_files(path), 5)
    notes: list[str] = []
    folder_holds: list[dict] = []
    issues: list[str] = []
    missing_shards: list[str] = []
    if stat.S_ISDIR(details.st_mode):
        shards, ignored_auxiliary, cut = _list_gguf(path)
        if cut:
            notes.append(f"This folder holds more than {MAX_LISTED} GGUF files; only the first {MAX_LISTED} were looked at.")
        if not shards:
            places = _folders_with_models(path)
            if not places:
                raise ProfileError("no GGUF files found at the model import path (or in the folders inside it)", 5)
            scanned = [(place, *_list_gguf(place)[:2]) for place in places]
            usable = [(place, files, readers, members) for place, files, readers in scanned
                      for _key, members in sorted(_split_groups(files).items(), key=lambda kv: kv[0]) if _known(members)]
            if len(usable) == 1:
                place, shards, ignored_auxiliary, members = usable[0]
                notes.append(f"The model files are in {place}.")
            else:
                place, shards, ignored_auxiliary = scanned[0]
                if len(usable) > 1 or len(scanned) > 1:
                    issues.append("multiple_model_groups")
                    folder_holds = _holds([(p, _split_groups(f)) for p, f, _r in scanned])
                else:
                    notes.append(f"The model files are in {place}.")
    elif stat.S_ISREG(details.st_mode) and path.name.lower().endswith(".gguf"):
        ignored_auxiliary = []
        try:
            ignored_auxiliary = [c.name for c in path.parent.iterdir()
                                 if c.name.lower().startswith("mmproj") and c.name.lower().endswith(".gguf")][:8]
        except OSError:
            pass
        if path.name.lower().startswith("mmproj"):
            raise ProfileError("this is a picture reader (mmproj), not a model. Choose the model's own "
                               ".gguf file; Litor finds the reader next to it", 5)
        match = SHARD.fullmatch(path.name)
        if match:
            total = int(match.group(3))
            if not 1 <= total <= MAX_IMPORT_SHARDS:
                raise ProfileError("GGUF shard count must be in 1..128", 5)
            shards = [path.with_name(f"{match.group(1)}-{i:05d}-of-{total:05d}.gguf")
                      for i in range(1, total + 1)]
        else:
            shards = [path]
    else:
        raise ProfileError("model import needs a GGUF file or directory", 5)
    if not shards:
        raise ProfileError("no GGUF files found at the model import path", 5)
    shards.sort(key=lambda item: item.name)
    groups = _split_groups(shards)
    if len(groups) != 1 and "multiple_model_groups" not in issues:
        known_sets = [key for key, members in groups.items() if _known(members)]
        if len(known_sets) == 1:

            keep = known_sets[0]
            others = sorted(sorted(m, key=lambda x: x.name)[0].name for k, m in groups.items() if k != keep)
            shards = sorted(groups[keep], key=lambda item: item.name)
            notes.append("The folder also holds " + ", ".join(others[:6]) + (" and more" if len(others) > 6 else "") +
                         f"; Litor uses {shards[0].name} and leaves the others alone.")
            groups = {keep: shards}
        else:
            issues.append("multiple_model_groups")
            folder_holds = _holds([(shards[0].parent, groups)])
    if len(groups) == 1 and "multiple_model_groups" not in issues:
        (_, total), members = next(iter(groups.items()))
        found = {int(m.group(2)) for m in (SHARD.fullmatch(item.name) for item in members) if m} or {1}
        if total > MAX_IMPORT_SHARDS or found != set(range(1, total + 1)):
            issues.append("incomplete_or_invalid_shard_set")
            sample = next((SHARD.fullmatch(item.name) for item in members if SHARD.fullmatch(item.name)), None)
            if sample and total <= MAX_IMPORT_SHARDS:
                missing_shards = [f"{sample.group(1)}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1) if i not in found]
    files = []
    for item in shards:
        if missing_shards and not item.exists():
            continue
        try:
            files.append(_gguf_header(item))
        except ProfileError as exc:
            issues.append(f"{item.name}: {exc}")
    metadata = None
    observed_experts: set[str] = set()
    observed_tensor_count = 0
    observed_payload = 0
    if files and not issues:
        for item in shards:
            try:
                inspected = inspect_metadata(item)
            except ProfileError as exc:
                issues.append(f"{item.name}: {exc}")
                continue
            if metadata is None:
                metadata = inspected
            observed_experts.update(inspected["expert_tensor_types"])
            observed_tensor_count += inspected["tensor_count_scanned"]
            observed_payload += int(inspected.get("payload_bytes_required") or 0)
            if inspected["architecture"] is not None and inspected["architecture"] not in ("qwen4exp", "qwen35moe"):
                issues.append(f"{item.name}: unsupported_architecture")
    q36_candidate = None
    if metadata is not None:
        if metadata["architecture"] == "qwen35moe" and not issues:
            q36_candidate = _qwen36_candidate(shards, issues, notes)
        elif metadata["architecture"] != "qwen4exp":
            issues.append("unsupported_or_missing_architecture")
        if metadata["tokenizer_model"] != "gpt2" or not metadata["tokenizer_tokens_present"] or \
                not metadata["tokenizer_merges_present"]:
            issues.append("unsupported_or_incomplete_tokenizer_metadata")
    model_dir = shards[0].parent
    projectors = [_assess_projector(model_dir / n) for n in sorted(ignored_auxiliary)[:8]]
    messages = list(notes)
    if folder_holds:
        several = len({h.get("folder") for h in folder_holds}) > 1
        names = [(f"{h['family']} {h['model']}" if h.get("model") else h["file"]) + (f" in {h['folder']}" if several else f" ({h['file']})")
                 for h in folder_holds[:8]]
        messages.append(f"The folder holds {len(folder_holds)} models: " + "; ".join(names) + (" and more" if len(folder_holds) > 8 else "") +
                        ". Choose the folder of the one you want, or type the path of its .gguf file.")
    if any(i.endswith("unsupported_architecture") or i == "unsupported_or_missing_architecture" for i in issues):
        messages.append(UNSUPPORTED_MODEL_TYPE)
    elif projectors:
        messages.extend(p["plain"] for p in projectors)
    candidate = q36_candidate or (_candidate_selection(shards) if not (metadata and metadata["architecture"] == "qwen35moe") else None)
    if candidate is None and metadata is not None and not issues and metadata["architecture"] == "qwen4exp":
        candidate = _candidate_by_header(shards, observed_tensor_count, observed_payload, observed_experts)
        if candidate is None:
            candidate = _candidate_by_layout(shards, observed_tensor_count, observed_payload, observed_experts)
            if candidate is not None:
                messages.append(f"These files are not exactly a build Litor has tested; they have the layout of {candidate['family']} "
                                f"{candidate['model']}, so Litor uses them as that model. Check a few answers before you rely on them.")
    if "multiple_model_groups" in issues:
        candidate = None
    if candidate is None and not {"multiple_model_groups", "incomplete_or_invalid_shard_set"} & set(issues):
        issues.append("unrecognized_or_unsupported_model_variant")
    elif candidate is not None and metadata is not None:
        expected = set(candidate["expected_expert_types"])
        if not observed_experts or observed_experts - expected:
            issues.append("missing_or_unexpected_expert_quantization")
    return {"source": str(path), "model_dir": str(model_dir), "scope": "local_gguf_candidate", "files": files,
            "file_count": len(files), "total_bytes": sum(item["bytes"] for item in files),
            "metadata": metadata, "candidate_selection": candidate,
            "plain_issues": list(dict.fromkeys((missing_words(missing_shards) if (i == "incomplete_or_invalid_shard_set" and missing_shards) else plain_issue(i)) for i in issues)),
            "observed_expert_types": sorted(observed_experts),
            "observed_tensor_count": observed_tensor_count,
            "ignored_auxiliary_files": sorted(ignored_auxiliary),
            "projectors": projectors, "messages": messages, "already_set_up": _already_set_up(shards, candidate),
            "reads_pictures": any(p["status"] in ("ok", "other_name") for p in projectors) and
            not any(i.endswith("unsupported_architecture") for i in issues),
            "folder_holds": folder_holds, "missing_shards": missing_shards,
            "file_set_status": "plausible" if not issues else "invalid_or_incomplete",
            "issues": issues, "adoption_status": "requires_architecture_quantization_tokenizer_and_engine_checks",
            "execution_compatibility": "unverified", "would_write": False,
            "notes": ["A known shard name is only a selection hint; it does not prove provenance or file integrity",
                      "Tensor directory, model-pack, engine version and hardware checks remain before adoption",
                      "No model is adopted or copied by this preview"]}
