from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from litor_ctl import vram_fit
from litor_ctl.childenv import quiet_crash_env
from litor_ctl import reader_room
from litor_ctl import atomic as _atomic_mod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from litor_cli.launch import access as acc
from litor_cli.launch import modelstate
from litor_cli.launch import settings as S
from litor_cli.launch.catalog import Catalog, CatalogUnavailable

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = os.name == "nt"

def install_isolation_words(catalog, data_dir: str | os.PathLike | None = None) -> list[str]:
    chosen = data_dir or os.environ.get("LITOR_DATA_DIR")
    places = getattr(catalog, "places", None) or []
    if not chosen or not places or places[0].source == "explicit":
        return []
    main = Path(places[0].path)
    try:
        inside = os.path.commonpath([os.path.abspath(main), os.path.abspath(chosen)]) == os.path.abspath(chosen)
    except ValueError:
        inside = False
    if inside:
        return []
    return [f"Litor is using the earlier install in {main} ({places[0].configs} saved model setting(s) and its engine settings), not a clean one in "
            f"{chosen}: the data folder only says where model files are kept. To test from scratch, use a new user account or remove the earlier install first."]

GYRO_METAL_ENGINE = (0, 1, 47)

def version_tuple(version: str | None) -> tuple[int, ...]:
    m = re.match(r"\d+(?:\.\d+)*", str(version or "").strip())
    return tuple(int(x) for x in m.group(0).split(".")) if m else ()

def python_failure(lines: list[str]) -> str | None:
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith("Traceback (most recent call last)"):
            for line in lines[i + 1:]:
                if line.strip() and not line[:1].isspace():
                    return line.strip()[:300]
            return None
    return None

def argparse_failure(lines: list[str]) -> str:
    for line in reversed(lines):
        found = re.match(r"\s*(?:setup|litor)(?:\.py)?: error: (.+)", line)
        if found:
            return found.group(1).strip()[:300]
    return ""

def missing_file(failure: str) -> bool:
    return failure.startswith(("ModuleNotFoundError", "ImportError", "FileNotFoundError"))

def capital(text: str) -> str:
    first = text.split(" ", 1)[0]
    if "." in first.strip(".") and re.fullmatch(r"[a-z0-9.-]+", first.rstrip(".")):
        return text
    return text[:1].upper() + text[1:]

class LaunchError(RuntimeError):

    def __init__(self, text: str, next: str = "", code: int = 6):
        super().__init__((text + " " + next).strip())
        self.text, self.next, self.code = text, next, code

MAC_FIRST_ANSWER = " The first answer on this Mac takes about 10 seconds longer, because it prepares its graphics code once."

PICTURES_WAY_ON = (" To start now without it, turn pictures off (the Pictures step, or --vision off). "
                   "Or put the picture reader file (mmproj) next to your model files.")

def setup_failure(lines: list[str], err: str, hint: str, details: str | None, own_files: bool) -> LaunchError:
    err = err or argparse_failure(lines)
    crashed = python_failure(lines) if not err else None
    if crashed:
        where = f" The whole setup output is in {details}." if details else ""
        if missing_file(crashed):
            return LaunchError(f"The model could not be installed. A file that setup needs is missing from this Litor install ({crashed}).",
                               "Update Litor (`litor update`) and run it again." + where, 6)
        if crashed.startswith("PermissionError"):
            folder = re.findall(r"'([^']+)'", crashed)
            shown = folder[-1] if folder else None
            try:
                shown = str(Path(shown).parent) if shown and Path(shown).name in ("models", "packs", "mtp") else shown
            except (OSError, ValueError):
                pass
            return LaunchError("The model could not be installed. " + (f"Windows would not let Litor write to {shown}" if shown else
                               "Windows would not let Litor write to a folder") + " (access denied).",
                               "Pick a folder you own for the model files (the Folder step, or --data-dir D:\\Litor-models) and start again. "
                               "Nothing was downloaded." + where, 6)
        return LaunchError(f"The model could not be installed. Setup stopped with an error ({crashed}).", "Run it again." + where, 6)
    way_on = PICTURES_WAY_ON if "picture reader" in err.lower() else ""
    return LaunchError("The model could not be installed." + (f" {capital(err.rstrip('.'))}." if err else ""),
                       (hint or ("Run it again: finished steps are skipped." if own_files else
                                 "Run it again: finished steps are skipped and a download continues where it stopped."))
                       + way_on + (f" Details: {details}" if details else ""), 6)

class Cancelled(LaunchError):
    def __init__(self):
        super().__init__("Stopped. Nothing was changed on your computer beyond files already downloaded.", "", 130)

@dataclass
class Event:
    stage: str
    text: str
    pct: float | None = None
    level: str = "info"
    data: dict = field(default_factory=dict)

def _on_linux() -> bool:
    return sys.platform.startswith("linux")

@dataclass
class Result:
    profile: str
    urls: list[str]
    key: str | None
    tune_word: str | None
    notices: list[str]
    config: str
    tunnel: str | None = None
    serving: bool = True
    engine_problem: str | None = None
    final_text: str = ""
    reused: bool = False
    last_run: str = ""

NO_ENGINE_NEXT = ("Update Litor (`litor update`) and run `litor launch` again. Nothing was downloaded, and any model files you already have are kept.")

STAGES = ("engine", "model", "config", "tune", "start", "access")

NO_ENGINE_STEP = ("run `litor update` to get the newest engines and start again; if this stays, your graphics card is not one Litor supports yet, "
                  "and the model files stay on this computer for when it is")

NO_GPU_PREFIX = "no graphics card that Litor can use was found"
NO_GPU_STEP = ("Litor needs an NVIDIA or AMD graphics card, an Intel Arc card or an Apple Silicon Mac, and there is no CPU-only engine for this "
                "computer. Run Litor on a computer that has one; the model files stay here")

def no_gpu_words(names: list[str] | None = None) -> str:
    names = [n for n in (names or []) if n]
    if names:
        return f"{NO_GPU_PREFIX}; this computer has {', '.join(names[:3])}"
    return NO_GPU_PREFIX

def _step_for(reason: str) -> str:
    return NO_GPU_STEP if reason.startswith(NO_GPU_PREFIX) else NO_ENGINE_STEP

def no_engine_warning(reason: str) -> str:
    reason = reason.strip().rstrip(".")
    if reason.startswith(NO_GPU_PREFIX):
        return (f"Litor can't run on this computer: {reason}. The model will download, but it will not run here "
                f"(next step: {NO_GPU_STEP}).")
    return (f"Litor couldn't find an engine for this computer ({reason}). The model will download, but it may not run until you install "
            f"the right engine (next step: {NO_ENGINE_STEP}).")

def no_engine_final(reason: str, name: str = "") -> str:
    reason = reason.strip().rstrip(".")
    if reason.startswith(NO_GPU_PREFIX):
        return f"The model is ready, but Litor can't start it on this computer: {reason}. Next step: {NO_GPU_STEP}."
    return (f"The model is ready, but Litor can't start it yet: it couldn't find an engine for this computer ({reason}). "
            f"Next step: {NO_ENGINE_STEP}. The model files stay on this computer.")

def tune_words(result: dict | None, code: int | None = None) -> tuple[str, str]:
    if not result:
        return "failed", "The tuner did not finish, so the standard settings run. Nothing was changed."
    out = result.get("outcome")
    if out == "improved":
        gain = result.get("gain_pct")
        return "faster", (f"Done: answers are about {gain:.0f}% faster with the tuned settings." if isinstance(gain, (int, float))
                          else "Done: the tuned settings are faster.")
    if out == "default_confirmed" and result.get("not_tried"):
        n = int(result["not_tried"])
        return "some not tried", f"{n} setting{'s' if n != 1 else ''} could not be tried: not enough free memory"
    if out == "default_confirmed":
        return "already fastest", "Your computer already runs at its best with the standard settings. Nothing needed changing."
    if out == "inconclusive":
        return "busy PC", ("The computer was too busy to tell a real gain from noise, so the standard settings run. "
                           "Close other programs and tune again later (litor tune auto).")
    if out == "cancelled":
        return "stopped", "Tuning was stopped. Your settings were not changed."
    return "failed", (result.get("message") or "Tuning could not run here.") + " The standard settings run."

def runtime_max_wait() -> int:
    from litor_ctl import runtime
    return int(runtime.MAX_START_WAIT)

def read_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def desc_matches(desc: dict, s: S.LaunchSettings) -> bool:
    if s.context and desc.get("context") != s.context:
        return False
    want_kv = s.kv or ("int8" if (s.context or 32768) > 8192 else "fp16")
    if desc.get("kv") not in (None, want_kv) and (s.context or 32768) > 8192:
        return False
    images = desc.get("images") or "off"
    if s.vision is None:
        return True
    if (s.vision == "off") != (images == "off"):
        return False
    if s.vision in ("gpu", "cpu") and images != s.vision:
        return False
    return True

def _inside(path: Path, folder: Path) -> bool:
    a, b = os.path.normcase(str(path)), os.path.normcase(str(folder))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)

def files_present(cfg: dict) -> list[str]:
    missing = []
    for tok in cfg.get("args") or []:
        if isinstance(tok, str) and tok.lower().endswith(".gguf") and not Path(tok).exists():
            missing.append(tok)
    for flag in ("--pack", "--mtp"):
        args = [str(a) for a in cfg.get("args") or []]
        if flag == "--mtp" and flag in args and args.index(flag) + 1 < len(args) and args[args.index(flag) + 1].isdigit():
            continue
        if flag in args and args.index(flag) + 1 < len(args) and not Path(args[args.index(flag) + 1]).exists():
            missing.append(args[args.index(flag) + 1])
    vision = cfg.get("vision")
    if isinstance(vision, dict) and vision.get("mmproj") and not Path(str(vision["mmproj"])).exists():
        missing.append(str(vision["mmproj"]))
    return missing

def apply_choices(cfg: dict, s: S.LaunchSettings) -> dict:
    import copy
    cfg = copy.deepcopy(cfg)
    args = [str(a) for a in cfg.get("args") or []]

    def put(flag: str, value: str) -> None:
        if flag in args:
            i = args.index(flag)
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                args[i + 1] = value
                return
            args.insert(i + 1, value)
        else:
            args.extend([flag, value])

    if s.context:
        put("--max-context", str(int(s.context)))
    kv = s.kv or ("int8" if (s.context or 32768) > 8192 else "fp16")
    if "--kv" in args or s.kv:
        put("--kv", kv)
    if s.vision == "off":
        args = [a for a in args if a != "--vision"]
        cfg.pop("vision", None)
    elif s.vision and "--vision" not in args:
        args.append("--vision")
    cfg["args"] = args
    return cfg

def as_started(cfg: dict) -> dict:
    try:
        from server import server as _server
        return _server.apply_vision_defaults(json.loads(json.dumps(cfg)))
    except Exception:
        return cfg

def card_signals(cfg: dict, gpus: Any, want: dict) -> dict:
    try:
        from litor_ctl import drafting, user_args
        cfg = as_started(cfg)
        args = [str(a) for a in cfg.get("args") or []]
        if cfg.get("user_args"):
            args = user_args.merge(args, cfg["user_args"])
        run = {**cfg, "gpu": [int(g) for g in gpus] if gpus else cfg.get("gpu")}
        return {"args": args, "vram_mib": drafting.card_vram_mib(run, want.get("backend"), want.get("archs"))}
    except Exception:
        return {"args": [], "vram_mib": None}

def auto_signals(catalog, s: S.LaunchSettings, family: str | None) -> dict:
    try:
        from litor_ctl import drafting
        path = catalog.installed_config(catalog.tag_of(s.family, s.model))
        cfg = apply_choices(read_config(path) if path is not None else {}, s)
        backend, archs = drafting.hardware_for(cfg.get("backend"))
        return {"model_name": cfg.get("model_name") or catalog.model_name_of(family, s.model), "engine_backend": cfg.get("backend"),
                **card_signals(cfg, s.gpus, {"backend": backend, "archs": archs})}
    except Exception:
        return {}

def apply_cards(cfg: dict, gpus: "list[int] | dict | None") -> None:
    if isinstance(gpus, dict):
        for k in ("gpu", "gpu_order", "gpu_none", "gpu_roles", "gpu_cards"):
            cfg.pop(k, None)
        cfg.update(gpus)
        cfg["gpus_asked"] = True
        cfg.pop("hip_ordinal", None)
        on = gpus.get("gpu")
        if isinstance(on, list) and len(on) > 1:
            cfg["layer_split"] = cfg.get("layer_split") or "auto"
        else:
            cfg.pop("layer_split", None)
        return
    if not gpus:
        return
    for k in ("gpu_roles", "gpu_cards", "gpu_none", "gpu_order"):
        cfg.pop(k, None)
    gpus = [int(g) for g in gpus]
    cfg["gpu"] = gpus[0] if len(gpus) == 1 else gpus
    cfg["gpus_asked"] = True
    cfg.pop("hip_ordinal", None)
    if len(gpus) > 1:
        cfg["layer_split"] = cfg.get("layer_split") or "auto"
    else:
        cfg.pop("layer_split", None)

def installed_cards(base: dict | None, usable: list[dict] | None = None) -> list[int] | None:
    if not isinstance(base, dict) or not (base.get("gpus_asked") or base.get("gpu_roles")):
        return None
    if not base.get("gpu_roles") and base.get("gpus_by") == "setup":
        return None
    g = base.get("gpu")
    if g is None or g == "":
        return None
    try:
        cards = [int(str(x).strip()) for x in (g if isinstance(g, (list, tuple)) else str(g).split(",")) if str(x).strip() != ""]
    except ValueError:
        return None
    return cards or None

def fit_parallel_for(catalog, s: S.LaunchSettings, vram_gb: float | None) -> int:
    table = S.fit_parallel(vram_gb)
    try:
        setup = catalog.litor.setup_module()
        fam = (getattr(setup, "OWN_PATH_FAMILIES", None) or {}).get(s.family) if setup is not None else None
        if fam is None or not s.model:
            return table
        rec = setup.own_path_parallel_recommend(fam, str(s.model), float(vram_gb or 0.0), int(s.context or 32768))
    except Exception:
        return table
    return max(1, min(table, rec or 1))

def cards_for_launch(s: S.LaunchSettings, catalog, ram_gb: float | None = None, base: dict | None = None) -> "list[int] | dict | None":
    if s.gpu_roles:
        try:
            from litor_ctl import gpu_roles
            comp = catalog.computer()
            cards = gpu_roles.rows(comp.gpus, comp.engine_vendor)
            named = {int(k): v for k, v in s.gpu_roles.items()}
            roles = gpu_roles.normalize({int(c.get("index", 0)): named.get(int(c.get("index", 0)), "off") for c in cards}, cards)
            return gpu_roles.mirror(roles, cards)
        except Exception:
            return None
    if s.gpus:
        return [int(g) for g in s.gpus]
    try:
        usable_now = catalog.computer().usable_gpus
    except Exception:
        usable_now = None
    if installed_cards(base, usable_now) or (isinstance(base, dict) and base.get("gpu_roles")):
        return None
    try:
        from litor_ctl import gpu_roles
        comp = catalog.computer()
        if len(comp.usable_gpus) < 2:
            return None
        cards = gpu_roles.rows(comp.gpus, comp.engine_vendor)
        rec = gpu_roles.recommend(cards, comp.engine_vendor)["roles"]
        return gpu_roles.order(rec, cards) or None
    except Exception:
        return None

def used_cards(computer, s: "S.LaunchSettings") -> list:
    cards = list(computer.usable_gpus)
    chosen = None
    if s.gpu_roles:
        chosen = {int(k) for k, v in s.gpu_roles.items() if str(v) != "off"}
    elif s.gpus:
        chosen = {int(g) for g in s.gpus}
    if chosen is not None:
        cards = [c for c in cards if int(c.get("index", 0)) in chosen]
    return cards

def uses_integrated_gpu(computer, s: "S.LaunchSettings") -> bool:
    for c in used_cards(computer, s):
        if str(c.get("vendor")) == "apple" or c.get("unified_gb"):
            continue
        if c.get("integrated") or c.get("uma") or c.get("unified_memory"):
            return True
    return False

_SETUP_LOG_NAME = re.compile(r"^litor-[A-Za-z0-9_.-]+\.log$")

def own_log_path(base: dict) -> str | None:
    value = base.get("log")
    if not isinstance(value, str) or not value.strip():
        return None
    return None if _SETUP_LOG_NAME.match(Path(value.replace("\\", "/")).name) else value

WEB_SETTINGS_KEYS = ("reasoning_budget_tokens", "fit_max_tokens", "anthropic_thinking", "effort_position",
                     "aliases", "idle_unload_s", "lazy_load", "engine_silence_s", "api_monitor")
WEB_SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p")

SERVER_CONFIG_OPTIONS = {"--idle-unload": "idle_unload_s"}

def take_server_options(a_changes: dict) -> dict:
    out: dict[str, float | None] = {}
    for flag, key in SERVER_CONFIG_OPTIONS.items():
        if flag not in a_changes:
            continue
        value = a_changes.pop(flag)
        if value is None:
            out[key] = None
            continue
        try:
            number = float(str(value))
        except ValueError:
            raise LaunchError(f"idle-unload={value} is not a number of seconds.",
                              "Use 0 or 'off' to never unload, or a number of seconds such as 300.")
        out[key] = int(number) if number.is_integer() else number
    return out

USER_DEFAULTS_FILE = "run-defaults.json"
USER_DEFAULTS_KEY = "user_defaults"
_DEFAULTS_NOT = ("mtp", "open_browser", "vram_reserve_mib")

def user_defaults_path() -> Path:
    from litor_ctl import profiles
    return profiles.profile_dir().parent / USER_DEFAULTS_FILE

def read_user_defaults(path: Path | None = None) -> tuple[dict, list[str]]:
    from server import runconfig
    path = Path(path) if path is not None else user_defaults_path()
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}, []
    except OSError as exc:
        return {}, [f"{path} is skipped: {exc.strerror or exc}."]
    try:
        data = json.loads(raw)
    except ValueError as exc:
        return {}, [f"{path} is skipped: it is not valid JSON ({exc})."]
    if not isinstance(data, dict):
        return {}, [f"{path} is skipped: it must hold one JSON object of settings."]
    out, notes = {}, []
    for key, value in data.items():
        flat = {f"sampling.{k}": v for k, v in value.items()} if key == "sampling" and isinstance(value, dict) else {key: value}
        for name, v in flat.items():
            try:
                if name == "undeclared_tool_calls":
                    if v not in ("text", "call"):
                        raise ValueError('expected "text" or "call"')
                    checked = v
                elif name in runconfig.SPEC and name not in _DEFAULTS_NOT:
                    checked = runconfig.check(name, v, {})
                else:
                    raise ValueError("not a setting this file can hold")
            except ValueError as exc:
                notes.append(f"{path}: {name} is skipped ({exc}).")
                continue
            if checked is not None:
                out[name] = checked
    return out, notes

def _has_setting(cfg: dict, key: str) -> bool:
    if key.startswith("sampling."):
        return isinstance(cfg.get("sampling"), dict) and key.split(".", 1)[1] in cfg["sampling"]
    return key in cfg

def _setting_of(cfg: dict, key: str):
    if key.startswith("sampling."):
        return (cfg.get("sampling") or {}).get(key.split(".", 1)[1]) if isinstance(cfg.get("sampling"), dict) else None
    return cfg.get(key)

def apply_user_defaults(cfg: dict, base: dict, defaults: dict) -> dict:
    applied = {}
    for key, value in (defaults or {}).items():
        if _has_setting(base, key):
            continue
        if key.startswith("sampling."):
            merged = dict(cfg["sampling"]) if isinstance(cfg.get("sampling"), dict) else {}
            merged[key.split(".", 1)[1]] = value
            cfg["sampling"] = merged
        elif key == "lazy_load" and value and cfg.get("vision"):
            continue
        else:
            cfg[key] = value
        applied[key] = value
    if applied:
        cfg[USER_DEFAULTS_KEY] = applied
    else:
        cfg.pop(USER_DEFAULTS_KEY, None)
    return applied

def carry_settings(cfg: dict, prev: dict | None) -> None:
    if not prev:
        return
    from_defaults = prev.get(USER_DEFAULTS_KEY) if isinstance(prev.get(USER_DEFAULTS_KEY), dict) else {}

    def untouched_default(key: str) -> bool:
        return key in from_defaults and _setting_of(prev, key) == from_defaults[key]

    for key in WEB_SETTINGS_KEYS:
        if key not in prev or untouched_default(key):
            continue
        if key == "lazy_load" and prev[key] and cfg.get("vision"):
            continue
        cfg[key] = prev[key]
    sampling = prev.get("sampling")
    if isinstance(sampling, dict):
        keep = {k: v for k, v in sampling.items() if k in WEB_SAMPLING_KEYS and not untouched_default(f"sampling.{k}")}
        if keep:
            merged = dict(cfg["sampling"]) if isinstance(cfg.get("sampling"), dict) else {}
            merged.update(keep)
            cfg["sampling"] = merged

def derive_config(base: dict, s: S.LaunchSettings, *, bool_flags: frozenset[str], log: str | None = None, gpus: "list[int] | dict | None" = None,
                  prev: dict | None = None, defaults: dict | None = None) -> dict:
    from litor_ctl import arg_layers, tune_knobs
    cfg = json.loads(json.dumps(base))
    cfg["host"] = acc.host_for(s.access, s.listen)
    cfg["port"] = int(s.port)
    if s.api_key:
        cfg["api_key"] = s.api_key
    elif s.no_key and s.access != "local":
        cfg["api_key"] = "none"
    else:
        cfg.pop("api_key", None)
    chosen = s.drafting
    if chosen:
        cfg["drafting"] = chosen
    if s.split_engine:
        cfg["split_engine"] = s.split_engine
    cfg.setdefault("exe", "component:litor-engine")
    cfg["open_browser"] = False
    if isinstance(cfg.get("args"), list):
        cfg["args"] = [a for a in cfg["args"] if a != "--open"]
    if log and not own_log_path(base):
        cfg["log"] = log
    apply_cards(cfg, gpus)
    from litor_ctl import drafting as _drafting
    drafting_off = _drafting.normalize(chosen if chosen is not None else cfg.get("drafting")) == "off"
    if s.mtp == "off" or drafting_off:
        from litor_ctl import draft_layer
        cfg["mtp"] = False
        draft_layer.apply(cfg)
    elif s.mtp == "on":
        cfg["mtp"] = True
    if cfg.get("backend") == "sycl":
        from litor_ctl import intel_spec
        intel_spec.apply_for_launch(cfg)
    word_flags = S.WORD_VALUE_FLAGS
    a_changes, e_changes = S.as_argv_changes(s.extra, bool_flags, word_flags) if s.extra else ({}, {})
    server_set = take_server_options(a_changes)
    arg_layers.layer(cfg, a_changes, prev, bool_flags)
    if e_changes:
        cfg["env"] = tune_knobs.apply_to_env(dict(cfg.get("env") or {}), e_changes)
    from litor_ctl import draft_layer
    draft_layer.apply(cfg)
    apply_user_defaults(cfg, base, defaults or {})
    carry_settings(cfg, prev)
    for key, value in server_set.items():
        if value is None:
            cfg.pop(key, None)
        else:
            cfg[key] = value
    return cfg

def write_private(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".launch-cfg-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write((json.dumps(data, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        _atomic_mod.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    if WINDOWS:
        try:
            from litor_ctl import private_files
            private_files.restrict_to_current_user(path, directory=False)
        except Exception:
            pass

def launch_dir() -> Path:
    from litor_ctl import paths
    d = paths.state_base() / "launch"
    d.mkdir(parents=True, exist_ok=True)
    return d

def launch_name_of(s) -> str:
    return S.slug(s.name or (s.model or "model") + "-" + S.context_label(s.context).lower())

def saved_launch_word(name: str) -> str | None:
    try:
        from litor_ctl import drafting
        prev = read_config(launch_dir() / f"{name}.json")
        word = prev.get("drafting") if isinstance(prev, dict) else None
        word = word.strip().lower() if isinstance(word, str) else None
        return word if word in drafting.MODES else None
    except Exception:
        return None

def is_reader_file(name: object) -> bool:
    return any(w in str(name or "").lower() for w in ("vision", "picture", "mmproj"))

def download_text(dl: dict, already: bool, label: str | None = None) -> str:
    if already:
        return f"The model files are already on this computer ({dl['total_gb']:.1f} GB); checking them"
    return f"{label}: {dl['done_gb']:.1f} of {dl['total_gb']:.1f} GB" if label else f"Downloading {dl['done_gb']:.1f} of {dl['total_gb']:.1f} GB"

class DownloadPace:

    WINDOW_S = 90.0
    END_GB = 1.0
    END_FRACTION = 0.05

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.samples: list[tuple[float, float]] = []

    def add(self, done_gb: float) -> None:
        now = self.clock()
        self.samples.append((now, float(done_gb)))
        self.samples = [s for s in self.samples if now - s[0] <= self.WINDOW_S]

    def mb_per_s(self) -> float | None:
        now = self.clock()
        recent = [s for s in self.samples if now - s[0] <= self.WINDOW_S]
        if not recent or now - recent[0][0] < 5.0:
            return None
        (t0, d0), d1 = recent[0], recent[-1][1]
        return max(0.0, (d1 - d0) * 1000.0 / (now - t0))

    def finishing(self, dl: dict) -> str:
        total, done = float(dl.get("total_gb") or 0), float(dl.get("done_gb") or 0)
        left = total - done
        if total <= 0 or left <= 0 or not (left <= self.END_GB or left <= total * self.END_FRACTION) or float(dl.get("percent") or 0) < 90:
            return ""
        speed = self.mb_per_s()
        pace = "" if speed is None else (f", {speed:.1f} MB/s" if speed >= 0.05 else ", waiting for data")
        size = f"{left * 1000:.0f} MB" if left < 10 else f"{left:.1f} GB"
        return f" Finishing the last pieces ({size} left{pace})."

class SteadyBar:

    def __init__(self) -> None:
        self.high = 0.0
        self.last: dict | None = None

    def apply(self, phase: str | None, dl: dict, already: bool, text: str) -> tuple[str, float]:
        pct = float(dl["percent"])
        if phase == "download" and not already:
            self.last = dl
            self.high = max(self.high, pct)
            return text, self.high
        if phase == "verify" and not already and self.last is not None and self.high > 0:
            done, total = float(self.last.get("done_gb") or 0), float(self.last.get("total_gb") or 0)
            return f"Checking the files downloaded so far ({done:.1f} of {total:.1f} GB); the download goes on after it", self.high
        if phase not in ("download", "verify"):
            self.high, self.last = 0.0, None
        return text, pct

_END = object()

def _elapsed(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds} s" if seconds < 90 else f"{seconds // 60} min"

from litor_ctl.models import ISSUE_WORDS, plain_issue

def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

CAUSE_LINE = re.compile(r"error|exception|failed|cannot|can't|could not|no device|not found|out of memory|unsupported|abort|invalid|missing|"
                        r"no kernel|illegal|denied|refus", re.I)

HSA_START = re.compile(r"hsa_exception|HSA_STATUS_ERROR", re.I)
HSA_START_NEXT = ("The graphics card was not ready yet; wait a few seconds and run it again. If it keeps happening, restart the PC "
                  "and report the log.")
VRAM_STOP_NEXT = ("A graphics card is too full for this start, even after Litor moved what it could to the processor and the RAM. Close other programs that use the "
                  "cards, or start on fewer cards (--gpu), or turn pictures off (--vision off); the context and the number of requests were not changed.")
KNOWN_CAUSES = (
    (re.compile(r"cannot run the expert kernel|needs AVX-?512", re.I),
     "This model folder holds the pack for CPUs with AVX-512, and this PC's CPU does not have it. Run `litor setup` again: on a CPU "
     "without AVX-512 it builds the pack that runs on AVX2 CPUs (Ryzen 3000-5000, Intel Core 12th-14th generation)."),
    (re.compile(r"no device of requested type|device not found|no (gpu|sycl|level.zero) device|permission denied.*(dri|render)", re.I),
     "The engine could not open the graphics card. On Linux the account must be allowed to use it: add it to the render group "
     "(`sudo usermod -aG render $USER`), log in again and start it again."),
    (re.compile(r"out of memory|not enough (gpu |video |free )?memory|cudaerrormemory|allocation failed", re.I),
     "The card or memory ran out. Close other programs that use the card, or choose a smaller context (`--context 16k`) and start again."),
    (re.compile(r"tqk\d|no kernel|unsupported (quant|type|model)|unknown (quant|tensor) type", re.I),
     "This engine is too old for this model. Update it with `litor update` and start again."),
    (re.compile(r"dll|libcu|cannot open shared object|0xc0000135", re.I),
     "A library the engine needs is missing. Update the engine (`litor update`) or install the graphics driver again."),

    (re.compile(r"requests at once do not fit", re.I),
     "This PC's memory cannot hold that many requests at once. Lower Concurrent requests in the app (or `--parallel` in the Terminal) by one and start again."),
)

def _lines_since(path: str | os.PathLike | None, mark: int | None, limit: int = 65536) -> list[str]:
    if not path:
        return []
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            start = 0 if (mark is None or mark > size) else mark
            stream.seek(max(start, size - limit))
            data = stream.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [x.rstrip() for x in data.splitlines() if x.strip()]

def engine_log_tail(config: Path | None, limit: int = 65536, since: dict | None = None) -> tuple[list[str], str | None]:
    log = None
    if config:
        try:
            log = read_config(config).get("log")
        except (OSError, ValueError):
            log = None
    if not log:
        return [], None
    if since is not None:
        return _lines_since(log, since.get(str(log)), limit), str(log)
    try:
        with open(log, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - limit))
            data = stream.read().decode("utf-8", "replace")
    except OSError:
        return [], str(log)
    return [x.rstrip() for x in data.splitlines() if x.strip()], str(log)

def _reader_token_limit(config: Path | None) -> int | None:
    try:
        value = (read_config(config).get("vision") or {}).get("max_tokens") if config else None
        return int(value) if value is not None else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None

def _reader_room_facts(config: Path | None, room: reader_room.NoRoom) -> tuple[int | None, int | None]:
    card = free = None
    try:
        cfg = read_config(config) if config else {}
        vision = cfg.get("vision") or {}
        if vision.get("cuda_device") is not None:
            visible = [vision["cuda_device"]]
        else:
            from server import server as _server
            visible = _server.hip_visible(cfg) if cfg.get("backend") == "hip" else _server.ordered_gpus(cfg)
        card = reader_room.physical_card(room.device, visible)
    except Exception:
        card = None
    if card is not None:
        try:
            from litor_ctl import split_engine as SE
            cards = SE.probe_cards([card])
            free = cards[0].free_mib if cards else None
        except Exception:
            free = None
    return card, free

def explain_engine_exit(result: dict, config: Path | None, marks: dict | None = None, server_log: Path | None = None,
                        shared_memory: bool = False) -> tuple[str, str]:
    server_lines = _lines_since(server_log, (marks or {}).get(str(server_log))) if (server_log and marks is not None) else []
    for x in server_lines:
        busy = re.search(r"port (\d+) is already in use", x)
        if busy:
            return (f"Port {busy.group(1)} is already in use by another program.",
                    f"Close it, or start with a different port (for example --port {int(busy.group(1)) + 1}). The server's log: {server_log}")
    lines, log = engine_log_tail(config, since=marks)
    if marks is not None and not lines:
        own = [x for x in server_lines if re.search(r"server\.py: error:|error:", x, re.I)]
        if own:
            lines, log = own, str(server_log)
    lines = lines or [x.strip() for x in str(result.get("log_tail") or "").split(" | ") if x.strip()]

    vram_cause = vram_fit.engine_stop_reason(lines)
    reader = None if vram_cause else reader_room.find(lines)
    cause = vram_cause or next((x for x in reversed(lines) if CAUSE_LINE.search(x) and not x.lstrip().startswith(("litor generate: ", "litor serve: expert"))), None)
    cause = (cause or (lines[-1] if lines else "")).strip()
    cause = re.sub(r"^(\[litor\]\s*)?(\d{4}-\d\d-\d\d[ T][\d:.]+\s*)?", "", cause)[:240]
    state, why = result.get("state"), result.get("error") or result.get("message")
    if why == "startup_wait_expired":
        stage = "The model did not finish loading in time"
    elif why == "server_exited" or result.get("engine_exit_code") is not None:
        code = result.get("engine_exit_code")
        stage = "The engine stopped while it was loading the model" + (f" (exit code {code})" if code not in (None, 0) else "")
    else:
        stage = f"The server did not become ready ({state}: {why or 'see the engine log'})"
    hsa = HSA_START.search(" ".join(lines + [str(why or "")]))
    if hsa:

        real = next((x for x in reversed(lines) if any(p.search(x) for p, _ in KNOWN_CAUSES)), None)
        if real:
            hsa = None
            cause = re.sub(r"^(\[litor\]\s*)?(\d{4}-\d\d-\d\d[ T][\d:.]+\s*)?", "", real.strip())[:240]
        else:
            cause = ""
    if reader is not None and not hsa:
        card, free = _reader_room_facts(config, reader)
        said, nxt = reader_room.could_not_start(card, reader_room.whole_need_mib(reader.need_mib, _reader_token_limit(config)), free)
        return said, nxt + _log_sentence(log)
    text = stage + (f": {cause}" if cause else ".")
    if not text.endswith((".", "!")):
        text += "."
    step = HSA_START_NEXT if hsa else (VRAM_STOP_NEXT if vram_cause else next((words for pattern, words in KNOWN_CAUSES if pattern.search(" ".join([cause, str(why or "")]))), "Run it again; if it repeats, report the log."))
    if shared_memory and not hsa and not any(p.search(" ".join([cause, str(why or "")])) for p, _ in (*KNOWN_CAUSES[:2], KNOWN_CAUSES[-1])):

        try:
            from litor_ctl import uma_pool, user_args as _ua
            cfg = read_config(config) if config else {}
            effective = {"args": list(cfg.get("args") or []), _ua.USER_KEY: cfg.get(_ua.USER_KEY)}
            _ua.apply(effective)
            advice = uma_pool.stop_advice(effective["args"])
        except Exception:
            advice = None
        if advice:
            if cause and not CAUSE_LINE.search(cause):
                text = stage + "."
            return text, advice + _log_sentence(log)
    return text, step + _log_sentence(log)

def _log_sentence(log: str | None) -> str:
    if log and os.path.isfile(log):
        return f" The engine's log: {log}"
    if log:
        return " The engine did not get as far as writing its log, so the reason is in the lines above (`litor logs` has the server's own)."
    return " The engine's log has the reason (litor logs, or the log named in the run config)."

LEFTOVER_STATES = ("ready", "starting", "failed", "stale")

PROFILE_BUSY = re.compile(r"already has a live managed runtime", re.I)

def _log_hint(config: Path | None, error: object = None) -> str:
    if PROFILE_BUSY.search(str(error or "")):
        return ("Another Litor server for this preset is still running or starting, or one that stopped has not been cleared, so this start never began "
                "and there is no engine log for it. Run `litor launch --stop`, then start again without --retune: a tuning that finished is kept and is not measured again.")
    log = None
    if config:
        try:
            log = read_config(config).get("log")
        except (OSError, ValueError):
            log = None
    if log and os.path.isfile(log):
        return f"The engine's log has the reason: {log}"
    if log:
        return "The engine did not get as far as writing its log, so the reason is the message above (`litor logs` has the server's own)."
    return "The engine's log has the reason (litor logs, or the log named in the run config)."
