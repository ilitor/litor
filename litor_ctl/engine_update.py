from __future__ import annotations

import datetime as dt
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from litor_ctl import engine_component as ec, updater

EXIT_BUSY = 7
EXIT_NOT_RESTARTED = 8
NEXT_STEP = "`litor update`"

def _installed_words(root) -> dict:
    return {"engine": ec.newest_installed_version(root)}

def notice(root=None) -> dict | None:
    offers = ec.cached_offers(root)
    engine = offers.get("engine")
    if not engine:
        return None
    have = _installed_words(root)
    if not have["engine"]:
        return None
    head ="A new " + f"engine {engine}" + (f" (you have {have['engine']})" if have["engine"] else "") + " is available"
    return {"engine": engine, "have": have, "line": head}

def notice_line(root=None, how: str = f"Update with {NEXT_STEP}.") -> str | None:
    found = notice(root)
    return None if found is None else f"{found['line']}. {how}"

ATTEMPT_FILE = "notice-attempt.json"
CHECK_TIMEOUT_S = 5.0
CHECK_ENV = "LITOR_UPDATE_CHECK"

def _hours_since(text) -> float | None:
    try:
        return (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(str(text))).total_seconds() / 3600.0
    except (TypeError, ValueError):
        return None

def refresh_cache(check: Callable[[], object], root=None, *, max_age_hours: float = 24.0) -> bool:
    import os
    if os.environ.get(CHECK_ENV, "").strip().lower() in ("0", "off", "no", "false", "never"):
        return False
    base = Path(root) if root else ec.components_dir()
    try:
        last = json.loads((base / ec.UPDATE_STATE).read_text(encoding="utf-8-sig")).get("last_check", {}).get("at")
    except (OSError, ValueError, AttributeError):
        last = None
    try:
        tried = json.loads((base / updater.STATE_DIR / ATTEMPT_FILE).read_text(encoding="utf-8")).get("at")
    except (OSError, ValueError, AttributeError):
        tried = None
    for stamp in (last, tried):
        age = _hours_since(stamp)
        if age is not None and age < max_age_hours:
            return False
    try:
        folder = base / updater.STATE_DIR
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ATTEMPT_FILE).write_text(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat()}), encoding="utf-8")
    except OSError:
        return False
    try:
        check()
    except BaseException:
        return False
    return True

def monitor_note(root=None) -> str | None:
    found = notice(root)
    if found is None:
        return None
    return f"New engine {found['engine']} is available. Press u to update."

@dataclass
class RunningModel:
    profile: str
    name: str
    state: str = "ready"
    port: int | None = None
    kind: str = "launch"
    can_stop: bool = True
    choices: dict | None = field(default=None, repr=False)

    @property
    def label(self) -> str:
        return self.name + (f" (port {self.port})" if self.port else "")

    def to_dict(self) -> dict:
        return {"profile": self.profile, "name": self.name, "port": self.port, "kind": self.kind, "state": self.state}

def _launch_dir() -> Path | None:
    try:
        from litor_cli.launch.runner import launch_dir
        return launch_dir()
    except Exception:
        return None

def _saved_choices(profile: str) -> dict | None:
    folder = _launch_dir()
    if folder is None or not profile.startswith("launch-"):
        return None
    try:
        return json.loads((folder / f"{profile[7:]}.choices.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

def running_models(serving: list[dict] | None = None) -> list[RunningModel]:
    from litor_ctl import profiles
    items = updater.serving_now() if serving is None else serving
    out = []
    for item in items:
        pid = str(item.get("profile", ""))
        state = str(item.get("state", "ready"))
        if not profiles.PROFILE_ID.fullmatch(pid):
            out.append(RunningModel(pid or "a running Litor server", pid or "A Litor server", state, None, "server", can_stop=False))
            continue
        name, port = pid[7:] if pid.startswith("launch-") else pid, None
        try:
            prof, _rev = profiles.load(pid)
            port = int((prof.get("overrides") or {}).get("port") or 0) or None
            cfg = json.loads(Path(prof["source_config"]).read_text(encoding="utf-8-sig")) if prof.get("source_config") else {}
            name = str(cfg.get("model_name") or name)
        except Exception:
            pass
        out.append(RunningModel(pid, name, state, port, "launch" if pid.startswith("launch-") else "profile", True, _saved_choices(pid)))
    return out

def _names(models: list[RunningModel]) -> str:
    labels = [m.label for m in models]
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]

def stop_model(model: RunningModel, timeout: float = 180) -> None:
    from litor_ctl import runtime
    runtime.stop(model.profile, timeout=timeout)
    try:
        from litor_cli.launch import access
        access.stop_tunnel(model.profile)
    except Exception:
        pass

def _start_wait(model: RunningModel) -> float:
    try:
        from litor_ctl import profiles
        prof, _rev = profiles.load(model.profile)
        cfg = json.loads(Path(prof["source_config"]).read_text(encoding="utf-8-sig"))
        return min(1800.0, float(cfg.get("engine_ready_s") or 900) + 60)
    except Exception:
        return 960.0

def start_model(model: RunningModel) -> tuple[bool, str]:
    from litor_ctl import runtime
    cfg_path = None
    try:
        from litor_ctl import profiles
        cfg_path = Path(profiles.load(model.profile)[0]["source_config"])
    except Exception:
        pass
    why = ""
    try:
        result = runtime.start(model.profile, wait=_start_wait(model))
        if result.get("ok"):
            if (model.choices or {}).get("access") == "cloudflare":
                try:
                    from litor_cli.launch import access
                    access.start_tunnel(model.profile, int(model.port or 8080))
                except Exception:
                    return True, f"{model.label} is serving again; its Cloudflare tunnel did not open, start it again with `litor launch`."
            return True, f"{model.label} is serving again with the same settings."
        try:
            from litor_cli.launch.runner import explain_engine_exit
            why = explain_engine_exit(result, cfg_path)[0]
        except Exception:
            why = str(result.get("error") or result.get("next_action") or result.get("state") or "it stopped at its start")
    except Exception as exc:
        why = str(exc)
    for call in (lambda: runtime.stop(model.profile, timeout=30), lambda: runtime.cleanup(model.profile)):
        try:
            call()
        except Exception:
            pass
    return False, f"{model.label} did not start again: {why.rstrip('.')}."

def start_hint(model: RunningModel) -> str:
    if model.choices:
        try:
            from litor_cli.launch import settings as S
            return S.flags_text(S.LaunchSettings.from_dict({**model.choices, "name": model.name}))
        except Exception:
            pass
    return "`litor launch` (the screens start from your saved presets)"

class Declined(updater.UpdateError):

    def __init__(self, message: str):
        super().__init__(message, 0)

def update_with_models(ctx: "updater.Context", gate: ModelGate, show: Callable[[dict], None] | None = None, **kwargs) -> dict:
    ctx.gate = gate
    ok, out, error, changed = False, None, None, False
    try:
        out = updater.run_update(ctx, **kwargs)
        ok = out["exit_code"] == 0
        changed = any(r.get("changed") for r in out["results"])
        if show is not None:
            show(out)
    except Exception as exc:
        error = exc
    restarted = gate.finish(ok, changed) if gate.stopped else True
    if error is not None:
        raise error
    out["models"] = gate.report()
    if not restarted and out["exit_code"] in (0, 6):
        out["exit_code"] = EXIT_NOT_RESTARTED if out["exit_code"] == 0 else out["exit_code"]
    return out

def summary(out: dict) -> str:
    parts = []
    for r in out.get("results", []):
        name = {"engine": "Engine", "control": "Control"}.get(r.get("component"), str(r.get("component")))
        status = r.get("status")
        if status == "updated":
            parts.append(f"{name} is now {r.get('installed_after') if isinstance(r.get('installed_after'), str) else (r.get('installed_after') or {}).get('version', 'new')}")
        elif status == "failed":
            parts.append(f"{name} was not changed: {str(r.get('error', '')).rstrip('.')}")
    text = "; ".join(parts) or "Nothing needed updating."
    for r in (out.get("models") or {}).get("restarts", []):
        text += " " + (r.get("message") or (f"{r['name']} is stopped." if not r.get("restarted") else f"{r['name']} is serving again."))
    return text

def run_flow(*, ask, say, emit: Callable[[dict], None] = lambda event: None, allow_stop: bool = False, start_again: bool = False,
             feed: str | None = None, root=None, engine: bool = True, control: bool = True) -> dict:
    ctx = build_context(root, feed, emit)
    gate = ModelGate(ask=ask, say=say, emit=emit, allow_stop=allow_stop, start_again=start_again)
    return update_with_models(ctx, gate, engine=engine, control=control)
