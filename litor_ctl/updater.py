from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Callable

from litor_ctl import acquisition, components, engine_component as ec, feed as feedmod, folder_use, longpath, preset_marks, signing, transfer
from litor_ctl import atomic as _atomic_mod

STATE_DIR = ".updates"
STAGE_DIR = ".s"
SKEW_FREE_BYTES = 1.15

class UpdateError(RuntimeError):

    def __init__(self, message: str, exit_code: int = 6):
        super().__init__(message)
        self.exit_code = exit_code

LAUNCH_NEXT_STEP = "Stop the model first (`litor launch --stop`), then run `litor update` again. Nothing was changed."

class Busy(UpdateError):

    def __init__(self, serving: list[dict]):
        if any(str(item.get("profile", "")).startswith("launch-") for item in serving):
            super().__init__("Litor's own launch is using the graphics card. " + LAUNCH_NEXT_STEP, 7)
            self.serving = serving
            return
        names = ", ".join(item.get("profile", "an engine") for item in serving) or "an engine"
        super().__init__(f"{names} is serving. Stop it (or wait until it is idle) and run the update again; "
                         "the update never replaces or tests an engine while one is serving.", 7)
        self.serving = serving

_MISSING_LIBRARY = re.compile(r"error while loading shared libraries:\s*([^\s:]+):\s*cannot open shared object file")

LIBRARY_PACKAGES = {
    "libatomic.so.1": {"debian": "libatomic1", "fedora": "libatomic", "arch": "gcc-libs"},
    "libgomp.so.1": {"debian": "libgomp1", "fedora": "libgomp", "arch": "gcc-libs"},
    "libstdc++.so.6": {"debian": "libstdc++6", "fedora": "libstdc++", "arch": "gcc-libs"},
    "libgcc_s.so.1": {"debian": "libgcc-s1", "fedora": "libgcc", "arch": "gcc-libs"},
    "libnuma.so.1": {"debian": "libnuma1", "fedora": "numactl-libs", "arch": "numactl"},
    "libz.so.1": {"debian": "zlib1g", "fedora": "zlib", "arch": "zlib"},
}
_INSTALL = {"debian": "sudo apt install {}", "fedora": "sudo dnf install {}", "arch": "sudo pacman -S {}"}

def linux_family(os_release: str = "/etc/os-release") -> str | None:
    try:
        text = Path(os_release).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    words = []
    for line in text.splitlines():
        key, _, value = line.partition("=")
        if key.strip() in ("ID", "ID_LIKE"):
            words += value.strip().strip("\"'").lower().split()
    for family, names in (("debian", ("debian", "ubuntu")), ("fedora", ("fedora", "rhel", "centos")), ("arch", ("arch", "archlinux"))):
        if any(w in names for w in words):
            return family
    return None

def library_hint(library: str, family: str | None = None) -> str:
    packages = LIBRARY_PACKAGES.get(library)
    if packages and family in packages:
        return f"Install it with `{_INSTALL[family].format(packages[family])}`, then run `litor update` again."
    if packages:
        return (f"Install it with your system's package manager ({packages['debian']} on Debian and Ubuntu, {packages['fedora']} on Fedora, "
                f"{packages['arch']} on Arch), then run `litor update` again.")
    return "Install the package that has it with your system's package manager, then run `litor update` again."

def updates_dir(root: Path) -> Path:
    return root / STATE_DIR

@contextlib.contextmanager
def update_lock(root: Path):
    directory = updates_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    handle = open(directory / "update.lock", "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise UpdateError("another update is already running for this component folder", 7) from None
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise UpdateError("another update is already running for this component folder", 7) from None
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        handle.close()

def _amd_card_names() -> list[str]:
    if os.name != "nt":
        return []
    try:
        return [c["name"] for c in ec.windows_amd_cards() if c.get("name")]
    except Exception:
        return []

def _recovered_stale(runtime, entry: dict) -> bool:
    if entry.get("state") != "stale":
        return False
    try:
        result = runtime.recover_lost(entry["profile"])
    except Exception:
        return False
    return bool(result) and result.get("ok") is True and result.get("state") == "stopped"

def serving_now() -> list[dict]:
    from litor_ctl import profiles, runtime
    try:
        managed = runtime.active_managed_instances()
    except (profiles.ProfileError, OSError):
        managed = []

    managed = [entry for entry in managed if not _recovered_stale(runtime, entry)]
    if managed:
        return managed
    try:
        descriptor = runtime.acquire_activity_lease(shared=False)
    except profiles.ProfileError as exc:
        if "lease" in str(exc):
            return [{"profile": "a running Litor server", "state": "serving"}]
        return []
    except OSError:
        return []
    try:
        os.close(descriptor)
    except OSError:
        pass
    return []

def idle_gate(ctx: "Context") -> None:
    gate = getattr(ctx, "gate", None)
    if gate is not None:
        gate.release(ctx.serving)
    wait_until_idle(ctx.serving, wait=ctx.wait, emit=ctx.emit, cancel=ctx.cancel, poll=ctx.poll)

def require_acquisition(what: str) -> None:
    acquisition.require(what, "`litor update` from a terminal")

def _archive_size(archive: Path, fmt: str) -> int:
    if fmt == "zip":
        with zipfile.ZipFile(archive) as zf:
            return sum(info.file_size for info in zf.infolist())
    mode = {"tar.gz": "r:gz", "tar.xz": "r:xz"}[fmt]
    with tarfile.open(archive, mode) as tar:
        return sum(m.size for m in tar.getmembers() if m.isfile())

def folder_name(pkg: feedmod.EnginePackage) -> str:
    return f"{pkg.version}-{pkg.platform}-{pkg.backend}" + (f"-{pkg.variant}" if pkg.variant else "")

def _manifest_sha(folder: Path) -> str:
    return transfer.sha256_file(folder / ec.MANIFEST)

def _engine_view(component: ec.EngineComponent | None) -> dict | None:
    if component is None:
        return None
    return {"version": component.version, "platform": component.platform, "backend": component.backend,
            "variant": component.variant, "build_id": component.build_id, "folder": component.root.name,
            "signed": bool(component.signature)}

def decide_engine(feed: feedmod.Feed, ctx: Context, state: State) -> dict:
    return _choose_engine(feed, ctx, state)[0]

GPU_MAKES = ("cuda", "hip", "sycl")

def installed_gpu_makes(root: Path, platform: str | None) -> set[str]:
    try:
        found, _ = ec.scan(root)
    except OSError:
        return set()
    return {item.backend for item in found if item.platform == platform and item.backend in GPU_MAKES}

HOST_DEAD_WORDS = "runtime control is unavailable"

def _failed_by_an_older_control(mark: dict) -> bool:
    if HOST_DEAD_WORDS not in str(mark.get("reason", "")):
        return False
    mine = ec.runtime_version()
    return mark.get("control") != mine if mine else mark.get("control") is None

def installed_copy(root: Path, pkg: feedmod.EnginePackage) -> str | None:
    folder = ec.engine_dir(root) / folder_name(pkg)
    try:
        if (folder / ec.MANIFEST).is_file() and _manifest_sha(folder) == pkg.manifest_sha256:
            return folder.name
    except OSError:
        pass
    return None

def _serving_or_empty(ctx: Context) -> list[dict]:
    try:
        return ctx.serving()
    except Exception:
        return []

def _last_check(ctx: Context, report: dict, control_version: str | None = None) -> dict:
    return {
        "at": (ctx.now or dt.datetime.now(dt.timezone.utc)).isoformat(),
        "engine": report["engine"]["offered"]["version"] if report["engine"]["status"] in ("available", "install") and report["engine"]["offered"] else None,
        "app": report["app"]["offered"] if report["app"]["status"] == "available" else None,

        "control": control_version or ec.runtime_version(), "engine_installed": ec.newest_installed_version(ctx.components)}

def new_stage(root: Path, prefix: str = "") -> Path:
    base = root / STAGE_DIR
    for old in [base, updates_dir(root) / "staging"]:
        if old.exists():
            shutil.rmtree(longpath.long_path(old), ignore_errors=True)
    while True:
        stage = base / (prefix + uuid.uuid4().hex[:4])
        if not stage.exists():
            return stage

def discover_run_config(environ=None) -> Path | None:
    from litor_ctl import models, profiles, retired
    try:
        listed = models.list_installed()
    except Exception:
        return None
    ready = [m for m in listed.get("models", []) if m.get("component_status") == "present" and m.get("source_config")
             and not retired.config_file_reason(m["source_config"])]
    if not ready:
        return None
    try:
        used = {profile.get("source_config") for profile in profiles.list_profiles() if profile.get("source_config")}
    except Exception:
        used = set()
    ready.sort(key=lambda m: (m["source_config"] not in used, m["id"]))
    return Path(ready[0]["source_config"])

def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]

@contextlib.contextmanager
def _patched_environ(values: dict):
    old = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

def hip_test_cards(component: ec.EngineComponent, env: dict, timeout: float = 60) -> tuple[str | None, list[dict]]:
    if not str(getattr(component, "backend", "") or "").startswith("hip") or env.get("HIP_VISIBLE_DEVICES") or env.get("ROCR_VISIBLE_DEVICES"):
        return None, []
    probe = component.root / ("litor-device.exe" if os.name == "nt" else "litor-device")
    if not probe.is_file():
        return None, []
    try:
        done = subprocess.run([str(probe), "--list-devices"], capture_output=True, text=True, errors="replace", timeout=timeout, env=env,
                              cwd=str(component.root), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None, []
    if done.returncode != 0:
        return None, []
    from server.server import parse_hip_devices
    devices = parse_hip_devices(done.stdout)
    runnable = [d for d in devices if not d["cannot_run"]]
    pool = [d for d in runnable if not d["integrated"]] or runnable
    if not pool or len(pool) == len(devices):
        return None, devices
    return ",".join(str(d["index"]) for d in pool), devices

def _cards_seen(devices: list[dict], visible: str | None) -> str:
    shown = [d for d in devices if visible is None or str(d["index"]) in visible.split(",")]
    return ", ".join(f"GPU {d['index']} ({d['name'] or 'graphics card'}, {d['arch'] or 'unknown'})" for d in shown)

def _same_failure_again(ctx: "Context | None", component: ec.EngineComponent, reason: str) -> bool:
    if ctx is None:
        return False
    path = updates_dir(ctx.components) / "logs" / "test-start-last-failure.json"
    now = {"version": component.version, "reason": reason[:600]}
    try:
        before = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        before = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(now), encoding="utf-8")
    except OSError:
        pass
    return isinstance(before, dict) and before.get("version") == now["version"] and before.get("reason") == now["reason"]

def _log_tail(sandbox: Path, component: ec.EngineComponent) -> str:
    log = sandbox / "engine.log"
    try:
        lines = log.read_text(errors="replace").splitlines()[-3:]
    except OSError:
        return ""

    return " | " + " ".join(lines)[-1000:] if lines else ""

_RECORD_LIMIT = 65536
_RECORDS_KEPT = 3

def _scrub(value, key: str = ""):
    if isinstance(value, dict):
        return {k: _scrub(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v, key) for v in value]
    low = key.lower()
    if isinstance(value, str) and value and ("api_key" in low or low in ("key", "authorization")):
        return "<removed>"
    if isinstance(value, str) and ("token" in low or "secret" in low or low.endswith("_key")):
        return value[:8] + "...(rest removed)"
    return value

TEST_CONTEXT = 4096
_TEST_DROP_WITH_VALUE = ("--kv-resident", "--vision-tokens")

_TEST_PLE_IO = "direct"
TEST_ENV = {"LITOR_PLE_AUTO_RAM": "0"}
_TEST_DROP_FLAGS = ("--vision",)

def light_test_args(args: list) -> list:
    out, i = [], 0
    values = [str(x) for x in args]
    while i < len(values):
        item = values[i]
        nxt = values[i + 1] if i + 1 < len(values) else None
        if item == "--max-context" and nxt is not None:
            try:
                out += [item, str(min(int(nxt), TEST_CONTEXT))]
            except ValueError:
                out += [item, nxt]
            i += 2
        elif item in _TEST_DROP_WITH_VALUE and nxt is not None:
            i += 2
        elif item == "--ple-io" and nxt == "ram":
            out += [item, _TEST_PLE_IO]
            i += 2
        elif item in _TEST_DROP_FLAGS:
            i += 2 if nxt is not None and not nxt.startswith("--") else 1
        else:
            out.append(item)
            i += 1
    return out

LOW_MEMORY_MODE = "binary-low-memory"
TABLE_OS_SHARE_GB = 4.0
_SETUP_MODELS: list = []

TEST_HEADROOM_GB = 4.0
ENGINE_BASE_GB = 5.3
_LOW_RAM_FLAGS = ("--mmap-experts", "--resident-experts")

def _flag_number(args: list[str], flag: str) -> float | None:
    if flag in args[:-1]:
        try:
            return float(args[args.index(flag) + 1])
        except ValueError:
            return None
    return None

def test_ram_need_gb(cfg: dict) -> float | None:
    args = [str(a) for a in cfg.get("args") or []]
    extra = ENGINE_BASE_GB + TEST_HEADROOM_GB
    if "--ple-io" in args[:-1] and args[args.index("--ple-io") + 1] == "ram" and "--ple-gguf" in args[:-1]:
        try:
            extra += Path(args[args.index("--ple-gguf") + 1]).stat().st_size / 1e9
        except OSError:
            pass
    budget = _flag_number(args, "--resident-budget-gib")
    if budget is not None:
        return budget * 1.073741824 + extra
    if any(f in args for f in _LOW_RAM_FLAGS):
        return extra
    name = str(cfg.get("model_name") or "").lower()
    best = None
    for size, entry in _setup_models().items():
        if name.endswith("-" + str(size).lower()) and isinstance(entry, dict) and (entry.get("arena_gb") or entry.get("ram_gb")):
            if best is None or len(str(size)) > len(best[0]):
                best = (str(size), entry)
    if best is not None:
        entry = best[1]
        if entry.get("arena_gb"):
            return float(entry["arena_gb"]) + extra
        return max(0.0, float(entry["ram_gb"]) - TABLE_OS_SHARE_GB)
    total = 0
    for flag in ("--native", "--ple-gguf"):
        if flag in args[:-1]:
            try:
                total += Path(args[args.index(flag) + 1]).stat().st_size
            except OSError:
                pass
    return total / 1e9 + extra if total else None

def free_ram_gb() -> float | None:
    try:
        from litor_ctl import tune_machine
        mib = tune_machine.memory().get("available_mib")
        return None if mib is None else mib * 1048576 / 1e9
    except Exception:
        return None

def low_memory(cfg: dict) -> tuple[float, float] | None:
    need, free = test_ram_need_gb(cfg), free_ram_gb()
    if need is None or free is None or free >= need:
        return None
    return free, need

MOVE_PATIENCE_S = 40.0

def prune_engines(root: Path, keep: set[str]) -> list[str]:
    removed = []
    folder = ec.engine_dir(root)
    if not folder.is_dir():
        return removed
    for entry in sorted(folder.iterdir()):
        if entry.is_dir() and not entry.name.startswith(".") and entry.name not in keep:
            try:
                shutil.rmtree(longpath.long_path(entry))
                removed.append(entry.name)
            except OSError:
                pass
    return removed

def _archive_format(archive: Path) -> str:
    name = archive.name.lower()
    for suffix, fmt in ((".tar.gz", "tar.gz"), (".tgz", "tar.gz"), (".tar.xz", "tar.xz"), (".zip", "zip")):
        if name.endswith(suffix):
            return fmt
    raise UpdateError("this is not a Litor engine package (it should be a .tar.gz or .zip file from the release page)", 5)

FALLBACK_NOTE = ("The new engine {new} could not start your model, so Litor went back to engine {old}. Your settings are unchanged; "
                 "the update will be offered again.")

def control_dir(root: Path) -> Path:
    return root / "control"

def active_control(root: Path) -> dict | None:
    try:
        data = json.loads((control_dir(root) / "active.json").read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) and data.get("version") and data.get("folder") else None
    except (OSError, ValueError):
        return None

CONTROL_VERSION_TIMEOUTS = (240, 360)

def _control_version(interpreter: str, entry: Path, stage: Path, ctx: Context, version: str):
    last_error = None
    done = None
    for attempt, timeout in enumerate(CONTROL_VERSION_TIMEOUTS):
        try:
            done = subprocess.run([interpreter, str(entry), "--version"], capture_output=True, text=True, errors="replace", timeout=timeout, cwd=str(stage),
                                  env={**ctx.environ, "PYTHONNOUSERSITE": "1", "LITOR_NO_ACQUIRE": "1", "LITOR_HANDOVER": "1"},
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            last_error = None
            if done.returncode == 0 and version in done.stdout:
                return done
        except (OSError, subprocess.SubprocessError) as exc:
            last_error = exc
        if attempt + 1 < len(CONTROL_VERSION_TIMEOUTS):
            ctx.say("test", f"Control {version} did not answer yet (a virus scanner may be checking it); trying once more", component="control")
    if last_error is not None:
        raise TestStartFailed(f"Control {version}", f"{type(last_error).__name__}: {last_error}") from None
    return done

def _failed_mark_is_old(mark: dict, ctx: Context, hours: float = 24.0) -> bool:
    try:
        then = dt.datetime.fromisoformat(str(mark.get("at")))
        if then.tzinfo is None:
            then = then.replace(tzinfo=dt.timezone.utc)
        return (ctx.now or dt.datetime.now(dt.timezone.utc)) - then > dt.timedelta(hours=hours)
    except (TypeError, ValueError):
        return False

def app_public_key(environ=None) -> str | None:
    environ = os.environ if environ is None else environ
    explicit = environ.get("LITOR_APP_UPDATE_PUBKEY")
    if explicit:
        return explicit
    try:
        data = json.loads(signing.BUILTIN_KEYS.read_text(encoding="utf-8-sig"))
        value = data.get("app_minisign_public")
        return value if isinstance(value, str) and value else None
    except (OSError, ValueError):
        return None

def pending_changes(feed: feedmod.Feed, ctx: Context, state: State, *, engine: bool = True, control: bool = True) -> list[str]:
    out = []
    if engine:
        decision = decide_engine(feed, ctx, state)
        if decision["status"] in ("install", "available") or (ctx.force and decision["status"] in ("failed-before", "skipped")):
            offered = (decision.get("offered") or {}).get("version")
            have = (decision.get("installed") or {}).get("version")
            out.append(f"engine {have} -> {offered}" if have else f"engine {offered}")
    if control:
        decision = decide_control(feed, ctx, state)
        if decision["status"] == "available":
            out.append(f"Control {decision['installed']} -> {decision['offered']}")
    return out

def _model_check(ctx: Context, feed: feedmod.Feed, state: State, *, engine: bool, control: bool) -> None:
    changes = pending_changes(feed, ctx, state, engine=engine, control=control)
    if not changes:
        return
    if ctx.wait:
        wait_until_idle(ctx.serving, wait=ctx.wait, emit=ctx.emit, cancel=ctx.cancel, poll=ctx.poll)
    serving = ctx.serving()
    if not serving:
        return
    gate = getattr(ctx, "gate", None)
    if gate is None:
        raise Busy(serving)
    gate.consent(serving, "It would update the " + " and the ".join(changes) + ".")

def _shape_steps(ctx: Context, feed: feedmod.Feed, engine: bool) -> list:
    if not engine:
        return []
    from litor_ctl import shape_engine
    return [(shape_engine.component_id(shape), (lambda shape=shape: shape_engine.update_one(ctx, feed, shape, install_missing=False)))
            for shape in shape_engine.installed_shapes(ctx.components)]

