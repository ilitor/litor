from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

PAUSE_BUDGET_S = 600.0
PAUSE_MAX_S = 30.0
RUN_MIN_S = 3.0
STOP_FRACTION = 0.70
RESUME_FRACTION = 0.30
POLL_S = 0.5
TRIM_FRACTION = 0.30
TRIM_EVERY_S = 1.0
STOP_CONFIRM_S = 2.0
STOP_CONFIRM_POLL_S = 0.1
SIGSTOP = getattr(signal, "SIGSTOP", 19)
SIGCONT = getattr(signal, "SIGCONT", 18)
OOMD_FULL_SCALE = 4294967295.0
CGROUP_ROOT = Path("/sys/fs/cgroup")
_USER_MANAGER = re.compile(r"/user@(\d+)\.service(?=/|$)")

def manager_cgroup(cgroup_text: str | None = None) -> str | None:
    try:
        text = Path("/proc/self/cgroup").read_text(encoding="utf-8") if cgroup_text is None else cgroup_text
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("0::"):
            m = _USER_MANAGER.search(line[3:])
            if m:
                return line[3:][:m.end()]
    return None

def kill_limit_percent(show_text: str) -> float | None:
    values = dict(line.split("=", 1) for line in show_text.splitlines() if "=" in line)
    if values.get("ManagedOOMMemoryPressure", "").strip() != "kill":
        return None
    try:
        raw = float(values.get("ManagedOOMMemoryPressureLimit", "0").strip() or 0)
    except ValueError:
        return None
    return 60.0 if raw <= 0 else round(raw / OOMD_FULL_SCALE * 100.0, 1)

def _run(args: list[str]) -> str | None:
    try:
        done = subprocess.run(args, capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=5, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None

def avg10(text: str) -> float | None:
    m = re.match(r"\s*some\s+avg10=([0-9.]+)", text)
    return float(m.group(1)) if m else None

def applicable(environ=None) -> tuple[Path, float] | None:
    environ = os.environ if environ is None else environ
    if not sys.platform.startswith("linux") or environ.get("LITOR_OOMD_PACER") == "0":
        return None
    cg = manager_cgroup()
    if cg is None:
        return None
    pressure = CGROUP_ROOT / cg.lstrip("/") / "memory.pressure"
    try:
        if avg10(pressure.read_text(encoding="utf-8")) is None:
            return None
    except OSError:
        return None
    if _run(["systemctl", "is-active", "systemd-oomd"]) is None:
        return None
    unit = cg.rsplit("/", 1)[-1]
    shown = _run(["systemctl", "show", unit, "-p", "ManagedOOMMemoryPressure", "-p", "ManagedOOMMemoryPressureLimit"])
    limit = kill_limit_percent(shown) if shown else None
    return (pressure, limit) if limit else None

ROOM_MIN_CACHE = 1 << 30
ROOM_FREE_FRACTION = 0.8
ROOM_FREE_FRACTION_BOXED = 1.1
ROOM_MIN_FREED = 256 << 20
ROOM_MAX_FILES = 200000

def size_words(nbytes: int) -> str:
    return f"{nbytes / 1e9:.0f} GB" if nbytes >= 1e9 else f"{nbytes / 1e6:.0f} MB"
_DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", None)

def _arg_files(args) -> list[Path]:
    found: list[Path] = []
    folders: list[Path] = []
    for item in args:
        text = str(item)
        if not os.path.isabs(text):
            continue
        p = Path(text)
        try:
            if p.is_file():
                found.append(p)
            elif p.is_dir():
                folders.append(p)
        except OSError:
            continue
    for folder in folders:
        for root, _dirs, files in os.walk(folder):
            for name in files:
                found.append(Path(root) / name)
                if len(found) >= ROOM_MAX_FILES:
                    return found
    return found

def ple_table_file(args) -> Path | None:
    items = [str(a) for a in args]
    io = None
    for i, a in enumerate(items):
        if a == "--ple-io" and i + 1 < len(items):
            io = items[i + 1]
    if io == "direct":
        return None
    for i, a in enumerate(items):
        if a == "--ple-gguf" and i + 1 < len(items) and os.path.isabs(items[i + 1]):
            return Path(items[i + 1])
    return None

def _same_file(a: Path, b: Path) -> bool:
    try:
        return a == b or os.path.samefile(a, b)
    except OSError:
        return False

def _drop_cache(path: Path) -> bool:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        os.posix_fadvise(fd, 0, 0, _DONTNEED)
        return True
    except (OSError, AttributeError):
        return False
    finally:
        os.close(fd)

def _stat_value(cgroup_dir: Path, key: str) -> int | None:
    try:
        for line in (cgroup_dir / "memory.stat").read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition(" ")
            if name == key:
                return int(value)
    except (OSError, ValueError):
        pass
    return None

def in_container(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return sys.platform.startswith("linux") and (os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv") or bool(environ.get("container")))

def _meminfo_cached() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("Cached:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None

def _mem_free() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemFree:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None

def make_room(args, say=None, environ=None, *, found=None, drop=_drop_cache, cache_of=None, free_of=None, sizes=None) -> int:
    environ = os.environ if environ is None else environ
    debug = environ.get("LITOR_OOMD_DEBUG") == "1"

    def why(text: str) -> int:
        if debug:
            print(f"[litor] memory guard (debug): make_room: {text}", flush=True)
        return 0
    try:
        if environ.get("LITOR_OOMD_ROOM") == "0" or _DONTNEED is None:
            return why("turned off")
        guard = applicable(environ) if found is None else found
        boxed = guard is None and found is None and in_container(environ)
        if guard is None and not boxed:
            return why("not below a user manager watched by systemd-oomd")
        if boxed:
            cache = cache_of or _meminfo_cached
            fraction = ROOM_FREE_FRACTION_BOXED
        else:
            cg = manager_cgroup()
            if cg is None and found is None:
                return why("no user manager cgroup")
            cgroup_dir = CGROUP_ROOT / (cg or "").lstrip("/")
            cache = (cache_of or (lambda: _stat_value(cgroup_dir, "file")))
            fraction = ROOM_FREE_FRACTION
        before = cache()
        if before is None or before < ROOM_MIN_CACHE:
            return why(f"file cache of the manager {before} < {ROOM_MIN_CACHE}")
        files = _arg_files(args)
        total = 0
        for p in files:
            try:
                total += (sizes or (lambda q: q.stat().st_size))(p)
            except OSError:
                continue
        free = (free_of or _mem_free)()
        if not files or total <= 0 or free is None or free >= fraction * total:
            return why(f"enough room: free {free}, files {len(files)}, bytes {total}")
        kept = ple_table_file(args)
        for p in files:
            if kept is not None and _same_file(p, kept):
                continue
            drop(p)
        after = cache()
        freed = max(0, before - (after if after is not None else before))
        if freed < ROOM_MIN_FREED and free_of is None:
            time.sleep(0.3)
            later = _mem_free()
            if later is not None:
                freed = max(freed, later - free)
        if debug:
            print(f"[litor] memory guard (debug): make_room: cache {before} -> {after}, {len(files)} files, free {free}", flush=True)
        if freed >= ROOM_MIN_FREED:
            (say or (lambda text: print(text, flush=True)))(
                f"[litor] memory guard: freed {size_words(freed)} of memory that still held copies of this model's files from an earlier start, "
                + ("so that loading does not run short of memory and a memory guard of this computer (such as systemd-oomd) does not end the container"
                   if boxed else "so that loading does not run short of memory and this desktop (systemd-oomd) does not end it"))
        return freed
    except Exception as exc:
        return why(f"error {type(exc).__name__}: {exc}")

def process_state(pid: int) -> str | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        return text[text.rindex(")") + 2:].split()[0]
    except (OSError, ValueError, IndexError):
        return None

class Pacer:

    def __init__(self, pid: int, read, limit: float, say, *, alive, kill=os.kill, now=time.monotonic, sleep=time.sleep,
                 budget: float = PAUSE_BUDGET_S, state=None, trim=None):
        self.trim, self.last_trim, self.trimmed = trim, -TRIM_EVERY_S, False
        self.pid, self.read, self.say, self.alive = pid, read, say, alive
        self.kill, self.now, self.sleep, self.budget = kill, now, sleep, budget
        self.state = state
        self.stop_at, self.resume_at = limit * STOP_FRACTION, limit * RESUME_FRACTION
        self.limit = limit
        self.pauses = 0
        self.unstoppable = 0
        self.paused_s = 0.0
        self.stopped = False

    def _maybe_trim(self, value) -> None:
        if self.trim is None or value is None or value < self.limit * TRIM_FRACTION or self.now() - self.last_trim < TRIM_EVERY_S:
            return
        self.last_trim = self.now()
        try:
            self.trim()
        except Exception:
            return
        if not self.trimmed:
            self.trimmed = True
            self.say("[litor] memory guard: memory is tight, so the memory that holds copies of the model's file is given back as it loads "
                     "(this does not slow the load)")

    def run(self, loading: threading.Event) -> None:
        last_cont = self.now() - RUN_MIN_S
        try:
            while self.alive() and not loading.is_set():
                value = self.read()
                self._maybe_trim(value)
                if value is not None and value >= self.stop_at and self.now() - last_cont >= RUN_MIN_S:
                    if self.paused_s >= self.budget:
                        self.say(f"[litor] memory guard: the engine was paused for {self.paused_s:.0f} s in all and is not paused any more; "
                                 "the load goes on (this desktop may still end it)")
                        return
                    self._pause(value, loading)
                    last_cont = self.now()
                    continue
                self.sleep(POLL_S)
        finally:
            self._cont()
            if self.pauses and loading.is_set():
                self.say(f"[litor] memory guard: the load needed {self.pauses} short pause(s), {self.paused_s:.0f} s in all, so that this desktop did not end it")

    def _took_hold(self) -> bool:
        if self.state is None:
            return True
        end = self.now() + STOP_CONFIRM_S
        while True:
            letter = self.state()
            if letter is None or letter == "T":
                return True
            if not self.alive():
                return True
            if self.now() >= end:
                return False
            self.sleep(STOP_CONFIRM_POLL_S)

    def _pause(self, value: float, loading: threading.Event) -> None:
        start = self.now()
        try:
            self.kill(self.pid, SIGSTOP)
        except OSError:
            return
        self.stopped = True
        if not self._took_hold():
            self._cont()
            self.unstoppable += 1
            return
        self.pauses += 1
        self.say(f"[litor] memory guard: this desktop (systemd-oomd) ends a program when memory has been under strain for 20 s "
                 f"(now {value:.0f} %, its limit {self.limit:.0f} %). The engine waits a few seconds while memory settles (pause {self.pauses}).")
        try:
            while self.alive() and not loading.is_set() and self.now() - start < PAUSE_MAX_S and self.paused_s + (self.now() - start) < self.budget:
                v = self.read()
                if v is not None and v <= self.resume_at:
                    break
                self.sleep(POLL_S)
        finally:
            self._cont()
            self.paused_s += self.now() - start

    def _cont(self) -> None:
        if self.stopped:
            self.stopped = False
            try:
                self.kill(self.pid, SIGCONT)
            except OSError:
                pass

def killed_words(rc, environ=None) -> str:
    try:
        if rc != -9 or applicable(environ) is None:
            return ""
    except Exception:
        return ""
    return ("\n  This desktop's memory guard (systemd-oomd) most likely ended it: it ends a program when memory has been under strain for 20 s, "
            "and a large model loading can do that. Close other programs and start again; a text console or an ssh login is not watched by it.")

def trim_files(args) -> list[Path]:
    items = [str(a) for a in args]
    return [Path(items[i + 1]) for i, a in enumerate(items[:-1]) if a == "--native" and os.path.isabs(items[i + 1]) and Path(items[i + 1]).is_file()]

def start(proc, loading: threading.Event, say=None, args=None) -> threading.Thread | None:
    try:
        found = applicable()
        if found is None:
            return None
        pressure, limit = found
        say = say or (lambda text: print(text, flush=True))

        def read() -> float | None:
            try:
                return avg10(pressure.read_text(encoding="utf-8"))
            except OSError:
                return None
        targets = trim_files(args or []) if os.environ.get("LITOR_OOMD_TRIM") != "0" else []
        pacer = Pacer(proc.pid, read, limit, say, alive=lambda: proc.poll() is None, state=lambda: process_state(proc.pid),
                      trim=(lambda: [_drop_cache(p) for p in targets]) if targets else None)
        thread = threading.Thread(target=pacer.run, args=(loading,), name="litor-oomd-pacer", daemon=True)
        thread.start()
        return thread
    except Exception:
        return None
