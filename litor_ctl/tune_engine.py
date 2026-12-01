from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from litor_ctl.childenv import quiet_crash_env

DEFAULT_WORKLOAD = {
    "prompt_tokens": 512,
    "max_new": 128,
    "seed": 1,
    "temperature": 0.0,
}

class MeasurementError(RuntimeError):
    pass

@dataclass
class EngineMeasurement:

    tokens_per_s: float

    peak_memory_mib: float | None = None
    prompt_tokens_per_s: float | None = None
    decode_tokens_per_s: float | None = None
    ttft_ms: float | None = None
    client_ttft_ms: float | None = None
    produced: int = 0
    prompt_tokens: int = 0
    finish: str = ""
    memory_mib: float | None = None
    source: str = "engine-serve-protocol"

    mode: str = "protocol"
    raw: dict[str, Any] = field(default_factory=dict)

    def to_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {"tokens_per_s": self.tokens_per_s}
        for key in ("prompt_tokens_per_s", "decode_tokens_per_s", "ttft_ms", "client_ttft_ms",
                    "memory_mib", "peak_memory_mib"):
            value = getattr(self, key)
            if isinstance(value, (int, float)):
                out[key] = float(value)
        return out

_READY = re.compile(r"^READY\s+(\d+)\s+(\S+)\s*$")
_PP = re.compile(r"^PP\s+(\d+)\s+(\d+)\s+([\d.]+)(?:\s+([\d.]+))?\s*$")
_DONE = re.compile(r"^DONE\s+(.*)$")
_TOKEN = re.compile(r"^T\s+(\d+)\s*$")

def parse_done(line: str) -> dict[str, Any]:
    m = _DONE.match(line.strip())
    if not m:
        raise MeasurementError(f"not a DONE line: {line[:120]!r}")
    parts = m.group(1).split()
    if len(parts) < 5:
        raise MeasurementError(f"a DONE line with fewer than 5 fields: {line[:120]!r}")
    try:
        produced = int(parts[0])
        prompt_tokens = int(parts[1])
        prompt_ms = float(parts[2])
        decode_ms = float(parts[3])
    except ValueError as e:
        raise MeasurementError(f"a DONE line with an unreadable number: {line[:120]!r}") from e
    return {
        "produced": produced,
        "prompt_tokens": prompt_tokens,
        "prompt_ms": prompt_ms,
        "decode_ms": decode_ms,
        "finish": parts[4],
        "drafts_accepted": _int(parts[5]) if len(parts) > 5 else None,
        "drafts_offered": _int(parts[6]) if len(parts) > 6 else None,
        "tail": parts[7:],
    }

def _int(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None

def parse_ready(line: str) -> int:
    m = _READY.match(line.strip())
    if not m:
        raise MeasurementError(f"not a READY line: {line[:120]!r}")
    return int(m.group(1))

def parse_pp(line: str) -> dict[str, float]:
    m = _PP.match(line.strip())
    if not m:
        raise MeasurementError(f"not a PP line: {line[:120]!r}")
    out = {"processed": float(m.group(1)), "total": float(m.group(2)), "ms": float(m.group(3))}
    if m.group(4):
        out["tok_s"] = float(m.group(4))
    return out

def measurement_from_protocol(done: dict[str, Any], *, tokens_seen: int,
                              client_ttft_ms: float | None = None,
                              ready_ms: float | None = None) -> EngineMeasurement:
    finish = str(done.get("finish", ""))
    produced = int(done.get("produced", 0))
    if finish in ("cancel", "nonfinite"):
        raise MeasurementError(f"the engine finished with '{finish}', which is not a measurement")
    if produced <= 0:
        raise MeasurementError("the engine produced no tokens")
    if tokens_seen and tokens_seen != produced:

        raise MeasurementError(
            f"the engine reported {produced} tokens but streamed {tokens_seen}; refusing to score it")

    decode_ms = float(done.get("decode_ms") or 0.0)
    prompt_ms = float(done.get("prompt_ms") or 0.0)
    prompt_tokens = int(done.get("prompt_tokens") or 0)

    decode_per_s = (produced * 1000.0 / decode_ms) if decode_ms > 0 else None
    prompt_per_s = (prompt_tokens * 1000.0 / prompt_ms) if prompt_ms > 0 and prompt_tokens else None

    total_ms = prompt_ms + decode_ms
    overall = (produced * 1000.0 / total_ms) if total_ms > 0 else (decode_per_s or 0.0)

    per_token_ms = (decode_ms / produced) if produced else None
    ttft = (prompt_ms + per_token_ms) if per_token_ms is not None else (prompt_ms or None)

    return EngineMeasurement(
        tokens_per_s=overall,
        prompt_tokens_per_s=prompt_per_s,
        decode_tokens_per_s=decode_per_s,
        ttft_ms=ttft,
        client_ttft_ms=client_ttft_ms,
        produced=produced,
        prompt_tokens=prompt_tokens,
        finish=finish,
        raw=dict(done),
    )

class LineReader:

    def __init__(self, stream, name: str = "engine") -> None:
        import queue
        import threading
        self._queue: "queue.Queue[str | None]" = queue.Queue()
        self._stream = stream
        self.name = name
        self._thread = threading.Thread(target=self._pump, daemon=True,
                                        name=f"litor-{name}-reader")
        self._thread.start()

    def _pump(self) -> None:
        try:
            for line in self._stream:
                self._queue.put(line)
        except (OSError, ValueError):
            pass
        finally:

            self._queue.put(None)

    def read_line(self, deadline: float) -> str | None:
        import queue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            line = self._queue.get(timeout=remaining)
        except queue.Empty:
            return None
        if line is None:
            raise EOFError(f"the {self.name} stream ended")
        return line

    def drain_available(self) -> list[str]:
        import queue
        out: list[str] = []
        while True:
            try:
                line = self._queue.get_nowait()
            except queue.Empty:
                return out
            if line is None:
                return out
            out.append(line)

def _windows_tree_peak_mib(pid: int) -> float | None:
    import ctypes
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]

    snapshot = kernel.CreateToolhelp32Snapshot(0x2, 0)
    if snapshot in (None, wintypes.HANDLE(-1).value):
        return None
    rows: list[tuple[int, int]] = []
    try:
        entry = ProcessEntry()
        entry.dwSize = ctypes.sizeof(ProcessEntry)
        more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            rows.append((entry.th32ProcessID, entry.th32ParentProcessID))
            more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    if pid not in {child for child, _ in rows}:
        return None
    wanted = {pid}
    changed = True
    while changed:
        changed = False
        for child, parent in rows:
            if parent in wanted and child not in wanted:
                wanted.add(child)
                changed = True
    total = 0
    for member in wanted:
        handle = kernel.OpenProcess(0x1000 | 0x0010, False, member)
        if not handle:
            handle = kernel.OpenProcess(0x0400 | 0x0010, False, member)
        if not handle:
            continue
        try:
            counters = MemoryCounters()
            counters.cb = ctypes.sizeof(MemoryCounters)
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                total += counters.PeakWorkingSetSize
        finally:
            kernel.CloseHandle(handle)
    return round(total / (1024.0 * 1024.0), 1) if total else None

def process_tree_peak_mib(pid: int) -> float | None:
    if os.name == "nt":
        return _windows_tree_peak_mib(pid)
    try:
        out = subprocess.run(["ps", "-o", "rss=,pid=,ppid=", "-ax"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows: list[tuple[int, int, int]] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            rows.append((int(parts[1]), int(parts[2]), int(parts[0])))
        except ValueError:
            continue
    wanted = {pid}
    changed = True
    while changed:
        changed = False
        for child, parent, _ in rows:
            if parent in wanted and child not in wanted:
                wanted.add(child)
                changed = True
    total = sum(rss for child, _, rss in rows if child in wanted)
    return round(total / 1024.0, 1) if total else None

class EngineHarness:

    def __init__(self, engine: Path, args: dict[str, str], *, workload: dict[str, Any] | None = None,
                 cwd: Path | None = None, env: dict[str, str] | None = None,
                 boot_timeout_s: float = 600.0, request_timeout_s: float = 600.0) -> None:
        self.engine = Path(engine)
        self.args = dict(args)
        self.workload = {**DEFAULT_WORKLOAD, **(workload or {})}
        self.cwd = Path(cwd) if cwd else Path.cwd()
        if env is None:
            from litor_ctl.tuning import engine_env
            env = engine_env(self.engine)
        self.env = env
        self.boot_timeout_s = boot_timeout_s
        self.request_timeout_s = request_timeout_s
        self._proc: subprocess.Popen | None = None
        self._reader: LineReader | None = None
        self.last_measurement: EngineMeasurement | None = None
        self._ready_ms: float | None = None
        self._context: int | None = None

    def _argv(self) -> list[str]:
        from litor_ctl.tuning import engine_command, flag_argv
        argv = [*engine_command(self.engine), "--serve"]
        for flag, value in self.args.items():
            argv.extend(flag_argv(flag, value))
        return argv

    def _start_env(self) -> dict[str, str]:
        from litor_ctl import speed_switches
        return speed_switches.engine_env_defaults(quiet_crash_env(dict(os.environ if self.env is None else self.env)))

    def __enter__(self) -> "EngineHarness":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> None:
        if not self.engine.exists():
            raise MeasurementError(f"the engine binary is not at {self.engine}")
        started = time.monotonic()
        try:
            from server import lifeline
            self._proc = lifeline.popen(
                self._argv(), "engine", cwd=str(self.cwd), env=self._start_env(),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, errors="replace", bufsize=1)
        except OSError as e:
            raise MeasurementError(f"the engine could not be started: {e}") from e

        self._reader = LineReader(self._proc.stdout, "engine")
        deadline = time.monotonic() + self.boot_timeout_s
        while True:
            if time.monotonic() >= deadline:
                if self._proc.poll() is not None:
                    raise MeasurementError(
                        f"the engine exited with code {self._exit_code()} before it was ready"
                        + self._stderr_tail())
                raise MeasurementError(
                    f"the engine did not report READY within {self.boot_timeout_s:.0f}s")
            try:
                line = self._reader.read_line(deadline)
            except EOFError:
                raise MeasurementError(
                    f"the engine exited with code {self._exit_code()} before it was ready"
                    + self._stderr_tail()) from None
            if line is None:

                if self._proc.poll() is not None:
                    raise MeasurementError(
                        f"the engine exited with code {self._exit_code()} before it was ready"
                        + self._stderr_tail())
                continue
            line = line.strip()
            if line.startswith("READY"):
                self._context = parse_ready(line)
                self._ready_ms = (time.monotonic() - started) * 1000.0
                return
            if line.startswith("ERR"):
                raise MeasurementError(f"the engine refused to start: {line}")

    def _exit_code(self) -> int | None:
        if self._proc is None:
            return None
        if self._proc.poll() is None:
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                return None
        return self._proc.returncode

    def _stderr_tail(self, limit: int = 400) -> str:
        if self._proc is None or self._proc.stderr is None:
            return ""
        try:

            if self._proc.poll() is None:
                return ""
            text = self._proc.stderr.read() or ""
            return f"; stderr: {text[-limit:].strip()}"
        except OSError:
            return ""

    def measure(self) -> EngineMeasurement:
        if self._proc is None or self._proc.poll() is not None:
            raise MeasurementError("the engine is not running")
        if self._proc.stdin is None or self._proc.stdout is None:
            raise MeasurementError("the engine has no input/output pipe")

        tokens = self._prompt_tokens()
        flags = (f" temperature={self.workload['temperature']} seed={self.workload['seed']}")
        request = f"GEN {int(self.workload['max_new'])}{flags} {','.join(str(t) for t in tokens)}\n"

        client_start = time.monotonic()
        try:
            self._proc.stdin.write(request)
            self._proc.stdin.flush()
        except (OSError, BrokenPipeError) as e:
            raise MeasurementError(f"the engine stopped accepting work: {e}" + self._stderr_tail()) from e

        deadline = time.monotonic() + self.request_timeout_s
        seen = 0
        client_ttft: float | None = None
        done: dict[str, Any] | None = None
        while True:
            if time.monotonic() >= deadline:
                break
            try:
                raw = self._reader.read_line(deadline)
            except EOFError:
                raise MeasurementError(
                    f"the engine exited with code {self._exit_code()} during the request"
                    + self._stderr_tail()) from None
            if raw is None:
                if self._proc.poll() is not None:
                    raise MeasurementError(
                        f"the engine exited with code {self._exit_code()} during the request"
                        + self._stderr_tail())
                continue
            line = raw.strip()
            if _TOKEN.match(line):
                seen += 1
                if client_ttft is None:
                    client_ttft = (time.monotonic() - client_start) * 1000.0
            elif line.startswith("DONE"):
                done = parse_done(line)
                break
            elif line.startswith("ERR"):
                raise MeasurementError(f"the engine reported an error: {line}")
        if done is None:
            raise MeasurementError(
                f"the engine produced no DONE line within {self.request_timeout_s:.0f}s")

        result = measurement_from_protocol(done, tokens_seen=seen, client_ttft_ms=client_ttft,
                                          ready_ms=self._ready_ms)
        if self._proc is not None:
            result.peak_memory_mib = process_tree_peak_mib(self._proc.pid)
        result.mode = "protocol"
        self.last_measurement = result
        return result

    def _prompt_tokens(self) -> Sequence[int]:
        n = max(1, int(self.workload["prompt_tokens"]))
        return [1000 + (i % 97) for i in range(n)]

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write("QUIT\n")
                self._proc.stdin.flush()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
        except (OSError, ValueError):
            try:
                self._proc.kill()
            except OSError:
                pass
        finally:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
            self._proc = None

def make_measure(engine: Path, workload: dict[str, Any] | None = None,
                 cwd: Path | None = None) -> "callable":
    def measure(candidate) -> dict[str, float]:
        harness = EngineHarness(engine, candidate.args if hasattr(candidate, "args") else candidate,
                                workload=workload, cwd=cwd)
        try:
            harness.start()
            return harness.measure().to_metrics()
        finally:
            harness.close()

    return measure
