from __future__ import annotations

import os
import re
import subprocess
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

_READY = re.compile(r"^READY\s+(\d+)\s+(\S+)\s*$")
_PP = re.compile(r"^PP\s+(\d+)\s+(\d+)\s+([\d.]+)(?:\s+([\d.]+))?\s*$")
_DONE = re.compile(r"^DONE\s+(.*)$")
_TOKEN = re.compile(r"^T\s+(\d+)\s*$")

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
