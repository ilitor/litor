from __future__ import annotations

import contextlib
import json
import os
import random
import re
import secrets
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol

from litor_ctl import loopback, tune_machine
from litor_ctl.childenv import quiet_crash_env

class StartFailed(RuntimeError):

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason

@dataclass
class RequestSet:

    warmups: int = 1
    decodes: int = 3
    decode_tokens: int = 200
    pp_tokens: int = 4096
    long_tokens: int = 0
    clients: int = 1
    load_rounds: int = 3

@dataclass
class RunResult:
    status: str = "PASS"
    reason: str = ""
    load_s: float | None = None
    decode_tok_s: float | None = None
    decode_runs: list[float] = field(default_factory=list)
    pp_tok_s: float | None = None
    pp_cold_tok_s: float | None = None
    ttft_s: float | None = None
    pp_long_tok_s: float | None = None
    load_tok_s: float | None = None
    load_runs: list[float] = field(default_factory=list)
    rss_peak_mib: float | None = None
    vram_used_mib: float | None = None
    vram_added_mib: float | None = None
    min_avail_mib: float | None = None
    facts: dict[str, Any] = field(default_factory=dict)
    wall_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

class Engine(Protocol):
    facts: dict[str, Any]

    def measure(self, spec: RequestSet) -> RunResult: ...

    def decode_once(self, tune: dict[str, Any] | None = None, tokens: int = 200) -> float | None: ...

class Session(Protocol):
    def engine(self, args: list[str], env: dict[str, str | None], pre_start: Callable[[], None] | None = None) -> contextlib.AbstractContextManager[Engine]: ...

    def system(self) -> dict[str, Any]: ...

_FACTS = [
    ("slots", re.compile(r"expert cache (\d+) slots"), int),
    ("workers", re.compile(r"(\d+) (?:expert-)?pool workers"), int),
    ("cpu_threads", re.compile(r"(\d+) CPU threads"), int),
    ("pcie_gbs", re.compile(r"PCIe probe: ([\d.]+) GB/s"), float),
    ("pcie_frac", re.compile(r"-> pcie_frac ([\d.]+)"), float),
    ("chunk", re.compile(r"prompt chunk auto: (\d+) tokens"), int),
    ("avail_gib", re.compile(r"available ([\d.]+) GiB \(MemAvailable"), float),
    ("loaded_gib", re.compile(r"loaded ([\d.]+) GiB at"), float),
    ("batch_slots", re.compile(r"batch_slots=(\d+)"), int),
]

def parse_facts(text: str) -> dict[str, Any]:
    facts: dict[str, Any] = {}
    for key, rx, cast in _FACTS:
        found = rx.findall(text)
        if found:
            try:
                facts[key] = cast(found[-1])
            except ValueError:
                pass
    if "workers" not in facts and "cpu_threads" in facts:
        facts["workers"] = facts["cpu_threads"]
    low = text.lower()

    facts["resident_ram"] = bool(re.search(r"resident ram mode|resident complement|resident [\d.]+ gib, pinned|low-ram mode", low))
    facts["hybrid_experts"] = "hybrid experts" in low or "hybrid:" in low
    facts["unknown_argument"] = bool(re.search(r"unknown argument|unrecognized (?:argument|option)", low))
    return facts

_CUDA_BUSY = re.compile(r"failed to initialize cuda|no cuda-capable device|cuda-capable device\(s\) is/are busy|"
                        r"cuda driver version is insufficient|hipinit.{0,40}(?:fail|error)|no hip-capable device", re.I)

_NATIVE_ERROR = re.compile(r"out of memory|cuda(?:malloc|error)|hip(?:malloc|error)|cublas|ze_result|std::bad_alloc|terminate called|assert|abort|"
                           r"segmentation|fatal|failed|error", re.I)
_NATIVE_OOM = re.compile(r"out of memory|cudamalloc|hipmalloc|bad_alloc|cannot allocate", re.I)

def native_failure(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines()
             if _NATIVE_ERROR.search(ln) and not re.search(r"memory guard: (?:limit|the available)", ln, re.I)]
    return " | ".join(lines[-2:])[:300]

def failure_kind(text: str, returncode: int | None) -> tuple[str, str]:
    low = text.lower()
    lines = [ln.strip() for ln in text.splitlines()
             if re.search(r"unknown argument|unrecognized|invalid value|out of memory|cannot|failed|error|refus|killed", ln, re.I)
             and not re.search(r"memory guard: (?:limit|the available)", ln, re.I)]
    reason = " | ".join(lines[:3])[:300]
    if re.search(r"unknown argument|unrecognized (argument|option)", low):
        return "UNSUPPORTED", reason or "the engine does not accept one of the settings"
    if _CUDA_BUSY.search(text):
        return "FAIL_BOOT", ("the graphics card could not be opened by the measuring engine; it is probably in use by the "
                             "loaded model. Unload the model and tune again (" + reason + ")")[:400]
    if re.search(r"out of memory|memory guard: (?:refus|not enough|too)|cannot allocate|std::bad_alloc|\boom\b|(?:^|\n)killed(?:\r?\n|$)", low) or returncode in (-9, 137, 3221226505):
        return "OOM", reason or "the engine ran out of memory"
    return "FAIL_BOOT", reason or f"the engine stopped while starting (exit {returncode})"

_SENTENCES = (
    "The harbour town woke slowly, with fishing boats knocking against the wooden piers.",
    "A small team measured how long each step of the process took and wrote the numbers in a notebook.",
    "Rain fell on the old railway station while a clerk sorted letters by hand.",
    "The recipe asked for two cups of flour, a pinch of salt and patience.",
    "In the library, a quiet reader turned pages while the clock in the hall struck three.",
    "Engineers compared the two bridges and noted how each handled wind and weight.",
    "The orchard produced more apples than the village could eat, so the surplus went to the city market.",
    "She packed a map, a flask of tea and a spare pair of boots for the long walk north.",
    "Each morning the baker lit the oven before dawn and left the shop door unlocked for the milkman.",
    "A careful gardener keeps a record of when each seed is planted and when it first sprouts.",
    "The museum's new wing displayed instruments that once guided ships across open water.",
    "Traffic slowed near the tunnel entrance, and the radio suggested taking the coast road instead.",
    "Two neighbours argued kindly over whose tomato plants had grown taller that summer.",
    "The orchestra tuned together, a single note spreading through the hall until the conductor raised a hand.",
    "He wrote down every question he had about the machine before opening its case.",
    "A river of lanterns floated past the bridge as the festival reached its final evening.",
)

def make_prompt(tokens: int, salt: str, chars_per_token: float = 4.4) -> str:
    rng = random.Random(salt)
    target = int(tokens * chars_per_token)
    parts = [f"Reference {salt}."]
    size = len(parts[0])
    while size < target:
        s = rng.choice(_SENTENCES)
        parts.append(s)
        size += len(s) + 1
    parts.append("Now answer in one short sentence: what is the main subject of the text above?")
    return " ".join(parts)

DECODE_PROMPTS = (
    "Write a long, detailed story about a lighthouse keeper who finds a message in a bottle. Keep going without stopping.",
    "Explain step by step how a bicycle works, covering the frame, wheels, gears, chain and brakes in depth.",
)

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def tune_engine_peak(pid: int) -> float | None:
    try:
        from litor_ctl.tune_engine import process_tree_peak_mib
        return process_tree_peak_mib(pid)
    except Exception:
        return None

