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

class Engine(Protocol):
    facts: dict[str, Any]

    def measure(self, spec: RequestSet) -> RunResult: ...

    def decode_once(self, tune: dict[str, Any] | None = None, tokens: int = 200) -> float | None: ...

class Session(Protocol):
    def engine(self, args: list[str], env: dict[str, str | None], pre_start: Callable[[], None] | None = None) -> contextlib.AbstractContextManager[Engine]: ...

    def system(self) -> dict[str, Any]: ...

_CUDA_BUSY = re.compile(r"failed to initialize cuda|no cuda-capable device|cuda-capable device\(s\) is/are busy|"
                        r"cuda driver version is insufficient|hipinit.{0,40}(?:fail|error)|no hip-capable device", re.I)

_NATIVE_ERROR = re.compile(r"out of memory|cuda(?:malloc|error)|hip(?:malloc|error)|cublas|ze_result|std::bad_alloc|terminate called|assert|abort|"
                           r"segmentation|fatal|failed|error", re.I)
_NATIVE_OOM = re.compile(r"out of memory|cudamalloc|hipmalloc|bad_alloc|cannot allocate", re.I)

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

