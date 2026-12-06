from __future__ import annotations
import sys
if sys.platform == "win32":

    sys.modules["_wmi"] = None

import argparse
import contextlib
import collections
import base64
import hashlib
import hmac
import codecs
import json
import math
import os
import platform
import queue
import random
import re
import secrets
import select
import signal
import socket
import socketserver
import struct
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.request
import uuid
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, urlsplit, unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from server.server_parts.anthropic_api import (
    anthropic_collect,
)
from server.server_parts.base import (
    ANSWER_RESERVE_MIN,
    ANSWER_ROOM_MIN_CAP,
    COALESCE_BURST_MS,
    COALESCE_MIN_REQS,
    COALESCE_PREFILL,
    COALESCE_TOKENS,
    COALESCE_WAIT_MS,
    CTX_SLACK,
    ContextOverflow,
    EFFORT_TEXT,
    EFFORT_TURN,
    ENGINE_SILENCE_S,
    FIT_MIN_ROOM,
    HIGH_EFFORT,
    HOLD_KEY,
    IMAGE_PAD,
    IM_END,
    KEEPALIVE_S,
    LEFTOVER_SETTLE_S,
    LOOPBACK_NAMES,
    CONTENT_LOOP_CHECK_EVERY,
    CONTENT_LOOP_COVERAGE,
    LOOP_CHECK_EVERY,
    LOOP_COVERAGE,
    LOOP_HISTORY_WORDS,
    LOOP_TAIL_CHARS,
    LOOP_TAIL_PERIOD,
    LOW_EFFORT,
    PAR_COUNTERS,
    PICTURE_FORMATS,
    PP_CHUNK_MAX,
    PP_FLOOR_TOK_S,
    PP_SLACK,
    RATE_MIN_SPAN_S,
    RATE_WINDOW_S,
    REASONING_CLOSE,
    REASONING_WRAP_UP,
    REPEAT_STOP_TOKENS,
    SESSION_WAIT_MAX_S,
    STALL_CPU_EPS_S,
    STALL_IO_EPS_B,
    V1_V1_ALIASES,
    VISION_START,
    _timeout_env,
    engine_frozen,
    fit_floor,
    content_repeat_coverage,
    focused_recovery_prompt,
    listen_problem,
    reasoning_repeat_coverage,
    rttime_limit_note,
    write_temporary,
)
from server.server_parts.core import (
    Detokenizer,
    NO_LINE,
    OPENAI_MAX_STOP,
    SPLIT_REFUSED_FEATURES,
    StopMatcher,
    TOOL_RETRY_MIN_ROOM,
    ToolMarkupHold,
    _MARKUP_OPENER,
    _WIN_DEVICES,
    _line_start,
    add_carry,
    allowed_ids,
    answer_speed,
    batch_slots_on,
    carry_leg,
    closest_declared,
    dead_markup_tail,
    markup_names,
    prefill_leg_stats,
    prompt_tokens_seen,
    request_stats,
    request_timings,
    slot_filename_problem,
    slot_save_dir,
    stop_strings,
    token_limit,
    tool_retry_note,
    top_logprobs,
)
from server.server_parts.end_tokens import (
    end_token_ids,
)
from server.server_parts.engines import (
    ByteTokenizer,
    ClientGone,
    DRAFT_COSTS_DEFAULT_PLATFORMS,
    DRAFT_HEAD_FAIL,
    DRAFT_HEAD_HINT,
    ENGINE_REQUEST,
    Engine,
    EngineClosing,
    EngineDied,
    EngineNonFinite,
    EngineSilent,
    EngineStarting,
    EngineStuck,
    FATAL_PREFIXES,
    GpuBusy,
    HIP_IGPU_ARCHS,
    HOOK_REASON_MAX,
    ModelBusy,
    PAGE_CSP,
    PARALLEL_MAX,
    QueueCancelled,
    QueueWaitExpired,
    SPLIT_MAX_LANES,
    ServerStopping,
    SessionRefused,
    TRANSIENT_START_MARKS,
    VisionNoRoom,
    _BTRACE,
    _POOL_CORES_OK,
    _RequestOwned,
    _VISION_ARCH_SIGNS,
    _WIN_CRASH,
    _dir_writable,
    _echoing,
    _engine_texts,
    _gpu_numbers,
    btrace,
    card_note,
    card_roles_lines,
    conversation_cache_view,
    conversation_slots,
    cpu_isa_words,
    died_note,
    draft_costs_default,
    draft_costs_dir,
    engine_arch_note,
    engine_binary,
    engine_crashed,
    engine_exit_words,
    engine_has_text,
    engine_silence_s,
    experts_loading_words,
    gpu_all_off,
    gpu_list,
    gpu_roles_active,
    gpu_speed_scores,
    hip_no_card_message,
    hip_speed_scores,
    hook_echo,
    hook_reason,
    hook_text,
    igpu_cards,
    layer_split_of,
    layer_split_value,
    learned_profile_args,
    monitored_gpu,
    network_path,
    own_path_context_warning,
    parallel_args,
    parallel_flag_conflicts,
    parallel_slots,
    parse_batch_window_sample,
    parse_engine_stage_line,
    parse_hip_devices,
    parse_stage_in_flight_sample,
    pick_hip_devices,
    pool_cores_args,
    profile_shape,
    read_engine_stage_log,
    sh_stream_warning,
    start_exit_note,
    start_failure_hint,
    start_log_marks,
    start_log_tail,
    start_log_text,
    unload_wait,
    helper_gpus,
    visible_device_order,
    vision_log_size,
    vision_log_tail,
    vision_start_error,
)
from server.server_parts.http_api import (
    BadBody,
    CARD_PENALTIES,
    DESKTOP_FREE_MIB,
    DESKTOP_RESERVE_MIB,
    FAMILY_MODEL_NAMES,
    FAULTHANDLER_OFF,
    MODEL_CARD_SAMPLING,
    READER_NEEDS_MIB,
    SAMPLING_ALIASES,
    SHARED_KEYS,
    SPLIT_KEYS,
    Server,
    VISION_ON_DEMAND_BY_DEFAULT,
    VISION_RESERVE_MIB,
    _ON_DEMAND_NOT_WITH,
    _component_exe,
    _history_call_names,
    _is_ip,
    _name_in,
    allowed_hosts_of,
    anthropic_error_type,
    api_key_of,
    apply_saved_tuning,
    arm_faulthandler,
    asks_greedy,
    check_request_sampling,
    clean_shared_defaults,
    default_model_name,
    desktop_vram_note,
    explicit_no_key,
    host_allowed,
    host_name,
    key_list,
    key_matches,
    lift_reasoning_effort_arg,
    linux_desktop,
    load_shared_settings,
    model_card_sampling,
    open_server_warning,
    origin_allowed,
    origins_of,
    parse_config_text,
    read_config,
    sampling_defaults_from_config,
    split_joined_args,
    tool_call_recovery_setting,
    undeclared_tool_calls_setting,
    warn_budget_over_ram,
    warn_tight_ram,
    with_component_engine,
    with_current_reader,
    with_history_tools,
)
from server.server_parts.openai_api import (
    LPLines,
    LogprobEntries,
    PP_DONE_TAIL,
    _is_json,
    _same_json,
    _structured_logprobs,
    _with_reasoning,
    logprob_span,
    openai_collect,
)
from server.frontend import (CALL_END, CALL_START, FUNC_END, FUNC_START, THINK_END, ChatTemplate, Event, OutputParser,
                            parser_for_template, anthropic_to_messages, anthropic_tools,
                            forced_call, images_of, literal_tags, mark_think_literals, openai_to_messages, require_messages,
                            tool_choice_of, unmark_think_literals)
from server.mcp import McpCancelled, hub_from_config, resolve_image_results
from server import appendlog
from server import runconfig
from server import expert_heat
from server import commit_limit
from server import oomd_pacer
from server import lastrun
from server.webfiles import subtree_file as web_subtree_file
from litor_ctl import engine_component
from litor_ctl import tls
from litor_ctl.childenv import arena_env, limit_own_arenas, quiet_crash_env
from litor_ctl import reader_room

tls.install()
from litor_ctl import hipblaslt_tuning
from litor_ctl import speed_switches
from litor_ctl import vision_reader
from litor_ctl import draft_layer
from litor_ctl import drafting
from litor_ctl import vram_fit
from litor_ctl import user_args
from litor_ctl import gpu_roles
from server import ready as ready_file
from server import owner_guard
from server import launch_identity
from server import logit_bias as bias_api
from server import lifeline
from server.structured import StructuredOutputError, prepare_format, validated_json, extract_json
from server import responses as responses_api
from server.models import Catalog, lmstudio_dir
from server import inkling as inkling_family
from server.frontend import JsonOutputParser
from server.responses import ResponsesError, error_body as responses_error_body
from server import images as images_api

def popen(what: str, args: list, role: str = "engine", **kw):
    if os.name == "nt":
        kw.setdefault("creationflags", getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        return lifeline.popen(args, role, **kw)
    except OSError as e:
        if getattr(e, "winerror", None) in (4551, 1260):
            raise OSError(f"Windows blocked {what} ({args[0]}): Smart App Control, or an application-control policy, does "
                          "not let a program that is not signed run. Turn Smart App Control off (Windows Security > App "
                          "& browser control > Smart App Control settings), or - for the image encoder only - run setup "
                          "with --vision no (see docs/TROUBLESHOOTING.md)") from e
        raise

ENGINE_QUIT_WAIT_S, ENGINE_TERM_WAIT_S, ENGINE_KILL_WAIT_S = 20, 5, 20

PREVIEW_CSP = (
    "sandbox allow-scripts allow-forms allow-modals allow-popups allow-downloads; "
    "default-src 'none'; "
    "script-src 'unsafe-inline' 'unsafe-eval' blob: data: https:; "
    "style-src 'unsafe-inline' blob: data: https:; "
    "img-src data: blob: https: http:; "
    "font-src data: blob: https:; "
    "media-src data: blob: https:; "
    "worker-src blob: data:; "
    "connect-src 'none'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'self'"
)
PREVIEW_TTL_S = 900.0
PREVIEW_MAX_ITEMS = 24
PREVIEW_MAX_BYTES = 2 << 20
_PREVIEW_LOCK = threading.Lock()
_PREVIEW_STORE: collections.OrderedDict[str, tuple[float, bytes]] = collections.OrderedDict()

def _prune_previews_locked(now: float):
    cutoff = now - PREVIEW_TTL_S
    expired = [k for k, (ts, _) in _PREVIEW_STORE.items() if ts < cutoff]
    for k in expired:
        _PREVIEW_STORE.pop(k, None)
    while len(_PREVIEW_STORE) >= PREVIEW_MAX_ITEMS:
        _PREVIEW_STORE.popitem(last=False)

def store_preview_html(html: str) -> str:
    if not isinstance(html, str):
        raise ValueError("html must be a string")
    raw = html.encode("utf-8")
    if len(raw) > PREVIEW_MAX_BYTES:
        raise ValueError("preview HTML exceeds 2 MiB limit")
    pid = secrets.token_urlsafe(16)
    now = time.monotonic()
    with _PREVIEW_LOCK:
        _prune_previews_locked(now)
        _PREVIEW_STORE[pid] = (now, raw)
    return pid

def get_preview_html(pid: str) -> bytes | None:
    now = time.monotonic()
    with _PREVIEW_LOCK:
        item = _PREVIEW_STORE.get(pid)
        if item is None:
            return None
        ts, raw = item
        if now - ts > PREVIEW_TTL_S:
            _PREVIEW_STORE.pop(pid, None)
            return None
        _PREVIEW_STORE.move_to_end(pid)
        return raw

def end_leftover_engines(exe: str) -> None:
    if os.environ.get("LITOR_KEEP_LEFTOVERS") == "1":
        return
    try:
        from litor_ctl import procs
        say = lambda text: print(text, flush=True)
        stuck = [r["pid"] for r in procs.end_leftovers(say=say, settle=LEFTOVER_SETTLE_S)["stuck"]]
        stuck += [r["pid"] for r in procs.end_orphans(exe, say=say, settle=LEFTOVER_SETTLE_S) if r["outcome"] == "stuck"]
        if stuck:
            print(f"[litor] WARNING: the engine from an earlier run (process {', '.join(map(str, stuck))}) was told to stop "
                  f"but still holds its memory after {LEFTOVER_SETTLE_S:.0f} s. Starting the next one now can leave this PC "
                  "short of RAM and very slow: wait until that process is gone (it is shown by `ps`/Task Manager), "
                  "or restart the PC if it does not go.", flush=True)
    except Exception as e:
        print(f"[litor] could not check for engines left by an earlier run: {type(e).__name__}", flush=True)

def combined_embeddings_path(vision_dir: Path, nbytes: int) -> Path:
    name = f"req-{uuid.uuid4().hex[:12]}.sve"
    shm = Path("/dev/shm")
    if os.name != "nt" and shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free > 2 * nbytes + (16 << 20):
                return shm / f"litor-vision-{os.getpid()}-{name}"
        except OSError:
            pass
    return Path(vision_dir) / name

QUEUE_BEAT_S = 10.0

STREAM_WRITE_TIMEOUT_S = float(os.environ.get("LITOR_STREAM_WRITE_TIMEOUT_S", "60") or 0)

ENGINE_STALL_S = _timeout_env("LITOR_ENGINE_STALL_S", 90.0)

try:
    ADMIT_SHORT_FIRST = max(0, int(os.environ.get("LITOR_ADMIT_SHORT_FIRST") or 0))
except ValueError:
    ADMIT_SHORT_FIRST = 0
ADMIT_MAX_WAIT_S = _timeout_env("LITOR_ADMIT_MAX_WAIT_S", 30.0) or 0.0

VISION_READY_S = _timeout_env("LITOR_VISION_READY_S", 300.0)
VISION_ENCODE_S = _timeout_env("LITOR_VISION_ENCODE_S", 300.0)
ENGINE_READY_S = _timeout_env("LITOR_ENGINE_READY_S", 900.0)

PEER_STALL_S = _timeout_env("LITOR_PEER_STALL_S", 120.0)

class MockEngine:

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 cycle: bool = False):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0

        self.cycle = bool(cycle)
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            if self.cycle:
                self.script = self.scripts[self.turns % len(self.scripts)]
            else:
                self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        for t in self.script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t

START_RETRIES = max(0, int(os.environ.get("LITOR_START_RETRIES", "3") or 0))

def transient_start_failure(log: str | None, offset: int, elapsed_s: float, rc: int | None = None) -> bool:
    if not log or elapsed_s > 30.0:
        return False
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return False
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    engine_lines = [x for x in lines if not x.startswith("[litor]")]
    if any(m in text for m in TRANSIENT_START_MARKS):
        return all(x.startswith("terminate called") or x.startswith("what()") or
                   any(m in x for m in TRANSIENT_START_MARKS) for x in engine_lines)

    return not engine_lines and rc != 1 and not engine_crashed(rc)

def echo_requests(log_path: str, offset: int) -> None:
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.2)
                continue
            m = ENGINE_REQUEST.search(line)
            if m:
                read_ms, gen_ms = float(m["read"]), float(m["gen_ms"])
                print("[litor] request prompt %s cached %s output %s prompt_read %.0f ms total %.0f ms prefill %s "
                      "tok/s decode %s tok/s" % (m["prompt"], m["reused"], m["gen"], read_ms, read_ms + gen_ms, m["pp"],
                                                 m["tg"]), flush=True)

OPENS_BROWSER = False

def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    gb = 0.0
    if "--native" in args:
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    loading = experts_loading_words(args, size)
    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)

    say("weights", "[litor] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line or "experts via mmap" in line:
                    say("arena", f"[litor] {loading}\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait and don't close this window"
                                 + ("; the browser opens when it is ready." if OPENS_BROWSER else "; the server says when it is ready."))
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[litor] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[litor] filling the GPU's expert cache ({n}) ...")
                elif "session is up" in line:
                    say("up", "[litor] almost ready ...")
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[litor] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)

class ConvCacheLog:

    CLEARED = re.compile(
        r"litor serve: after non-finite logits \(#879\): (?:the restored session replaces the live one; dropped \d+ parked "
        r"conversations?|dropped the live session, \d+ checkpoints?, \d+ parked conversations? and \d+ idle slots? "
        r"\(\d+ running slots? not kept after their reply\); reading this prompt from token 0)$")
    EVENT = re.compile(r"conversation cache: (parked|skipped|restored) (\d+) tokens.*?parked=(\d+) bytes=(\d+)"
                       r"(?: evictions=(\d+))?")
    DROPPED = re.compile(r"conversation cache: dropped \d+ superseded .*?parked=(\d+)")

    SKIP = re.compile(r"conversation cache: (?:skip parking \((.*)\)|allocation failed; skip parking)")
    REASONS = (("gave no memory back", "ram_no_progress"), ("physical RAM admission", "ram_floor"),
               ("RAM floor after capture", "ram_after_capture"), ("exceeds available budget", "budget"),
               ("below the", "short"), ("stage CUDA", "estimate"))
    READ_MAX = 1 << 20

    def __init__(self):
        self.key, self.pos = None, 0
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.state = {"parked": 0, "bytes": 0, "evictions": 0, "parks": 0, "restores": 0, "last_event": None,
                      "last_tokens": None, "last_at": None, "refused": {}, "refused_total": 0, "last_refused": None}

    def poll(self, path, start) -> dict:
        with self.lock:
            st = self._poll(path, start)
            st["refused"] = dict(st["refused"])
            return st

    def _refused(self, reason: str) -> None:
        st = self.state
        st["refused"][reason] = st["refused"].get(reason, 0) + 1
        st["refused_total"] += 1
        st["last_refused"] = reason

    def _poll(self, path, start) -> dict:
        if not path or start is None:
            return dict(self.state)
        if self.key != (path, start):
            self.key, self.pos = (path, start), start
            self.reset()
        try:
            size = os.path.getsize(path)
            if size < self.pos:
                self.pos = 0
            if size - self.pos > self.READ_MAX:
                self.pos = size - self.READ_MAX
            with open(path, "rb") as f:
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError:
            return dict(self.state)
        end = data.rfind(b"\n") + 1
        self.pos += end
        now = time.time()
        for line in data[:end].decode("utf-8", "replace").splitlines():
            if "conversation cache:" not in line:
                if self.CLEARED.fullmatch(line):
                    self.state["parked"] = self.state["bytes"] = 0
                continue
            m = self.EVENT.search(line)
            if m:
                st = self.state
                st["parked"], st["bytes"] = int(m.group(3)), int(m.group(4))
                if m.group(5) is not None:
                    st["evictions"] = int(m.group(5))
                if m.group(1) != "skipped":
                    st["parks" if m.group(1) == "parked" else "restores"] += 1
                    st["last_event"], st["last_tokens"], st["last_at"] = m.group(1), int(m.group(2)), now
                else:
                    self._refused("put")
                continue
            m = self.DROPPED.search(line)
            if m:
                self.state["parked"] = int(m.group(1))
                continue
            m = self.SKIP.search(line)
            if m:
                text = m.group(1)
                if text is None:
                    self._refused("alloc")
                else:
                    self._refused(next((r for k, r in self.REASONS if k in text), "estimate" if text else "other"))
        return dict(self.state)

EOS_IDS = {248044, 248046}

def configure_batch_telemetry_env(env: dict, cfg: dict, override: bool | None) -> None:
    choice = override if override is not None else cfg.get("batch_telemetry")
    if choice is True:
        env["LITOR_BATCH_TELEMETRY"] = "1"
    elif choice is False:
        env.pop("LITOR_BATCH_TELEMETRY", None)

class LitorEngine:
    silence_s = ENGINE_SILENCE_S
    silent_note = None
    gpu_busy = None
    last_err = None
    batch = 0
    _ctl_mode = _RequestOwned()
    _ctl_result = _RequestOwned()
    _yielded = _RequestOwned()
    _last_done = _RequestOwned()
    _ctl_erred = _RequestOwned(False)
    _ctl_held = _RequestOwned(False)
    CONTROL_WAIT_S = 300.0
    DRAIN_TIMEOUT_S = 300.0
    QUARANTINE_S = 600.0

    @property
    def last(self):
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            if not hasattr(tl, "last"):
                tl.last = {}
            return tl.last
        return self.__dict__.get("_last", {})

    @last.setter
    def last(self, value):
        self.__dict__["_last"] = value
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            tl.last = value

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, lazy: bool = False, cpus: list[int] | None = None, _attempt: int = 0,
                 retry_args: list[str] | None = None, retry_vram_args: list[str] | None = None):

        self.spawn = (exe, list(args), cwd, log, env, False, cpus)

        self.split_engine = os.path.basename(str(exe)).startswith("litor-split")
        self.session_save_reclaim = '--session-save-reclaim' in args
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack")}
        self.model_path = paths.get("--native") or paths.get("--pack", "pack/full")
        self.log_path = log
        self.proc, self.pump, self.log = None, None, None
        self.ended, self.unloaded = True, True
        self.max_context = int(args[args.index("--max-context") + 1]) if "--max-context" in args else 4096
        self.can_stop = False
        self.can_hold = False
        self.can_hold_batch = False
        self.last = {}
        self.info = {}
        self.terminal_stages: list[dict] = []
        self.terminal_batch_sample: dict | None = None
        self.terminal_stage_sample: dict | None = None
        self.prefill_tok_s_mean = None
        self.progress = None
        self.progress_ms = 0
        self.reused = 0
        self.silent_note = None
        self.last_err = None
        try:
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        if lazy:
            return
        self.unloaded = False
        self.log = appendlog.open_append(log) if log else subprocess.DEVNULL
        loading = threading.Event()
        log_start = os.path.getsize(log) if log else 0
        self.log_start = log_start
        if log:
            threading.Thread(target=narrate_start, args=(log, os.path.getsize(log), args, loading),
                             daemon=True).start()

            if os.environ.get("LITOR_REQUEST_LINES") and os.path.abspath(log) not in _echoing:
                _echoing.add(os.path.abspath(log))
                threading.Thread(target=echo_requests, args=(log, os.path.getsize(log)), daemon=True).start()
        if log:
            try:
                self.log.write(f"[litor] {time.strftime('%Y-%m-%d %H:%M:%S')} engine started: {exe} --serve "
                               f"{' '.join(args)}\n")
                self.log.flush()
            except OSError:
                pass
        self.max_context = 0
        pin = {}
        if cpus and hasattr(os, "sched_setaffinity"):
            pin["preexec_fn"] = lambda: os.sched_setaffinity(0, cpus)
        nice = engine_nice(env)
        if nice:
            say_nice = pin.get("preexec_fn")
            pin["preexec_fn"] = lambda: (say_nice() if say_nice else None, os.nice(nice))[0]
            print(f"[litor] engine priority: nice +{nice} (this PC has built-in Radeon graphics that usually draw the desktop; "
                  "LITOR_ENGINE_NICE=0 turns it off)", flush=True)
        end_leftover_engines(exe)
        oomd_pacer.make_room(args)
        spawned_at = time.monotonic()
        try:
            self.proc = popen("the Litor engine", [exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8", errors="replace",
                              bufsize=1, env=env, **pin)
        except OSError:
            loading.set()
            if log:
                self.log.close()
            raise
        proc = self.proc
        oomd_pacer.start(proc, loading, args=args)

        ready_q: queue.Queue = queue.Queue()
        threading.Thread(target=self._ready_pump, args=(self.proc, ready_q), daemon=True).start()
        ready_deadline = None if ENGINE_READY_S is None else time.monotonic() + ENGINE_READY_S
        timed_out = False
        while True:
            left = None if ready_deadline is None else ready_deadline - time.monotonic()
            if left is not None and left <= 0:
                timed_out = True
                break
            try:
                line = ready_q.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                break
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    self.info[k] = int(v) if v.lstrip("-").isdigit() else v
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                self.can_hold = "hold" in f[2:]
                self.can_hold_batch = "holdb" in f[2:]
                break
        loading.set()
        if self.max_context <= 0:
            if timed_out:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=5)
                proc.stdin.close()
                proc.stdout.close()
                if log:
                    self.log.close()
            except (OSError, subprocess.TimeoutExpired):
                pass
            if not timed_out and _attempt < START_RETRIES and \
                    transient_start_failure(log, log_start, time.monotonic() - spawned_at, proc.returncode):
                wait_s = 2.0 * (2 ** _attempt)
                exit_words = engine_exit_words(proc.returncode)
                if start_log_marks(log, log_start):
                    print(f"[litor] the engine stopped while the GPU runtime was starting (most often right after "
                          f"another engine exited, whose GPU queues were still being released"
                          f"{'; ' + exit_words if exit_words else ''}): starting it again in {wait_s:.0f} s "
                          f"(try {_attempt + 2} of {START_RETRIES + 1})", flush=True)
                else:
                    print(f"[litor] the engine exited before it wrote anything to its log"
                          f"{' (' + exit_words + ')' if exit_words else ''}; it may be a GPU runtime that was not "
                          f"ready yet: starting it again in {wait_s:.0f} s (try {_attempt + 2} of {START_RETRIES + 1})",
                          flush=True)
                time.sleep(wait_s)
                LitorEngine.__init__(self, exe, args, cwd, log, env, lazy, cpus, _attempt + 1, retry_args, retry_vram_args)
                return
            short_reason = None if timed_out else vram_fit.engine_stop_reason(start_log_text(log, log_start).splitlines())
            if short_reason and retry_vram_args and retry_vram_args != list(args):

                print(f"[litor] {drafting.line('off', drafting.SHORT_OF_VRAM)}: starting again without a drafter ({short_reason})", flush=True)
                try:
                    with open(log, "a", encoding="utf-8") as handle:
                        handle.write(f"[litor] {time.strftime('%Y-%m-%d %H:%M:%S')} the engine ended before it was ready because a card was short of memory "
                                     f"(exit code {proc.returncode}); starting it again without a drafter\n")
                except (OSError, TypeError):
                    pass
                drafting.remember_note(drafting.SHORT_OF_VRAM)
                LitorEngine.__init__(self, exe, retry_vram_args, cwd, log, env, lazy, cpus, 0, None, None)
                return
            if not timed_out and not short_reason and retry_args and retry_args != list(args):

                print(f"[litor] {drafting.line('mtp', drafting.DIDNT_START)}: starting again with the MTP", flush=True)
                try:
                    with open(log, "a", encoding="utf-8") as handle:
                        handle.write(f"[litor] {time.strftime('%Y-%m-%d %H:%M:%S')} the engine ended before it was ready with the DFlash2 drafter "
                                     f"(exit code {proc.returncode}); starting it again with the MTP\n")
                except (OSError, TypeError):
                    pass
                drafting.remember_note(drafting.DIDNT_START)
                LitorEngine.__init__(self, exe, retry_args, cwd, log, env, lazy, cpus, 0, None, None)
                return
            why = (f"the engine did not report READY within {ENGINE_READY_S:.0f} s" if timed_out else
                   "the engine exited before it was ready")

            note = "" if timed_out else start_exit_note(proc.returncode, exe)
            tail = start_log_tail(log, log_start)
            lines = [x for x in tail.split("\n")[2:] if x.strip()]
            if tail and lines and all(x.strip().startswith("[litor]") for x in lines):
                tail += "\n  (those are the launcher's own lines: the engine itself wrote nothing)"
            raise EngineDied(why + (f" (see {log})" if log else "") + note +
                             start_failure_hint(log, log_start) + tail)
        self.known_ctx = self.max_context

        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        self.terminal_stages = read_engine_stage_log(log, log_start) if log else []
        self.info.pop("commit_warning", None)
        try:
            warned = commit_limit.commit_warning(start_log_text(log, log_start)) if log else None
            if warned:
                self.info["commit_warning"] = warned
        except Exception:
            pass
        try:
            self.info.update(drafting.engine_info(args, start_log_text(log, log_start), drafting.take_note()))
        except Exception:
            pass
        self.ended = False
        self.closing = False

        self.gen = self.__dict__.get("gen", 0) + 1

        self.lines: queue.Queue = queue.Queue()

        asked = next((int(args[args.index(k) + 1]) for k in ("--batch", "--slots", "--parallel") if k in args), 0)
        self.batch = int(self.info.get("batch_slots") or 0)
        if asked and self.batch != asked:
            print(f"[litor] parallel requests: {asked} asked, the engine runs {self.batch or 'one at a time'} "
                  "(its log says why)", flush=True)
        _bg = args[args.index("--batch-groups") + 1] if "--batch-groups" in args else "default"

        groups = int(self.info.get("batch_groups") or 1) if _bg in ("auto", "default") else int(_bg)
        groups = groups if self.batch and groups > 0 and self.batch % groups == 0 else 1
        gs = self.batch // groups if self.batch else 0

        self.slot_order = [g * gs + t for t in range(gs) for g in range(groups)]
        self.slot_group = [b // gs if gs else 0 for b in range(self.batch)]
        self.slot_groups = groups

        groups_run = int(self.info.get("batch_groups") or groups)
        self.slot_gs = gs if groups > 1 and groups_run > 1 and not self.info.get("slot_read") else 0
        self.slot_q = [queue.Queue() for _ in range(self.batch)]
        self.slot_busy = [False] * self.batch

        self.slot_claims: set[int] = set()
        self.slot_releasing: set[int] = set()
        self._orphan_seen: dict[int, float] = {}

        self.slot_held: list[list[int]] = [[] for _ in range(self.batch)]
        self.slot_used = [0.0] * self.batch
        self.slot_live: list[dict | None] = [None] * self.batch

        if "slot_cv" not in self.__dict__:
            self.slot_cv = threading.Condition()
            self.waiting = 0
            self.admitting = 0
            self.par_counters = {"queued": 0, "queue_wait_s": 0.0}
            self.wait_lens: list[list[int]] = []
            self.arrivals = collections.deque(maxlen=64)
            self.ctl_epoch = 0
            self.ctl = threading.Lock()
        self._ctl_erred = False
        self._yielded = None
        self.wlock = threading.Lock()
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()

    def _pump(self):
        proc, lines = self.proc, self.lines
        slot_q = self.slot_q
        slot_busy = self.slot_busy
        log = getattr(self, "log", None)
        line = None
        for line in proc.stdout:

            if line.startswith("ERR ") and log not in (None, subprocess.DEVNULL):
                try:
                    log.write(f"[litor] {time.strftime('%Y-%m-%d %H:%M:%S')} native {line.rstrip()}\n")
                    log.flush()
                except (OSError, ValueError):
                    pass

            if line.startswith(FATAL_PREFIXES):

                if self.proc is proc:
                    self.silent_note = "Unrecoverable native verification failure: " + line[4:].strip()
                    self.ended = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                break
            if line.startswith("BSTAT"):
                sample = parse_batch_window_sample(line)
                if sample is not None and self.proc is proc:
                    self.terminal_batch_sample = {**sample, "observed_monotonic": time.monotonic()}
                continue
            if line.startswith("PSTAT"):
                sample = parse_stage_in_flight_sample(line)
                if sample is not None and self.proc is proc:
                    self.terminal_stage_sample = {**sample, "observed_monotonic": time.monotonic()}
                continue
            if line.startswith(("BT ", "BDONE ")) and slot_q:
                try:
                    b = int(line.split()[1])
                    if 0 <= b < len(slot_q) and not slot_busy[b]:

                        self.stale_frames = getattr(self, "stale_frames", 0) + 1
                        btrace("stale frame dropped", line.strip()[:60])
                        continue
                    slot_q[b].put(line)
                    continue
                except (IndexError, ValueError):
                    pass
            lines.put(line)
        if self.proc is proc:
            self.ended = True
            if line and line.startswith("ERR"):
                self.last_err = line[4:].strip()
        lines.put(None)
        for q in slot_q:
            q.put(None)

    def death_note(self) -> str:
        if getattr(self, "silent_note", None):
            return self.silent_note
        tail = wide = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 262144))
                wide = f.read().decode("utf-8", "replace")
            tail = wide[-4096:]
        except (OSError, TypeError):
            pass

        for line in reversed(wide.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - please report it at github.com/Niko1221/Litor/issues.")
        if (self.last_err or "").startswith("fatal GPU error"):
            return ("The graphics card reported a fatal error (" + self.last_err[len("fatal GPU error:"):].strip()[:160] + "), so the engine "
                    "ended. The next request starts it again. If this repeats, please report it at github.com/Niko1221/Litor/issues "
                    "with the log.")
        proc = self.proc
        rc = proc.poll() if proc is not None else None
        if rc is not None and rc >= 0 and self.last_err:
            return (f"The engine exited (code {rc}) after it reported: {self.last_err} - please report it at "
                    "github.com/Niko1221/Litor/issues with the log.")
        last = next((x.strip() for x in reversed(tail.splitlines()) if x.strip().startswith(("litor", "ERR"))), "")
        if rc is not None and rc >= 0 and last:
            return (f"The engine exited (code {rc}). Its last log line: {last} - if that does not explain it, please "
                    "report it at github.com/Niko1221/Litor/issues with the log.")
        card = next((x.strip() for x in reversed(tail.splitlines())
                     if re.search(r"out of memory", x, re.I) and re.search(r"cuda|hip|vram|gpu|graphics", x, re.I)), "")
        if card and rc != -9:
            return ("The engine stopped because the graphics card ran out of memory (its log says: " + card[:200] + "). Close other programs "
                    "that use the graphics card and try again. If it keeps happening, keep more graphics memory free: "
                    "litor launch --set vram-reserve-mib=2048.")
        rt_note = rttime_limit_note() if rc == -9 else ""
        if rt_note:
            return ("The engine was ended by signal 9. " + rt_note + " If dmesg (sudo dmesg | grep -i -E 'killed "
                    "process|out of memory') shows an out-of-memory kill instead, close other programs or use a smaller "
                    "model (Q2_0 / IQ2_XS).")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        proc = self.proc
        return proc is not None and not getattr(self, "ended", False) and proc.poll() is None

    def exit_code(self):
        if self.proc is None:
            return None
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def unload(self):
        self.close()
        self.unloaded = True

    RESTART_RETRY_S = 15.0

    @staticmethod
    def _ready_pump(proc, out: queue.Queue) -> None:
        done = False
        try:
            for line in proc.stdout:
                out.put(line)
                if line.startswith("READY"):
                    done = True
                    return
        except (OSError, ValueError):
            pass
        finally:
            if not done:
                out.put(None)

    def restart(self, tries: int = 3):
        info = dict(self.info)
        self.starting = True
        try:
            self.close()
            for i in range(tries):

                self.ended = True
                try:
                    self.__init__(*self.spawn)
                    break
                except RuntimeError:
                    try:
                        self.proc.wait(timeout=60)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                    if i == tries - 1:
                        raise
                    print(f"[litor] the engine did not start (try {i + 1} of {tries}); again in "
                          f"{self.RESTART_RETRY_S:g} s", flush=True)
                    time.sleep(self.RESTART_RETRY_S)
        finally:
            self.starting = False

            if "slot_cv" in self.__dict__:
                with self.slot_cv:
                    self.slot_cv.notify_all()
        self.info = {**info, **self.info}

    def _parse_done(self, line):
        f = line.split()
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 14:
            self.last.update(ram_blobs=int(f[11]), file_blobs=int(f[12]), file_mb=float(f[13]))
        if len(f) >= 15:
            self.last.update(prompt_read=int(f[14]))
        if len(f) >= 16:
            self.last.update(offloaded=int(f[15]))
        for tok in f[16:]:
            key, eq, value = tok.partition("=")
            if eq and key in ("chunk", "experts_streamed"):
                try:
                    self.last[key] = int(value)
                except ValueError:
                    pass

    @contextlib.contextmanager
    def _exclusive_control(self):
        ctl = self.__dict__.get("ctl")
        if not self.batch or ctl is None or self._ctl_held:
            yield
            return
        if not ctl.acquire(timeout=self.CONTROL_WAIT_S):
            raise ValueError("a request is still running; try again when it has finished")
        try:
            yield
        finally:
            ctl.release()

    def vram(self, reserve_mib: int | None, timeout: float = 120.0) -> dict:
        with self._exclusive_control():
            return self._vram(reserve_mib, timeout)

    def swap(self, path: str, timeout: float = 60.0) -> int:
        if not self.alive():
            raise EngineDied("the engine is not running")
        self.proc.stdin.write(f"SWAP {path}\n")
        self.proc.stdin.flush()
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                break
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the SWAP command")
            if line.startswith("SWAP rows="):
                return int(line.split("=", 1)[1])
        raise EngineDied("the engine did not answer the SWAP command")

    def _vram(self, reserve_mib: int | None, timeout: float = 120.0) -> dict:
        if not self.alive():
            raise EngineDied("the engine is not running")
        self.proc.stdin.write("VRAM" + ("" if reserve_mib is None else f" {int(reserve_mib)}") + "\n")
        self.proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                raise EngineDied("the engine did not answer the VRAM command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the VRAM command")
            if line.startswith("VRAM "):
                out = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.lstrip("-").isdigit() else v
                self.info.update({k: out[k] for k in ("expert_slots", "vram_free_mib") if k in out})
                self.info["vram"] = out
                return out
            if time.time() > deadline:
                raise EngineDied("the engine did not answer the VRAM command")

    def pen_from_key(self, orig_len: int, prompt_len: int) -> str:
        if self.split_engine or prompt_len <= orig_len:
            return ""
        return f" pen_from={orig_len - 1}"

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        keys = ""
        t = sampling.get("temperature")
        stochastic = isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0
        if stochastic:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and not isinstance(tp, bool) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            keys += f" top_k={0 if tk == 0 else min(tk, 256)}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:

            pln = sampling.get("penalty_last_n")
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            else:
                keys += " penalty_last_n=64"
        seed = sampling.get("seed")
        if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
            keys += f" seed={seed}"
        elif stochastic:
            keys += f" seed={random.randrange(1, (1 << 63) - 1)}"

        tune = sampling.get("litor_tune")
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    keys += f" {k}={float(v)!r}"

            v = tune.get("prefill_pipe")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 262144.0:
                keys += f" pipe={float(v)!r}"

            ac = tune.get("aux_cpus")
            if isinstance(ac, bool) or (isinstance(ac, (int, float)) and ac in (0, 1)):
                keys += f" aux_cpus={int(ac)}"

        hold = sampling.get(HOLD_KEY)
        if (isinstance(hold, tuple) and len(hold) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in hold)
                and hold[0] > 0 and hold[1] >= 0):
            keys += f" hold={hold[0]}:{hold[1]}"

        if sampling.get("litor_checkpoint") is False:
            keys += " ckpt=0"

        ik = sampling.get("litor_img_keys")
        if isinstance(ik, list) and ik and all(isinstance(k, str) and k and all(c in "0123456789abcdef" for c in k)
                                               for k in ik):
            keys += " img_keys=" + ",".join(ik)

        prefix = sampling.get("litor_prefix")
        if isinstance(prefix, dict):
            pn = prefix.get("tokens")
            if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
                keys += f" pin={pn}"

        k = top_logprobs(sampling)
        if k is not None:
            keys += f" logprobs={k}"
            ids = allowed_ids(sampling)
            if ids:

                keys += " allowed=" + ",".join(str(i) for i in ids)
        return keys + LitorEngine.projection_key(sampling) + bias_api.engine_key(sampling.get("logit_bias"))

    @staticmethod
    def projection_key(sampling: dict) -> str:
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def _send(self, text: str):
        btrace("send>", text[:60])
        try:
            with self.wlock:
                self.proc.stdin.write(text + "\n")
                self.proc.stdin.flush()
        except (OSError, AttributeError, ValueError):

            if getattr(self, "closing", False):
                raise EngineClosing("this instance is draining; retry against the next instance") from None
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None

    def _send_for(self, born: int, text: str):
        if self.gen != born:
            raise EngineDied("the engine restarted while this request was running; it was not completed")
        self._send(text)

    def _quarantine_control(self, until: str, born: int, lines_q, slot, holding: bool) -> None:
        if slot is not None:
            with self.slot_cv:
                self.slot_releasing.add(slot)
                self.slot_claims.discard(slot)

        def run():
            try:
                line = self._drain_control(until, timeout=self.QUARANTINE_S, born=born, lines_q=lines_q)
                if line is None:
                    self._end_out_of_step(born, "the engine did not end an interrupted request (STOP) in time")
                cont = bool(until == "BADM" and line and line.startswith("BADM ") and line.split()[2:3] == ["1"])
                if slot is not None and self.gen == born:
                    if cont and self.alive():
                        self._release_slot_when_done(slot, None, born)
                    else:
                        with self.slot_cv:
                            self.slot_busy[slot] = False
                            self.slot_releasing.discard(slot)
                            self.slot_cv.notify_all()
            finally:
                if holding:
                    self.ctl.release()
                with self.slot_cv:
                    self.slot_cv.notify_all()
        threading.Thread(target=run, daemon=True).start()

    def _control(self, cancel, on_token, stop_when=None, on_quiet=None, want_lp=False, lines_q=None):
        stopped = False
        beat = time.monotonic()
        held = NO_LINE
        lines_q = self.lines if lines_q is None else lines_q

        def send_stop():
            if lines_q is self.lines:
                self._send("STOP")
        while True:
            if held is not NO_LINE:
                line, held = held, NO_LINE
            else:
                try:

                    line = lines_q.get(timeout=0.5)
                except queue.Empty:
                    if cancel.is_set() and not stopped:
                        send_stop()
                        stopped = True
                    if on_quiet is not None:
                        on_quiet()
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None
                    continue
            beat = time.monotonic()
            if line is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            if not line.startswith(("PP ", "INFO")):
                btrace("ctl<", self._ctl_mode, line.strip()[:60])
            if line.startswith("T "):
                t = int(line[2:])
                if want_lp:

                    try:
                        held = lines_q.get(timeout=0.5)
                    except queue.Empty:
                        held = NO_LINE
                    if isinstance(held, str) and held.startswith("LP "):
                        own = getattr(cancel, "_litor_lp_lines", None)
                        if own is not None:
                            own.append((t, held))
                        held = NO_LINE
                on_token(t)
                if not stopped and (cancel.is_set() or (stop_when is not None and stop_when())):
                    send_stop()
                    stopped = True
                yield False
            elif line.startswith("PP "):
                f = line.split()
                if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                    self.progress = (int(f[1]), int(f[2]))
                    self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                    self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                if not stopped and cancel.is_set():

                    send_stop()
                    stopped = True
                yield None
            elif line.startswith("RESUME "):
                try:
                    self.reused = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line.startswith("DONE"):
                self._parse_done(line)
                self._last_done = line
            elif line.startswith("BADM "):
                f = line.split()
                self._ctl_result = ("badm", len(f) >= 3 and f[2] == "1")
                return
            elif line.startswith("BCOK "):
                pass
            elif line.startswith("YIELDED "):
                f = line.split()
                if len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                    self._yielded = (int(f[1]), int(f[2]))
            elif line.startswith("ERR"):
                self._ctl_erred = True
                self._raise_if_fatal_gpu(line)
                raise ValueError(line[4:].strip())
            if line.startswith("DONE") and self._ctl_mode == "solo":
                self._ctl_result = ("done", None)
                return

    def _raise_if_closed_under(self, finish: str | None, cancel: threading.Event) -> None:
        if finish == "cancel" and getattr(self, "closing", False) and not cancel.is_set():
            raise EngineClosing("this instance is draining; retry against the next instance")

    def _done_finish(self) -> str | None:
        f = (getattr(self, "_last_done", None) or "").split()
        return f[5] if len(f) > 5 else None

    def _drain_control(self, until: str, timeout: float | None = None, born: int | None = None, lines_q=None):
        wait_s = self.DRAIN_TIMEOUT_S if timeout is None else timeout
        end = time.monotonic() + wait_s
        lines_q = self.lines if lines_q is None else lines_q
        while time.monotonic() < end:
            if born is not None and (self.gen != born or not self.alive()):
                return None
            try:
                line = lines_q.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
            except queue.Empty:
                continue
            if line is None:
                return None
            end = time.monotonic() + wait_s
            if line.startswith("DONE"):
                self._parse_done(line)
            if line.startswith(until) or line.startswith("ERR"):
                return line
        return None

    def _apply_bdone(self, f: list[str]) -> None:
        if len(f) >= 5 and isinstance(self.last, dict):
            admission_ms = self.last.get("decode_ms")
            self.last = {**self.last, "finish": f[3],
                         "decode_ms": admission_ms + float(f[4]) if admission_ms is not None else None,
                         "generated": int(f[2]) if f[2].isdigit() else None}
            for tok in f[5:]:
                key, eq, value = tok.partition("=")
                if eq and key == "read":
                    try:
                        self.last["prompt_ms"] = (self.last.get("prompt_ms") or 0.0) + float(value)
                    except ValueError:
                        pass
                elif eq and key == "drafts":
                    offered, colon, accepted = value.partition(":")
                    if colon and offered.isdigit() and accepted.isdigit():
                        self.last["drafts_offered"] = (self.last.get("drafts_offered") or 0) + int(offered)
                        self.last["drafts_accepted"] = (self.last.get("drafts_accepted") or 0) + int(accepted)

    def _raise_if_fatal_gpu(self, line: str) -> None:
        text = line[4:].strip()
        if not text.startswith("fatal GPU error"):
            return
        self.last_err = text
        self.ended = True
        raise EngineDied("the GPU reported a fatal error and the engine ended: " + text[len("fatal GPU error:"):].strip()[:200])

    def _bdone_after_eos(self, slot: int, wait_s: float = 2.0, q=None):
        if q is None and slot >= len(self.slot_q):
            return None
        q = self.slot_q[slot] if q is None else q
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            try:
                line = q.get(timeout=max(0.05, end - time.monotonic()))
            except queue.Empty:
                return None
            if line is None:
                return None
            if line.startswith("BDONE "):
                return line
        return None

    def _end_out_of_step(self, born: int, what: str) -> None:
        if self.gen == born and self.alive():
            self._silent(what)

    def _release_slot_when_done(self, slot: int, stream: list[int] | None = None, born: int | None = None):
        if slot >= len(self.slot_q):
            return
        if born is not None and self.gen != born:
            return
        born = self.gen if born is None else born
        try:
            self._send(f"BSTOP {slot}")
        except EngineDied:
            pass
        q, busy, held = self.slot_q[slot], self.slot_busy, self.slot_held
        releasing, claims = self.slot_releasing, self.slot_claims
        if self.gen != born:
            return
        with self.slot_cv:

            releasing.add(slot)
            claims.discard(slot)

        def wait():
            end = time.monotonic() + self.QUARANTINE_S
            tail = list(stream or [])
            confirmed = False
            while time.monotonic() < end:
                try:
                    line = q.get(timeout=5.0)
                except queue.Empty:
                    if self.gen != born or not self.alive():
                        break
                    continue
                if line is None:
                    tail = []
                    break
                end = time.monotonic() + self.QUARANTINE_S
                if line.startswith("BT "):
                    try:
                        tail.append(int(line.split()[2]))
                    except (IndexError, ValueError):
                        tail = []
                if line.startswith("BDONE "):
                    confirmed = True
                    if line.split()[3:4] == ["nonfinite"]:
                        tail = []
                    break
            if not confirmed:
                tail = []

                self._end_out_of_step(born, "the engine did not end a stopped batch slot (BSTOP) in time")
            held[slot] = tail[:-1] if stream and tail else []
            with self.slot_cv:
                busy[slot] = False
                releasing.discard(slot)
                self.slot_cv.notify_all()
        threading.Thread(target=wait, daemon=True).start()

    BGEN_REFUSALS_MAX = 6
    SLOT_PARK_S = 2.0

    def _park_slot(self, slot: int) -> None:
        with self.slot_cv:
            self.slot_claims.discard(slot)
            self.slot_busy[slot] = True
        busy = self.slot_busy

        def free():
            with self.slot_cv:
                if slot not in self.slot_claims and slot not in self.slot_releasing:
                    busy[slot] = False
                self.slot_cv.notify_all()
        t = threading.Timer(self.SLOT_PARK_S, free)
        t.daemon = True
        t.start()

    ORPHAN_SLOT_S = 3.0

    def _reap_orphan_slots(self) -> list[int]:
        now = time.monotonic()
        freed = []
        for b, busy in enumerate(self.slot_busy):
            if busy and b not in self.slot_claims and b not in self.slot_releasing:
                first = self._orphan_seen.setdefault(b, now)
                if now - first >= self.ORPHAN_SLOT_S:
                    self.slot_busy[b] = False
                    self._orphan_seen.pop(b, None)
                    freed.append(b)
            else:
                self._orphan_seen.pop(b, None)
        if freed:
            print(f"[litor] parallel: slot(s) {', '.join(map(str, freed))} were marked busy with no request using them "
                  "(issue #1603); freed, the waiting request goes on", flush=True)
            self.slot_cv.notify_all()
        return freed

    YIELDS_MAX = 2

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None, new: bool = False, prompt=None):
        entry = [plen, time.monotonic(), new, prompt, cancel]
        with self.slot_cv:
            self.waiting += 1
            self.wait_lens.append(entry)
            self.arrivals.append(entry[1])
        beat = time.monotonic()
        try:
            while True:
                deadline = getattr(cancel, "_litor_queue_deadline", None)
                if deadline is not None and time.monotonic() >= deadline:
                    raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                if not self.alive() and not getattr(self, "starting", False):

                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    turn = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                    if turn and new and ADMIT_SHORT_FIRST > 0:
                        turn = self._admit_next() is entry
                left = deadline - time.monotonic() if deadline is not None else 0.5
                if turn and left > 0 and self.ctl.acquire(timeout=min(0.5, left)):
                    if new and ADMIT_SHORT_FIRST > 0:
                        with self.slot_cv:
                            first = self._admit_next() is entry
                        if not first:
                            self.ctl.release()
                            with self.slot_cv:
                                self.slot_cv.notify_all()
                            continue
                    if self.alive():
                        if deadline is not None and time.monotonic() >= deadline:
                            self.ctl.release()
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        break
                    self.ctl.release()
                    turn = False
                if not turn:
                    with self.slot_cv:

                        eligible = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                        if eligible and new and ADMIT_SHORT_FIRST > 0:
                            eligible = self._admit_next() is entry
                        if not eligible or not self.alive():
                            self.slot_cv.wait(timeout=min(0.5, max(0, left)))
                if cancel.is_set():
                    return False
                if time.monotonic() - beat >= 10.0:
                    beat = time.monotonic()
                    yield None
        finally:
            with self.slot_cv:
                previous_waiting = self.waiting
                self.waiting = max(0, self.waiting - 1)
                if entry in self.wait_lens:
                    self.wait_lens.remove(entry)
                if (previous_waiting > 1 and self.waiting <= 1) or (new and ADMIT_SHORT_FIRST > 0):

                    self.slot_cv.notify_all()
        with self.slot_cv:
            self.ctl_epoch += 1
            self.slot_cv.notify_all()
        return True

    def _release_preslot(self, cancel):
        slot = getattr(cancel, "_litor_preslot", None)
        if slot is None:
            return
        cancel._litor_preslot = None
        with self.slot_cv:
            self.slot_busy[slot] = False
            self.slot_claims.discard(slot)
            self.slot_cv.notify_all()

    def _coalesce(self, cancel, lead_prompt):
        picked = []
        total = len(lead_prompt)
        def seen() -> int:
            now = time.monotonic()
            with self.slot_cv:
                return max(sum(1 for t in self.arrivals if now - t <= COALESCE_BURST_MS / 1000.0), 1 + len(self.wait_lens))
        recent = seen()
        if recent < COALESCE_MIN_REQS and COALESCE_WAIT_MS > 0:
            time.sleep(0.010)
            recent = seen()
        if recent < COALESCE_MIN_REQS:
            return
        if COALESCE_WAIT_MS > 0:
            time.sleep(COALESCE_WAIT_MS / 1000.0)
        with self.slot_cv:
            for e in list(self.wait_lens):
                if len(picked) >= COALESCE_PREFILL - 1:
                    break
                prompt = e[3] if len(e) > 4 else None
                rq = e[4] if len(e) > 4 else None
                if prompt is None or rq is None or rq is cancel or getattr(rq, "_litor_preslot", None) is not None:
                    continue
                if getattr(rq, "_litor_co", False) or len(prompt) < 32 or total + len(prompt) > COALESCE_TOKENS:
                    continue
                slot = self.pick_slot(prompt)
                if slot is None:
                    break
                self.slot_busy[slot] = True
                self.slot_claims.add(slot)
                self.slot_held[slot] = []
                rq._litor_preslot = slot
                rq._litor_co = True
                total += len(prompt)
                picked.append((slot, prompt))
        for slot, prompt in picked:
            self._send(f"BCO {slot} {','.join(str(int(t)) for t in prompt)}")
        if picked:
            print(f"[litor] coalesce: {len(picked)} waiting prompt(s) ({total - len(lead_prompt)} tokens) read with this "
                  f"request's {len(lead_prompt)}", flush=True)

    def _admit_next(self):
        now = time.monotonic()
        ordered = [e for e in self.wait_lens if len(e) > 2 and e[2]]
        if not ordered:
            return None
        return min(ordered, key=lambda e: (0 if e[0] <= ADMIT_SHORT_FIRST or now - e[1] >= ADMIT_MAX_WAIT_S else 1,
                                           e[1]))

    SOLO_AGAIN_MAX = 2
    SOLO_AGAIN_MIN_LEFT = 32

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        if (embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
                not (self.info or {}).get("slot_cache") or os.environ.get("LITOR_PARALLEL_SOLO") == "0"):
            return False
        if self.slot_read and self._several_chats():
            return False
        with self.slot_cv:
            return sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0

    PARALLEL_STICKY_S = float(os.environ.get("LITOR_PARALLEL_STICKY_S", "20") or 0)

    @property
    def slot_read(self) -> bool:
        return bool((self.info or {}).get("slot_read")) and os.environ.get("LITOR_SLOT_READ") != "0"

    def _several_chats(self) -> bool:
        if self.PARALLEL_STICKY_S <= 0:
            return False
        now = time.time()
        with self.slot_cv:
            return sum(1 for b in range(self.batch)
                       if self.slot_busy[b] or now - self.slot_used[b] <= self.PARALLEL_STICKY_S) >= 2

    def _turn_in_slot(self, prompt: list[int]) -> bool:
        if not self.slot_read or not self._several_chats():
            return False
        with self.slot_cv:
            agreed = {}
            return any(not self.slot_busy[b] and self._slot_prefix(b, prompt, agreed) >= self.SLOT_PREFIX_MIN
                       for b in range(self.batch))

    def _shorter_waiting(self, plen: int) -> bool:
        with self.slot_cv:
            return any(e[0] * 2 <= plen for e in self.wait_lens)

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self.progress, self.progress_ms, self.reused = None, 0, 0
        born = self.gen
        hold = (sampling or {}).get(HOLD_KEY)
        keys0 = self.sampling_keys({k: v for k, v in (sampling or {}).items() if k != HOLD_KEY})

        want_lp = top_logprobs(sampling or {}) is not None
        if want_lp:
            cancel._litor_lp_lines = LPLines(cancel)
        out: list[int] = []
        pending: list[int] = []
        began, first_at = time.time(), None

        def arrived(t):
            nonlocal first_at
            if first_at is None:
                first_at = time.time()
            pending.append(t)
        prompt, left = list(ids), int(max_new)

        def leg_keys() -> str:
            if isinstance(hold, tuple) and len(hold) == 2 and hold[0] > 0 and hold[1] >= 0 and hold[1] not in out:
                return keys0 + f" hold={max(1, hold[0] - len(out))}:{hold[1]}"
            return keys0
        orig_len = len(prompt)
        reused0 = None
        carry = {}
        yielded_legs = []
        ok = yield from self._take_control(cancel, len(prompt), new=True,
                                           prompt=prompt if (COALESCE_PREFILL > 1 and not embeddings) else None)
        if not ok:
            self._release_preslot(cancel)
            return
        holding, born = True, self.gen
        lines_q, sq = self.lines, self.slot_q

        btrace("ctl acquired")
        slot, gen0, reserved = None, None, None
        pre = getattr(cancel, "_litor_preslot", None)
        if pre is not None:
            slot, cancel._litor_preslot = pre, None
        phase = "none"
        stop_sent = False
        admission_pending, admission_before = False, None
        yields, solo_again, refused = 0, 0, 0
        admit_wait, admit_since, admit_said = False, 0.0, False
        try:
            while True:
                if not holding:
                    ok = yield from self._take_control(cancel, len(prompt))
                    if not ok:
                        return
                    holding, born = True, self.gen
                    lines_q, sq = self.lines, self.slot_q
                with self.slot_cv:
                    alone = not any(self.slot_busy) and self.waiting == 0
                if alone and left > 1 and not (not embeddings and self._turn_in_slot(prompt)):
                    pf = self.pen_from_key(orig_len, len(prompt))
                    head = f"GENI {left}{leg_keys()}{pf} {embeddings}" if embeddings else f"GEN {left}{leg_keys()}{pf}"
                    self._last_done = None
                    deadline = getattr(cancel, "_litor_queue_deadline", None)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    self._send(f"{head} {','.join(str(int(t)) for t in prompt)}")
                    if deadline is not None:
                        cancel._litor_queue_deadline = None
                    started = getattr(cancel, "_litor_queue_started", None)
                    if started is not None:
                        started()
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False
                    def others():
                        with self.slot_cv:
                            return self.waiting > 0

                    def give_way():
                        nonlocal reserved
                        if (reserved is None and not out and not embeddings and yields < self.YIELDS_MAX and
                                self._shorter_waiting(len(prompt))):
                            with self.slot_cv:
                                reserved = self.pick_slot(prompt)
                                if reserved is not None:
                                    self.slot_busy[reserved] = True
                                    self.slot_claims.add(reserved)
                            if reserved is not None:
                                self._send_for(born, f"BYIELD {reserved}")
                    for x in self._control(cancel, arrived, stop_when=others, on_quiet=give_way,
                                           want_lp=want_lp, lines_q=lines_q):
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if x is None:
                            give_way()
                            yield None
                    phase = "none"
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if self._done_finish() == "nonfinite":
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                        yielded_legs.append(self.last)
                        slot, reserved = reserved, None
                    elif reserved is not None:
                        with self.slot_cv:
                            self.slot_busy[reserved] = False
                            self.slot_claims.discard(reserved)
                            self.slot_cv.notify_all()
                        reserved = None
                    if slot is None:
                        finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                        left = int(max_new) - len(out)
                        if cancel.is_set() or left <= 0 or finish in ("stop", "length", "hold") or (out and out[-1] in EOS_IDS):
                            return
                        if reused0 is None:
                            reused0 = (self.last or {}).get("reused")
                        carry_leg(carry, self.last)

                        prompt = list(ids) + out
                while True:
                    if slot is None:

                        while True:
                            deadline = getattr(cancel, "_litor_queue_deadline", None)
                            if deadline is not None and time.monotonic() >= deadline:
                                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                            with self.slot_cv:
                                slot = self.pick_slot(prompt)
                                if slot is not None:
                                    self.slot_busy[slot] = True
                                    self.slot_claims.add(slot)
                                    if admit_wait:
                                        admit_wait = False
                                        self.admitting = max(0, self.admitting - 1)
                                        if PAR_COUNTERS:
                                            self.par_counters["queued"] += 1
                                            self.par_counters["queue_wait_s"] += time.monotonic() - admit_since
                                    break
                                if not admit_wait:
                                    admit_wait, admit_since = True, time.monotonic()
                                    self.admitting += 1
                            if holding:
                                self.ctl.release()
                                holding = False
                            with self.slot_cv:
                                if self.pick_slot(prompt) is None:
                                    if (ENGINE_STALL_S or 0) > 0 and time.monotonic() - admit_since >= ENGINE_STALL_S:

                                        if not admit_said:
                                            admit_said = True
                                            busy = [b for b, v in enumerate(self.slot_busy) if v]
                                            print(f"[litor] parallel: a request has waited {time.monotonic() - admit_since:.0f} s "
                                                  f"for a free slot (busy: {busy}, in use: {sorted(self.slot_claims)}, "
                                                  f"ending: {sorted(self.slot_releasing)}) (issue #1603)", flush=True)
                                    self._reap_orphan_slots()
                                if self.pick_slot(prompt) is None:
                                    wait_remaining = deadline - time.monotonic() if deadline is not None else 1.0
                                    self.slot_cv.wait(timeout=min(1.0, max(0, wait_remaining)))
                            if cancel.is_set():
                                return
                            if not holding:
                                ok = yield from self._take_control(cancel, len(prompt))
                                if not ok:
                                    return
                                holding, born = True, self.gen
                                lines_q, sq = self.lines, self.slot_q
                    if self._yielded is not None:
                        self.slot_held[slot] = list(prompt[:self._yielded[1]])
                        self._yielded = None
                        yields += 1
                        self.ctl.release()
                        holding = False
                        with self.slot_cv:
                            epoch = self.ctl_epoch
                        ok = yield from self._take_control(cancel, len(prompt), after_epoch=epoch)
                        if not ok:
                            return
                        if self.gen != born:
                            holding = True
                            raise EngineDied("the engine restarted while this request waited for it; it was not completed")
                        holding, born = True, self.gen
                    while not sq[slot].empty():
                        sq[slot].get_nowait()
                    pf = self.pen_from_key(orig_len, len(prompt))
                    sr = " slot_read=1" if self.slot_read else ""
                    head = (f"BGENI {slot} {left}{leg_keys()}{pf} {embeddings}" if embeddings
                            else f"BGEN {slot} {left}{leg_keys()}{pf}{sr}")
                    live = {"slot": slot, "request_id": getattr(cancel, "_litor_request_id", None),
                            "state": "reading", "prompt_tokens": len(prompt), "prompt_read": 0, "generated": 0,
                            "started": began, "first_token": None}
                    deadline = getattr(cancel, "_litor_queue_deadline", None)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    self.slot_live[slot] = live
                    self._last_done = None
                    if COALESCE_PREFILL > 1 and not embeddings:
                        self._coalesce(cancel, prompt)
                    self._send(f"{head} {','.join(str(int(t)) for t in prompt)}")
                    if deadline is not None:
                        cancel._litor_queue_deadline = None
                    started = getattr(cancel, "_litor_queue_started", None)
                    if started is not None:
                        started()
                    self.slot_held[slot] = []
                    adm_from = len(out)
                    admission_pending, admission_before = True, self.last
                    phase = "admit"
                    self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                    self._ctl_erred = False
                    asked = False

                    def ask():
                        nonlocal asked
                        if (not asked and not embeddings and yields < self.YIELDS_MAX and
                                self._shorter_waiting(len(prompt))):
                            self._send_for(born, f"BYIELD {slot}")
                            asked = True

                    def note_progress():

                        if self.progress and live["state"] == "reading":
                            live["prompt_read"] = self.progress[0]
                    try:
                        for x in self._control(cancel, arrived, on_quiet=lambda: (ask(), note_progress()),
                                               want_lp=want_lp, lines_q=lines_q):
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                ask()
                                note_progress()
                                yield None
                    except ValueError as e:

                        if not (self._ctl_erred and str(e).startswith("BGEN:") and left >= 1 and not cancel.is_set()):
                            raise
                        refused += 1
                        print(f"[litor] parallel: the engine refused slot {slot} ({e}); trying another slot "
                              f"({refused}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                        if refused > self.BGEN_REFUSALS_MAX:
                            raise GpuBusy("the engine's batch slots are not free right now; try again in a moment",
                                      retry_after=5) from e
                        self.slot_live[slot] = None
                        self.slot_held[slot] = []
                        phase = "none"
                        self._ctl_erred = False
                        self._park_slot(slot)
                        slot = None
                        continue
                    cont = bool(self._ctl_result and self._ctl_result[1])
                    admission_pending = cont
                    phase = "slot" if cont else "none"
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if not cont and self._done_finish() == "nonfinite":
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    if not cont:
                        self._raise_if_closed_under(self._done_finish(), cancel)
                    if not cont and self._yielded is not None and self._yielded[0] == slot and not cancel.is_set():
                        yielded_legs.append(self.last)
                        continue
                    break
                self.ctl.release()
                holding = False
                if not cont:
                    return

                adm_tok = len(out) > adm_from
                live.update(state="decoding" if adm_tok else "reading", first_token=(first_at or time.time()) if adm_tok else None,
                            generated=len(out))
                gen0 = len(out) - 1 if adm_tok else len(out)
                going_solo = False
                while True:
                    try:
                        line = sq[slot].get(timeout=10.0)
                    except queue.Empty:
                        if self.gen != born:
                            phase = "none"
                            raise EngineDied("the engine restarted while this request was running; it was not completed")
                        if cancel.is_set() and not stop_sent:
                            self._send_for(born, f"BSTOP {slot}")
                            stop_sent = True
                        yield None
                        continue
                    if line is None:
                        phase = "none"
                        raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                    if line.startswith("BT "):
                        t = int(line.split()[2])
                        out.append(t)
                        live["generated"] = len(out)
                        if live["first_token"] is None:
                            live.update(state="decoding", first_token=first_at or time.time())
                        if cancel.is_set():
                            if not stop_sent:
                                self._send_for(born, f"BSTOP {slot}")
                                stop_sent = True
                            continue
                        yield t
                        if not going_solo and not stop_sent and self._may_go_solo(int(max_new) - len(out), solo_again,
                                                                                  embeddings):
                            self._send_for(born, f"BSTOP {slot}")
                            going_solo = True
                    elif line.startswith("BDONE "):
                        phase = "none"
                        f = line.split()
                        self._apply_bdone(f)
                        admission_pending = False

                        self.slot_held[slot] = list(prompt) + out[gen0:-1] if len(out) > gen0 else []
                        if f[3:4] == ["nonfinite"]:
                            self.slot_held[slot] = []
                            raise EngineNonFinite("the engine's logits became non-finite (#879)")
                        self._raise_if_closed_under(f[3] if len(f) > 3 else None, cancel)
                        if (going_solo and f[3:4] == ["cancel"] and not cancel.is_set() and len(out) < int(max_new)
                                and not (out and out[-1] in EOS_IDS)):

                            carry_leg(carry, self.last)
                            self.slot_live[slot] = None
                            self.slot_used[slot] = time.time()
                            with self.slot_cv:
                                self.slot_busy[slot] = False
                                self.slot_claims.discard(slot)
                                self.slot_cv.notify_all()
                            slot, gen0 = None, None
                            if reused0 is None:
                                reused0 = (self.last or {}).get("reused")
                            prompt, left = list(ids) + out, int(max_new) - len(out)
                            solo_again += 1
                            btrace("back to the solo path")
                            break
                        return
        finally:

            btrace("finally phase", phase, "slot", slot, "holding", holding)
            same = self.gen == born

            undrained = None
            try:
                if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                    phase = "none"
                if phase in ("solo", "admit") and self._ctl_erred:
                    phase = "none"
                if phase == "solo":
                    self._send("STOP")
                    if self._drain_control("DONE", born=born, lines_q=lines_q) is None and self.gen == born and self.alive():
                        undrained = "DONE"
                elif phase == "admit":
                    line = self._drain_control("BADM", born=born, lines_q=lines_q)
                    if line and line.startswith("BADM "):
                        admission_pending = line.split()[2:3] == ["1"]
                    if line and line.startswith("BADM ") and line.split()[2:3] == ["1"]:
                        phase = "slot"
                    elif line is None and self.gen == born and self.alive():
                        undrained = "BADM"
            except EngineDied:
                pass
            handed = False
            if undrained is not None:

                self._quarantine_control(undrained, born, lines_q, slot if undrained == "BADM" else None, holding)
                holding, handed = False, True
            bdone_in = False
            if phase == "slot" and slot is not None and out and out[-1] in EOS_IDS and same:
                bd = self._bdone_after_eos(slot, q=sq[slot])
                if bd is not None:
                    self._apply_bdone(bd.split())
                    admission_pending = False
                    bdone_in = True
            ended_on_yield = bool(yielded_legs and self.last is yielded_legs[-1])
            if admission_pending and isinstance(self.last, dict) and (self.last is not admission_before or carry):

                self.last = {**self.last, "generated": None, "decode_ms": None}
            if reused0 is not None and isinstance(self.last, dict):
                self.last = {**self.last, "reused": reused0}
            if carry and isinstance(self.last, dict):
                self.last = add_carry(carry, self.last)
            earlier_reads = yielded_legs[:-1] if ended_on_yield else yielded_legs
            if earlier_reads and isinstance(self.last, dict):
                self.last = prefill_leg_stats(earlier_reads, self.last, len(ids))
            if holding:
                self.ctl.release()
            if admit_wait:
                with self.slot_cv:
                    self.admitting = max(0, self.admitting - 1)
            if reserved is not None and same:
                with self.slot_cv:
                    self.slot_busy[reserved] = False
                    self.slot_claims.discard(reserved)
                    self.slot_cv.notify_all()
            if slot is not None and same and not handed:
                self.slot_live[slot] = None
                self.slot_used[slot] = time.time()
                if phase == "slot" and bdone_in:
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    self.slot_held[slot] = stream[:-1] if stream else []
                    with self.slot_cv:
                        self.slot_busy[slot] = False
                        self.slot_claims.discard(slot)
                        self.slot_cv.notify_all()
                elif phase == "slot":
                    self.slot_held[slot] = []
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    self._release_slot_when_done(slot, stream, born)
                else:
                    with self.slot_cv:
                        self.slot_busy[slot] = False
                        self.slot_claims.discard(slot)
                        self.slot_cv.notify_all()

    slot_groups = 1
    SLOT_PREFIX_MIN = 512
    BRANCH_BOUNDARY_MIN = 8192
    TURN_ID = 248045

    def _slot_agree(self, b: int, prompt: list[int], agreed: dict) -> int:
        if b not in agreed:
            h = self.slot_held[b]
            lo, hi = 0, min(len(h), len(prompt))
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if h[:mid] == prompt[:mid]:
                    lo = mid
                else:
                    hi = mid - 1
            agreed[b] = lo
        return agreed[b]

    def _slot_prefix(self, b: int, prompt: list[int], agreed: dict) -> int:
        h = self.slot_held[b]
        if not h:
            return 0
        if len(h) < len(prompt) and prompt[:len(h)] == h:
            return len(h)
        if self.TURN_ID not in h:
            return 0
        lo = self._slot_agree(b, prompt, agreed)
        last = len(h) - 1 - h[::-1].index(self.TURN_ID)
        if 0 < last < len(prompt) and last <= lo:
            return last

        i = min(lo, len(prompt) - 1, last - 1)
        if i < self.BRANCH_BOUNDARY_MIN:
            return 0
        window = h[self.BRANCH_BOUNDARY_MIN:i + 1]
        if self.TURN_ID not in window:
            return 0
        i -= window[::-1].index(self.TURN_ID)

        if not any(self._slot_agree(c, prompt, agreed) < i for c in range(self.batch) if c != b and self.slot_held[c]):
            return 0
        return i

    def pick_slot(self, prompt: list[int]) -> int | None:
        free = [b for b in self.slot_order if not self.slot_busy[b]]
        if not free:
            return None
        gs = getattr(self, "slot_gs", 0)
        if gs > 1:

            def fills_hole(b):
                g0 = b - b % gs
                return any(self.slot_busy[x] for x in range(b + 1, g0 + gs))
            return min(free, key=lambda b: (not fills_hole(b), self.slot_order.index(b)))
        agreed = {}
        held_prefix = lambda b: self._slot_prefix(b, prompt, agreed)
        best = max(free, key=held_prefix)

        if held_prefix(best) >= (self.SLOT_PREFIX_MIN if self.slot_groups > 1 else 1):
            return best

        busy_in = {}
        for b in range(self.batch):
            if self.slot_busy[b]:
                busy_in[self.slot_group[b]] = busy_in.get(self.slot_group[b], 0) + 1
        return min(free, key=lambda b: (busy_in.get(self.slot_group[b], 0) if self.slot_groups > 1 else 0,
                                        bool(self.slot_held[b]), self.slot_used[b]))

    def slots_view(self) -> list[dict]:
        now, view = time.time(), []
        for b in range(self.batch):
            r = self.slot_live[b]
            if r is None:
                view.append({"slot": b, "state": "idle", "held_tokens": len(self.slot_held[b])})
                continue
            ft = r.get("first_token")
            view.append({"slot": b, "state": r["state"], "prompt_tokens": r["prompt_tokens"],
                         "prompt_read": r.get("prompt_read") if r["state"] == "reading" else None,
                         "generated": r["generated"], "elapsed_s": round(now - r["started"], 1),
                         "tok_s": round(r["generated"] / max(1e-6, now - ft), 1) if ft else None})
        return view

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        bias_api.validate_request(sampling or {}, self, None)
        refuse_for_split(self, sampling or {})
        if getattr(self, "batch", 0):
            yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings)
            return
        self.progress, self.progress_ms, self.reused = None, 0, 0
        self.prefill_tok_s_mean = None
        lines_q, stop_line = self.lines, "STOP\n"
        proc0 = self.proc

        want_lp = top_logprobs(sampling or {}) is not None
        self.lp_lines = LPLines(cancel)
        carry = NO_LINE

        head = f"GENI {int(max_new)}{self.sampling_keys(sampling or {})} {embeddings}" if embeddings else \
            f"GEN {int(max_new)}{self.sampling_keys(sampling or {})}"
        if prefill_only:
            if embeddings or int(max_new) != 0:
                raise ValueError("prefill_only is a text prompt and max_new 0")
            head = "GEN 0 prefill=1"
        line = f"{head} {','.join(str(int(t)) for t in ids)}\n"
        try:
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
        except (OSError, ValueError, AttributeError, EngineDied):
            if getattr(self, "closing", False):
                raise EngineClosing("this instance is draining; retry against the next instance") from None
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        done = False

        silence = float(self.silence_s or 0)
        allow = silence + min(len(ids), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
        heard, read_to = time.monotonic(), 0
        beat = heard
        stall_s = ENGINE_STALL_S or 0.0
        stall_state: dict = {}
        try:
            while True:
                wait = 10.0
                if allow > 0:
                    wait = min(wait, allow - (time.monotonic() - heard))
                    if wait <= 0:
                        done = True
                        raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                           "the request")
                try:
                    if carry is not NO_LINE:
                        line, carry = carry, NO_LINE
                    else:
                        line = lines_q.get(timeout=min(wait, 0.5))
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if stall_s > 0:
                        try:
                            self._stall_check(heard, stall_state, stall_s)
                        except EngineSilent:
                            done = True
                            raise
                    if allow > 0 and time.monotonic() - heard >= allow:
                        continue
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()
                beat = heard
                if stall_state:
                    stall_state.clear()
                if line.startswith("T "):
                    allow = silence
                    if cancel.is_set():
                        return
                    t = int(line[2:])
                    if want_lp:

                        try:
                            carry = lines_q.get(timeout=0.5)
                        except queue.Empty:
                            carry = NO_LINE
                        if isinstance(carry, str) and carry.startswith("LP "):
                            self.lp_lines.append((t, carry))
                            carry = NO_LINE
                    yield t
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self.progress = (int(f[1]), int(f[2]))
                        self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                        read_to = int(f[1])
                        if silence > 0 and rate > 0 and chunk > 0:
                            allow = max(silence, PP_SLACK * chunk / rate)
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("RESUME "):
                    try:
                        read_to = self.reused = int(line.split()[1])
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    if self.last.get("finish") == "nonfinite":
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    self._raise_if_closed_under(self.last.get("finish"), cancel)
                    return
                elif line.startswith("ERR"):
                    done = True
                    self._raise_if_fatal_gpu(line)
                    self._swallow_trailing_done(lines_q)
                    raise ValueError(line[4:].strip())
        finally:
            if not done:

                proc = self.proc
                if proc is not proc0:
                    proc = None
                if self.can_stop and proc is not None:
                    try:
                        proc.stdin.write(stop_line)
                        proc.stdin.flush()
                    except (OSError, ValueError):
                        pass

                heard = time.monotonic()
                while True:
                    left = allow - (time.monotonic() - heard) if allow > 0 else None
                    try:
                        if carry is not NO_LINE:
                            line, carry = carry, NO_LINE
                        elif left is not None and left <= 0:
                            raise queue.Empty
                        else:
                            line = lines_q.get(timeout=left)
                    except queue.Empty:
                        raise self._silent("the engine did not finish the request after it was stopped (STOP) "
                                           f"within {allow:.0f} s") from None
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break
                    if not self.can_stop:
                        heard = time.monotonic()

    @staticmethod
    def _swallow_trailing_done(lines_q, wait: float = 0.3) -> None:
        end = time.monotonic() + wait
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return
            try:
                late = lines_q.get(timeout=left)
            except queue.Empty:
                return
            if late is None or late.startswith(("DONE", "ERR")):
                return

    def _activity(self) -> tuple[float, int] | None:
        try:
            import psutil
            pr = psutil.Process(self.proc.pid)
            t = pr.cpu_times()
            io = pr.io_counters()
            return (t.user + t.system, io.read_bytes + io.write_bytes)
        except Exception:
            return None

    def _stall_check(self, heard: float, state: dict, stall_s: float) -> None:
        age = time.monotonic() - heard
        if state.get("base") is None:
            state["base"] = self._activity()
            return
        if age < state.get("next", stall_s) or state["base"] is None:
            return
        now = self._activity()
        try:
            gpu_working = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:
            gpu_working = False
        if now is not None and not gpu_working and engine_frozen(state["base"], now):
            raise self._silent(f"the engine said nothing for {age:.0f} s and used no CPU or disk in that time (frozen; "
                               "LITOR_ENGINE_STALL_S sets this, 0 = off)")
        if now is not None:
            state["base"], state["next"] = now, age + stall_s
            if not state.get("warned"):
                state["warned"] = True
                print(f"[litor] the engine has said nothing for {age:.0f} s but is still working; it is not ended (the "
                      "limit is engine_silence_s). If it is stuck, \"engine_silence_s\" can be set lower.", flush=True)
        else:
            state["next"] = float("inf")

    def _silent(self, what: str) -> EngineSilent:
        self.silent_note = ("The engine and the server lost step (issue #481; a very slow PC can raise "
                            "\"engine_silence_s\" in the config, 0 = wait forever). If it happens again, please add "
                            "the end of the engine log to github.com/Niko1221/Litor/issues/481.")
        self.ended = True
        proc = self.proc
        try:
            proc.kill()
            proc.wait(timeout=20)
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass
        return EngineSilent(f"{what}; the server ended the engine")

    def end_for_restart(self) -> None:
        self.ended = True
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass

    def session_file(self, action: str, path: str) -> dict:
        with self._exclusive_control():
            return self._session_file(action, path)

    def _session_file(self, action: str, path: str) -> dict:
        if action not in ("save", "restore") or any(c in path for c in "\r\n\0"):
            raise ValueError("invalid session command")
        try:
            self.proc.stdin.write(f"{'SAVE' if action == 'save' else 'RESTORE'} {path}\n")
            self.proc.stdin.flush()
        except OSError:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        silence = float(self.silence_s or 0)
        heard = time.monotonic()
        want = "SAVED" if action == "save" else "RESTORED"

        def out_of_step(line: str) -> EngineDied:
            self.ended = True
            try:
                self.proc.kill()
                self.proc.wait(timeout=20)
            except (OSError, AttributeError, subprocess.TimeoutExpired):
                pass
            return EngineDied(f"the engine answered a session {action} with {line.strip()[:200]!r}; "
                              "the server ended the engine")

        def count(s: str) -> int:
            if not s.isdigit():
                raise ValueError
            return int(s)

        last_done = -1
        allow = 0.0
        while True:
            limit = max(silence, allow)
            left = limit - (time.monotonic() - heard) if silence > 0 else None
            try:
                if left is not None and left <= 0:
                    raise queue.Empty
                line = self.lines.get(timeout=left)
            except queue.Empty:
                raise self._silent(f"the engine said nothing for {limit:.0f} s during a session {action}"
                                   + (f" (in a blocking step allowed {allow:.0f} s)" if allow > silence else "")) from None
            if line is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            f = line.split()
            head = f[0] if f else ""
            if head == "SESSION":
                try:
                    if len(f) != 3:
                        raise ValueError
                    done, total = count(f[1]), count(f[2])
                    if done > total or done < last_done:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                last_done = done
                heard, allow = time.monotonic(), 0.0
                continue
            if head == "SWAIT":
                try:
                    if len(f) != 3 or not f[1].isalpha() or not f[1].isascii():
                        raise ValueError
                    seconds = count(f[2])
                    if not 0 < seconds <= SESSION_WAIT_MAX_S:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                heard, allow = time.monotonic(), float(seconds)
                continue
            if head == "FATAL":
                raise EngineDied(line[6:].strip() or "the engine ended during a session restore")
            if head == "SERR":
                parts = line.rstrip("\r\n").split(" ", 3)
                if len(parts) != 4 or parts[1] not in SessionRefused.STATUS or parts[2] not in ("0", "1"):
                    raise out_of_step(line)
                raise SessionRefused(parts[1], parts[3].strip(), parts[2] == "1")
            if head == want:
                try:
                    if len(f) != 4:
                        raise ValueError
                    tokens, size, ms = count(f[1]), count(f[2]), float(f[3])
                    if not math.isfinite(ms) or ms < 0:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                return {"tokens": tokens, "bytes": size, "ms": ms}
            if head == "INFO" or head == "WARN":
                heard = time.monotonic()
                continue
            raise out_of_step(line)

    def close(self):
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                try:

                    self.closing = True
                    self.proc.stdin.write("STOP\nQUIT\n")
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
                    self.proc.wait(timeout=ENGINE_QUIT_WAIT_S)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    self.proc.terminate()
                    self.proc.wait(timeout=ENGINE_TERM_WAIT_S)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            try:
                self.proc.wait(timeout=ENGINE_KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                raise EngineStuck("Litor is still releasing GPU/RAM; retry unloading after it exits") from None
        except OSError:
            pass
        finally:
            if self.proc.poll() is not None:
                if self.pump is not None and self.pump.ident is not None:
                    self.pump.join(timeout=2)
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
                self.proc.stdout.close()
                if self.log not in (None, subprocess.DEVNULL):
                    self.log.close()
                self.proc = None
                self.ended = True
                self.progress, self.last = None, {}
                self.progress_ms, self.reused = 0, 0

IMAGE_URL_MAX = 32 << 20

def card_free_mib(index: int | None, amd: bool = False) -> int | None:
    try:
        from server.telemetry import gpu_reader
        g = gpu_reader(int(index or 0), amd=amd)
        if not g.ok():
            return None
        r = g.read()
        if r.get("mem_total") is None or r.get("mem_used") is None:
            return None
        return int((r["mem_total"] - r["mem_used"]) >> 20)
    except Exception:
        return None

class Vision:

    @staticmethod
    def work_dir() -> Path:
        for parent in (None, Path.cwd(), Path(os.environ.get("SystemDrive", "C:") + os.sep)):
            try:
                d = Path(tempfile.mkdtemp(prefix="litor-vision-", dir=parent))
            except OSError:
                continue
            if " " not in str(d):
                return d
            try:
                d.rmdir()
            except OSError:
                pass
        return Path(tempfile.mkdtemp(prefix="litor-vision-"))

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False):
        args = self.reader_args(cfg)
        self.dir = self.work_dir()
        self.spawn = (args, log, env)

        cpu = vision_reader.cpu_fallback(cfg, same_program=True)
        self.fallback = (self.reader_args(cpu), log, env) if cpu else None
        self.gpu_spawn, self.cpu_spawn = self.spawn, self.fallback
        self.on_cpu = False
        self.cpu_note = None
        self.reader = None
        self.proc = None
        self.stopped = True
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int]] = {}

        self.max_tokens = self.token_limit(cfg)
        self.elastic = cfg.get("elastic") is True
        self.elastic_mib = self.elastic_ask_mib(cfg, self.max_tokens)
        self.elastic_idle_s = float(cfg.get("elastic_idle_s") or 120)
        if not lazy and not self.elastic:
            self._start()

    DEFAULT_MAX_TOKENS = {"gpu": 1024, "cpu": 300}

    @staticmethod
    def elastic_ask_mib(cfg: dict, max_tokens: int) -> int:
        if cfg.get("elastic_mib"):
            return int(cfg["elastic_mib"])
        return max(2048, math.ceil(reader_room.reader_needs_mib(max_tokens)))

    @staticmethod
    def token_limit(cfg: dict) -> int:
        if cfg.get("max_tokens") is not None:
            try:
                return max(0, int(cfg["max_tokens"]))
            except (TypeError, ValueError):
                pass
        return Vision.DEFAULT_MAX_TOKENS["gpu" if cfg.get("gpu") else "cpu"]

    @staticmethod
    def reader_args(cfg: dict) -> list:
        absolute = lambda p: os.path.abspath(p) if os.path.dirname(str(p)) else p
        args = [absolute(cfg["exe"]), "--mmproj", absolute(cfg["mmproj"]), "--model", absolute(cfg["model"])]
        if cfg.get("gpu"):
            args.append("--gpu")
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        limit = Vision.token_limit(cfg)
        if limit:
            args += ["--max-tokens", str(limit)]
        if cfg.get("min_tokens"):
            args += ["--min-tokens", str(cfg["min_tokens"])]
        return args

    def _ensure_dir(self) -> bool:
        if not self.dir.is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)
            self.cache.clear()
            return True
        return False

    def _start(self):
        try:
            self._start_gpu_reader()
        except (RuntimeError, OSError) as e:
            fallback = getattr(self, "fallback", None)
            if fallback is None:
                raise
            why = " ".join(str(e).split())[:240]
            again = " until it is idle" if getattr(self, "elastic", False) else ""
            self.cpu_note = self.no_room_note(e.room) if isinstance(e, VisionNoRoom) else self.not_started_note()
            print(f"[litor] the GPU picture reader did not start ({why}); pictures are read on the CPU{again}", flush=True)
            self.spawn, self.fallback, self.on_cpu = fallback, None, True
            self._start_reader()

    def _start_gpu_reader(self):
        args, log, _env = self.spawn
        retries = 0
        first = time.monotonic()
        prof = bool(os.environ.get("LITOR_VIT_PROF"))
        while True:
            since = vision_log_size(log)
            try:
                res = self._start_reader()
                if prof and retries:
                    print(f"vit-prof: GPU reader started after {retries} retries, {time.monotonic() - first:.2f} s", flush=True)
                return res
            except (RuntimeError, OSError) as e:
                text = str(e) + chr(10) + vision_log_tail(log, since=since)
                if not vision_reader.retry_gpu_start(linux=sys.platform.startswith("linux"), arm=platform.machine().lower() in ("aarch64", "arm64"),
                                                     hip="hip" in Path(str(args[0])).name.lower(), text=text, retries_done=retries,
                                                     next_start_s=time.monotonic() - first + vision_reader.CONTEXT_RETRY_WAIT_S):
                    if prof and retries:
                        print(f"vit-prof: GPU reader did not start after {retries} retries, {time.monotonic() - first:.2f} s", flush=True)
                    raise
                retries += 1
                time.sleep(vision_reader.CONTEXT_RETRY_WAIT_S)

    def no_room_note(self, room) -> str:
        amd, visible = self.visible_cards()
        card = reader_room.physical_card(room.device, visible)
        need = reader_room.whole_need_mib(room.need_mib, getattr(self, "max_tokens", None))
        return reader_room.on_processor(card, need, card_free_mib(card, amd) if card is not None else None)

    def not_started_note(self) -> str:
        _amd, visible = self.visible_cards()
        card = None if sys.platform == "darwin" else reader_room.physical_card(0, visible)
        return reader_room.not_started_on_processor(card, getattr(self.spawn[1], "name", None))

    def visible_cards(self):
        args, _log, env = self.spawn
        amd = "hip" in Path(str(args[0])).name.lower()
        return amd, (env if env is not None else os.environ).get("HIP_VISIBLE_DEVICES" if amd else "CUDA_VISIBLE_DEVICES")

    def use_cpu(self) -> bool:
        if self.fallback is None:
            return False
        self.spawn, self.fallback, self.on_cpu = self.fallback, None, True
        return True

    def _start_reader(self):
        args, log, env = self.spawn
        self._ensure_dir()

        since = vision_log_size(log)
        self.proc = popen("the image encoder", args, role="vision", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=log or subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
                          env=env, cwd=self.dir)
        strays: list[str] = []
        try:
            line = self._await_ready(VISION_READY_S, strays)
        except RuntimeError as e:
            self.proc, self.stopped = None, True
            if VISION_READY_S:
                raise RuntimeError(vision_start_error("", log, waited=VISION_READY_S, strays=strays, since=since)) from None
            raise RuntimeError(str(e)) from None
        if not line.startswith("READY"):
            proc, self.proc = self.proc, None
            self.stopped = True
            code = proc.poll() if hasattr(proc, "poll") else None
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if code is None:
                code = getattr(proc, "returncode", None)
            message = vision_start_error(line, log, code, strays=strays, since=since)
            room = reader_room.find((line + chr(10) + chr(10).join(strays) + chr(10) + vision_log_tail(log, since=since)).splitlines())
            raise (VisionNoRoom(message, room) if room else RuntimeError(message))
        self.stopped = False

        words = line.split()
        self.reader = words[2] if len(words) > 2 else None

    READY_GRACE_S = 2.0

    STRAY_KEEP = 20

    def _await_ready(self, timeout: float | None, strays: list) -> str:
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            while True:
                try:
                    line = proc.stdout.readline()
                except (OSError, ValueError):
                    line = ""
                got.put(line)
                if not line or line.startswith(("READY", "ERR")):
                    return

        threading.Thread(target=read, daemon=True).start()
        deadline = None if timeout is None else time.monotonic() + timeout
        ended_at = None
        said = 0
        while True:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                try:
                    proc.kill()
                except OSError:
                    pass
                raise RuntimeError(f"the vision encoder did not start: it said nothing for {timeout:.0f} s")
            try:
                line = got.get(timeout=0.25 if deadline is None else max(0.01, min(0.25, deadline - now)))
            except queue.Empty:
                code = proc.poll() if hasattr(proc, "poll") else None
                if code is not None:
                    ended_at = now if ended_at is None else ended_at
                    if now - ended_at >= self.READY_GRACE_S:
                        return ""
                continue
            if not line or line.startswith(("READY", "ERR")):
                return line
            stray = line.strip()
            if stray:
                strays.append(stray[:300])
                del strays[:-self.STRAY_KEEP]
                said += 1
                if said <= self.STRAY_KEEP:
                    print(f"[litor] the image encoder printed on its output, not an answer: {stray[:200]}", flush=True)

    def _readline(self, timeout: float, what: str) -> str:
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None

    def alive(self) -> bool:
        return self.proc is not None and not self.stopped and self.proc.poll() is None

    def unload(self):
        self.close()
        self.stopped = True
        if self.elastic and self.on_cpu:
            self.spawn, self.fallback, self.on_cpu = self.gpu_spawn, self.cpu_spawn, False
            self.cpu_note = None

    def all_cached(self, sources: list) -> bool:
        try:
            with self.lock:
                self._ensure_dir()
                return all(hashlib.sha256(self.normalize(src if isinstance(src, bytes) else self.load(src))).hexdigest()[:32] in self.cache
                           for src in sources)
        except (ValueError, OSError):
            return False

    def restart(self):
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
        self.proc = None
        self.stopped = True
        self._start()

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            try:
                return base64.b64decode(source.split(",", 1)[1])
            except (IndexError, ValueError) as e:
                raise ValueError(f"the image's data: URL could not be read ({e})") from None
        if source.startswith(("http://", "https://")):
            return Vision.download(source)
        path = source[7:] if source.startswith("file://") else source

        host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
        if network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
            raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, //host/share, "
                             "file://host/...) are not read")
        allow_local = os.environ.get("LITOR_ALLOW_LOCAL_IMAGES") == "1"
        if path and os.path.isfile(path):
            rp = Path(path).resolve()
            in_media = False
            try:
                in_media = rp.is_relative_to((ROOT / "data").resolve())
            except ValueError:
                in_media = False
            if not allow_local and not in_media:
                raise ValueError("local file path images are disabled (send a data: URL or set LITOR_ALLOW_LOCAL_IMAGES=1)")
            try:
                return rp.read_bytes()
            except OSError as e:
                raise ValueError(f"the image could not be read ({e})") from None
        raise ValueError("an image must be a data: URL or a public http(s) URL")

    @staticmethod
    def download(url: str) -> bytes:
        from server import websearch
        if not websearch.is_safe_public_url(url):
            raise ValueError("the image URL is blocked (private, loopback, or non-public host)")
        too_big = f"the image URL's file is over {IMAGE_URL_MAX >> 20} MiB"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "litor"})
            with websearch.safe_public_urlopen(req, timeout=60) as r:
                size = r.headers.get("Content-Length") or ""
                if size.isdigit() and int(size) > IMAGE_URL_MAX:
                    raise ValueError(too_big)
                data = r.read(IMAGE_URL_MAX + 1)
        except (OSError, HTTPException, ValueError) as e:
            if isinstance(e, ValueError) and ("over " in str(e) or "blocked" in str(e)):
                raise
            raise ValueError(f"the image URL could not be read: {e}") from None
        if len(data) > IMAGE_URL_MAX:
            raise ValueError(too_big)
        return data

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=PICTURE_FORMATS) as im:
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:
            return False

    @staticmethod
    def normalize(data: bytes) -> bytes:
        jpeg = data[:3] == b"\xff\xd8\xff"
        if (jpeg and not Vision._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data), formats=PICTURE_FORMATS)
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def encode_all(self, sources: list, cancel=None) -> list[tuple[Path, int]]:
        out: list[tuple[Path, int]] = []
        for src in sources:
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            out.append(self.encode(src, keep=[p for p, _ in out]))
        return out

    def encode(self, source: str | bytes, keep=()) -> tuple[Path, int]:
        data = self.normalize(source if isinstance(source, bytes) else self.load(source))
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if self._ensure_dir() and self.alive():
                self.restart()

            if key in self.cache:
                self.cache[key] = self.cache.pop(key)
                return self.cache[key]
            if self.proc is None or self.proc.stdin is None:
                raise ValueError("the picture reader is not running")
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            try:
                self.proc.stdin.write(f"ENC {img.name} {out.name}\n")
                self.proc.stdin.flush()
                try:
                    line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
                except RuntimeError as e:
                    self.stopped = True
                    raise ValueError(str(e)) from None
            finally:
                img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.cache[key] = (out, int(line.split()[1]))
            self.warn_if_over_limit(self.cache[key][1])
            held = {str(p) for p in keep} | {str(out)}
            for old in list(self.cache):
                if len(self.cache) <= 64:
                    break
                if str(self.cache[old][0]) not in held:
                    self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    def warn_if_over_limit(self, tokens: int) -> None:
        limit = getattr(self, "max_tokens", 0)
        if limit and tokens > 4 * limit:
            print(f"[litor] images: one picture became {tokens} image tokens, more than 4 times the limit of {limit} (vision.max_tokens); "
                  "the picture reader is not applying its limit. Update the engine, and send the line 'litor-vision: warmed up at N image "
                  "tokens' from the reader's log with the report", flush=True)

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            self.stopped = True
            return
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.stopped = True

    def shutdown(self):
        self.close()
        shutil.rmtree(self.dir, ignore_errors=True)

def effort_end_args(cfg: dict, exe: str, tok) -> list[str] | None:
    pos = cfg.get("effort_position", "start")
    if pos not in ("start", "end"):
        raise ValueError(f'"effort_position" must be "start" (the default) or "end", not {pos!r}')
    if pos == "start":
        return None
    try:
        with open(engine_binary(exe, cfg), "rb") as f:
            known = b"--tail-role-token" in f.read()
    except OSError:
        known = False
    role = tok.encode("system", parse_special=True)
    if not known or len(role) != 1:
        print("[litor] effort_position \"end\" needs engine 0.1.39 or newer (--tail-role-token): the reasoning "
              "effort stays at the top of the prompt", flush=True)
        return None
    print("[litor] effort_position end: a request's non-default reasoning effort goes right before the answer, so "
          "changing it keeps the cached conversation", flush=True)
    return ["--tail-role-token", str(role[0])]

def apply_ready_timeout(cfg: dict) -> None:
    global ENGINE_READY_S
    v = cfg.get("engine_ready_s")
    if v is None:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
        raise ValueError(f'"engine_ready_s" must be a number of seconds above 0, not {v!r}')
    ENGINE_READY_S = float(v)

_CARD_CLASS: list = []

def drafting_card_class() -> str:
    if not _CARD_CLASS:
        archs: list[str] = []
        try:
            from litor_ctl import engine_component
            archs = list(engine_component.cuda_archs_present()) + list(engine_component.hip_archs_present())
        except Exception:
            pass
        _CARD_CLASS.append(drafting.card_class(archs))
    return _CARD_CLASS[0]

def drafting_vram_mib(cfg: dict, backend: str | None, archs) -> float | None:
    try:
        gl = gpu_list(cfg)
        arch = str((list(archs or [""]) or [""])[0]).lower()
        if len(gl) > 1 or arch in HIP_IGPU_ARCHS or arch == "sm_121":
            return None
        got = gpu_vram_mib(gl or [0], hip=(backend == "hip"))
        return float(next(iter(got.values()))) if got else None
    except Exception:
        return None

def mtp_retry_args(cfg: dict, exe: str | None, extra: list[str] | None = None) -> list[str] | None:
    if drafting.normalize(cfg.get("drafting")) != "auto" or "args" not in cfg:
        return None
    try:
        first = engine_args(cfg, exe, announce=False)
        if "--draft" not in first or first[first.index("--draft") + 1:first.index("--draft") + 2] != ["dflash2"]:
            return None
        alt = engine_args({**cfg, "drafting": "mtp"}, exe, announce=False) + list(extra or [])
    except Exception:
        return None
    return alt if alt != first + list(extra or []) else None

def nodraft_retry_args(cfg: dict, exe: str | None, extra: list[str] | None = None) -> list[str] | None:
    if drafting.normalize(cfg.get("drafting")) != "auto" or "args" not in cfg:
        return None
    try:
        first = engine_args(cfg, exe, announce=False)
        if "--draft" not in first and "--mtp" not in first:
            return None
        alt = engine_args({**cfg, "drafting": "off"}, exe, announce=False) + list(extra or [])
    except Exception:
        return None
    return alt if alt != first + list(extra or []) else None

def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    args = list(cfg["args"])

    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)

    shaped = {**cfg, "args": args, **({"user_args": mine} if mine else {})}
    backend, archs = drafting.hardware_for(cfg.get("backend"))
    parallel_n = cfg.get("parallel")
    decision = drafting.apply(shaped, klass=drafting.card_class(archs) if archs else drafting_card_class(), data_dir=drafting.data_dir_of(args), backend=backend, archs=archs,
                              vram_mib=drafting_vram_mib(cfg, backend, archs),
                              slots=parallel_n if isinstance(parallel_n, int) and not isinstance(parallel_n, bool) else 0,
                              engine=engine_binary(exe, cfg) if exe else exe,
                              stages=len(gpu_list(cfg)) if layer_split_of(cfg) else 1)
    args = shaped["args"]
    if announce:
        drafting.remember_note(decision.note)
        if decision.note:
            print(f"[litor] {drafting.line(decision.drafter, decision.note)}", flush=True)
            hint = drafting.fetch_hint(decision, model_name=cfg.get("model_name"), backend=backend, archs=archs, data_dir=drafting.data_dir_of(args), args=args,
                                       vram_mib=drafting_vram_mib(cfg, backend, archs))
            if hint:
                print(f"[litor] {hint}", flush=True)
        elif decision.flags and drafting.slot_drafts_run(args, parallel_n, layer_split_of(cfg)):
            print(f"[litor] {drafting.SLOT_DRAFTS_LINE}", flush=True)
        elif decision.flags:
            print(f"[litor] drafting: DFlash2 alone ({' '.join(decision.flags[:2])}, --draft-conf {args[args.index('--draft-conf') + 1] if '--draft-conf' in args else '-'})", flush=True)
        if decision.vocab:
            print(f"[litor] drafting: {decision.vocab}", flush=True)

    try:
        args, fit_parallel, fit_note = vram_fit.fit_start(cfg, args, drafting_vram_mib(cfg, backend, archs), backend)
    except Exception:
        fit_parallel, fit_note = None, ""
    if fit_note and announce:
        print(f"[litor] {fit_note}", flush=True)
    if announce:
        too_big = own_path_context_warning(cfg, args, drafting_vram_mib(cfg, backend, archs))
        if too_big:
            print(f"[litor] {too_big}", flush=True)
    if fit_parallel is not None:
        cfg = {**cfg, "parallel": fit_parallel}

    if draft_layer.is_off(cfg) and not decision.flags:
        args, removed = draft_layer.strip(args)
        if removed:
            print(f'[litor] "mtp": false - starting without the draft layer ({" ".join(removed)} left out)', flush=True)

    if isinstance(cfg.get("vision"), dict) and "--vision" not in args:
        args.append("--vision")
        note = "added --vision"
        if cfg["vision"].get("gpu") and "--vram-reserve-mib" not in args:
            args += ["--vram-reserve-mib", "700"]
            note += " and --vram-reserve-mib 700"
        print(f'[litor] the config has a "vision" section but no --vision in its args: {note} (run setup again with '
              "--vision to write them)", flush=True)
    if layer_split_of(cfg) and "--layer-split" not in args:
        args += ["--layer-split", layer_split_value(cfg)]

    if layer_split_of(cfg) and cfg.get("split_skip_if_fits") and "--split-skip-if-fits" not in args:
        args.append("--split-skip-if-fits")

    if cfg.get("vram_elastic") is True and "--vram-elastic" not in args:
        args.append("--vram-elastic")
        seg = cfg.get("vram_segment_mib")
        if isinstance(seg, int) and not isinstance(seg, bool) and seg > 0 and "--vram-segment-mib" not in args:
            args += ["--vram-segment-mib", str(seg)]
    args += parallel_args(cfg, args)
    args += pool_cores_args(cfg, args)
    return draft_costs_args(cfg, learned_profile_args(cfg, args), exe or cfg.get("exe"))

DRAFT_COSTS_DEFAULT = draft_costs_default()

def draft_costs_args(cfg: dict, args: list[str], exe: str | None = None) -> list[str]:
    explicit = "draft_costs" in cfg
    want = cfg.get("draft_costs", DRAFT_COSTS_DEFAULT)
    if want is not True or "--draft-costs" in args:
        return args
    knows = engine_has_text(exe, b"--draft-costs") if exe else None

    if knows is False or (not explicit and knows is not True):
        return args
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(cfg.get("model_name") or "model"))[:64]
    digest = hashlib.sha256("\0".join(map(str, args)).encode("utf-8", "replace")).hexdigest()[:12]
    out = args + ["--draft-costs", str(draft_costs_dir() / f"{name}-{digest}.costs")]
    try:
        size = os.path.getsize(exe) if exe else None
    except OSError:
        size = None
    if size:
        out += ["--draft-costs-key", f"engine file {size} bytes"]
    return out

def hip_visible(cfg: dict) -> list[int]:
    ordinal = cfg.get("hip_ordinal")
    if ordinal is not None and str(ordinal).strip() != "" and len(gpu_list(cfg)) <= 1:
        try:
            return [int(str(ordinal).strip())]
        except ValueError:
            pass
    return ordered_gpus(cfg)

def engine_nice(env: dict | None = None, archs: dict[int, str] | None = None, platform: str | None = None) -> int:
    if not (platform or sys.platform).startswith("linux"):
        return 0
    asked = (env or os.environ).get("LITOR_ENGINE_NICE")
    if asked is not None and str(asked).strip() != "":
        try:
            return max(0, min(19, int(str(asked).strip())))
        except ValueError:
            return 0
    ar = archs if archs is not None else hip_gpu_archs()
    return 5 if ar and any(a in HIP_IGPU_ARCHS for a in ar.values()) else 0

def hip_gpu_archs(root: str = "/sys/class/kfd/kfd/topology/nodes") -> dict[int, str] | None:
    try:
        nodes = sorted(int(n) for n in os.listdir(root) if n.isdigit())
    except OSError:
        return None
    out: dict[int, str] = {}
    for n in nodes:
        try:
            with open(os.path.join(root, str(n), "properties")) as fh:
                props = dict(line.split() for line in fh if len(line.split()) == 2)
            ver, simd = int(props.get("gfx_target_version", 0)), int(props.get("simd_count", 0))
        except (OSError, ValueError):
            continue
        if simd > 0 and ver > 0:
            out[len(out)] = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
    return out or None

def gpu_vram_mib(indices: list[int], hip: bool = False) -> dict[int, int] | None:
    try:
        from server.telemetry import gpu_reader
    except ImportError:
        return None
    out = {}
    for i in indices:
        g = gpu_reader(i, amd=hip)
        if not g.ok():
            return None
        total = g.read().get("mem_total")
        if total is None:
            return None
        out[i] = int(total) >> 20
    return out

def ordered_gpus(cfg: dict, scores=None, vrams=None, archs=None) -> list[int]:
    gl = gpu_list(cfg)
    if len(gl) < 2 or cfg.get("gpu_order") == "as_given" or gpu_roles_active(cfg):
        return gl
    args = cfg.get("args") or []
    if "--peer-device" in args or "--layer-split" in args or layer_split_value(cfg) != "auto":
        return gl
    hip = cfg.get("backend") == "hip"
    if hip:

        ar = archs if archs is not None else (hip_gpu_archs() if scores is None else None)
        ig = igpu_cards(gl, ar)
        if ig and len(ig) < len(gl):
            sc0 = scores if scores is not None else hip_speed_scores(gl)
            rest = [i for i in gl if i not in ig]
            if sc0 and all(i in sc0 for i in rest):
                rest = sorted(rest, key=lambda i: sc0[i]) if max(sc0[i] for i in rest) >= 1.05 * min(sc0[i] for i in rest) else rest
            out = [i for i in gl if i in ig] + rest
            if out != gl:
                print(f"[litor] layer split: card order {','.join(map(str, out))} (GPU {','.join(str(i) for i in sorted(ig))} is built-in "
                      f"graphics: it takes the first layers, never the last stage; \"gpu_order\": \"as_given\" keeps {','.join(map(str, gl))})",
                      flush=True)
            return out
    sc = scores if scores is not None else (hip_speed_scores(gl) if hip else gpu_speed_scores(gl))
    if not sc or any(i not in sc for i in gl):
        return gl

    out, why, seen = gpu_roles.speed_stage_order(
        gl, sc, vrams if vrams is not None else (None if scores is not None else (lambda: gpu_vram_mib(gl, hip))))
    if why == "kept-vram":
        print(f"[litor] layer split: keeping card order {','.join(map(str, gl))} - the faster card has "
              f"less VRAM than the one the split ends on ({seen[0]} vs {seen[1]} MiB, #1576)",
              flush=True)
    elif why == "faster-last":
        print(f"[litor] layer split: card order {','.join(map(str, out))} (the faster card last; "
              f'"gpu_order": "as_given" keeps {",".join(map(str, gl))}, #1352)', flush=True)
    return out

def hip_auto_devices(cfg: dict, env: dict) -> list[int] | None:
    if cfg.get("backend") != "hip" or gpu_list(cfg) or gpu_all_off(cfg) or str(cfg.get("hip_ordinal") if cfg.get("hip_ordinal") is not None else "").strip() \
            or env.get("HIP_VISIBLE_DEVICES") or env.get("ROCR_VISIBLE_DEVICES"):
        return None
    exe = cfg.get("exe")
    if not isinstance(exe, str) or not exe or engine_component.is_reference(exe):
        return None
    probe = Path(exe).with_name("litor-device.exe" if os.name == "nt" else "litor-device")
    if not probe.is_file():
        return None
    try:
        done = subprocess.run([str(probe), "--list-devices"], capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=60, cwd=str(probe.parent), env=env,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    devices = parse_hip_devices(done.stdout)
    visible, problem = pick_hip_devices(devices)
    if problem:
        raise SystemExit(problem)
    if visible:
        d = next(x for x in devices if x["index"] == visible[0])
        print(f"[litor] automatic GPU choice: GPU {d['index']} ({d['name']}, {d['arch']}); the engine skips cards it has no code for and "
              f"integrated chips while a card of its own can run", flush=True)
    return visible

def child_env(cfg: dict, *, offline: bool = False) -> dict:
    env = arena_env(quiet_crash_env(dict(os.environ)))
    if gpu_all_off(cfg):
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
    elif hip_visible(cfg) and cfg.get("backend") == "hip":
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in hip_visible(cfg))
    elif gpu_list(cfg):
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in ordered_gpus(cfg))
    for k, v in (cfg.get("env") or {}).items():
        env[str(k)] = str(v)

    speed_switches.engine_env_defaults(env)

    if offline:
        try:
            from litor_ctl import offline as offline_policy
            env.update(offline_policy.OFFLINE_ENV)
        except ImportError:

            env["LITOR_OFFLINE"] = "1"
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    if cfg.get("backend") == "hip":
        hip_env_guard(env, cfg)
        note = sh_stream_warning(env, cfg)
        if note:
            print(note, flush=True)
        auto = hip_auto_devices(cfg, env)
        if auto:
            env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in auto)
    return env

def hip_env_guard(env: dict, cfg: dict) -> list[str]:
    said: list[str] = []
    for k in ("HIP_PATH", "HIP_DEVICE_LIB_PATH", "LLVM_PATH"):
        v = env.get(k)
        if v and not Path(v).exists():
            del env[k]
            said.append(f"{k}={v} does not exist: not passed to the engine")
    bad = [k for k in ("TEMP", "TMP", "TMPDIR") if env.get(k) and not _dir_writable(env[k])]
    if bad:
        base = Path(cfg.get("log") or cfg.get("cwd") or ROOT).resolve()
        for d in (base.parent / "tmp", ROOT / "tmp"):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                continue
            if _dir_writable(str(d)):
                for k in bad:
                    said.append(f"{k}={env[k]} is not writable: using {d}")
                    env[k] = str(d)
                break
        else:
            said.append(f"{', '.join(bad)} not writable (AMD's runtime needs a writable temporary folder)")
    for line in said:
        print(f"litor serve: AMD: {line}", file=sys.stderr, flush=True)
    return said

def igpu_split_warning(cfg: dict, archs: dict[int, str] | None = None) -> str | None:
    if cfg.get("backend") != "hip":
        return None
    gl = gpu_list(cfg)
    if len(gl) < 2:
        return None
    ar = archs if archs is not None else hip_gpu_archs()
    ig = igpu_cards(gl, ar)
    if not ig or len(ig) == len(gl):
        return None
    return ("[litor] note: GPU " + ", ".join(str(i) for i in sorted(ig)) + " is built-in graphics (its memory is the system RAM, and it "
            "usually draws the desktop). Running part of the model on it can freeze the screen and uses RAM twice; the cards with memory of "
            "their own are faster alone (docs/STRIX_HALO.md). Turn it Off in the card roles, or name only the other card, to leave it out")

def vision_card_off_igpu(env: dict, archs: dict[int, str] | None = None) -> int | None:
    vis = [x.strip() for x in str(env.get("HIP_VISIBLE_DEVICES") or "").split(",") if x.strip().isdigit()]
    if len(vis) < 2:
        return None
    idx = [int(x) for x in vis]
    ar = archs if archs is not None else hip_gpu_archs()
    ig = igpu_cards(idx, ar)
    own = [i for i in idx if i not in ig and ar and i in ar]
    if not ig or not own:
        return None
    print(f"[litor] the picture reader runs on GPU {own[-1]}, not on the built-in graphics (GPU {','.join(str(i) for i in sorted(ig))}) "
          "that draws the desktop; \"vision\": {\"cuda_device\": N} chooses another card", flush=True)
    return own[-1]

def vision_env(cfg: dict, env: dict, archs: dict[int, str] | None = None) -> dict:
    dev = (cfg.get("vision") or {}).get("cuda_device")
    if dev is None and cfg.get("backend") == "hip":
        dev = vision_card_off_igpu(env, archs)
    if dev is None:
        return env
    env = dict(env)
    if cfg.get("backend") == "hip":
        env["HIP_VISIBLE_DEVICES"] = str(dev)
    else:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(dev)
    return env

def refuse_for_split(engine, req: dict) -> None:
    if not getattr(engine, "split_engine", False):
        return
    if top_logprobs(req) is not None:
        raise ValueError("logprobs: not supported by the all-cards split engine; start with --split-engine off")

def pack_tokenizer(tpath: Path):
    from server import litor_tokenizer as ST
    vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")
    try:
        tcfg = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tcfg = {}
    return ST.Tokenizer(tokens, merges, json.loads((tpath / "token_type.json").read_text()),
                        tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)

def template_of(tpath: Path, arch: str | None = None) -> ChatTemplate:
    tpl = tpath / "chat_template.jinja"
    if tpl.exists():
        return ChatTemplate(tpl)
    if arch in ("inkling2", "inkling2_loop"):
        ink = ROOT / "server/chat_template_inkling2.jinja"
        if ink.exists():
            return ChatTemplate(ink)
    return ChatTemplate(ROOT / "server/chat_template.jinja")

class ChatJob:

    def __init__(self, job_id: str, chat_id: str):
        self.job_id = job_id
        self.chat_id = chat_id
        self.cancel = threading.Event()
        self.cv = threading.Condition()
        self.status = "running"
        self.created_at = time.time()
        self.finished_at: float | None = None
        self.first_at: float | None = None
        self.think_start: float | None = None
        self.think_secs: float | None = None
        self.reasoning = ""
        self.content = ""
        self.error: str | None = None
        self.req_id = ""
        self.auto_wrap = False
        self.prompt_progress: dict | None = None
        self.usage: dict | None = None
        self.timings: dict | None = None
        self.pieces = 0
        self.seq = 0
        self.events: list[tuple[int, dict]] = []
        self.search_state: dict | None = None

    def _rate_locked(self) -> float:
        if self.timings and self.timings.get("predicted_per_second"):
            return float(self.timings["predicted_per_second"])
        if self.first_at is not None and self.pieces > 1:
            end = self.finished_at if self.finished_at is not None else time.monotonic()
            dt = max(0.05, end - self.first_at)
            n = (self.usage or {}).get("completion_tokens") or self.pieces
            return float(n) / dt
        return 0.0

    def snapshot_locked(self) -> dict:
        ts = self.think_secs
        if ts is None and self.think_start is not None:
            end = self.finished_at if self.finished_at is not None else time.monotonic()
            ts = max(0.0, end - self.think_start)
        return {
            "type": "snapshot",
            "job_id": self.job_id,
            "chat_id": self.chat_id,
            "status": self.status,
            "seq": self.seq,
            "reasoning": self.reasoning,
            "content": self.content,
            "error": self.error,
            "req_id": self.req_id,
            "auto_wrap": self.auto_wrap,
            "prompt_progress": self.prompt_progress,
            "usage": self.usage,
            "timings": self.timings,
            "pieces": self.pieces,
            "think_secs": ts,
            "tok_s": round(self._rate_locked(), 1),
            "search": self.search_state,
        }

    def snapshot(self) -> dict:
        with self.cv:
            return self.snapshot_locked()

    def push_search(self, state: dict) -> None:
        with self.cv:
            self.search_state = dict(state)
            self.seq += 1
            self.events.append((self.seq, {"type": "search", "search": self.search_state}))
            self.cv.notify_all()

    def push_chunk(self, c: dict) -> None:
        now = time.monotonic()
        with self.cv:
            if c.get("litor_request_id"):
                self.req_id = str(c["litor_request_id"])
            elif c.get("id") and not self.req_id:
                self.req_id = str(c["id"])
            if c.get("litor_reasoning_recoveries"):
                self.auto_wrap = True
            if c.get("prompt_progress"):
                self.prompt_progress = c["prompt_progress"]
            if c.get("usage"):
                self.usage = c["usage"]
            if c.get("timings"):
                self.timings = c["timings"]
            ch = (c.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            r_part = delta.get("reasoning_content") or delta.get("reasoning") or ""
            c_part = delta.get("content") or ""
            if r_part:
                if self.first_at is None:
                    self.first_at = now
                if self.think_start is None:
                    self.think_start = now
                self.reasoning += r_part
                self.pieces += 1
            if c_part:
                if self.first_at is None:
                    self.first_at = now
                if self.think_start is not None and self.think_secs is None:
                    self.think_secs = max(0.0, now - self.think_start)
                self.content += c_part
                self.pieces += 1
            ev = {
                "type": "delta",
                "r": r_part,
                "c": c_part,
                "pp": c.get("prompt_progress"),
                "req_id": self.req_id,
                "auto_wrap": self.auto_wrap,
                "usage": c.get("usage"),
                "timings": c.get("timings"),
                "pieces": self.pieces,
                "think_secs": self.think_secs if self.think_secs is not None else (
                    max(0.0, now - self.think_start) if self.think_start is not None else None
                ),
                "tok_s": round(self._rate_locked(), 1),
            }
            self.seq += 1
            self.events.append((self.seq, ev))
            self.cv.notify_all()

    def finish(self, status: str, error: str | None = None) -> None:
        now = time.monotonic()
        with self.cv:
            if self.status != "running":
                return
            self.status = status
            self.error = error
            self.finished_at = now
            self.prompt_progress = None
            if self.think_start is not None and self.think_secs is None:
                self.think_secs = max(0.0, now - self.think_start)
            ev = {
                "type": "done",
                "status": self.status,
                "error": self.error,
                "req_id": self.req_id,
                "auto_wrap": self.auto_wrap,
                "usage": self.usage,
                "timings": self.timings,
                "pieces": self.pieces,
                "think_secs": self.think_secs,
                "tok_s": round(self._rate_locked(), 1),
                "search": self.search_state,
            }
            self.seq += 1
            self.events.append((self.seq, ev))
            self.cv.notify_all()


def _recent_user_texts(messages: list[dict], count: int = 2) -> list[str]:
    out = []
    for m in reversed(messages or []):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                txt = c
            elif isinstance(c, list):
                txt = " ".join(
                    p.get("text", "") for p in c
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            else:
                txt = ""
            if txt.strip():
                out.append(txt.strip())
                if len(out) >= count:
                    break
    return out


def _last_user_text(messages: list[dict]) -> str:
    got = _recent_user_texts(messages, 1)
    return got[0] if got else ""


def _inject_search_context(messages: list[dict], ctx_text: str) -> list[dict]:
    if not ctx_text:
        return messages
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        prev = out[0].get("content")
        if isinstance(prev, str):
            out[0]["content"] = (prev + "\n\n" + ctx_text).strip() if prev.strip() else ctx_text
        elif isinstance(prev, list):
            out[0]["content"] = list(prev) + [{"type": "text", "text": "\n\n" + ctx_text}]
        else:
            out[0]["content"] = ctx_text
    else:
        out.insert(0, {"role": "system", "content": ctx_text})
    return out


_TOOL_TAG_PREFIXES = (
    ("<tool_call", ("</tool_call>",)),
    ("<tool-call", ("</tool-call>", "</tool_call>")),
    ("<toolcall", ("</toolcall>", "</tool_call>")),
    ("<function_calls", ("</function_calls>",)),
    ("<function=", ("</function>", "</tool_call>")),
    ("<invoke ", ("</invoke>", "</function_calls>")),
)
_TOOL_BLOCK_RE = re.compile(
    r"<tool[_-]?call\b[^>]*>[\s\S]*?(?:</tool[_-]?call>|$)"
    r"|<function_calls\b[^>]*>[\s\S]*?(?:</function_calls>|$)"
    r"|<function\s*=[\s\S]*?(?:</function>|$)",
    re.I,
)
_TOOL_XML_CALL_RE = re.compile(
    r"<tool[_-]?call\b[^>]*>([\s\S]*?)(?:</tool[_-]?call>|$)"
    r"|(<function\s*=\s*[A-Za-z0-9_.-]+\s*>[\s\S]*?(?:</function>|$))",
    re.I,
)
_TOOL_OPEN_NAME_RE = re.compile(r"<\s*(?:function|parameter)\s*=\s*([A-Za-z0-9_.-]+)\s*>", re.I)
_TOOL_PARAM_RE = re.compile(
    r"<\s*parameter(?:\s*=\s*([A-Za-z0-9_.-]+)|\s+name\s*=\s*\"([^\"]+)\")\s*>([\s\S]*?)</\s*parameter\s*>",
    re.I,
)


def _strip_tool_markup(text: str) -> str:
    return _TOOL_BLOCK_RE.sub("", text or "").strip()


def _extract_fallback_web_calls(text: str, allowed: set[str]) -> list[dict]:
    found: list[dict] = []
    if not text or not allowed:
        return found
    for m in _TOOL_XML_CALL_RE.finditer(text):
        body = (m.group(1) if m.group(1) is not None else m.group(2) or "").strip()
        if not body:
            continue
        if body.startswith("{"):
            try:
                obj = json.loads(body)
                if isinstance(obj, dict):
                    nm = str(obj.get("name") or "").strip()
                    args = obj.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    if nm in allowed and isinstance(args, dict):
                        found.append({"id": "", "name": nm, "arguments": json.dumps(args, ensure_ascii=False)})
                        continue
            except ValueError:
                pass
        om = _TOOL_OPEN_NAME_RE.search(body)
        if not om:
            continue
        nm = om.group(1).strip()
        if nm not in allowed:
            continue
        rest = body[om.end():]
        args: dict[str, str] = {}
        for pm in _TOOL_PARAM_RE.finditer(rest):
            k = (pm.group(1) or pm.group(2) or "").strip()
            v = (pm.group(3) or "").strip()
            if k:
                args[k] = v
        if args:
            found.append({"id": "", "name": nm, "arguments": json.dumps(args, ensure_ascii=False)})
    return found


class _ToolLeakGuard:

    def __init__(self):
        self._buf = ""
        self._closers: tuple[str, ...] = ()

    def feed(self, text: str) -> str:
        if not text:
            return ""
        if not self._buf and not self._closers and "<" not in text:
            return text
        self._buf += text
        out: list[str] = []
        while self._buf:
            if self._closers:
                low = self._buf.lower()
                hit = -1
                hit_len = 0
                for cl in self._closers:
                    idx = low.find(cl)
                    if idx >= 0 and (hit < 0 or idx < hit):
                        hit, hit_len = idx, len(cl)
                if hit < 0:
                    if len(self._buf) > 32:
                        self._buf = self._buf[-32:]
                    break
                self._buf = self._buf[hit + hit_len:]
                self._closers = ()
                continue
            lt = self._buf.find("<")
            if lt < 0:
                out.append(self._buf)
                self._buf = ""
                break
            if lt > 0:
                out.append(self._buf[:lt])
                self._buf = self._buf[lt:]
            low = self._buf.lower()
            matched = False
            partial = False
            for pref, closers in _TOOL_TAG_PREFIXES:
                if low.startswith(pref):
                    self._closers = closers
                    self._buf = self._buf[len(pref):]
                    matched = True
                    break
                if pref.startswith(low):
                    partial = True
            if matched:
                continue
            if partial:
                break
            out.append(self._buf[0])
            self._buf = self._buf[1:]
        return "".join(out)

    def flush(self) -> str:
        if self._closers:
            self._buf = ""
            self._closers = ()
            return ""
        low = self._buf.lower()
        if low and any(pref.startswith(low) for pref, _ in _TOOL_TAG_PREFIXES):
            self._buf = ""
            return ""
        res = self._buf
        self._buf = ""
        return res


class ChatJobHub:

    RETAIN_S = 600.0
    MAX_FINISHED = 32

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: dict[str, ChatJob] = {}

    def _prune_locked(self) -> None:
        now = time.time()
        dead = [
            jid for jid, j in self._jobs.items()
            if j.status != "running" and (now - j.created_at) > self.RETAIN_S
        ]
        for jid in dead:
            self._jobs.pop(jid, None)
        fin = sorted(
            ((j.created_at, jid) for jid, j in self._jobs.items() if j.status != "running"),
        )
        while len(fin) > self.MAX_FINISHED:
            _, jid = fin.pop(0)
            self._jobs.pop(jid, None)

    def any_running(self) -> bool:
        with self._lock:
            return any(j.status == "running" for j in self._jobs.values())

    def get(self, job_id: str) -> ChatJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict]:
        with self._lock:
            self._prune_locked()
            items = list(self._jobs.values())
        return [j.snapshot() for j in items]

    def stop(self, job_id: str) -> bool:
        j = self.get(job_id)
        if j is None:
            return False
        j.cancel.set()
        return True

    def start(self, svc, chat_id: str, req: dict, no_local_images) -> ChatJob:
        chat_id = str(chat_id or "").strip()[:80]
        if not chat_id:
            raise ValueError("chat_id is required")
        with self._lock:
            self._prune_locked()
            for existing in self._jobs.values():
                if existing.chat_id == chat_id and existing.status == "running":
                    raise GpuBusy("this chat already has an active generation", retry_after=1)
        req = dict(req or {})
        raw_ws = req.pop("web_search", None)
        ws_opts = ({"enabled": True} if raw_ws is True else dict(raw_ws) if isinstance(raw_ws, dict) else {})
        req = svc.with_shared(req, "openai")
        req["_litor_session"] = chat_id
        req["stream"] = True
        req["return_progress"] = True
        bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
        messages, tools, kw = openai_to_messages(req)
        require_messages(messages)
        no_local_images(messages)
        if tool_choice_of(req.get("tool_choice"))[0] == "none":
            tools = None
        force = svc.force_text(forced_call(req.get("tool_choice"), tools))
        svc.load(req.get("model"))
        limit_new = token_limit(req.get("max_completion_tokens"), "max_completion_tokens")
        limit_old = token_limit(req.get("max_tokens"), "max_tokens")
        max_new = limit_new or limit_old or 0
        refuse_for_split(svc.engine, req)
        bias_api.validate_request(req, svc.engine, len(getattr(svc.tok, "tokens", ())) or None)
        svc.reasoning_budget(req)
        stop_strings(req)
        check_request_sampling(req)

        job = ChatJob("job-" + uuid.uuid4().hex[:12], chat_id)
        with self._lock:
            self._jobs[job.job_id] = job

        def worker():
            chunks = None
            try:
                run_msgs = list(messages)
                ws_enabled = bool(ws_opts.get("enabled"))
                ws_mode = str(ws_opts.get("mode") or "auto").strip().lower()
                ws_auto = (
                    ws_enabled
                    and ws_mode != "force"
                    and tool_choice_of(req.get("tool_choice"))[0] != "none"
                    and force is None
                )
                if ws_enabled and not ws_auto and not job.cancel.is_set():
                    from server import websearch
                    recents = _recent_user_texts(messages, 2)
                    raw_u = recents[0] if recents else ""
                    prev_u = recents[1] if len(recents) > 1 else ""
                    q_txt = websearch.clean_query(raw_u)
                    if raw_u or q_txt:
                        scfg = websearch.load_config(svc.search_config_path())
                        prov = ws_opts.get("provider") or scfg.get("provider") or "auto"
                        job.push_search({
                            "status": "searching",
                            "query": q_txt or raw_u[:120],
                            "provider": prov,
                            "used": [],
                            "sources": [],
                            "note": "",
                            "error": "",
                            "elapsed_ms": 0,
                        })
                        res = websearch.search(
                            raw_u,
                            scfg,
                            provider=prov,
                            max_results=ws_opts.get("max_results"),
                            fetch_pages=ws_opts.get("fetch_pages"),
                            context_hint=prev_u,
                        )
                        if job.cancel.is_set():
                            job.finish("stopped")
                            return
                        ui_sources = [
                            {
                                "title": r.get("title", ""),
                                "url": r.get("url", ""),
                                "snippet": r.get("snippet", ""),
                                "domain": r.get("domain", ""),
                                "provider": r.get("provider", ""),
                            }
                            for r in (res.get("results") or [])
                        ]
                        job.push_search({
                            "status": "done" if ui_sources else "error",
                            "query": res.get("query", q_txt),
                            "provider": res.get("provider", prov),
                            "used": res.get("used") or [],
                            "sources": ui_sources,
                            "note": res.get("note", ""),
                            "error": res.get("error", ""),
                            "elapsed_ms": res.get("elapsed_ms", 0),
                        })
                        ctx_txt = websearch.format_search_context(res)
                        if ctx_txt:
                            run_msgs = _inject_search_context(messages, ctx_txt)

                if ws_auto:
                    from server import websearch
                    scfg = websearch.load_config(svc.search_config_path())
                    prov = ws_opts.get("provider") or scfg.get("provider") or "auto"
                    base_tools = list(tools or [])
                    seen_tnames = {t.get("name") for t in base_tools if isinstance(t, dict)}
                    auto_tools = base_tools + [
                        dict(spec) for spec in websearch.WEB_TOOL_SPECS
                        if spec["name"] not in seen_tnames
                    ]
                    run_msgs = _inject_search_context(run_msgs, websearch.web_tools_instructions())
                    all_sources: list[dict] = []
                    src_idx_by_url: dict[str, int] = {}
                    used_provs: list[str] = []
                    total_ms = 0
                    last_q = ""
                    max_rounds = 4

                    def _stream_round(cur_msgs, cur_tools):
                        nonlocal chunks
                        ids, thinking, eff_max = svc.prepare(
                            cur_msgs, cur_tools, kw, max_new, force=force, req=req, cancel=job.cancel
                        )
                        chunks = openai_chunks(svc, req, ids, thinking, cur_tools, eff_max, job.cancel, force=force)
                        calls_by_idx: dict[int, dict] = {}
                        r_reason: list[str] = []
                        r_text: list[str] = []
                        emitted: list[str] = []
                        guard = _ToolLeakGuard()
                        for c in chunks:
                            if c is None:
                                continue
                            ch = (c.get("choices") or [{}])[0]
                            delta = ch.get("delta") or {}
                            tcs = delta.get("tool_calls")
                            if tcs:
                                for tc in tcs:
                                    t_i = int(tc.get("index", 0))
                                    cur = calls_by_idx.setdefault(t_i, {"id": "", "name": "", "arguments": ""})
                                    if tc.get("id"):
                                        cur["id"] = str(tc["id"])
                                    fn = tc.get("function") or {}
                                    if fn.get("name"):
                                        cur["name"] += str(fn["name"])
                                    if fn.get("arguments"):
                                        cur["arguments"] += str(fn["arguments"])
                                continue
                            rp = delta.get("reasoning_content") or delta.get("reasoning") or ""
                            cp = delta.get("content") or ""
                            if rp:
                                r_reason.append(rp)
                            if cp:
                                r_text.append(cp)
                                safe = guard.feed(cp)
                                if safe:
                                    emitted.append(safe)
                                new_delta = dict(delta)
                                if safe:
                                    new_delta["content"] = safe
                                else:
                                    new_delta.pop("content", None)
                                if new_delta or ch.get("finish_reason") or c.get("usage") or c.get("timings") or c.get("prompt_progress"):
                                    out_c = dict(c)
                                    out_c["choices"] = [{**ch, "delta": new_delta}]
                                    job.push_chunk(out_c)
                                continue
                            job.push_chunk(c)
                        chunks.close()
                        chunks = None
                        tail = guard.flush()
                        if tail:
                            emitted.append(tail)
                            job.push_chunk({"choices": [{"delta": {"content": tail}}]})
                        ordered = [calls_by_idx[k] for k in sorted(calls_by_idx)]
                        return ordered, "".join(r_reason), "".join(r_text), "".join(emitted)

                    for r_idx in range(max_rounds):
                        if job.cancel.is_set():
                            break
                        allow_web = r_idx < max_rounds - 1
                        round_tools = auto_tools if allow_web else (base_tools or None)
                        ordered_calls, round_reason, round_raw, round_vis = _stream_round(run_msgs, round_tools)
                        web_calls = [tc for tc in ordered_calls if tc["name"] in websearch.WEB_TOOL_NAMES]
                        if not web_calls and allow_web:
                            web_calls = _extract_fallback_web_calls(round_raw, websearch.WEB_TOOL_NAMES)
                        if not web_calls or job.cancel.is_set():
                            if not round_vis.strip() and all_sources and not job.cancel.is_set():
                                synth_msgs = list(run_msgs) + [{
                                    "role": "user",
                                    "content": "Respondé ahora directamente en texto plano usando las fuentes ya obtenidas, citando [1], [2]. No escribas etiquetas <tool_call>.",
                                }]
                                _stream_round(synth_msgs, None)
                            break

                        parsed_calls = []
                        for ci, tc in enumerate(web_calls):
                            cid = tc["id"] or f"call_web_{r_idx}_{ci}"
                            try:
                                arg_obj = json.loads(tc["arguments"]) if tc["arguments"].strip() else {}
                                if not isinstance(arg_obj, dict):
                                    arg_obj = {}
                            except ValueError:
                                arg_obj = {}
                            parsed_calls.append((cid, tc["name"], arg_obj))

                        run_msgs.append({
                            "role": "assistant",
                            "content": _strip_tool_markup(round_raw),
                            "reasoning_content": round_reason,
                            "tool_calls": [
                                {"id": cid, "_call_id": cid, "function": {"name": nm, "arguments": args}}
                                for cid, nm, args in parsed_calls
                            ],
                        })

                        for cid, nm, args in parsed_calls:
                            if job.cancel.is_set():
                                break
                            if nm == "web_search":
                                q_val = str(args.get("query") or "").strip()
                                last_q = q_val or last_q
                                job.push_search({
                                    "status": "searching",
                                    "query": q_val,
                                    "provider": prov,
                                    "used": list(used_provs),
                                    "sources": list(all_sources),
                                    "note": "",
                                    "error": "",
                                    "elapsed_ms": total_ms,
                                })
                                res = websearch.search(
                                    q_val,
                                    scfg,
                                    provider=prov,
                                    max_results=ws_opts.get("max_results"),
                                    fetch_pages=ws_opts.get("fetch_pages"),
                                )
                                total_ms += int(res.get("elapsed_ms") or 0)
                                for u_p in (res.get("used") or []):
                                    if u_p and u_p not in used_provs:
                                        used_provs.append(u_p)
                                numbered_lines = [f'Resultados web para "{res.get("query") or q_val}":', ""]
                                items = res.get("results") or []
                                for it in items:
                                    u_raw = (it.get("url") or "").strip()
                                    u_key = u_raw.rstrip("/").lower()
                                    if u_key and u_key in src_idx_by_url:
                                        idx = src_idx_by_url[u_key]
                                    else:
                                        idx = len(all_sources) + 1
                                        if u_key:
                                            src_idx_by_url[u_key] = idx
                                        all_sources.append({
                                            "title": it.get("title", ""),
                                            "url": u_raw,
                                            "snippet": it.get("snippet", ""),
                                            "domain": it.get("domain", ""),
                                            "provider": it.get("provider", ""),
                                        })
                                    numbered_lines.append(f"[{idx}] {it.get('title', '')} ({it.get('domain', '')})")
                                    if "news.google.com/rss/" in u_raw.lower():
                                        numbered_lines.append(f"URL: {u_raw} (enlace de redirección; no usar web_fetch)")
                                    else:
                                        numbered_lines.append(f"URL: {u_raw}")
                                    if it.get("snippet"):
                                        numbered_lines.append(f"Resumen: {it['snippet']}")
                                    if it.get("excerpt"):
                                        numbered_lines.append(f"Extracto:\n{it['excerpt']}")
                                    numbered_lines.append("")
                                tool_txt = (
                                    "\n".join(numbered_lines).strip()
                                    if items
                                    else f'Sin resultados para "{q_val}". ({res.get("error") or res.get("note") or "sin coincidencias"})'
                                )
                                job.push_search({
                                    "status": "done" if all_sources else "error",
                                    "query": res.get("query") or last_q,
                                    "provider": res.get("provider", prov),
                                    "used": list(used_provs),
                                    "sources": list(all_sources),
                                    "note": res.get("note", ""),
                                    "error": res.get("error", ""),
                                    "elapsed_ms": total_ms,
                                })
                                run_msgs.append({
                                    "role": "tool",
                                    "tool_call_id": cid,
                                    "_call_id": cid,
                                    "name": "web_search",
                                    "content": tool_txt,
                                })
                            elif nm == "web_fetch":
                                u_val = str(args.get("url") or "").strip()
                                last_q = u_val or last_q
                                job.push_search({
                                    "status": "searching",
                                    "query": u_val,
                                    "provider": "direct",
                                    "used": list(used_provs),
                                    "sources": list(all_sources),
                                    "note": "",
                                    "error": "",
                                    "elapsed_ms": total_ms,
                                })
                                fres = websearch.fetch_url(u_val)
                                total_ms += int(fres.get("elapsed_ms") or 0)
                                if not fres.get("error"):
                                    if "direct" not in used_provs:
                                        used_provs.append("direct")
                                    u_key = (fres.get("url") or "").strip().rstrip("/").lower()
                                    if u_key and u_key in src_idx_by_url:
                                        idx = src_idx_by_url[u_key]
                                    else:
                                        idx = len(all_sources) + 1
                                        if u_key:
                                            src_idx_by_url[u_key] = idx
                                        all_sources.append({
                                            "title": fres.get("title", ""),
                                            "url": fres.get("url", ""),
                                            "snippet": fres.get("snippet", ""),
                                            "domain": fres.get("domain", ""),
                                            "provider": "direct",
                                        })
                                    tool_txt = (
                                        f"[{idx}] {fres.get('title', '')} ({fres.get('domain', '')})\n"
                                        f"URL: {fres.get('url', '')}\n"
                                        f"Contenido:\n{fres.get('excerpt') or fres.get('snippet') or ''}"
                                    )
                                else:
                                    tool_txt = f"No se pudo leer {u_val}: {fres.get('error')}"
                                job.push_search({
                                    "status": "done" if all_sources else "error",
                                    "query": last_q,
                                    "provider": prov,
                                    "used": list(used_provs),
                                    "sources": list(all_sources),
                                    "note": "",
                                    "error": fres.get("error", "") if not all_sources else "",
                                    "elapsed_ms": total_ms,
                                })
                                run_msgs.append({
                                    "role": "tool",
                                    "tool_call_id": cid,
                                    "_call_id": cid,
                                    "name": "web_fetch",
                                    "content": tool_txt,
                                })
                        if r_idx == max_rounds - 2 and run_msgs and run_msgs[-1].get("role") == "tool":
                            run_msgs[-1]["content"] = (
                                str(run_msgs[-1].get("content") or "")
                                + "\n\n[Ya tenés las fuentes consultadas. Respondé directamente al usuario en texto plano citando [1], [2], sin invocar más herramientas.]"
                            )
                        if job.reasoning and not job.reasoning.endswith("\n\n"):
                            job.push_chunk({"choices": [{"delta": {"reasoning_content": "\n\n"}}]})
                else:
                    ids, thinking, eff_max = svc.prepare(
                        run_msgs, tools, kw, max_new, force=force, req=req, cancel=job.cancel
                    )
                    chunks = openai_chunks(svc, req, ids, thinking, tools, eff_max, job.cancel, force=force)
                    for c in chunks:
                        if c is None:
                            continue
                        job.push_chunk(c)
                job.finish("stopped" if job.cancel.is_set() else "done")
            except EngineDied as e:
                job.finish("error", died_note(e))
            except Exception as e:
                if job.cancel.is_set():
                    job.finish("stopped")
                else:
                    job.finish("error", str(e))
            finally:
                if chunks is not None:
                    try:
                        chunks.close()
                    except Exception:
                        pass

        threading.Thread(target=worker, daemon=True).start()
        return job


class Service:
    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = True):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.literals = literal_tags(getattr(tokenizer, "control_tokens", ()))
        self.fit_max_tokens = fit_max_tokens
        self.aliases: list[str] = []
        self.answer_room = True
        self.reasoning_close_retry = False
        self.codex_compaction_cache = False
        self.codex_thread_titles = False
        self.sampling_defaults = dict(sampling_defaults or {})
        self.model_arch = None
        self.shared = {}
        self.shared_path = None
        self.config_effort = None
        self.keep_awake = None
        self.fifo = threading.Lock()
        self.slot_save_path = None
        self.embeddings = threading.local()
        self.api_key = ""

        self.effort_end = False
        self.conv_log = ConvCacheLog()
        self.config_path = None
        self.config_lock = threading.Lock()

        self.cors_origins: list[str] = []

        self.trusted_origins: list[str] = []

        self.allowed_hosts: list[str] = []
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        self.status = {"busy": False, "queued": 0}
        self.rate = collections.deque(maxlen=32)

        self.live_reqs: dict[int, tuple[dict, collections.deque]] = {}

        self.terminal_requests: dict[str, dict] = {}
        self.terminal_events = collections.deque(maxlen=128)
        self.terminal_event_seq = 0

        self.max_queue: int | None = None
        self.queue_timeout_s: float | None = None
        self.admission_reserved = 0
        self.admission_rejected = 0
        self.queue_timeouts = 0
        self.client_disconnect_cancels = 0
        self.draining = False
        self.active_cancels: set[threading.Event] = set()

        self.api_monitor = False
        self.api_requests = collections.deque(maxlen=100)
        self.request_trace = threading.local()
        self.history = collections.deque(maxlen=500)

        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0,
                       "drafts_offered": 0, "drafts_accepted": 0}
        self.last_timings = None

        self.scrape_bucket = (0, 0.0, 0, 0.0)
        from server.prometheus import Latencies
        self.latencies = Latencies()
        self.last_request_at = None
        self.started_at = time.time()
        self.instance_id = uuid.uuid4().hex
        self.status_lock = threading.Lock()
        self.admission_changed = threading.Condition(self.status_lock)
        self.mcp = None
        self.offline = False
        self.telemetry_key = ""

        self.idle_unload_s = 0
        self.min_free_vram_mib = 0
        self.before_load = None
        self.before_load_timeout_s = 120.0
        self.before_load_ignore_failure = False
        self.vram_free_wait_s = 15.0
        self.before_load_strict = False
        self.vram_reserve = None
        self.vram_reserve_asked = False
        self.vision_held = False
        self.vision_no_shrink = False
        self.vision_no_shrink_said = False
        self.last_image_at = 0.0
        self.reasoning_loop_recovery = "wrap"
        self.reasoning_budget_configured = False
        self.reasoning_budget_tokens = 0
        self.repeat_stop_tokens = REPEAT_STOP_TOKENS
        self.anthropic_think_unasked = True
        self.undeclared_tool_calls = "text"
        self.tool_call_recovery = True

        self.tool_markup_retry = os.environ.get("LITOR_TOOL_MARKUP_RETRY", "1").strip().lower() not in ("0", "off", "false", "no")
        self.images = None
        self.embedder = None
        self.embedder_lock = threading.Lock()
        self.hub_dl = None
        self.updater = None
        self.relaunch_args: list[str] = []
        self.restore_after_load = None
        self.stop_ids = end_token_ids(tokenizer)

        self.catalog: Catalog | None = None
        self.switch_on_request = True
        self.remember_model_in = None
        self.config_aliases: list[str] = []
        self.family = None
        self.parser_cls = parser_for_template(getattr(template, "source", None))

        self.prompts = self.prompt_encoder(tokenizer)
        self.inkling_replay = inkling_family.AssistantReplayCache()
        self.replay_meta = threading.local()
        self.jobs = ChatJobHub()

    def prompt_encoder(self, tokenizer):
        if not (hasattr(tokenizer, "encode_marked") and hasattr(tokenizer, "max_special_len")):
            return None
        from server.litor_tokenizer import PromptEncoder

        slots = conversation_slots(self.engine)
        return PromptEncoder(tokenizer, keep=slots) if slots is not None and slots > 0 else PromptEncoder(tokenizer)

    def set_family(self, family: str | None) -> None:
        self.family = family
        if family == "inkling2":
            self.stop_ids = inkling_family.stop_ids(self.tok)
            self.parser_cls = JsonOutputParser
        import server.frontend as _frontend
        _frontend.use_family(family)

    def detokenizer(self, thinking: bool):
        return inkling_family.InklingDetokenizer(self.tok, thinking) if self.family == "inkling2" else Detokenizer(self.tok)

    _force_text = None

    def force_text(self, force):
        return self._force_text(force) if self._force_text is not None else force

    def loaded(self) -> bool:
        return not hasattr(self.engine, "alive") or self.engine.alive()

    def admission_limit(self) -> int | None:
        if self.max_queue is None:
            return None
        return max(1, int(getattr(self.engine, "batch", 0) or 0)) + self.max_queue

    def _terminal_event_locked(self, request_id: str, event: str, outcome: str | None = None) -> None:
        if event not in ("queued", "admitted", "reading", "first_token", "finished", "cancelled",
                         "disconnected", "timeout", "error"):
            return
        if outcome is not None and outcome not in ("stop", "length", "cancel", "disconnect", "timeout", "error"):
            outcome = "error"
        self.terminal_event_seq += 1
        row = {"seq": self.terminal_event_seq, "at": time.time(),
               "request_id": request_id, "event": event}
        if outcome is not None:
            row["outcome"] = outcome
        self.terminal_events.append(row)

    def reserve_inference(self) -> bool | None:
        with self.status_lock:
            if self.draining:
                return None
            limit = self.admission_limit()
            if limit is not None and self.admission_reserved >= limit:
                self.admission_rejected += 1
                return False
            self.admission_reserved += 1
            return True

    def release_inference(self) -> None:
        with self.admission_changed:
            self.admission_reserved -= 1
            self.admission_changed.notify_all()

    def note_client_disconnect(self, cancel: threading.Event) -> None:
        with self.status_lock:
            if not cancel.is_set():
                request_id = getattr(cancel, "_litor_request_id", None)
                active = request_id in self.terminal_requests
                cancel.set()
                if active:
                    self.client_disconnect_cancels += 1

    @contextlib.contextmanager
    def _inference_fifo(self, deadline: float | None, cancel: threading.Event | None = None):
        if deadline is None:
            with self.fifo:
                yield
            return
        while True:
            if cancel is not None and cancel.is_set():
                raise QueueCancelled("the client disconnected while waiting for the engine")
            left = deadline - time.monotonic()
            if left <= 0:
                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
            if self.fifo.acquire(timeout=min(0.1, left)):
                break
        try:
            if cancel is not None and cancel.is_set():
                raise QueueCancelled("the client disconnected while waiting for the engine")
            if time.monotonic() >= deadline:
                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
            yield
        finally:
            self.fifo.release()

    def begin_drain(self) -> int:
        with self.admission_changed:
            self.draining = True
            self.admission_changed.notify_all()
            return self.admission_reserved

    def wait_for_drain(self, timeout: float) -> int:
        deadline = time.monotonic() + max(0.0, timeout)
        with self.admission_changed:
            while self.admission_reserved:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.admission_changed.wait(left)
            return self.admission_reserved

    def cancel_owned_requests(self) -> int:
        with self.status_lock:
            active = list(self.active_cancels)
        for cancel in active:
            cancel.set()
        return len(active)

    def slot_action(self, slot: str, action: str, filename) -> tuple[int, dict]:
        def error(code, message):
            return code, {"error": {"code": code, "message": message,
                                    "type": "invalid_request_error" if code < 500 else "server_error"}}
        if not self.slot_save_path or not hasattr(self.engine, "session_file"):
            return error(501, "slot save/restore is disabled (start the server with --slot-save-path DIR)")
        if getattr(self.engine, "batch", 0):

            return error(501, "slot save/restore is not available with parallel requests (\"parallel\" / --batch)")
        if slot != "0":
            return error(400, "this server has one slot: 0")
        if action not in ("save", "restore"):
            return error(400, "action must be save or restore")
        why = slot_filename_problem(filename)
        if why:
            return error(400, f"filename {why}")
        path = os.path.join(self.slot_save_path, filename)
        if action == "restore":
            try:
                os.lstat(path)
            except OSError:
                return error(404, f"no saved session named {filename}")
        self.last_request_at = time.time()
        with self.status_lock:
            self.status["queued"] += 1
        waiting = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                waiting = False
                if not self.loaded():
                    return error(503, "the model is not loaded")
                with self.status_lock:
                    self.status.update(busy=True, phase="saving the session" if action == "save"
                                       else "restoring a session", started=time.time(), first_token=None,
                                       prompt_tokens=None, generated=None, max_tokens=None)
                try:
                    if action == 'save' and getattr(self.engine, 'session_save_reclaim', False):
                        from server.session_save_retry import session_file
                        r = session_file(self, action, path, SessionRefused)
                    else:
                        r = self.engine.session_file(action, path)
                except SessionRefused as e:
                    body = error(e.status, str(e))
                    body[1]["error"]["kind"] = e.kind
                    if e.published:
                        body[1]["error"]["published"] = True
                    return body
                except ValueError as e:
                    return error(400, str(e))
                finally:
                    with self.status_lock:
                        self.status["busy"] = False
                    self.last_request_at = time.time()
        finally:
            if waiting:
                with self.status_lock:
                    self.status["queued"] -= 1
        if action == "save":
            return 200, {"id_slot": 0, "filename": filename, "n_saved": r["tokens"], "n_written": r["bytes"],
                         "timings": {"save_ms": r["ms"]}}
        return 200, {"id_slot": 0, "filename": filename, "n_restored": r["tokens"], "n_read": r["bytes"],
                     "timings": {"restore_ms": r["ms"]}}

    def set_aliases(self, aliases) -> None:
        if aliases is None:
            aliases = []
        if isinstance(aliases, str):
            aliases = aliases.split(",")
        if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
            raise ValueError(f"aliases={aliases!r}: expected a list of model names")
        names = []
        for x in (x.strip() for x in aliases):
            if x and x != self.model and x not in names:
                names.append(x)
        self.aliases = names

    def model_names(self) -> list[str]:
        return [self.model, *self.aliases]

    def model_for(self, req) -> str:
        asked = req.get("model") if isinstance(req, dict) else None
        return asked if isinstance(asked, str) and asked in self.aliases else self.model

    def reported_ctx(self) -> int:
        return int(getattr(self.engine, "max_context", 0) or getattr(self.engine, "known_ctx", 0) or 0)

    def reasoning_budget(self, req) -> int | None:
        req = req if isinstance(req, dict) else {}
        value = req.get("reasoning_budget_tokens")
        for alias in ("thinking_token_budget", "thinking_budget", "thinking_budget_tokens"):
            if value is None:
                value = req.get(alias)
        if value is None:
            value = self.reasoning_budget_tokens
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"reasoning_budget_tokens={value!r}: expected a whole number of tokens (0: no budget)")
        return value if value > 0 else None

    def _release_orphan_encoder(self) -> bool:
        vision = self.vision
        if vision is None or not hasattr(vision, "alive") or not hasattr(vision, "unload") or self.loaded():
            return False
        try:
            if not vision.alive():
                return False
            print("[litor] the engine is not running but its picture encoder is: stopping the encoder to give its memory back", flush=True)
            vision.unload()
            self.vision_held = False
            return True
        except Exception as e:
            print(f"[litor] the picture encoder could not be stopped: {e}", flush=True)
            return False

    def _vision_down(self) -> bool:
        return (self.vision is not None and hasattr(self.vision, "alive") and not self.vision.alive()
                and not getattr(self.vision, "elastic", False))

    def _engine_reserve(self) -> int | None:
        return self.vram_reserve if self.vram_reserve_asked else 0

    def _engine_has_vram_command(self) -> bool:
        return "vram_elastic" in (getattr(self.engine, "info", None) or {})

    def _vision_up(self):
        v = self.vision
        if not getattr(v, "elastic", False) or v.alive():
            return
        if self.loaded() and not self._engine_has_vram_command():
            self.vision_no_shrink = self.vision_no_shrink_said = True
        if hasattr(self.engine, "vram") and self.loaded() and not self.vision_no_shrink:
            try:
                out = self.engine.vram((self._engine_reserve() or 0) + v.elastic_mib)
                self.vision_held = True
                print(f"[litor] images: the expert cache keeps {v.elastic_mib} MiB free for the image encoder "
                      f"({out.get('expert_cache_mib')} of {out.get('expert_cache_full_mib')} MiB left)", flush=True)
            except ValueError as e:
                self.vision_no_shrink = "--vram-elastic" in str(e)
                note = "" if self.vision_no_shrink and self.vision_no_shrink_said else f" ({e})"
                self.vision_no_shrink_said = True
                self._vision_room_check(v, note)
        elif self.vision_no_shrink:
            self._vision_room_check(v, "")
        if self.vision_held:
            time.sleep(0.2)
        free0, t0 = self.free_vram_mib(), time.time()
        try:
            v.restart()
        except Exception as e:
            raise EngineDied(f"the image encoder failed to start: {e}") from e
        free1 = self.free_vram_mib()
        took = f", {free0 - free1} MiB of VRAM" if free0 is not None and free1 is not None else ""
        on_cpu = getattr(v, "on_cpu", False)
        print(f"[litor] images: the image encoder started in {time.time() - t0:.1f} s{', on the CPU' if on_cpu else took}", flush=True)
        if on_cpu and self.vision_held and hasattr(self.engine, "vram") and self.loaded():

            try:
                self.engine.vram(self._engine_reserve())
            except ValueError as e:
                print(f"[litor] images: the expert cache did not grow back ({e})", flush=True)
            self.vision_held = False

    def _vision_room_check(self, v, note: str):
        free = self.free_vram_mib()
        need = min(v.elastic_mib, READER_NEEDS_MIB)
        if free is not None and free < need and getattr(v, "use_cpu", lambda: False)():
            print(f"[litor] images: only {free} MiB of VRAM is free and the GPU reader needs about {need}{note}: this picture is "
                  "read on the CPU", flush=True)
        elif note:
            print(f"[litor] images: the expert cache did not make room for the image encoder{note}; starting it anyway", flush=True)

    def _vision_idle_down(self, force: bool = False) -> str:
        v = self.vision
        if not getattr(v, "elastic", False) or not (self.vision_held or v.alive()):
            return "nothing"
        if not force and time.time() - self.last_image_at < v.elastic_idle_s:
            return "busy"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            v.unload()
            back = ""
            if self.vision_held and hasattr(self.engine, "vram") and self.loaded():
                out = self.engine.vram(self._engine_reserve())
                back = (f"; the expert cache took its VRAM back ({out.get('expert_cache_mib')} of "
                        f"{out.get('expert_cache_full_mib')} MiB)")

            print(f"[litor] images: the image encoder stopped after {v.elastic_idle_s:g} s without a picture{back}",
                  flush=True)
            self.vision_held = False
            return "down"
        finally:
            self.fifo.release()

    def start_vision_idle(self):
        v = self.vision
        if not getattr(v, "elastic", False):
            return
        print(f"[litor] images: the image encoder starts with the first picture and stops after {v.elastic_idle_s:g} s "
              f"without one", flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, v.elastic_idle_s / 4)))
                try:
                    self._vision_idle_down()
                except Exception as e:
                    print(f"[litor] images: stopping the idle image encoder: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def free_vram_mib(self) -> int | None:
        try:
            from server.telemetry import gpu_reader
            g = gpu_reader(int(getattr(self, "gpu_index", 0) or 0), amd=getattr(self, "backend", None) == "hip")
            if not g.ok():
                return None
            r = g.read()
            if r.get("mem_total") is None or r.get("mem_used") is None:
                return None
            return int((r["mem_total"] - r["mem_used"]) >> 20)
        except Exception:
            return None

    FATAL_GPU_MAX = 3
    FATAL_GPU_WINDOW_S = 600.0

    def _note_fatal_gpu_exit(self, code) -> None:
        why = getattr(self.engine, "last_err", None) or ""
        if "fatal GPU error" not in why:
            return
        pid = getattr(getattr(self.engine, "proc", None), "pid", None)
        seen = self.__dict__.setdefault("_fatal_gpu_pids", set())
        times = self.__dict__.setdefault("_fatal_gpu_times", [])
        now = time.time()
        if pid not in seen:
            seen.add(pid)
            times.append(now)
        times[:] = [t for t in times if now - t < self.FATAL_GPU_WINDOW_S]
        print(f"[litor] the GPU reported a fatal error ({why[len('fatal GPU error:'):].strip()[:160]}); the engine ended "
              f"(exit code {code}) and is started again; the request that was running failed and can be sent again "
              f"({len(times)} of {self.FATAL_GPU_MAX} allowed in {self.FATAL_GPU_WINDOW_S / 60:g} minutes)", flush=True)
        if len(times) >= self.FATAL_GPU_MAX:
            raise EngineDied(f"the GPU reported a fatal error {len(times)} times in {self.FATAL_GPU_WINDOW_S / 60:g} minutes, so "
                             "the engine is not started again (the last: " + why[:160] + "). Check the graphics driver, the "
                             "card's temperature and power, and the log; a request after "
                             f"{self.FATAL_GPU_WINDOW_S / 60:g} minutes tries again")

    def ensure_loaded(self):
        if self.loaded() and not self._vision_down():
            return
        hook_failed = None
        if self.before_load:
            cmd = self.before_load
            print(f"[litor] before loading: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}", flush=True)
            why, reason = None, ""
            try:

                r = subprocess.run(cmd, shell=isinstance(cmd, str), timeout=self.before_load_timeout_s,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                hook_echo(r.stdout)
                hook_echo(r.stderr, sys.stderr)
                if r.returncode != 0:
                    why = f"it exited with code {r.returncode}"
                    reason = hook_reason(r.stdout, stderr=r.stderr)
            except subprocess.TimeoutExpired as e:
                hook_echo(e.output)
                hook_echo(e.stderr, sys.stderr)
                why = f"it did not finish in {self.before_load_timeout_s:g} s (before_load_timeout_s)"
            except (OSError, subprocess.SubprocessError) as e:
                why = f"it could not run ({e})"
            if why is not None:

                if self.before_load_strict and not self.before_load_ignore_failure:
                    print(f"[litor] the before_load command failed ({why}); the model stays unloaded and this "
                          "request is answered 503 - try again (before_load_strict)", flush=True)

                    raise GpuBusy(reason or f"the before_load command failed ({why}): the GPU was not given back, so the "
                                            "model was not loaded; try again in a moment", retry_after=15)
                hook_failed = why
                if self.before_load_ignore_failure or not self.min_free_vram_mib:
                    print(f"[litor] the before_load command failed ({why}); loading anyway"
                          + ("" if self.before_load_ignore_failure else
                             " (set min_free_vram_mib to have the free VRAM checked, or before_load_strict to refuse)"),
                          flush=True)
                else:
                    print(f"[litor] the before_load command failed ({why}); checking the free VRAM", flush=True)
        if self.min_free_vram_mib and not (hook_failed and self.before_load_ignore_failure):
            free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib and self._release_orphan_encoder():
                free = self.free_vram_mib()
            deadline = time.time() + self.vram_free_wait_s
            while free is not None and free < self.min_free_vram_mib and time.time() < deadline:
                time.sleep(0.5)
                free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib:
                if hook_failed and not self.before_load_ignore_failure:
                    print(f"[litor] the before_load command failed ({hook_failed}) and only {free} MiB of VRAM is "
                          f"free (the model needs {self.min_free_vram_mib}): not loading; 503", flush=True)
                raise GpuBusy(f"the GPU is in use by another program: {free} MiB of VRAM free, the model needs "
                              f"{self.min_free_vram_mib} (min_free_vram_mib) - it stays unloaded until that is free"
                              + (f"; the before_load command failed ({hook_failed})" if hook_failed else ""),
                              retry_after=15)
            if hook_failed and not self.before_load_ignore_failure:
                print(f"[litor] the before_load command failed ({hook_failed}), but {free} MiB of VRAM is free: "
                      "loading", flush=True)
        vision_started = False
        if self._vision_down():
            print("[litor] starting the vision encoder ...", flush=True)
            try:
                self.vision.restart()
            except Exception as e:
                raise EngineDied(f"the vision encoder failed to start: {e}") from e
            vision_started = True
        if self.loaded():
            return
        if getattr(self.engine, "unloaded", False):
            print("[litor] loading the model again (it was unloaded) ...", flush=True)
        else:
            code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
            self._note_fatal_gpu_exit(code)
            print(f"[litor] the engine had stopped (exit code {code}); starting it again "
                  "(a minute or two) ...", flush=True)
        try:
            self.engine.restart()
        except Exception as e:
            if vision_started:
                self.vision.unload()

            if isinstance(e, OSError):
                raise EngineDied(f"the engine could not be started: {e}") from e
            raise
        print("[litor] the engine is running again", flush=True)
        if self.restore_after_load:
            images_api.restore_session(self)
        if self.vram_reserve is not None and hasattr(self.engine, "vram"):
            try:
                self.engine.vram(self.vram_reserve)
            except (ValueError, EngineDied) as e:
                print(f"[litor] the VRAM reserve ({self.vram_reserve} MiB) was not applied: {e}", flush=True)

    vram_wait_s = 300.0

    def vram(self, reserve_mib: int | None) -> dict:
        if not hasattr(self.engine, "vram") or (self.loaded() and not self._engine_has_vram_command()):
            raise ValueError("this engine cannot resize its VRAM use")
        if not self.fifo.acquire(timeout=self.vram_wait_s):
            raise ModelBusy("a request is still running; try again when it has finished")

        ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
        if ctl is not None and not ctl.acquire(timeout=self.vram_wait_s):
            self.fifo.release()
            raise ModelBusy("a request is still running; try again when it has finished")
        if ctl is not None:
            self.engine._ctl_held = True
        try:
            if not self.loaded():
                self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
                return {"status": "not loaded", "reserve_mib": reserve_mib,
                        "note": "applied when the model loads"}

            out = self.engine.vram((reserve_mib or 0) + self.vision.elastic_mib if self.vision_held else reserve_mib)
            self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
            print(f"[litor] VRAM: {out.get('vram_free_mib')} MiB free, expert cache {out.get('expert_cache_mib')} of "
                  f"{out.get('expert_cache_full_mib')} MiB ({out.get('expert_slots')} experts)", flush=True)
            return {"status": "ok", **out}
        finally:
            if ctl is not None:
                self.engine._ctl_held = False
                ctl.release()
            self.fifo.release()

    def swaps(self, pairs: list[dict] | None = None) -> dict:
        from server import litor_swaps
        path = litor_swaps.swap_file(self.engine)
        if path is None:
            raise ValueError("this model was started without --embed-swap")
        if pairs is None:
            return {**litor_swaps.load(path), "vocab": len(getattr(self.tok, "tokens", []) or [])}
        rows, report = litor_swaps.token_pairs(self.tok, pairs)
        if not self.fifo.acquire(timeout=self.vram_wait_s):
            raise ModelBusy("a request is still running; try again when it has finished")
        try:
            litor_swaps.save(path, pairs, rows, report)
            applied = self.engine.swap(str(path)) if self.loaded() else None
        finally:
            self.fifo.release()
        print(f"[litor] word swaps: {len(pairs)} words, {len(rows)} token rows", flush=True)
        return {"pairs": pairs, "report": report, "rows": len(rows), "applied": applied,
                "vocab": len(getattr(self.tok, "tokens", []) or [])}

    def _say_died(self, e: Exception) -> None:
        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
        log = getattr(self.engine, "log_path", None)
        print(f"[litor] {e}. {note} The next request starts the engine again."
              f"{' Its log: ' + log if log else ''}", flush=True)

    def other_model(self, name) -> bool:
        return (self.catalog is not None and isinstance(name, str) and name not in self.model_names() and
                self.catalog.get(name) is not None)

    def switch_model(self, name) -> bool:
        if not self.other_model(name):
            return False
        m = self.catalog.get(name)
        if m.why:
            raise ValueError(f"{name}: {m.why}")
        if getattr(m, "kind", "chat") == "embed" or m.arch == "mistral_contrastive":
            raise ValueError(f"{name} es un modelo de embeddings; cargalo desde la pestaña Embeddings o POST /v1/embeddings")
        tdir = self.catalog.tokenizer_dir(m)
        tok, template = pack_tokenizer(tdir), template_of(tdir, m.arch)
        before = self.engine.spawn
        print(f"[litor] switching to {name} ({m.path}) ...", flush=True)
        self.engine.spawn = (before[0], self.catalog.engine_args(m), *before[2:])
        self.engine.info = {}
        try:
            self.engine.restart()
        except Exception as e:
            print(f"[litor] {name} did not start ({e}); starting {self.model} again ...", flush=True)
            self.engine.spawn = before
            self.engine.info = {}
            try:
                self.engine.restart()
            except Exception:
                pass
            raise ValueError(f"{name} did not start: {e}") from e
        self.tok, self.template, self.model, self.stop_ids = tok, template, name, end_token_ids(tok)
        self.literals = literal_tags(getattr(tok, "control_tokens", ()))
        self.parser_cls = parser_for_template(getattr(template, "source", None))
        if m.arch:
            self.model_arch = m.arch
            self.set_family("inkling2" if m.arch in ("inkling2", "inkling2_loop") else None)
        elif self.family:
            self.set_family(self.family)
        self.prompts = self.prompt_encoder(tok)
        self.inkling_replay.clear()
        self.aliases = list(self.config_aliases) if m.path == self.catalog.default_path else []
        print(f"[litor] {name} is loaded (context {self.engine.max_context} tokens)", flush=True)
        if self.remember_model_in:
            p = Path(self.remember_model_in)
            try:
                saved = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
                p.write_text(json.dumps({**saved, "model": str(m.path)}, indent=2), encoding="utf-8")
            except (OSError, ValueError) as e:
                print(f"[litor] could not keep {name} in {p}: {e}", flush=True)
        return True

    def get_embedder(self):
        with self.embedder_lock:
            if self.embedder is not None:
                return self.embedder
            from server.clipstral import ClipstralService
            spawn = getattr(self.engine, "spawn", None)
            exe = spawn[0] if isinstance(spawn, tuple) and spawn else str(ROOT / "engine" / "sm86" / "litor-engine.exe")
            env = spawn[4] if isinstance(spawn, tuple) and len(spawn) > 4 else None
            data_dir = Path(self.config_path).parent if self.config_path else (ROOT / "data")
            models_dir = ROOT / "models"

            def before_load(need_mib: int) -> int:
                if not self.loaded() or not self._engine_has_vram_command():
                    return 0
                if not self.fifo.acquire(blocking=False):
                    return 0
                try:
                    base = (self.vram_reserve or 0) + (self.vision.elastic_mib if self.vision_held and self.vision else 0)
                    self.engine.vram(base + need_mib)
                    return need_mib
                except Exception:
                    return 0
                finally:
                    self.fifo.release()

            def after_unload() -> None:
                if not self.loaded() or not self._engine_has_vram_command():
                    return
                if not self.fifo.acquire(blocking=False):
                    return
                try:
                    base = (self.vram_reserve or 0) + (self.vision.elastic_mib if self.vision_held and self.vision else 0)
                    self.engine.vram(base if base else None)
                except Exception:
                    pass
                finally:
                    self.fifo.release()

            self.embedder = ClipstralService(
                engine_exe=exe,
                models_dir=models_dir,
                data_dir=data_dir,
                catalog=self.catalog,
                env=env,
                on_before_load=before_load,
                on_after_unload=after_unload,
            )
            return self.embedder

    def get_hub_downloader(self):
        with self.embedder_lock:
            if self.hub_dl is not None:
                return self.hub_dl
            from server.hf_hub import HubDownloader
            data_dir = Path(self.config_path).parent if self.config_path else (ROOT / "data")
            self.hub_dl = HubDownloader(ROOT / "models", data_dir)
            return self.hub_dl

    def installed_gguf_map(self) -> dict[str, str]:
        from server.models import split_info
        out: dict[str, str] = {}
        if self.catalog is not None:
            for m in self.catalog.models():
                if not m.why:
                    out[m.path.name.lower()] = m.id
        models_dir = ROOT / "models"
        if models_dir.is_dir():
            for p in models_dir.glob("*.gguf"):
                sno, stot, _, sibs = split_info(p)
                if stot > 1 and (sno != 1 or not all(s.is_file() and s.stat().st_size > 0 for s in sibs)):
                    continue
                out.setdefault(p.name.lower(), p.stem)
        return out

    def delete_model(self, model_id: str) -> dict:
        from server.models import split_info
        mid = str(model_id or "").strip()
        if not mid:
            raise ValueError("missing model id")
        if self.catalog is None:
            raise FileNotFoundError("model catalog unavailable")
        m = self.catalog.get(mid)
        if m is None:
            raise FileNotFoundError(f"model not found: {mid}")
        with self.status_lock:
            busy_same = bool(self.status.get("busy")) and m.id == self.model
        if m.id == self.model and (self.loaded() or busy_same):
            raise GpuBusy("Cannot delete the currently loaded model. Unload or switch models first.")
        if self.embedder is not None and self.embedder.loaded() and getattr(self.embedder, "_model_id", None) == m.id:
            raise GpuBusy("Cannot delete the currently loaded embedding model. Unload it first.")
        _, _, _, sibs = split_info(m.path)
        sib_names = {s.name.lower() for s in sibs}
        if self.hub_dl is not None:
            jobs = self.hub_dl.status().get("jobs") or []
            for j in jobs:
                if j.get("status") == "downloading" and str(j.get("filename") or "").lower() in sib_names:
                    raise GpuBusy("Cannot delete a model while it is downloading. Cancel the download first.")
        roots: list[Path] = []
        with self.catalog._lock:
            cand_dirs = list(self.catalog.dirs) + [ROOT / "models"]
        for d in cand_dirs:
            try:
                if d and d.exists():
                    roots.append(d.resolve())
            except OSError:
                continue

        def in_roots(p: Path) -> bool:
            try:
                par = p.parent.resolve()
                res = p.resolve()
            except OSError:
                return False
            return any(par.is_relative_to(r) and res.is_relative_to(r) for r in roots)

        targets: list[Path] = []
        seen_t: set[str] = set()
        for s in sibs:
            for cand in (s, Path(str(s) + ".part")):
                key = os.path.normcase(os.path.abspath(str(cand)))
                if key in seen_t:
                    continue
                seen_t.add(key)
                if cand.exists() or cand.is_symlink():
                    if cand.is_dir() or cand.suffix.lower() not in (".gguf", ".part") or not in_roots(cand):
                        raise ValueError("model path is outside allowed model folders")
                    targets.append(cand)
        if not targets:
            raise FileNotFoundError(f"model file not found on disk: {mid}")
        freed = 0
        removed: list[str] = []
        for tpath in targets:
            try:
                if not tpath.is_symlink():
                    freed += tpath.stat().st_size
            except OSError:
                pass
            tpath.unlink()
            removed.append(tpath.name)
        with self.catalog._lock:
            self.catalog._seen.pop(m.path, None)
        return {
            "ok": True,
            "deleted": mid,
            "files": removed,
            "freed_bytes": freed,
            "runtime": self.runtime_state(),
        }

    def search_config_path(self) -> Path:
        if self.remember_model_in:
            return Path(self.remember_model_in).parent / "search.json"
        if self.config_path:
            return Path(self.config_path).parent / "search.json"
        return ROOT / "data" / "search.json"

    def count_chat_context(self, body: dict) -> dict:
        raw_msgs = body.get("messages") if isinstance(body.get("messages"), list) else []
        draft_txt = str(body.get("draft") or "")
        draft_imgs = max(0, int(body.get("draft_images") or 0))
        eff = body.get("effort")
        chat_id = str(body.get("chat_id") or "").strip()[:80]
        max_ctx = int(self.reported_ctx() or getattr(self.engine, "max_context", 0) or 65536)

        def tok_len(s: str) -> int:
            if not s:
                return 0
            try:
                return len(self.tok.encode(s, parse_special=False))
            except Exception:
                return max(1, len(s) // 4)

        def msg_text_and_imgs(content) -> tuple[str, int]:
            if isinstance(content, str):
                return content, 0
            if isinstance(content, list):
                parts = []
                imgs = 0
                for p in content:
                    if isinstance(p, dict):
                        if p.get("type") == "text":
                            parts.append(str(p.get("text") or ""))
                        elif p.get("type") in ("image_url", "image"):
                            imgs += 1
                return "\n".join(parts), imgs
            return "", 0

        user_tok = 0
        asst_tok = 0
        sys_txt_tok = 0
        img_est = 0
        clean_msgs = []
        for m in raw_msgs:
            if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
                continue
            role = m["role"]
            txt, n_img = msg_text_and_imgs(m.get("content"))
            rc = str(m.get("reasoning_content") or "")
            img_tok = n_img * 256
            img_est += img_tok
            if role == "system":
                sys_txt_tok += tok_len(txt)
                clean_msgs.append({"role": "system", "content": txt})
            elif role == "user":
                user_tok += tok_len(txt) + img_tok
                clean_msgs.append({"role": "user", "content": txt})
            else:
                asst_tok += tok_len(txt) + (tok_len(rc) if not txt and rc else 0)
                o = {"role": "assistant", "content": txt}
                if not txt and rc:
                    o["reasoning_content"] = rc
                clean_msgs.append(o)

        kw = {}
        if eff == "none":
            kw["enable_thinking"] = False
        elif isinstance(eff, str) and eff in ("low", "medium", "high", "xhigh"):
            kw["reasoning_effort"] = eff

        has_turn = any(m["role"] != "system" for m in clean_msgs)
        if has_turn:
            try:
                history_tok = len(self.encode_prompt(clean_msgs, None, kw, store=False, replay=False)) + img_est
            except Exception:
                history_tok = sys_txt_tok + user_tok + asst_tok
        else:
            history_tok = sys_txt_tok

        draft_tok = 0
        if draft_txt.strip() or draft_imgs > 0:
            draft_msgs = list(clean_msgs) + [{"role": "user", "content": draft_txt}]
            try:
                with_draft = len(self.encode_prompt(draft_msgs, None, kw, store=False, replay=False)) + img_est + draft_imgs * 256
                draft_tok = max(0, with_draft - history_tok)
                total_tok = with_draft
            except Exception:
                draft_tok = tok_len(draft_txt) + draft_imgs * 256
                total_tok = history_tok + draft_tok
        else:
            total_tok = history_tok

        system_tok = max(sys_txt_tok, history_tok - user_tok - asst_tok) if has_turn else sys_txt_tok
        if system_tok + user_tok + asst_tok > history_tok:
            system_tok = max(0, history_tok - user_tok - asst_tok)

        cached_tok = 0
        last_prompt = 0
        last_out = 0
        if chat_id:
            with self.status_lock:
                for row in reversed(self.history):
                    if row.get("session_id") == chat_id:
                        cached_tok = int(row.get("reused") or 0)
                        last_prompt = int(row.get("prompt_tokens") or 0)
                        last_out = int(row.get("output_tokens") or 0)
                        break

        free_tok = max(0, max_ctx - total_tok)
        pct = round((total_tok / max_ctx) * 100.0, 1) if max_ctx > 0 else 0.0
        return {
            "max_context": max_ctx,
            "total_tokens": total_tok,
            "history_tokens": history_tok,
            "system_tokens": system_tok,
            "user_tokens": user_tok,
            "assistant_tokens": asst_tok,
            "draft_tokens": draft_tok,
            "free_tokens": free_tok,
            "cached_tokens": min(cached_tok, history_tok),
            "last_prompt_tokens": last_prompt,
            "last_output_tokens": last_out,
            "pct": pct,
            "exact": True,
        }

    def runtime_state(self) -> dict:
        from server import runtime_profiles as rp
        cur_args = list(self.engine.spawn[1]) if getattr(self.engine, "spawn", None) else []
        cur_env = dict(self.engine.spawn[4]) if (getattr(self.engine, "spawn", None) and len(self.engine.spawn) > 4 and isinstance(self.engine.spawn[4], dict)) else {}
        profile, ctx_arg = rp.detect_profile_from_args(cur_args)
        parallel_arg = rp.detect_parallel_from_args(cur_args)
        is_q4_cur = self.model_arch == "qwen4exp"
        turbo = rp.detect_turbo_from_args(cur_args, cur_env, is_qwen35=(self.model_arch == "qwen35"), is_qwen4=is_q4_cur)
        kv_mode = rp.detect_kv_mode_from_env(cur_env, is_lfm2=(self.model_arch in ("lfm2moe", "lfm2")), is_qwen35=(self.model_arch == "qwen35"), is_qwen4=is_q4_cur, args=cur_args)
        ctx = self.reported_ctx() or ctx_arg
        parallel = int(self.engine.info.get("batch_slots") or parallel_arg or 1)
        found = self.catalog.models() if self.catalog is not None else []
        emb_loaded_id = self.embedder._model_id if (self.embedder is not None and self.embedder.loaded()) else None
        models = [
            {
                "id": m.id,
                "file": m.path.name,
                "folder": str(m.path.parent),
                "size": m.size,
                "arch": m.arch,
                "kind": getattr(m, "kind", "chat"),
                "embed_loaded": bool(emb_loaded_id and emb_loaded_id == m.id),
                "why": m.why,
            }
            for m in found
            if m.size >= (100 << 20) or m.id == self.model
        ]
        return {
            "model": self.model,
            "arch": self.model_arch or "",
            "loaded": self.loaded(),
            "images": self.vision is not None,
            "profile": profile,
            "ctx": ctx,
            "parallel": parallel,
            "turbo": turbo,
            "kv_mode": kv_mode,
            "kv_modes": list(rp.KV_MODES),
            "sampling_defaults": model_card_sampling(
                self.model_arch,
                True,
                greedy=asks_greedy(self.shared, self.sampling_defaults),
            ),
            "profiles": [rp.PROFILES[k] for k in rp.PROFILE_ORDER],
            "contexts": list(rp.CONTEXT_OPTIONS),
            "qwen4_contexts": list(rp.QWEN4_CONTEXT_OPTIONS),
            "parallels": list(rp.PARALLEL_OPTIONS),
            "models": models,
            "model_dirs": self.model_dirs_state(),
        }

    def model_dirs_data_dir(self) -> Path:
        if getattr(self, "remember_model_in", None):
            return Path(self.remember_model_in).resolve().parent
        return ROOT / "data"

    def updater_manager(self):
        if self.updater is None:
            from server.updater import UpdateManager
            self.updater = UpdateManager(ROOT, self.model_dirs_data_dir())
        return self.updater

    def update_state(self, force: bool = False) -> dict:
        return self.updater_manager().status(force=force)

    def handle_update_action(self, body: dict) -> dict:
        mgr = self.updater_manager()
        act = str(body.get("action") or "check").strip().lower()
        if act == "check":
            return mgr.check(force=True)
        if act == "prefs":
            return mgr.set_prefs(
                auto_check=body.get("auto_check") if isinstance(body.get("auto_check"), bool) else None,
                skip_version=body.get("skip_version") if isinstance(body.get("skip_version"), str) else None,
                clear_skip=bool(body.get("clear_skip")),
            )
        if act == "download":
            return mgr.start_download()
        if act == "cancel":
            return mgr.cancel_download()
        if act == "apply":
            if any(getattr(self.engine, "slot_busy", ())) or self.jobs.any_running():
                raise GpuBusy("a request is still running; try again when it has finished", retry_after=2)
            res = self.unload()
            if res == "busy":
                raise GpuBusy("a request is still running; try again when it has finished", retry_after=2)
            out = mgr.apply_staged(os.getpid(), self.relaunch_args)
            def _delayed_exit():
                time.sleep(0.8)
                os._exit(0)
            threading.Thread(target=_delayed_exit, daemon=True, name="litor-update-exit").start()
            return out
        raise ValueError(f"unknown update action: {act}")

    def model_dirs_state(self) -> dict:
        if self.catalog is not None:
            return self.catalog.dir_entries()
        from server.models import auto_model_dirs, load_custom_model_dirs
        data_dir = self.model_dirs_data_dir()
        return {
            "custom": [{"path": p, "exists": Path(p).is_dir()} for p in load_custom_model_dirs(data_dir)],
            "auto": [{"source": src, "path": str(p), "exists": p.is_dir()} for src, p in auto_model_dirs()],
        }

    def update_model_dirs(self, action: str | None = None, path: str | None = None, dirs: list | None = None) -> dict:
        from server.models import load_custom_model_dirs, save_custom_model_dirs
        data_dir = self.model_dirs_data_dir()
        cur = load_custom_model_dirs(data_dir)
        act = (action or "").strip().lower()
        if act == "add":
            raw = (path or "").strip().strip('"').strip("'")
            if not raw:
                raise ValueError("path is required")
            norm = os.path.abspath(os.path.expanduser(os.path.expandvars(raw)))
            if not Path(norm).is_dir():
                raise ValueError(f"directory not found: {norm}")
            cur = save_custom_model_dirs(data_dir, cur + [norm])
        elif act == "remove":
            raw = (path or "").strip()
            if not raw:
                raise ValueError("path is required")
            target = os.path.normcase(os.path.abspath(os.path.expanduser(os.path.expandvars(raw))))
            cur = save_custom_model_dirs(data_dir, [p for p in cur if os.path.normcase(p) != target])
        elif dirs is not None:
            if not isinstance(dirs, list):
                raise ValueError("dirs must be a list")
            cleaned = []
            for item in dirs:
                if not isinstance(item, str) or not item.strip():
                    continue
                norm = os.path.abspath(os.path.expanduser(os.path.expandvars(item.strip().strip('"').strip("'"))))
                if not Path(norm).is_dir():
                    raise ValueError(f"directory not found: {norm}")
                cleaned.append(norm)
            cur = save_custom_model_dirs(data_dir, cleaned)
        if self.catalog is not None:
            self.catalog.set_custom_dirs(cur)
        st = self.runtime_state()
        return {**st["model_dirs"], "models": st["models"]}

    def apply_runtime(self, model=None, profile=None, ctx=None, parallel=None, turbo=None, kv_mode=None) -> dict:
        from server import runtime_profiles as rp
        self.last_request_at = time.time()
        with self.fifo:
            if any(getattr(self.engine, "slot_busy", ())) or self.jobs.any_running():
                raise GpuBusy("a request is still running; try again when it has finished", retry_after=2)
            cur_args = list(self.engine.spawn[1]) if getattr(self.engine, "spawn", None) else []
            cur_env = dict(self.engine.spawn[4]) if (getattr(self.engine, "spawn", None) and len(self.engine.spawn) > 4 and isinstance(self.engine.spawn[4], dict)) else {}
            cur_profile, cur_ctx = rp.detect_profile_from_args(cur_args)
            cur_parallel = rp.detect_parallel_from_args(cur_args)
            cur_turbo = rp.detect_turbo_from_args(cur_args, cur_env, is_qwen35=(self.model_arch == "qwen35"), is_qwen4=(self.model_arch == "qwen4exp"))
            cur_kv = rp.detect_kv_mode_from_env(cur_env, is_lfm2=(self.model_arch in ("lfm2moe", "lfm2")), is_qwen35=(self.model_arch == "qwen35"), is_qwen4=(self.model_arch == "qwen4exp"), args=cur_args)
            want_profile = rp.normalize_profile(profile) if profile is not None else cur_profile
            want_turbo = bool(turbo) if isinstance(turbo, bool) else cur_turbo
            want_kv = rp.normalize_kv_mode(kv_mode) if kv_mode is not None else cur_kv
            target_name = model if isinstance(model, str) and model.strip() else self.model
            m = self.catalog.get(target_name) if self.catalog is not None else None
            if model is not None and m is None and target_name not in self.model_names():
                raise ValueError(f"model not found: {target_name}")
            if m is not None and m.why:
                raise ValueError(f"{m.id}: {m.why}")
            if m is not None and (getattr(m, "kind", "chat") == "embed" or m.arch == "mistral_contrastive"):
                raise ValueError(f"{m.id} es un modelo de embeddings; usá la pestaña Embeddings o POST /v1/embeddings")
            if m is not None:
                model_path = m.path
                model_size = m.size
                arch = m.arch or self.model_arch or "inkling2"
            else:
                model_path = Path(cur_args[cur_args.index("-m") + 1]) if "-m" in cur_args else Path()
                model_size = model_path.stat().st_size if model_path.is_file() else 0
                arch = self.model_arch or "inkling2"
            is_lfm2 = arch in ("lfm2moe", "lfm2")
            is_qwen35 = arch == "qwen35"
            is_qwen4 = arch == "qwen4exp"
            switching_model = m is not None and m.id not in self.model_names()
            want_parallel = rp.normalize_parallel(parallel if parallel is not None else cur_parallel, is_lfm2=is_lfm2, is_qwen35=is_qwen35, is_qwen4=is_qwen4)
            raw_ctx = ctx
            if switching_model and (raw_ctx is None or ((is_qwen35 or is_qwen4) and int(raw_ctx) == cur_ctx and self.model_arch != arch)):
                raw_ctx = None
            elif raw_ctx is None:
                raw_ctx = rp.PROFILES[want_profile]["default_ctx"] if profile is not None else cur_ctx
            if is_lfm2:
                want_kv = "q8"
            want_ctx = rp.normalize_ctx(
                raw_ctx,
                want_profile, is_lfm2=is_lfm2, is_qwen35=is_qwen35, model_bytes=model_size,
                parallel=want_parallel, is_qwen4=is_qwen4, kv_mode=want_kv,
            )
            if is_qwen4 and int(want_ctx) > 524288 and rp.gpu_total_mib() <= 18000:
                want_kv = "q4"
            base_args = self.catalog.base_args if self.catalog is not None else cur_args
            new_args = rp.apply_runtime_args(
                base_args, str(model_path), want_profile, want_ctx, model_size,
                is_lfm2=is_lfm2, parallel=want_parallel, is_qwen35=is_qwen35, turbo=want_turbo,
                is_qwen4=is_qwen4, kv_mode=want_kv,
            )
            new_env = rp.apply_runtime_env(cur_env, is_lfm2=is_lfm2, is_qwen35=is_qwen35, turbo=want_turbo, kv_mode=want_kv, is_qwen4=is_qwen4)
            if switching_model:
                tdir = self.catalog.tokenizer_dir(m)
                tok, template = pack_tokenizer(tdir), template_of(tdir, arch)
            before = self.engine.spawn
            self.engine.spawn = (before[0], new_args, before[2], before[3], new_env, *before[5:])
            self.engine.info = {}
            try:
                self.engine.restart()
            except Exception as e:
                self.engine.spawn = before
                self.engine.info = {}
                try:
                    self.engine.restart()
                except Exception:
                    pass
                raise ValueError(f"engine restart failed: {e}") from e
            if self.catalog is not None:
                self.catalog.base_args = list(new_args)
            if switching_model:
                self.tok, self.template, self.model, self.stop_ids = tok, template, m.id, end_token_ids(tok)
                self.literals = literal_tags(getattr(tok, "control_tokens", ()))
                self.parser_cls = parser_for_template(getattr(template, "source", None))
                self.model_arch = arch
                self.set_family("inkling2" if arch in ("inkling2", "inkling2_loop") else None)
                self.prompts = self.prompt_encoder(tok)
                self.aliases = list(self.config_aliases) if self.catalog._is_default(m.path) else []
            self.inkling_replay.clear()
            if self.remember_model_in:
                p = Path(self.remember_model_in)
                try:
                    saved = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
                    info_d = saved.get("info") if isinstance(saved.get("info"), dict) else {}
                    info_d["arch"] = arch
                    saved.update(model=str(model_path), info=info_d, profile=want_profile, ctx=want_ctx, parallel=want_parallel, turbo=want_turbo, kv_mode=want_kv)
                    p.write_text(json.dumps(saved, indent=2), encoding="utf-8")
                except (OSError, ValueError):
                    pass
            if self.config_path:
                try:
                    cp = Path(self.config_path)
                    if cp.is_file():
                        cfg = json.loads(cp.read_text(encoding="utf-8"))
                        cfg["args"] = rp.strip_parallel_args(new_args)
                        cfg["env"] = rp.apply_runtime_env(cfg.get("env") if isinstance(cfg.get("env"), dict) else {}, is_lfm2=is_lfm2, is_qwen35=is_qwen35, turbo=want_turbo, kv_mode=want_kv, is_qwen4=is_qwen4)
                        if want_parallel > 1:
                            cfg["parallel"] = want_parallel
                        else:
                            cfg.pop("parallel", None)
                        cp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
                except (OSError, ValueError):
                    pass
            return self.runtime_state()

    def stats_state(self) -> dict:
        with self.status_lock:
            st = dict(self.status)
        now = time.time()
        tok_s = 0.0
        if st.get("busy") and st.get("first_token"):
            tok_s = round(self._tok_s(), 1)
        elif st.get("last_tok_s"):
            tok_s = round(float(st.get("last_tok_s") or 0.0), 1)
        gpu = {}
        try:
            snap = self.telemetry.snapshot() if getattr(self, "telemetry", None) else None
            if isinstance(snap, dict):
                cards = snap.get("gpus") or snap.get("cards") or []
                if cards and isinstance(cards[0], dict):
                    c = cards[0]
                    gpu = {
                        "name": c.get("name", ""),
                        "vram_used_mib": c.get("vram_used_mib") or c.get("mem_used_mib") or 0,
                        "vram_total_mib": c.get("vram_total_mib") or c.get("mem_total_mib") or 0,
                        "temp_c": c.get("temp_c") or c.get("temperature_c") or 0,
                        "util_pct": c.get("util_pct") or c.get("gpu_util") or 0,
                    }
        except Exception:
            pass
        if not gpu:
            try:
                import subprocess as _sp
                r = _sp.run(
                    ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2
                )
                if r.returncode == 0 and r.stdout.strip():
                    f = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
                    gpu = {
                        "name": f[0],
                        "vram_used_mib": int(float(f[1])),
                        "vram_total_mib": int(float(f[2])),
                        "temp_c": int(float(f[3])),
                        "util_pct": int(float(f[4])),
                    }
            except Exception:
                pass
        ram = {}
        try:
            import psutil
            vm = psutil.virtual_memory()
            ram = {"used_gib": round((vm.total - vm.available) / (1 << 30), 1), "total_gib": round(vm.total / (1 << 30), 1)}
        except Exception:
            pass
        return {
            "loaded": self.loaded(),
            "busy": bool(st.get("busy")),
            "tokens_per_s": tok_s,
            "prompt_tokens": int(st.get("prompt_tokens") or 0),
            "max_context": self.reported_ctx(),
            "model": self.model,
            "gpu": gpu,
            "ram": ram,
        }

    def load(self, model=None, explicit=False):

        self.last_request_at = time.time()
        switch = (explicit or self.switch_on_request) and self.other_model(model)
        if self.loaded() and not self._vision_down() and not switch:
            return
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        with self.status_lock:
            self.status["queued"] += 1
        counted = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                counted = False
                loading = time.perf_counter()
                if trace is not None:
                    with self.status_lock:
                        trace["queue_s"] += round(loading - waiting, 3)
                        trace["state"] = "loading"
                try:
                    if switch:
                        self.switch_model(model)
                    self.ensure_loaded()
                finally:
                    if trace is not None:
                        with self.status_lock:
                            trace["load_s"] += round(time.perf_counter() - loading, 3)
                            trace["state"] = "queued"
        finally:
            if counted:
                with self.status_lock:
                    self.status["queued"] -= 1

    UNLOAD_WAIT_S = 300.0

    def end_engine_if_unchanged(self, born) -> bool:
        end = getattr(self.engine, "end_for_restart", None)
        if end is None or born is None or batch_slots_on(self.engine):
            return False
        if not self.fifo.acquire(blocking=False):
            return False
        try:
            if getattr(self.engine, "gen", None) != born:
                return False
            end()
            return True
        finally:
            self.fifo.release()

    def unload_waiting(self, wait_s: float) -> str:
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            r = self.unload()
            if r != "busy" or time.monotonic() >= deadline:
                return r
            time.sleep(0.25)

    def unload(self, idle_for: float | None = None) -> str:
        if not hasattr(self.engine, "unload"):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            if not self.engine.alive():
                self._release_orphan_encoder()
                return "not loaded"
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            self.engine.unload()
            if self.vision is not None and hasattr(self.vision, "unload"):
                self.vision.unload()
            self.vision_held = False
            print(f"[litor] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''}; "
                  "the next request loads it again", flush=True)
            return "unloaded"
        finally:
            self.fifo.release()

    def start_idle_unload(self):
        if not self.idle_unload_s or not hasattr(self.engine, "unload"):
            return
        print(f"[litor] the model unloads after {self.idle_unload_s} s without requests", flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, self.idle_unload_s / 4)))
                try:
                    self.unload(idle_for=self.idle_unload_s)
                except EngineStuck as e:
                    print(f"[litor] idle unload: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def set_shared(self, defaults) -> dict:
        self.shared = clean_shared_defaults(defaults)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[litor] could not save the shared settings: {e}", flush=True)
        return self.shared

    def effort_default(self) -> str | None:
        return self.shared.get("reasoning_effort") or self.config_effort

    def with_shared(self, req: dict, api: str) -> dict:
        s = self.shared
        effort = self.effort_default()
        if not s and not effort:
            return req
        req = dict(req)
        if "max_tokens" in s and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = s["max_tokens"]
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if req.get("reasoning_effort") in (None, "") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
        return req

    def start_telemetry(self):
        if getattr(self, "telemetry", None) is None:
            from server.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=getattr(self, "backend", None) == "hip")
            if getattr(self, "engine", None) is not None and hasattr(self.engine, "gpu_busy"):

                self.engine.gpu_busy = lambda: (self.telemetry.snapshot()["now"].get("gpu_util") or 0) >= 10

    def _tok_s(self):
        with self.status_lock:
            many = [(dict(st), list(rt)) for st, rt in self.live_reqs.values()]
        if many:
            return sum(self._rate_of(st, rt) for st, rt in many)
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
        return self._rate_of(s, rate)

    @staticmethod
    def _rate_of(s, rate):
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        now = time.time()
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])

    def _tok_s_mean(self):
        with self.status_lock:
            many = [dict(st) for st, _ in self.live_reqs.values()] or [dict(self.status)]
        return sum(s["generated"] / max(1e-6, time.time() - s["first_token"]) for s in many
                   if s.get("busy") and s.get("first_token"))

    def _prefill_tok_s_mean(self):
        with self.status_lock:
            reading = self.status.get("busy") and self.status.get("first_token") is None
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    def begin_request(self, path, req):
        if not self.api_monitor:
            return None
        raw = json.dumps(req, ensure_ascii=False, indent=2)
        record = {"id": uuid.uuid4().hex[:12], "path": path, "model": req.get("model") or self.model,
                  "started_at": time.time(), "state": "queued", "stream": bool(req.get("stream")),
                  "response_format": (req.get("response_format") or {}).get("type")
                  if isinstance(req.get("response_format"), dict) else None,
                  "input": raw[:262144], "input_truncated": len(raw) > 262144,
                  "output": "", "reasoning": "", "output_truncated": False, "reasoning_truncated": False,
                  "queue_s": 0.0, "load_s": 0.0, "first_token_s": None,
                  "_clock": time.perf_counter()}
        with self.status_lock:
            self.api_requests.append(record)
        self.request_trace.record = record
        return record

    def request_records(self, request_id=None):
        with self.status_lock:
            records = list(self.api_requests)
            if request_id:
                record = next((r for r in records if r["id"] == request_id), None)
                if record is None:
                    return None
                return {k: v for k, v in record.items() if not k.startswith("_")}
            return [{k: v for k, v in r.items()
                     if k not in ("input", "output", "reasoning", "response") and not k.startswith("_")}
                    | {"wallclock_s": r.get("wallclock_s", round(time.perf_counter() - r["_clock"], 3))}
                    for r in reversed(records)]

    @staticmethod
    def _speed_stats(samples: list[tuple[float, float, float]], live_cur: float | None = None) -> dict:
        cur = round(float(live_cur), 1) if (live_cur is not None and live_cur > 0) else (
            round(samples[-1][2], 1) if samples else None
        )
        rates = [r for _, _, r in samples]
        if live_cur is not None and live_cur > 0:
            rates.append(float(live_cur))
        tot_tok = sum(t for t, _, _ in samples)
        tot_sec = sum(sec for _, sec, _ in samples)
        avg = round(tot_tok / tot_sec, 1) if tot_sec > 0 else cur
        series = [round(r, 1) for _, _, r in samples[-24:]]
        if live_cur is not None and live_cur > 0:
            series.append(round(float(live_cur), 1))
        return {
            "current": cur,
            "min": round(min(rates), 1) if rates else None,
            "max": round(max(rates), 1) if rates else None,
            "avg": avg,
            "count": len(samples),
            "series": series[-24:],
        }

    def metrics(self, all_requests=False) -> dict:
        with self.status_lock:
            s = dict(self.status)
            if self.live_reqs:
                s = {**s, **dict(list(self.live_reqs.values())[-1][0]), "queued": s.get("queued", 0)}
            hist = list(self.history)
            totals = dict(self.totals)
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        if s.get("busy") and s.get("first_token") is None:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        elif not self.loaded():
            state = "unloaded"
        else:
            state = "idle"
        live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,

                "reused": int(getattr(self.engine, "reused", 0) or 0) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress
        par = int(getattr(self.engine, "batch", 0) or 0)
        if par:
            with self.status_lock:
                running = len(self.live_reqs)
            slots = self.engine.slots_view() if hasattr(self.engine, "slots_view") else []

            in_slots = sum(1 for x in slots if x["state"] != "idle")
            if PAR_COUNTERS:
                live["par_counters"] = dict(self.par_counters)
            live.update(parallel=par, running=running, slots=slots, outside_slots=max(0, running - in_slots),
                        waiting=int(getattr(self.engine, "waiting", 0) or 0),
                        admitting=int(getattr(self.engine, "admitting", 0) or 0))
            if running and state == "idle":
                live["state"] = "generating"
        if hasattr(self.engine, "replica_view"):
            live["replicas"] = self.engine.replica_view()
        if hasattr(self.engine, "split_view"):
            live["split_serve"] = self.engine.split_view()
        engine = {"model": self.model, "max_context": self.reported_ctx(), "images": self.vision is not None,

                  "gen": getattr(self.engine, "gen", None),
                  **dict(getattr(self.engine, "info", {}) or {})}
        if getattr(self.vision, "cpu_note", None):
            engine["vision_note"] = self.vision.cpu_note
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        parked = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
        dec_samples: list[tuple[float, float, float]] = []
        pp_samples: list[tuple[float, float, float]] = []
        for r in hist:
            d_rate = r.get("decode_tok_s")
            d_ms = r.get("decode_ms")
            d_tok = r.get("engine_generated") or r.get("output_tokens") or 0
            if d_rate and d_rate > 0:
                d_sec = (float(d_ms) / 1000.0) if (d_ms and d_ms > 0) else (float(d_tok) / float(d_rate) if d_tok > 0 else 1.0)
                dec_samples.append((float(d_rate) * d_sec, d_sec, float(d_rate)))
            p_ms = r.get("prompt_ms")
            p_read = r.get("prompt_read")
            if p_read is None:
                p_read = max(0, (r.get("prompt_tokens") or 0) - (r.get("reused") or 0))
            p_rate = r.get("prefill_tok_s")
            if (not p_rate or p_rate <= 0) and p_ms and p_ms > 0 and p_read and p_read > 0:
                p_rate = float(p_read) / (float(p_ms) / 1000.0)
            if p_rate and p_rate > 0:
                p_sec = (float(p_ms) / 1000.0) if (p_ms and p_ms > 0) else (float(p_read) / float(p_rate) if p_read > 0 else 1.0)
                pp_samples.append((float(p_rate) * p_sec, p_sec, float(p_rate)))
        live_dec = live.get("tok_s") if state == "generating" else None
        live_pp = live.get("prefill_tok_s_mean")
        if (not live_pp or live_pp <= 0) and state == "reading" and live.get("prompt_read") and live.get("elapsed_s"):
            live_pp = float(live["prompt_read"]) / max(float(live["elapsed_s"]), 0.05)
        decode_stats = self._speed_stats(dec_samples, live_dec)
        prefill_stats = self._speed_stats(pp_samples, live_pp if state == "reading" else None)
        return {"engine": engine, "live": live, "requests": hist[::-1][:None if all_requests else 12],
                "conversation_cache": conversation_cache_view(engine, hist, totals, parked),
                "decode_stats": decode_stats, "prefill_stats": prefill_stats,
                "requests_kept": len(hist), "totals": totals, "hardware": tel["now"],
                "hardware_static":
                tel["static"], "history": tel["history"], "time": now}

    def prometheus(self) -> str:
        with self.status_lock:
            s, t = dict(self.status), dict(self.totals)
            running = len(self.live_reqs) or int(bool(s.get("busy")))
            prompt_n = t["prompt_tokens"] - t["reused"]
            prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000

            was_prompt_n, was_prompt_s, was_predicted_n, was_decode_s = self.scrape_bucket
            self.scrape_bucket = (prompt_n, prompt_s, t["output_tokens"], decode_s)
        d_prompt_n, d_prompt_s = prompt_n - was_prompt_n, prompt_s - was_prompt_s
        d_predicted_n, d_decode_s = t["output_tokens"] - was_predicted_n, decode_s - was_decode_s
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held",
             t["reused"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s, since the last scrape",
             d_prompt_n / d_prompt_s if d_prompt_s > 0 else 0),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s, since the last scrape",
             d_predicted_n / d_decode_s if d_decode_s > 0 else 0),
            ("llamacpp:requests_processing", "gauge", "Requests running", running),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
            ("litor:requests_total", "counter", "Requests finished", t["requests"]),
            ("litor:drafts_offered_total", "counter", "Speculative draft tokens offered", t["drafts_offered"]),
            ("litor:drafts_accepted_total", "counter", "Speculative draft tokens accepted", t["drafts_accepted"]),
            ("litor:tool_calls_unread_total", "counter", "<tool_call> blocks returned as text (an undeclared name or a form the template does not use)",
             t.get("tool_calls_unread", 0)),
            ("litor:tool_markup_retries_total", "counter", "Replies that ended in tool-call markup that is no call and were written again once (LITOR_TOOL_MARKUP_RETRY)",
             t.get("tool_markup_retries", 0)),
            ("litor:tool_args_repaired_total", "counter", "Tool call arguments (a JSON array or object) that were damaged and read as written",
             t.get("tool_args_repaired", 0)),
            ("litor:model_loaded", "gauge", "1 while the model is loaded", int(self.loaded())),
        ]

        cc = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
        rows += [
            ("litor:conversation_cache_parked", "gauge", "Conversations parked now", cc["parked"]),
            ("litor:conversation_cache_parks_total", "counter", "Conversations parked", cc["parks"]),
            ("litor:conversation_cache_restores_total", "counter", "Parked conversations restored", cc["restores"]),
            ("litor:conversation_cache_evictions_total", "counter", "Parked conversations evicted", cc["evictions"]),
        ]
        refused = "litor:conversation_cache_refused_total"
        return ("".join(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n" for name, kind, help_, value in rows) +
                f"# HELP {refused} Conversations the cache did not park, by reason\n# TYPE {refused} counter\n" +
                "".join(f'{refused}{{reason="{r}"}} {n}\n' for r, n in sorted(cc["refused"].items())))

    def v1_status(self) -> dict:
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
            running = len(self.live_reqs) if self.live_reqs else int(bool(s.get("busy")))
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.reported_ctx()
        images = self.vision is not None
        return {
            "service": "litor", "model": self.model,
            "loaded": self.loaded(), "auto_load": hasattr(self.engine, "restart"),
            "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                                  "constrained_decoding": False, "stream_buffered": True},
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},

            "concurrency": {"serving": max(1, int(getattr(self.engine, "batch", 0) or 0)),
                            "requested": getattr(self, "requested_slots", max(1, int(getattr(self.engine, "batch", 0) or 0)))},
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": {"enabled": images, "available": images, "error": None},
            "image_generation": self.images.status() if self.images is not None else {"enabled": False},
            "activity": {"requests": totals["requests"] + running,
                         "in_flight": running + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "vram": dict((getattr(self.engine, "info", {}) or {}).get("vram") or {},
                         elastic=bool((getattr(self.engine, "info", {}) or {}).get("vram_elastic"))),
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def _qwen4_template_kwargs(self, kwargs: dict) -> dict:
        tpl_src = getattr(self.template, "source", "") or ""
        if self.model_arch != "qwen4exp" and "Supported efforts are xhigh, high, low and off" not in tpl_src:
            return kwargs
        kw = dict(kwargs)
        eff = kw.get("reasoning_effort")
        eff_s = str(eff).strip().lower() if eff is not None else ""
        if kw.get("enable_thinking") is False or eff_s in ("off", "none", "minimal", "disabled", "false"):
            kw["enable_thinking"] = False
            kw.pop("reasoning_effort", None)
            return kw
        if eff_s == "medium":
            kw["reasoning_effort"] = "high"
        elif eff_s and eff_s not in ("xhigh", "high", "low"):
            kw["reasoning_effort"] = "high"
        return kw

    def render_prompt(self, messages, tools, kwargs) -> str:
        if self.family == "inkling2":
            return self.template.render(messages, tools=tools, **inkling_family.template_kwargs(kwargs))
        kwargs = self._qwen4_template_kwargs(kwargs)
        if "bos_token" not in kwargs and "bos_token" in getattr(self.template, "source", ""):
            bos_id = (getattr(self.tok, "special_ids", None) or {}).get("tokenizer.ggml.bos_token_id")
            if isinstance(bos_id, int) and 0 <= bos_id < len(self.tok.tokens):
                kwargs = {**kwargs, "bos_token": self.tok.tokens[bos_id]}
        effort = kwargs.get("reasoning_effort")
        off = kwargs.get("enable_thinking") is False
        if not self.effort_end or (not off and effort in (None, "", "xhigh", "high")):
            return self.template.render(messages, tools=tools, **kwargs)
        base = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
        history = self.template.render(messages, tools=tools, add_generation_prompt=False, **base)
        full = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        mine = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        if not full.startswith(mine):
            return full
        tail = "" if off else EFFORT_TURN.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
        return history + tail + full[len(mine):]

    def encode_prompt(self, messages, tools, kwargs, store: bool = True, replay: bool = True) -> list[int]:
        marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
        prompt = self.render_prompt(marked, marked_tools, kwargs)
        if self.family == "inkling2":
            if store:
                self.replay_meta.info = None
            if replay:
                def encode_chunk(chunk: str) -> list[int]:
                    if changed:
                        chunk, chunk_plain = unmark_think_literals(chunk, self.literals)
                        if chunk_plain:
                            return self.tok.encode(chunk, parse_special=True, plain=chunk_plain)
                    return self.tok.encode(chunk, parse_special=True)

                replayed_ids, meta = self.inkling_replay.encode_prompt(
                    prompt, messages, changed, encode_chunk, self.tok,
                    image_pad_id=self.tok.ids.get(inkling_family.IMAGE_PAD))
                if store:
                    self.replay_meta.info = meta
                if replayed_ids is not None:
                    return replayed_ids
        plain = ()
        if changed:
            prompt, plain = unmark_think_literals(prompt, self.literals)
        if self.prompts is not None:
            return self.prompts.encode(prompt, plain, store)
        return self.tok.encode(prompt, parse_special=True, plain=plain) if plain else \
            self.tok.encode(prompt, parse_special=True)

    @contextlib.contextmanager
    def _turn(self, cancel=None):
        if cancel is None:
            self.fifo.acquire()
        else:
            while not self.fifo.acquire(timeout=0.25):
                if cancel.is_set():
                    raise ClientGone()
        try:
            yield
        finally:
            self.fifo.release()

    def _note_unreadable_tool_images(self, messages, cancel=None):
        fetched = {}
        for m in messages:
            content = m.get("content")
            if m.get("role") != "tool" or not isinstance(content, list):
                continue
            for n, item in enumerate(content):
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                why = "this server has no image encoder" if self.vision is None else None
                if why is None:
                    src = item["source"]
                    try:
                        if cancel is not None and cancel.is_set():
                            raise ClientGone()
                        if self.offline and src.startswith(("http://", "https://")):
                            raise ValueError("offline mode cannot download an image URL")
                        if src.startswith(("http://", "https://")):
                            src = fetched[item["source"]] = Vision.download(src)
                        with self._turn(cancel):
                            self._vision_up()
                            self.vision.encode(src)
                    except (ValueError, OSError, RuntimeError) as e:
                        why = str(e)
                if why is not None:
                    print(f"[litor] a picture a tool returned was left out of the prompt: {why}", flush=True)
                    content[n] = {"type": "text", "text": f"[image omitted: {why}]"}
        return fetched

    def forget_prompt(self, ids):
        if self.prompts is not None:
            self.prompts.forget(ids)

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):

        for message in messages:
            for part in message.get("content", []) if isinstance(message.get("content"), list) else []:
                source = part.get("source", "") if isinstance(part, dict) else ""
                if isinstance(part, dict) and part.get("type") == "image" and isinstance(source, str) and source.startswith("litor-tool-media:"):
                    name = source[len("litor-tool-media:"):]
                    if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp)", name):
                        raise ValueError("invalid tool image reference")

                    media_dir = self.mcp.media_dir if self.mcp is not None else None
                    image = Path(media_dir) / name if media_dir is not None else None
                    if image is None or not image.is_file():
                        why = "tool image cache is disabled" if image is None else "cached tool image is no longer available"
                        part.clear()
                        part.update(type="text", text=f"[image omitted: {why}]")
                    else:
                        part["source"] = str(image)
        fetched = self._note_unreadable_tool_images(messages, cancel)
        ids = encoded_ids = self.encode_prompt(messages, tools, kwargs)
        if force and kwargs.get("enable_thinking", True) is False:
            ids = ids + self.tok.encode(force, parse_special=True)
        self.embeddings.path = None
        self.embeddings.keys = None
        images = images_of(messages)
        if images:
            if self.offline and any(src.startswith(("http://", "https://")) for src in images):
                raise ValueError("offline mode cannot download an image URL; send a data: image instead")
            if self.vision is None:
                raise ValueError("this server was started without the vision encoder (run setup again and choose "
                                 "'vision'), so it cannot read images")

            def fetch(src):
                if cancel is not None and cancel.is_set():
                    raise ClientGone()
                return fetched[src] if src in fetched else Vision.download(src) \
                    if src.startswith(("http://", "https://")) else src
            images = [fetch(src) for src in images]
        if images:

            pad_tag, start_tag = ((inkling_family.IMAGE_PAD, inkling_family.IMAGE_START) if self.family == "inkling2"
                                  else (IMAGE_PAD, VISION_START))
            pad = self.tok.encode(pad_tag, parse_special=True)[0]
            start = self.tok.encode(start_tag, parse_special=True)[0]

            with self._turn(cancel):
                if not (hasattr(self.vision, "all_cached") and self.vision.all_cached(images)):
                    self._vision_up()
                try:
                    encoded = (self.vision.encode_all(images, cancel) if hasattr(self.vision, "encode_all")
                               else [self.vision.encode(src) for src in images])
                finally:
                    self.last_image_at = time.time()

            def expand_images(raw_ids):
                literal = self.tok.encode(pad_tag, parse_special=False)
                out, k = [], 0
                for j, t in enumerate(raw_ids):
                    if t == pad and j > 0 and raw_ids[j - 1] == start:

                        if k == len(encoded):
                            raise ValueError("the prompt and its images do not match")
                        out += [pad] * encoded[k][1]
                        k += 1
                    elif t == pad:
                        out += literal
                    else:
                        out.append(t)
                if k != len(encoded):
                    raise ValueError("the prompt and its images do not match")
                return out
            ids = expand_images(ids)
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")

            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        room = ctx - CTX_SLACK - len(ids)
        replayed_n = (getattr(self.replay_meta, "info", None) or {}).get("replayed", 0)
        needs_drop = (room < 1 or (max_new and max_new > room and
                                   (not self.fit_max_tokens or room < fit_floor(ctx))))
        if replayed_n > 0 and needs_drop:
            print(f"[litor] dropping replayed thinking ({replayed_n} turn(s)) to fit context ({ctx})", flush=True)
            ids = encoded_ids = self.encode_prompt(messages, tools, kwargs, replay=False)
            if force and kwargs.get("enable_thinking", True) is False:
                ids = ids + self.tok.encode(force, parse_special=True)
            if images:
                ids = expand_images(ids)
            room = ctx - CTX_SLACK - len(ids)
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:

                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"prompt ({len(ids)} tokens) leaves no room to answer in the context "
                                      f"({ctx}); requests are never truncated", prompt=len(ids), context=ctx)
            max_new = room
        elif max_new > room:
            floor = fit_floor(ctx)
            if self.fit_max_tokens and room < floor:

                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"the prompt ({len(ids)} tokens) leaves {max(0, room)} of the {ctx}-token "
                                      f"context, fewer than the {floor} an answer needs; Litor never truncates "
                                      f"requests. Shorten the conversation, or send max_tokens {max(0, room)} or less",
                                      prompt=len(ids), context=ctx, max_new=max_new, min_room=floor)
            if not self.fit_max_tokens:
                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"prompt ({len(ids)} tokens) + max tokens ({max_new}) exceeds the context "
                                      f"({ctx}); requests are never truncated. Send a smaller "
                                      f"max_tokens (at most {max(0, room)} here), or add \"fit_max_tokens\": true to the "
                                      "model's litor-<model>.json to shorten it to the room left (#545)",
                                      prompt=len(ids), context=ctx, max_new=max_new)
            print(f"[litor] max_tokens {max_new} shortened to {max(1, room)}: the prompt ({len(ids)} tokens) leaves that much "
                  f"of the context ({ctx}); \"fit_max_tokens\": false answers 400 instead", flush=True)
            max_new = max(1, room)
        if images:

            combined = combined_embeddings_path(self.vision.dir, sum(Path(p).stat().st_size for p, _ in encoded))
            self.embeddings.path = combined

            self.embeddings.keys = [Path(p).stem[:16] for p, _ in encoded]
            write_temporary(combined, [p for p, _ in encoded])
        if req is not None and req.get("litor_prefix") is not None:
            req["litor_prefix"] = self.resolve_prefix(req["litor_prefix"], messages, tools, kwargs, ids, bool(images))
        tpl_src = getattr(self.template, "source", None)
        can_think = self.family == "inkling2" or not isinstance(tpl_src, str) or "<think>" in tpl_src
        qkw = self._qwen4_template_kwargs(kwargs)
        return ids, can_think and (qkw.get("enable_thinking", True) is not False), max_new

    PREFIX_END = "\u0001litor-prefix-end\u0001"

    def resolve_prefix(self, spec, messages, tools, kwargs, ids, has_images=False) -> dict:
        keys = ("messages", "message", "chars", "tokens")
        if (not isinstance(spec, dict) or not spec or any(k not in keys for k in spec) or
                set(spec) not in ({"messages"}, {"tokens"}, {"message", "chars"})):
            raise ValueError('litor_prefix: {"messages": K} (the first K messages), {"message": I, "chars": N} (the first '
                             'N characters of message I) or {"tokens": N}')
        for k, v in spec.items():
            if not isinstance(v, int) or isinstance(v, bool) or v < (0 if k == "message" else 1):
                raise ValueError(f"litor_prefix.{k}: a whole number ({'0' if k == 'message' else '1'} or more)")
        if has_images:
            print("[litor] litor_prefix ignored: the request has images", flush=True)
            return {}
        what = ",".join(f"{k}={v}" for k, v in spec.items())

        def lcp(a, b):
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
            return n

        def head_ids(msgs):
            marked, marked_tools, changed = mark_think_literals(msgs, tools, self.literals)
            qkw = self._qwen4_template_kwargs(kwargs)
            effort = qkw.get("reasoning_effort")
            off = qkw.get("enable_thinking") is False
            kw = ({k: v for k, v in qkw.items() if k not in ("reasoning_effort", "enable_thinking")}
                  if self.effort_end and (off or effort not in (None, "", "xhigh", "high")) else dict(qkw))
            kw["add_generation_prompt"] = False
            text = self.template.render(marked, tools=marked_tools, **kw)
            cut = text.find(self.PREFIX_END)
            if cut >= 0:
                text = text[:cut]
            if changed:
                text, plain = unmark_think_literals(text, self.literals)
                return self.tok.encode(text, parse_special=True, plain=plain)
            return self.tok.encode(text, parse_special=True)

        if "tokens" in spec:
            n = spec["tokens"]
        elif "messages" in spec:
            k = spec["messages"]
            if k >= len(messages):
                print(f"[litor] litor_prefix.messages={k} ignored: the request has {len(messages)} message(s) and the "
                      "prefix must leave at least the last one", flush=True)
                return {}
            head = head_ids(messages[:k])
            n = lcp(head, ids)
        else:
            i, chars = spec["message"], spec["chars"]
            text = messages[i].get("content") if 0 <= i < len(messages) else None
            if not isinstance(text, str) or chars > len(text):
                print(f"[litor] litor_prefix ignored: message {i} has no text of {chars} characters", flush=True)
                return {}
            cut = messages[:i] + [{**messages[i], "content": text[:chars] + self.PREFIX_END}]
            head = head_ids(cut)
            n = lcp(head, ids)
        if n < 1 or n >= len(ids) - 1:
            print(f"[litor] litor_prefix {what} ignored: it leaves no usable prefix of the {len(ids)}-token prompt "
                  f"(common start {n})", flush=True)
            return {}
        return {"tokens": n}

    def drop_embeddings(self) -> None:
        path, self.embeddings.path = getattr(self.embeddings, "path", None), None
        if path is not None:
            Path(path).unlink(missing_ok=True)

    def _note(self, n, evs, st=None, rate=None):
        with self.status_lock:
            s = self.status if st is None else st
            s["generated"] = n
            if s.get("first_token") is None:
                s["first_token"] = time.time()
            (self.rate if rate is None else rate).append((time.time(), n))
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]

    def _progress(self, last_print, every=1.0, st=None):
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status if st is None else st)
        el = now - s.get("started", now)
        if s.get("first_token") is None:
            pr = getattr(self.engine, "progress", None)
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{s.get('prompt_tokens', 0):,}"
            reused = getattr(self.engine, "reused", 0) or 0
            reused_txt = f" (reused {reused:,})" if reused else ""
            print(f"[litor] reading the prompt: {done} tokens{reused_txt}, {el:.0f} s so far", flush=True)
        else:
            rate = s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])

            limit = (f"budget {s['thinking_budget']} (max {s.get('max_tokens')})"
                     if s["phase"] == "thinking" and s.get("thinking_budget") else f"max {s.get('max_tokens')}")
            print(f"[litor] {s['phase']}: {s['generated']} of {limit} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
            declared_only=False, deferred=False) -> Iterator[tuple[str, object]]:
        ka = self.keep_awake
        if ka is not None:
            ka.acquire()
        try:
            yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred)
        finally:
            if ka is not None:
                ka.release()

    def _run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
             declared_only=False, deferred=False) -> Iterator[tuple[str, object]]:

        card = model_card_sampling(self.model_arch, thinking,
                                   greedy=asks_greedy(sampling, self.shared, self.sampling_defaults))
        defaults = {**card, **self.sampling_defaults, **self.shared}
        if defaults:
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}

        budget = self.reasoning_budget(sampling) if thinking else None
        if thinking and not budget and self.answer_room and max_new and max_new >= ANSWER_ROOM_MIN_CAP:

            budget = max_new - min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            if max_new <= 32768: print(f"[litor] thinking limited to {budget} of max_tokens {max_new} so the answer has room "
                  "(\"answer_room\": false in the config turns this off)", flush=True)
        if budget and max_new and max_new > 0:

            reserve = min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            if budget > max_new - reserve:
                print(f"[litor] thinking capped at {max_new - reserve} of max_tokens {max_new} to leave room for "
                      f"the answer (budget {budget})", flush=True)
                budget = max(1, max_new - reserve)
        parser = self.parser_cls(thinking=thinking, tools=with_history_tools(tools, sampling), stream_tools=True,
                                 recover=self.tool_call_recovery, declared_only=declared_only,
                                 deferred=deferred or self.undeclared_tool_calls == "call")
        detok, n, finish = self.detokenizer(thinking), 0, "length"
        run_tok, run_len, repeated = None, 0, False
        thinking_n = 0
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None

        declared = [t.get("name") for t in with_history_tools(tools, sampling) or []
                    if isinstance(t, dict) and isinstance(t.get("name"), str)]

        hold = ToolMarkupHold(bool(self.tool_markup_retry and declared and self.family is None
                                   and self.parser_cls is OutputParser))
        parser_done, markup_retried = False, None

        def cut(evs):
            return hold.push(_cut(evs))

        def _cut(evs):
            if stops is None:
                return evs
            out = []
            for ev in evs:
                if stops.hit is not None:
                    break
                if ev.kind == "content":
                    text = stops.push(ev.text or "")
                    if text:
                        out.append(Event("content", text))
                    continue
                held = stops.flush()
                if held:
                    out.append(Event("content", held))
                out.append(ev)
            return out
        forced_text = force
        opening = []
        if force and not thinking:
            opening, force = parser.feed(force), None
        tail = ""
        answered, close_retried = False, False
        nf_retried = False
        timings, before = None, None
        recovery_count, reasoning_text, content_text, repeat_coverage = 0, "", "", 0.0
        looped, content_looped = False, False
        next_loop_check, next_content_loop_check = LOOP_CHECK_EVERY, CONTENT_LOOP_CHECK_EVERY * 2
        raw_ids = []
        replay_meta = getattr(self.replay_meta, "info", None)
        self.replay_meta.info = None
        replay_content, replay_reasoning, replay_calls = [], [], []
        replay_saved = False

        def emit_ev(ev):
            if self.family == "inkling2":
                if ev.kind == "content" and ev.text:
                    replay_content.append(ev.text)
                elif ev.kind == "reasoning" and ev.text:
                    replay_reasoning.append(ev.text)
                elif ev.kind == "tool_call" and ev.call is not None:
                    replay_calls.append({"function": {"name": ev.call.name, "arguments": ev.call.arguments}})
            return ("event", ev)

        def record_replay():
            nonlocal replay_saved
            if (replay_saved or self.family != "inkling2" or not raw_ids or repeated or looped
                    or recovery_count or markup_retried is not None or admission_rejected
                    or finish not in ("stop", "length", "cancel", "disconnect")):
                return
            replay_saved = True
            eos_id = self.tok.ids.get(inkling_family.EOS)
            end_id = self.tok.ids.get(inkling_family.END)
            turn_ids = list(raw_ids)
            if eos_id is not None and turn_ids[-1] != eos_id:
                if end_id is not None and turn_ids[-1] != end_id:
                    turn_ids.append(end_id)
                turn_ids.append(eos_id)
            tail_eff = (replay_meta or {}).get("tail_effort_ids") or ()
            base_ids = ids[:-len(tail_eff)] if tail_eff and len(ids) >= len(tail_eff) else ids
            self.inkling_replay.record(
                base_ids, turn_ids, "".join(replay_content), "".join(replay_reasoning), replay_calls,
                tail_effort_ids=tail_eff, effort_num=(replay_meta or {}).get("effort_num"),
                effortless_hash=(replay_meta or {}).get("effortless_hash"),
                image_pad_id=self.tok.ids.get(inkling_family.IMAGE_PAD))
        admission_rejected = False
        emb, self.embeddings.path = getattr(self.embeddings, "path", None), None
        img_keys, self.embeddings.keys = getattr(self.embeddings, "keys", None), None
        if emb and img_keys:
            sampling = {**(sampling or {}), "litor_img_keys": img_keys}

        segments = []
        timed_out = False
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        first_engine_token_s = None

        par = bool(getattr(self.engine, "batch", 0))
        st = {} if par else self.status
        rate = collections.deque(maxlen=32) if par else self.rate
        request_id = uuid.uuid4().hex[:12]
        setattr(cancel, "_litor_request_id", request_id)
        deadline = time.monotonic() + self.queue_timeout_s if self.queue_timeout_s is not None else None
        if deadline is not None:
            setattr(cancel, "_litor_queue_deadline", deadline)
        def queue_started():
            with self.status_lock:
                row = self.terminal_requests.get(request_id)
                if row is not None and row["state"] != "reading":
                    row["state"] = "reading"
                    self._terminal_event_locked(request_id, "reading")
        setattr(cancel, "_litor_queue_started", queue_started)
        def replica_selected(index: int) -> None:
            with self.status_lock:
                row = self.terminal_requests.get(request_id)
                if row is not None:
                    row["replica"] = index
        setattr(cancel, "_litor_replica_selected", replica_selected)
        with self.status_lock:
            self.status["queued"] += 1
            self.terminal_requests[request_id] = {"id": request_id, "state": "queued",
                                                    "queued_at": time.time(), "admitted_at": None,
                                                    "prompt_tokens": len(ids)}
            self._terminal_event_locked(request_id, "queued")
        queued_counted = True
        try:

            turn = contextlib.ExitStack()
            if not par:

                got = False
                while not got:
                    if cancel.is_set():
                        raise QueueCancelled("the client disconnected while waiting for the engine")
                    left = deadline - time.monotonic() if deadline is not None else QUEUE_BEAT_S
                    if left <= 0:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    got = self.fifo.acquire(timeout=min(QUEUE_BEAT_S, left))
                    if got:
                        if cancel.is_set():
                            self.fifo.release()
                            raise QueueCancelled("the client disconnected while waiting for the engine")
                        if deadline is not None and time.monotonic() >= deadline:
                            self.fifo.release()
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        turn.callback(self.fifo.release)
                    else:
                        yield "ping", None
            with turn:
                try:
                    with self.status_lock:
                        if trace is not None:
                            trace["queue_s"] += round(time.perf_counter() - waiting, 3)
                            trace["state"] = "generating"
                        if not par:
                            self.status["queued"] -= 1
                            queued_counted = False
                            self.terminal_requests[request_id].update(state="admitted", admitted_at=time.time())
                            self._terminal_event_locked(request_id, "admitted")

                    if not par:
                        self.ensure_loaded()
                    elif not (self.loaded() and not self._vision_down()):
                        with self._inference_fifo(deadline, cancel):
                            self.ensure_loaded()
                    with self.status_lock:
                        if par:
                            self.status["queued"] -= 1
                            queued_counted = False
                            self.terminal_requests[request_id].update(state="waiting", admitted_at=time.time())
                            self._terminal_event_locked(request_id, "admitted")
                        st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids),
                                  generated=0, started=time.time(), first_token=None, tool=None, tail="",
                                  max_tokens=max_new, reasoning_recoveries=0, thinking_budget=budget)
                        if par:
                            self.live_reqs[id(st)] = (st, rate)
                            self.status.update(st)
                        self.last_request_at = time.time()
                        rate.clear()
                    before = getattr(self.engine, "last", None)
                    last_print = time.time()
                    prompt, thought = ids, 0

                    hold_end = None
                    if (budget and getattr(self.engine, "can_hold", False) is True
                            and (not getattr(self.engine, "batch", 0) or getattr(self.engine, "can_hold_batch", False) is True)
                            and getattr(self.engine, "split_engine", False) is not True):
                        te = self.tok.encode(THINK_END, parse_special=True)
                        hold_end = te[0] if len(te) == 1 else None
                    for ev in opening:
                        yield emit_ev(ev)
                    while True:
                        segment_before = getattr(self.engine, "last", None)
                        segments_before = len(segments)
                        held = hold_end is not None and budget is not None
                        if held:
                            pass_sampling = {k: v for k, v in (sampling or {}).items() if k != HOLD_KEY}
                            pass_sampling[HOLD_KEY] = (max(1, int(budget) - thought), int(hold_end))
                        elif sampling and HOLD_KEY in sampling:
                            pass_sampling = {k: v for k, v in sampling.items() if k != HOLD_KEY}
                        else:
                            pass_sampling = sampling
                        gen = self.engine.generate(prompt, max_new - n, pass_sampling, cancel, embeddings=emb) if emb \
                            else self.engine.generate(prompt, max_new - n, pass_sampling, cancel)
                        recover_prompt = None
                        seg, wrap, leaving = [], False, False
                        nonfinite = False
                        opens = False
                        try:

                            last_out = time.perf_counter()
                            for t in gen:
                                if t is None:
                                    last_print = self._progress(last_print, st=st)
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                    continue
                                n += 1
                                if first_engine_token_s is None:
                                    first_engine_token_s = round(time.perf_counter() - waiting, 3)
                                    with self.status_lock:
                                        row = self.terminal_requests.get(request_id)
                                        if row is not None:
                                            row["first_engine_token_s"] = first_engine_token_s
                                            self._terminal_event_locked(request_id, "first_token")
                                if trace is not None and trace["first_token_s"] is None:
                                    with self.status_lock:
                                        trace["first_token_s"] = round(time.perf_counter() - trace["_clock"], 3)
                                if t in self.stop_ids:
                                    if force and parser.state == "reasoning" and parser.buf == THINK_END:
                                        opens = True
                                        break
                                    finish = "stop"
                                    raw_ids.append(t)
                                    break
                                raw_ids.append(t)
                                seg.append(t)
                                thinking_n += parser.state in ("reasoning", "rcall")
                                run_len = run_len + 1 if t == run_tok else 1
                                run_tok = t
                                if self.repeat_stop_tokens and run_len >= self.repeat_stop_tokens:
                                    repeated = True
                                    break
                                piece = detok.push(t)
                                tail = (tail + piece)[-2:]
                                evs = cut(parser.feed(piece))
                                self._note(n, evs, st, rate)
                                last_print = self._progress(last_print, st=st)
                                for ev in evs:
                                    if self.reasoning_loop_recovery and ev.kind == "reasoning":
                                        reasoning_text += ev.text or ""
                                    if self.repeat_stop_tokens and ev.kind == "content" and ev.text:
                                        content_text = (content_text + ev.text)[-40960:]
                                    if ev.kind in ("content", "tool_start", "tool_call"):
                                        answered = True
                                    yield emit_ev(ev)
                                if evs:
                                    last_out = time.perf_counter()
                                elif time.perf_counter() - last_out >= KEEPALIVE_S:
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"
                                    break
                                if (self.repeat_stop_tokens and parser.state == "content"
                                        and n >= next_content_loop_check and not parser.buf and not parser.pending
                                        and not detok.pending()):
                                    next_content_loop_check = n + CONTENT_LOOP_CHECK_EVERY
                                    content_cov = content_repeat_coverage(content_text)
                                    if content_cov >= CONTENT_LOOP_COVERAGE:
                                        looped, content_looped, repeat_coverage = True, True, content_cov
                                        break
                                if (self.reasoning_loop_recovery and not recovery_count and parser.state == "reasoning"
                                        and n >= next_loop_check and not parser.buf and not parser.pending
                                        and not detok.pending()):
                                    next_loop_check = n + LOOP_CHECK_EVERY
                                    repeat_coverage = reasoning_repeat_coverage(reasoning_text)
                                    if repeat_coverage >= LOOP_COVERAGE:
                                        if self.reasoning_loop_recovery == "stop":
                                            looped = True
                                            break
                                        if self.reasoning_loop_recovery == "recover" and not emb:
                                            recover_prompt = focused_recovery_prompt(self.tok, ids, raw_ids)
                                            if recover_prompt is not None:
                                                break
                                        recovery_count += 1
                                        want_pp = max(1.0, float((sampling or {}).get("presence_penalty") or 0))
                                        sampling = {**(sampling or {}), "presence_penalty": want_pp}
                                        with self.status_lock:
                                            st["reasoning_recoveries"] = recovery_count
                                        if trace is not None:
                                            trace["reasoning_recoveries"] = recovery_count
                                            trace["reasoning_repeat_coverage"] = round(repeat_coverage, 3)
                                        print(f"[litor] repeated reasoning detected at {n} tokens "
                                              f"(coverage={repeat_coverage:.3f}); wrapping up thinking to answer",
                                              flush=True)
                                        wrap = True
                                        break
                                if budget and parser.state == "reasoning":
                                    thought += 1

                                    if thought >= budget and parser.clean and not detok.pending():
                                        wrap = True
                                        break
                                if force:
                                    if any(ev.kind in ("tool_start", "tool_call") for ev in evs):
                                        force = None
                                    elif parser.state == "content" and parser.clean and not detok.pending():
                                        opens = True
                                        break
                        except EngineNonFinite:
                            nonfinite = True
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except QueueWaitExpired:
                            finish = "error"
                            timed_out = True
                            raise
                        except ValueError as e:
                            finish = "error"
                            print(f"[litor] the engine reported an error: {e}", flush=True)
                            raise
                        except GeneratorExit:
                            leaving = True
                            raise
                        finally:
                            try:
                                gen.close()

                            except EngineSilent as e:
                                finish = "error"
                                self._say_died(e)
                                if not leaving and not cancel.is_set():
                                    raise
                            segment_done = getattr(self.engine, "last", None)
                            if segment_done is not None and segment_done is not segment_before:
                                segments.append(dict(segment_done))
                        if nonfinite and not cancel.is_set():

                            if n == 0 and not nf_retried:
                                nf_retried = True

                                del segments[segments_before:]
                                print("[litor] the engine's logits became non-finite before the first token (#879); it "
                                      "dropped its cached state: sending the request again once", flush=True)
                                continue
                            if n == 0:
                                finish = "error"
                                print("[litor] the engine's logits became non-finite again on the retry (#879): the "
                                      "request ends with an error", flush=True)
                                raise EngineNonFinite("the model's output became non-finite (NaN) twice in a row "
                                                      "(#879); the engine has dropped its cached state - send the "
                                                      "request again")
                            print(f"[litor] the engine's logits became non-finite after {n} tokens (#879): the reply "
                                  "ends here as \"length\"; the engine dropped its cached state, so the next request "
                                  "reads its prompt from the start", flush=True)
                            finish = "length"
                            break
                        if recover_prompt is not None and not cancel.is_set() and n < max_new:
                            recovery_count += 1

                            want = (max(1.0, float((sampling or {}).get("temperature") or 0)),
                                    max(1.5, float((sampling or {}).get("presence_penalty") or 0)))
                            if want != tuple(float((sampling or {}).get(k) or 0)
                                             for k in ("temperature", "presence_penalty")):
                                sampling = {**(sampling or {}), "temperature": want[0], "presence_penalty": want[1]}
                            prompt = recover_prompt
                            with self.status_lock:
                                st["reasoning_recoveries"] = recovery_count
                            if trace is not None:
                                trace["reasoning_recoveries"] = recovery_count
                                trace["reasoning_repeat_coverage"] = round(repeat_coverage, 3)
                            print(f"[litor] repeated reasoning detected at {n} tokens "
                                  f"(coverage={repeat_coverage:.3f}); resuming the same output with the low-effort "
                                  "instruction (reasoning_loop_recovery)", flush=True)
                            continue
                        if (self.reasoning_close_retry and thinking and finish == "stop" and not close_retried
                                and not answered and not wrap and not opens and parser.state == "reasoning"
                                and parser.buf != THINK_END
                                and (stops is None or stops.hit is None) and not cancel.is_set()):

                            close_retried = True
                            close_text = inkling_family.REASONING_CLOSE if self.family == "inkling2" else REASONING_CLOSE
                            extra = self.tok.encode(close_text, parse_special=True)
                            if max_new - n - len(extra) >= 1:
                                print("[litor] the reply ended inside its thinking with no answer: closing the "
                                      "thinking once and continuing (reasoning_close_retry)", flush=True)
                                for t in extra:
                                    n += 1
                                    raw_ids.append(t)
                                    thinking_n += parser.state in ("reasoning", "rcall")
                                    evs = cut(parser.feed(detok.push(t)))
                                    self._note(n, evs, st, rate)
                                    for ev in evs:
                                        yield emit_ev(ev)
                                prompt = prompt + seg + extra
                                finish = "length"
                                continue
                        if (held and not (wrap or opens) and not cancel.is_set() and finish != "stop" and not repeated
                                and not looped and n < max_new and segments and segments[-1].get("finish") == "hold"
                                and len(segments) > segments_before):

                            prompt = prompt + seg
                            continue
                        if (hold.armed and not hold.calls and finish == "stop" and not (wrap or opens)
                                and not cancel.is_set() and not repeated and not looped and parser.state != "reasoning"
                                and (stops is None or (stops.hit is None and not stops.held))):

                            for ev in cut(parser.finish("stop")):
                                yield emit_ev(ev)
                            parser_done = True
                            dead = dead_markup_tail(hold.text) if hold.held and not hold.calls else None
                            if dead is not None:
                                names = [x for x in markup_names(hold.text) if x not in declared]
                                kind = "rejected" if names else dead[1]
                                near = closest_declared(names[0], declared) if names else None
                                note = tool_retry_note(kind, names[:3], declared, near)
                                extra = self.tok.encode(IM_END + "\n<|im_start|>user\n" + note + IM_END
                                                        + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                                                        + (forced_text or ""), parse_special=True)
                                if max_new - n - len(extra) >= TOOL_RETRY_MIN_ROOM:
                                    dropped = hold.drop()
                                    hold.armed = False
                                    markup_retried = {"reason": kind, "chars": len(dropped), "names": names[:3]}
                                    with self.status_lock:
                                        t = self.totals
                                        t["tool_markup_retries"] = t.get("tool_markup_retries", 0) + 1
                                        t["tool_calls_unread"] = t.get("tool_calls_unread", 0) + parser.unread
                                    print(f"[litor] the reply ended in tool-call markup that is no call ({kind}"
                                          + (f": {', '.join(names[:3])}" if names else "") + (f", closest declared "
                                          f"{near}" if near else "") + f"; {len(dropped)} characters held back): writing "
                                          "the reply's end again once (LITOR_TOOL_MARKUP_RETRY=0 turns this off)",
                                          flush=True)
                                    max_new -= len(extra)
                                    prompt = prompt + seg + extra
                                    parser = self.parser_cls(thinking=False, tools=with_history_tools(tools, sampling),
                                                             stream_tools=True, recover=self.tool_call_recovery,
                                                             declared_only=declared_only,
                                                             deferred=deferred or self.undeclared_tool_calls == "call")
                                    detok, tail, parser_done, force, budget = self.detokenizer(False), "", False, None, None
                                    if forced_text:
                                        for ev in cut(parser.feed(forced_text)):
                                            yield emit_ev(ev)
                                    finish = "length"
                                    continue
                            break
                        if not (wrap or opens) or cancel.is_set():
                            break

                        if wrap:
                            budget = st["thinking_budget"] = None
                            wrap_text = (inkling_family.REASONING_WRAP_UP if self.family == "inkling2"
                                         else REASONING_WRAP_UP)
                            text = wrap_text + (force or "")
                        else:
                            text = "\n" * (2 - (len(tail) - len(tail.rstrip("\n")))) + force
                        force = None
                        extra = self.tok.encode(text, parse_special=True)
                        if max_new - n - len(extra) < 1:
                            break
                        if wrap:
                            print(f"[litor] thinking budget reached ({thought} tokens): wrapping up the thinking",
                                  flush=True)
                        for t in extra:
                            n += 1
                            raw_ids.append(t)
                            thinking_n += parser.state in ("reasoning", "rcall")
                            evs = cut(parser.feed(detok.push(t)))
                            self._note(n, evs, st, rate)
                            for ev in evs:
                                yield emit_ev(ev)
                        if stops is not None and stops.hit is not None:
                            finish = "stop"
                            break
                        prompt = prompt + seg + extra
                    if cancel.is_set():
                        finish = "cancel"
                    elif content_looped:
                        print(f"[litor] the reply repeated the same passages (coverage={repeat_coverage:.3f}) at "
                              f"{n} tokens: ended as \"length\" (repeat_stop_tokens in litor-<model>.json; 0 turns "
                              "this off)", flush=True)
                    elif looped:
                        print(f"[litor] the thinking repeated the same passages (coverage={repeat_coverage:.3f}) at "
                              f"{n} tokens: ended as \"length\" (reasoning_loop_recovery: \"stop\" in "
                              "litor-<model>.json; remove it to turn this off)", flush=True)
                    elif repeated:
                        print(f"[litor] the reply repeated one token ({self.tok.decode([run_tok])!r}) "
                              f"{run_len} times in a row: ended as \"length\" (repeat_stop_tokens in "
                              "litor-<model>.json; 0 turns this off). If a new request with a short prompt does the "
                              "same, restart the server and report it (#606)", flush=True)
                except GpuBusy:

                    if not segments and n == 0:
                        admission_rejected = True
                        finish = "error"
                    raise
                except GeneratorExit:
                    finish = "disconnect"
                    record_replay()
                    raise
                finally:

                    with self.status_lock:
                        if st.get("busy") and not timed_out:
                            last = request_stats(segments)
                            started = st.get("started", time.time())
                            cvec = (getattr(self.engine, "info", {}) or {}).get("cvec", 0)
                            loaded = str(cvec) not in ("0", "", "None")
                            hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None

                            routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
                            pcie_share = round(last["offloaded"] / routed, 3) \
                                if last.get("offloaded") is not None and routed else None
                            seen = 0 if admission_rejected else prompt_tokens_seen(len(ids), last)
                            sid = str((sampling or {}).get("_litor_session") or (sampling or {}).get("session_id") or "").strip()[:80] or None
                            self.history.append({
                                "id": request_id,
                                "session_id": sid,
                                "projection": (sampling or {}).get("experimental_speed_projection") is not False
                                if loaded else None,
                                "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                                "gen": getattr(self.engine, "gen", None),
                                "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": n,
                                "first_engine_token_s": first_engine_token_s,

                                "prompt_total": len(ids), "prompt_read": last.get("prompt_read"),
                                "reasoning_recoveries": recovery_count,
                                "reasoning_repeat_coverage": round(repeat_coverage, 3),
                                "engine_generated": last.get("generated"),
                                "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                                "prefill_tok_s": round(
                                    (last["prompt_read"] if last.get("prompt_read") is not None else max(0, seen - (last.get("reused") or 0)))
                                    / (last["prompt_ms"] / 1000), 1)
                                if last.get("prompt_ms") and (
                                    last["prompt_read"] if last.get("prompt_read") is not None else max(0, seen - (last.get("reused") or 0))
                                ) > 0 else None,
                                "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                                if n and (last.get("generated") or 0) >= 2 and last.get("decode_ms") else None,
                                "hit_rate": hit_rate, "pcie_share": pcie_share, "ram_blobs": last.get("ram_blobs"),
                                "file_blobs": last.get("file_blobs"), "file_mb": last.get("file_mb"),

                                "drafts_offered": last.get("drafts_offered"),
                                "drafts_accepted": last.get("drafts_accepted")})
                            if not admission_rejected:
                                t = self.totals
                                t["requests"] += 1
                                t["prompt_tokens"] += seen
                                t["reused"] += last.get("reused") or 0
                                t["output_tokens"] += n
                                t["prompt_ms"] += last.get("prompt_ms") or 0.0
                                t["decode_ms"] += last.get("decode_ms") or 0.0
                                t["drafts_offered"] += last.get("drafts_offered") or 0
                                t["drafts_accepted"] += last.get("drafts_accepted") or 0
                                ft0 = st.get("first_token")
                                self.latencies.observe(ft0 - started if ft0 else None, n,
                                                       (last.get("decode_ms") or 0.0) / 1000, time.time() - started)
                                fresh = getattr(self.engine, "last", None)
                                if fresh is not None and fresh is not before:
                                    timings = request_timings(seen, n, last)
                                    self.last_timings = dict(timings, at=int(time.time())) if timings else None
                            self.last_request_at = time.time()
                            now = time.time()
                            el = now - st.get("started", now)
                            ft = st.get("first_token")
                            rate = answer_speed(last, n, now - ft if ft else None)
                            hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                            if hit_msg and pcie_share:
                                hit_msg += f" (+{pcie_share*100:.1f}% of the routed experts over PCIe)"
                            rate_txt = f"{rate:.1f} tok/s" if rate is not None else "no speed"
                            reused_n = last.get("reused") or 0
                            reuse_msg = f", reused {reused_n:,}/{seen:,}" if reused_n else ""
                            print(f"[litor] done: {n} tokens in {el:.0f} s ({rate_txt}) "
                                  f"({finish}, cancel={cancel.is_set()}){reuse_msg}{hit_msg}", flush=True)
                            if finish == "length" and parser.state in ("reasoning", "rcall"):
                                print("[litor] the reply reached max tokens while still thinking, so it has no "
                                      "answer: a thinking budget (reasoning_budget_tokens, in the request or in "
                                      "litor-<model>.json for every request) leaves room to answer", flush=True)
                            if os.environ.get("LITOR_DEBUG") and raw_ids:
                                print(f"[litor] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                                print(f"[litor] raw ids: {list(raw_ids)}", flush=True)
                        st["busy"] = False
                        st.pop("tail", None)
                        st.pop("tool", None)
                        if par:
                            self.live_reqs.pop(id(st), None)
                            if self.live_reqs:
                                self.status.update(list(self.live_reqs.values())[-1][0])
                            else:
                                self.status.update(busy=False)
                                self.status.pop("tail", None)
                                self.status.pop("tool", None)
        except QueueCancelled:
            finish = "cancel"
            yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                           "reasoning_tokens": 0, "reasoning_recoveries": 0}
            return
        except QueueWaitExpired:
            finish = "timeout"
            with self.status_lock:
                self.queue_timeouts += 1
            raise
        except Exception:
            finish = "error"
            raise
        finally:
            with self.status_lock:
                if queued_counted:
                    self.status["queued"] -= 1
                self.terminal_requests.pop(request_id, None)
                event = {"stop": "finished", "length": "finished", "cancel": "cancelled",
                         "disconnect": "disconnected", "timeout": "timeout", "error": "error"}.get(finish, "error")
                self._terminal_event_locked(request_id, event, finish)
            if emb:
                Path(emb).unlink(missing_ok=True)
        if not parser_done:
            for ev in cut(parser.finish(finish)):
                yield emit_ev(ev)
        for ev in hold.release():
            yield emit_ev(ev)
        hold.armed = False
        if parser.rescued or parser.refused:
            self.totals["tool_calls_from_reasoning"] = self.totals.get("tool_calls_from_reasoning", 0) + parser.rescued
            print(f"[litor] tool calls inside the thinking: {parser.rescued} read as calls, {parser.refused} kept as "
                  f"reasoning (quoted, or the turn did not end on a stop)", flush=True)
        if getattr(parser, "stray_think", 0):

            self.totals["stray_think_closers"] = self.totals.get("stray_think_closers", 0) + parser.stray_think
            print(f"[litor] {parser.stray_think} extra closing think tag(s) in the answer were dropped (the model wrote one "
                  "while thinking, so the rest of its reasoning went out as the answer; a call after it still counts)", flush=True)
        if getattr(parser, "notes", None):
            self.totals["tool_args_repaired"] = self.totals.get("tool_args_repaired", 0) + len(parser.notes)
            print(f"[litor] {len(parser.notes)} tool call argument(s) repaired: {'; '.join(sorted(set(parser.notes)))}", flush=True)
        rejected = []
        if parser.unread:
            named = getattr(parser, "unread_names", None)
            print(f"[litor] {parser.unread} <tool_call> block(s) in the answer did not read as a call of a declared "
                  "tool and went back as text (a name the request did not declare, or a form the template does "
                  "not use)" + (f"; the names the model wrote: {', '.join(named)}" if named else "")
                  + "; the response carries them as litor_rejected_tool_calls, /metrics counts them", flush=True)
            with self.status_lock:
                self.totals["tool_calls_unread"] = self.totals.get("tool_calls_unread", 0) + parser.unread

            rejected = []
            for nm in named or []:
                entry = {"name": nm, "reason": "undeclared"}
                near = closest_declared(nm, declared)
                if near:
                    entry["closest_declared"] = near
                rejected.append(entry)
        if stops is not None and stops.hit is None and stops.held:

            for ev in hold.push([Event("content", stops.flush())]):
                yield emit_ev(ev)
        record_replay()
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "reasoning_tokens": thinking_n,
                "reasoning_recoveries": recovery_count,
                "reasoning_repeat_coverage": round(repeat_coverage, 3),
                "request_id": request_id,
                "session_id": str((sampling or {}).get("_litor_session") or (sampling or {}).get("session_id") or "").strip()[:80] or None}
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
            if finish == "length":

                done["finish"] = "stop"
        if rejected:
            done["rejected_tool_calls"] = rejected
        if markup_retried is not None:
            done["tool_markup_retry"] = markup_retried
        if declared:

            text = hold.reply_text()
            tail_markup = dead_markup_tail(text)
            if tail_markup is not None:
                said = {e["name"] for e in rejected}
                if not said.intersection(markup_names(text[tail_markup[0]:])):
                    done["unread_tool_markup"] = {"reason": tail_markup[1], "chars": len(text) - tail_markup[0]}
            if "unread_tool_markup" not in done and hold.started - hold.finished and finish != "cancel" and not cancel.is_set():

                done["unread_tool_markup"] = {"reason": "cut_off", "chars": 0}
        yield "done", done

def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    if not os.environ.get("LITOR_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[litor] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)

def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names):
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done = 0, 0, None
    finalizing = False
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel, declared_only=True):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and not finalizing and done["finish"] == "stop" and not cancel.is_set()
        if not run_them:
            for c in calls:
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        results = []
        for c in calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}

            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[litor] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r.get("model_content", r["text"]) if svc.vision is not None else r["text"])
            yield "mcp", {"event": "result", "id": c.id,
                          **({"images": r["images"], "vision": svc.vision is not None} if r.get("images") else {}),
                          **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()} if reasoning else {}),
                         "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
        messages += [{"role": "tool", "content": r} for r in results]
        if rounds >= max_rounds:
            finalizing = True
            tools = None
            system_end = next((index for index, message in enumerate(messages)
                               if message.get("role") not in ("system", "developer")), len(messages))
            messages.insert(system_end, {"role": "system", "content":
                f"The tool-use limit of {max_rounds} rounds has been reached. No tools are available for this final "
                "reply. Answer the user's original request in their language using the results already obtained. "
                "Explain any gaps in the available evidence. Do not request or emit further tool calls."})
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
        try:
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, cancel=cancel)
        except ClientGone:
            done = {**done, "finish": "cancel"}
            break
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}

def prompt_progress(svc: Service):
    engine = svc.engine
    if getattr(engine, "batch", 0):
        return None
    progress = getattr(engine, "progress", None)
    if not progress:
        return None
    read, total = progress
    if total <= 0 or total - read <= PP_DONE_TAIL:
        return None
    return {"total": int(total), "cache": int(getattr(engine, "reused", 0) or 0), "processed": int(read),
            "time_ms": int(getattr(engine, "progress_ms", 0) or 0)}

def _safe_session_name(sid: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", str(sid or "").strip()).strip("_-")[:80]
    return clean or "default"

def save_session_turn(session_id: str | None, entry: dict) -> None:
    if not session_id:
        return
    try:
        sdir = ROOT / "data" / "sessions"
        sdir.mkdir(parents=True, exist_ok=True)
        p = sdir / f"{_safe_session_name(session_id)}.jsonl"
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass

def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None, force=None):
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    model = svc.model_for(req)
    session_id = str(req.get("_litor_session") or req.get("session_id") or "").strip()[:80] or None

    want_progress = bool(req.get("return_progress"))

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    opened = False

    def first():
        nonlocal opened
        if opened:
            return ()
        opened = True
        c0 = chunk({"role": "assistant", "content": ""})
        if session_id:
            c0["litor_session"] = session_id
        return (c0,)

    lp = LogprobEntries(svc, allowed_ids(req), cancel) if top_logprobs(req) is not None else None

    def with_lp(c, key):
        got = lp.spell(svc.engine, c["choices"][0]["delta"][key]) if lp is not None else None
        if got:
            c["choices"][0]["logprobs"] = {key: got}
        return c
    calls = 0
    streamed = {}
    finished = set()
    answered_done = False
    born = getattr(svc.engine, "gen", None)
    acc_reason: list[str] = []
    acc_text: list[str] = []
    done_meta: dict = {}
    t_start = time.time()
    try:
        for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel, force=force, declared_only=True):
            born = getattr(svc.engine, "gen", born)
            if kind == "ping":

                pp = prompt_progress(svc) if want_progress else None
                if pp is not None:
                    yield from first()
                yield None if pp is None else {**chunk({}), "prompt_progress": pp}
            elif kind == "mcp":
                yield from first()
                c = chunk({})
                c["litor_mcp"] = x
                yield c
            elif kind == "event":
                ev: Event = x
                if ev.kind == "reasoning" and ev.text:
                    acc_reason.append(ev.text)
                    yield from first()
                    yield with_lp(chunk({"reasoning_content": ev.text}), "reasoning_content")
                elif ev.kind == "content" and ev.text:
                    acc_text.append(ev.text)
                    yield from first()
                    yield with_lp(chunk({"content": ev.text}), "content")
                elif ev.kind == "tool_start":
                    streamed[ev.call.id] = calls
                    calls += 1
                    yield from first()
                    yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                                 "function": {"name": ev.call.name, "arguments": ""}}]})
                elif ev.kind == "tool_args":
                    yield from first()
                    yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
                elif ev.kind == "tool_call" and ev.call.id in streamed:
                    finished.add(ev.call.id)
                elif ev.kind == "tool_call":
                    yield from first()
                    yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                                 "function": {"name": ev.call.name,
                                                              "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                    calls += 1
            else:
                answered_done = True
                done_meta = dict(x)

                yield from first()
                whole = calls and streamed.keys() <= finished
                finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
                last = chunk({}, finish)
                pt = x.get("prompt_tokens", len(ids))
                last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                                 "total_tokens": pt + x["completion_tokens"],

                                 "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
                if x.get("timings"):
                    last["timings"] = x["timings"]
                if x.get("request_id"):
                    last["litor_request_id"] = x["request_id"]
                if session_id:
                    last["litor_session"] = session_id
                if x.get("reasoning_recoveries"):
                    last["litor_reasoning_recoveries"] = x["reasoning_recoveries"]
                if x.get("rejected_tool_calls"):
                    last["litor_rejected_tool_calls"] = x["rejected_tool_calls"]
                if x.get("unread_tool_markup"):
                    last["litor_unread_tool_markup"] = x["unread_tool_markup"]
                yield last
    finally:
        if session_id:
            tim = done_meta.get("timings") or {}
            save_session_turn(session_id, {
                "time": t_start,
                "duration_s": round(time.time() - t_start, 2),
                "chat_id": cid,
                "request_id": done_meta.get("request_id"),
                "session_id": session_id,
                "model": model,
                "finish": done_meta.get("finish", "disconnect" if not answered_done else "stop"),
                "prompt_tokens": done_meta.get("prompt_tokens", len(ids)),
                "output_tokens": done_meta.get("completion_tokens", 0),
                "decode_tok_s": tim.get("predicted_per_second"),
                "reasoning_recoveries": done_meta.get("reasoning_recoveries", 0),
                "reasoning_repeat_coverage": done_meta.get("reasoning_repeat_coverage", 0.0),
                "reasoning": "".join(acc_reason),
                "content": "".join(acc_text),
            })
    if not answered_done and not cancel.is_set():

        print("[litor] a request ended without an answer and without a finish reason; it is answered as an error", flush=True)

        ended = svc.end_engine_if_unchanged(born)
        lost = EngineDied("the engine ended the request without an answer")
        lost.restarts = bool(ended)
        raise lost

def structured_chunks(chunks, validator):
    buffered = []
    heartbeat = time.monotonic()
    try:
        for chunk in chunks:
            if buffered is None:
                yield chunk
                continue
            progress = chunk is not None and "prompt_progress" in chunk
            if chunk is not None and not progress and (chunk.get("choices") or [{}])[0].get("delta", {}).get("tool_calls"):
                yield from buffered
                yield chunk
                buffered = None
                continue
            if chunk is not None and not progress:
                buffered.append(chunk)
            if chunk is None or progress or time.monotonic() - heartbeat >= 1:
                heartbeat = time.monotonic()
                yield chunk if progress else None
        if buffered is None:
            return
        result = openai_collect(buffered)
        choice = result["choices"][0]
        content = validated_json(choice["message"]["content"], validator, choice["finish_reason"])

        content, logprobs = _structured_logprobs(choice, content)
        yield buffered[0]
        delta = {"content": content}
        if choice["message"].get("reasoning_content"):
            delta["reasoning_content"] = choice["message"]["reasoning_content"]
        piece = {"index": 0, "delta": delta, "finish_reason": None}
        if logprobs:
            piece["logprobs"] = logprobs
        yield {**buffered[0], "choices": [piece]}
        end = buffered[-1]
        if end["choices"][0].get("logprobs"):

            end = {**end, "choices": [{k: v for k, v in end["choices"][0].items() if k != "logprobs"}]}
        yield end
    finally:
        chunks.close()

def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, deferred=False):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model_for(req), "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    streamed, finished = set(), set()
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, declared_only=True,
                           deferred=deferred):
        if kind == "ping":
            yield None
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
                continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass
            else:
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
        else:
            if open_kind is not None:
                yield close()
            stop = "stop_sequence" if x.get("stop_sequence") is not None else \
                "tool_use" if used_tool and streamed <= finished and x["finish"] == "stop" else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]

            reused = max(0, min(x.get("reused") or 0, len(ids) - 1))
            read_now = len(ids) - reused
            delta_event = {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": x.get("stop_sequence")},
                           "usage": {"input_tokens": 1, "cache_creation_input_tokens": read_now - 1,
                                     "cache_read_input_tokens": reused, "output_tokens": x["completion_tokens"]}}
            if x.get("rejected_tool_calls"):
                delta_event["litor_rejected_tool_calls"] = x["rejected_tool_calls"]
            if x.get("unread_tool_markup"):
                delta_event["litor_unread_tool_markup"] = x["unread_tool_markup"]
            yield "message_delta", delta_event
            yield "message_stop", {"type": "message_stop"}

CHUNKED_BODY_MAX = 256 << 20

def body_limit() -> int:
    try:
        mib = int(os.environ.get("LITOR_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return mib << 20 if mib > 0 else CHUNKED_BODY_MAX

def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        timeout = PEER_STALL_S
        protocol_version = "HTTP/1.0"

        record = None
        watch_done = None
        cancel_event = None
        body_read = False
        DRAIN_SECONDS = 5

        def log_message(self, fmt, *args):
            pass

        def handle_one_request(self):
            self.answer_started = False
            super().handle_one_request()
            self._drain_body()

        def send_response(self, code, message=None):
            self.answer_started = True
            super().send_response(code, message)

        def _chunked(self) -> bool:
            te = self.headers.get("Transfer-Encoding", "") or ""
            return te.split(",")[-1].strip().lower() == "chunked"

        def _read_chunked(self, limit: int, keep: bool = True, deadline: float | None = None) -> bytes:
            parts, total = [], 0
            while True:
                if deadline is not None:
                    wait = deadline - time.monotonic()
                    if wait <= 0:
                        return b"".join(parts)
                    self.connection.settimeout(wait)
                line = self.rfile.readline(1025)
                if not line.endswith(b"\n"):
                    raise BadBody(400, "malformed chunked request body")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise BadBody(400, "malformed chunk size in the request body") from None
                if size < 0:
                    raise BadBody(400, "malformed chunk size in the request body")
                if size == 0:
                    for _ in range(64):
                        trailer = self.rfile.readline(8193)
                        if trailer == b"\r\n":
                            return b"".join(parts)
                        if not trailer.endswith(b"\r\n"):
                            raise BadBody(400, "malformed or incomplete chunked request trailers")
                    raise BadBody(400, "too many chunked request trailers")
                total += size
                if total > limit:
                    self.close_connection = True
                    raise BadBody(413, f"the request body is larger than {limit >> 20} MiB")
                left = size
                while left > 0:
                    piece = self.rfile.read(min(left, 1 << 20))
                    if not piece:
                        raise BadBody(400, "the chunked request body ended early")
                    left -= len(piece)
                    if keep:
                        parts.append(piece)
                if self.rfile.read(2) != b"\r\n":
                    raise BadBody(400, "malformed chunked request body")

        def _body(self) -> bytes:
            self.body_read = True
            limit = body_limit()
            if self._chunked():
                return self._read_chunked(limit)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(LITOR_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _drain_body(self):
            headers = getattr(self, "headers", None)
            if self.body_read or headers is None:
                return
            if self._chunked():
                try:
                    self._read_chunked(body_limit(), keep=False, deadline=time.monotonic() + self.DRAIN_SECONDS)
                except (BadBody, OSError):
                    self.close_connection = True
                return
            try:
                left = int(headers.get("Content-Length", 0))
            except ValueError:
                return
            if left <= 0:
                return
            deadline = time.monotonic() + self.DRAIN_SECONDS
            try:
                while left > 0 and (wait := deadline - time.monotonic()) > 0:
                    self.connection.settimeout(wait)
                    piece = self.rfile.read1(min(left, 1 << 20))
                    if not piece:
                        break
                    left -= len(piece)
            except OSError:
                pass

        def parse_request(self):
            if not super().parse_request():
                return False
            host = self.headers.get("Host")
            if svc.api_key or host_allowed(host, svc.host_names, "*" in svc.allowed_hosts):
                return True
            print(f"[litor] refused a request for Host {host!r} from {self.client_address[0]}: not a name this server "
                  f"answers to (add it to \"allowed_hosts\" in the config or LITOR_ALLOWED_HOSTS, or set an API key)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching Litor under this "
                             f"name on purpose? Add it to \"allowed_hosts\" in the config (litor-<model>.json) or to "
                             f"the LITOR_ALLOWED_HOSTS environment variable, or set an API key (\"api_key\"), which "
                             f"turns this check off"}})
            return False

        def _foreign_page(self, body: bool = True) -> bool:
            origin = self.headers.get("Origin")
            if svc.api_key or origin is None:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                  [*svc.trusted_origins, *svc.cors_origins]):
                print(f"[litor] refused an API request from the web page {origin!r} (no API key; add its host to "
                      f"\"allowed_hosts\" or its origin to \"cors_origins\" in the config)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; set \"api_key\", "
                                 f"or add the page's host to \"allowed_hosts\" (or its origin to \"cors_origins\") "
                                 f"in the config"}})
                return True
            if body and not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def end_headers(self):

            self.send_header("Connection", "close")
            super().end_headers()

        def _watch_client(self, cancel: threading.Event) -> None:
            done = self.watch_done = threading.Event()
            self.cancel_event = cancel
            with svc.status_lock:
                svc.active_cancels.add(cancel)
            sock = self.connection

            def watch():
                while not done.wait(0.5) and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0)
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):
                        return
                    if gone and not done.is_set():
                        self._note(outcome="disconnected")
                        svc.note_client_disconnect(cancel)
                        return

            threading.Thread(target=watch, daemon=True, name="litor-client-watch").start()

        def _note(self, **values):
            if self.record is not None:
                with svc.status_lock:
                    self.record.update(values)

        def _cors(self):
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in svc.cors_origins:
                allow = "*"
            elif origin and origin in svc.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

            asked = (self.headers.get("Access-Control-Request-Headers") or "").strip()
            if not asked or not re.fullmatch(r"[A-Za-z0-9_,\-\s]{1,512}", asked):
                asked = "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta"
            self.send_header("Access-Control-Allow-Headers", asked)
            self.send_header("Access-Control-Max-Age", "600")

        def do_OPTIONS(self):

            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, code, obj, headers=None, retry_after=None):
            path = self.path.split("?")[0].rstrip("/")
            if code >= 400 and isinstance(obj.get("error"), dict) and \
                    V1_V1_ALIASES.get(path, path) in ("/v1/messages", "/v1/messages/count_tokens"):

                request_id = "req_" + (self.record["id"] if self.record is not None else uuid.uuid4().hex[:12])
                error = {**obj["error"], "type": anthropic_error_type(code, obj["error"].get("type"))}
                obj = {"type": "error", **obj, "error": error, "request_id": request_id}
                headers = {**(headers or {}), "request-id": request_id}
            if self.record is not None:
                with svc.status_lock:
                    self.record["http_status"] = code
                    raw = json.dumps(obj, ensure_ascii=False, indent=2)
                    self.record.update(response=raw[:262144], response_truncated=len(raw) > 262144)
                    for key in ("error", "usage", "timings"):
                        if key in obj:
                            self.record[key] = obj[key]
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            if retry_after is not None:
                self.send_header("Retry-After", str(retry_after))
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if key_matches(given, svc.api_key):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def _authorized_telemetry(self) -> bool:
            if not svc.api_key and not svc.telemetry_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if (svc.api_key and key_matches(given, svc.api_key)) or \
                    (svc.telemetry_key and key_matches(given, svc.telemetry_key)):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong telemetry key"}})
            return False

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/v1/") and self._foreign_page(body=False):
                return
            if path.startswith("/tool-media/"):
                if not self._authorized():
                    return
                name = path[len("/tool-media/"):]
                hub = svc.mcp
                if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp)", name) or not hub or not hub.media_dir:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                file = Path(hub.media_dir) / name
                if not file.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}[file.suffix])
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/fonts/"):

                name = path[len("/fonts/"):]
                f = ROOT / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            sub = web_subtree_file(path)
            if path.startswith(("/web/locales/", "/web/vendor/")):

                if sub is None:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = sub[0].read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", sub[1])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):

                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml"}
                f = ROOT / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path == "/metrics":
                from server import prometheus
                if prometheus.wants_prometheus(self.headers.get("Accept", ""), urlsplit(self.path).query):
                    if self._authorized():
                        body = prometheus.render(svc.metrics(), svc.latencies.snapshot()).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", prometheus.CONTENT_TYPE)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    return
                if self._authorized():

                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/v1/telemetry":
                if self._authorized_telemetry():
                    from litor_cli.client import normalize_legacy
                    snapshot = normalize_legacy(svc.metrics(), svc.v1_status())
                    snapshot["source"] = "server-v1"
                    snapshot["work"]["slots_requested"] = getattr(svc, "requested_slots", None)

                    replica_engines = (getattr(svc.engine, "engines", None)
                                       if hasattr(svc.engine, "replica_view") else None)
                    if replica_engines:
                        groups, live_slots, replica_by_slot = [], [], []
                        group_base = 0
                        all_batched = True
                        for replica, child in enumerate(replica_engines):
                            count = int(getattr(child, "batch", 0) or 0)
                            all_batched = all_batched and count > 0
                            count = max(1, count)
                            child_groups = getattr(child, "slot_group", [])
                            child_live = getattr(child, "slot_live", [])
                            for local in range(count):
                                group = child_groups[local] if local < len(child_groups) else None
                                groups.append(group_base + group if type(group) is int and group >= 0 else None)
                                live_slots.append(child_live[local] if local < len(child_live) else None)
                                replica_by_slot.append(replica)
                            group_base += int(getattr(child, "slot_groups", 0) or 0)
                        snapshot["work"]["groups"] = group_base if all_batched and group_base > 0 else None
                    else:
                        groups = getattr(svc.engine, "slot_group", [])
                        live_slots = getattr(svc.engine, "slot_live", [])
                        replica_by_slot = []
                    for slot in snapshot["work"]["slots"]:
                        i = slot.get("slot")
                        if type(i) is int and 0 <= i < len(groups):
                            slot["group"] = groups[i]
                        if type(i) is int and 0 <= i < len(replica_by_slot):
                            slot["replica"] = replica_by_slot[i]
                        if type(i) is int and 0 <= i < len(live_slots) and live_slots[i]:
                            slot["request_id"] = live_slots[i].get("request_id")
                    slot_by_id = {slot.get("request_id"): slot for slot in snapshot["work"]["slots"]
                                  if slot.get("request_id")}
                    with svc.status_lock:
                        active = list(svc.terminal_requests.values())
                        snapshot["activity"] = {"last_seq": svc.terminal_event_seq,
                                                "events": list(svc.terminal_events)[-32:]}
                        draining = svc.draining
                        admission_reserved = svc.admission_reserved
                        admission_rejected = svc.admission_rejected
                        queue_timeouts = svc.queue_timeouts
                        client_disconnect_cancels = svc.client_disconnect_cancels
                        in_flight_tokens = (sum(max(0, int(st.get("generated") or 0))
                                                for st, _ in svc.live_reqs.values())
                                            if svc.live_reqs else
                                            max(0, int(svc.status.get("generated") or 0))
                                            if svc.status.get("busy") else 0)
                        output_counter = int(svc.totals.get("output_tokens") or 0) + in_flight_tokens
                    snapshot["instance"]["id"] = svc.instance_id
                    snapshot["instance"]["state"] = "draining" if draining else "ready"
                    if getattr(svc, "launch_attestation", None) is not None:
                        snapshot["instance"]["launch_attestation"] = svc.launch_attestation
                    snapshot["rates"]["output_tokens_server_counter"] = output_counter
                    snapshot["work"]["requests_omitted"] = max(0, len(active) - 50)
                    snapshot["work"].update(max_queue=svc.max_queue, queue_timeout_s=svc.queue_timeout_s,
                                            queue_timeouts=queue_timeouts,
                                            client_disconnect_cancels=client_disconnect_cancels,
                                            admission_limit=svc.admission_limit(),
                                            admission_reserved=admission_reserved,
                                            admission_rejected=admission_rejected,
                                            oldest_queue_s=max((max(0, time.time() - row["queued_at"])
                                                                for row in active if row["state"] in ("queued", "waiting")),
                                                               default=0))
                    snapshot["work"]["requests"] = [
                        {**row, "state": slot_by_id[row["id"]]["state"] if row["id"] in slot_by_id else row["state"],
                         "slot": slot_by_id[row["id"]]["slot"] if row["id"] in slot_by_id else None,
                         "group": slot_by_id[row["id"]]["group"] if row["id"] in slot_by_id else None,
                         "replica": slot_by_id[row["id"]]["replica"] if row["id"] in slot_by_id else row.get("replica"),
                         "generated": slot_by_id[row["id"]].get("generated") if row["id"] in slot_by_id else None,
                         "prompt_read": slot_by_id[row["id"]].get("prompt_read") if row["id"] in slot_by_id else None}
                        for row in active[:50]]
                    snapshot["quality"]["request_correlation"] = "reported"
                    batch_sample = (getattr(svc.engine, "terminal_batch_sample", None)
                                    if svc.loaded() and not replica_engines else None)
                    if replica_engines:
                        replica_batches = []
                        for replica, child in enumerate(replica_engines[:16]):
                            row = {"replica": replica}
                            sample = (getattr(child, "terminal_batch_sample", None)
                                      if child.alive() else None)
                            if sample:
                                row.update(batch_sample_windows=sample["windows"],
                                           batch_sample_rows=sample["processed_rows"],
                                           batch_sample_active_rows=sample["active_rows"],
                                           batch_sample_span_s=sample["elapsed_ms"] / 1000.0,
                                           batch_sample_age_s=max(0.0, time.monotonic() -
                                                                  sample["observed_monotonic"]))
                            replica_batches.append(row)
                        snapshot["work"]["replica_batches"] = replica_batches
                    if batch_sample:
                        windows = batch_sample["windows"]
                        snapshot["work"].update(effective_rows_window=batch_sample["processed_rows"] / windows,
                                                batch_active_rows_window=batch_sample["active_rows"] / windows,
                                                batch_sample_windows=windows,
                                                batch_sample_rows=batch_sample["processed_rows"],
                                                batch_sample_active_rows=batch_sample["active_rows"],
                                                batch_sample_span_s=batch_sample["elapsed_ms"] / 1000.0,
                                                batch_sample_age_s=max(0.0, time.monotonic() -
                                                                       batch_sample["observed_monotonic"]))
                        snapshot["quality"]["batch_window_rows"] = "measured"
                        snapshot["quality"]["batch_window_source"] = "engine_bstat"
                    stage_sample = (getattr(svc.engine, "terminal_stage_sample", None)
                                    if svc.loaded() and not replica_engines else None)
                    if replica_engines:
                        replica_stage_samples = []
                        for replica, child in enumerate(replica_engines[:16]):
                            row = {"replica": replica}
                            sample = (getattr(child, "terminal_stage_sample", None)
                                      if child.alive() else None)
                            if sample:
                                row.update(stage_sample_elapsed_us=sample["elapsed_us"],
                                           stage_in_flight_us=sample["in_flight_us"],
                                           stage_sample_age_s=max(0.0, time.monotonic() -
                                                                  sample["observed_monotonic"]))
                            replica_stage_samples.append(row)
                        snapshot["work"]["replica_stage_samples"] = replica_stage_samples
                    if stage_sample:
                        snapshot["work"].update(stage_sample_elapsed_us=stage_sample["elapsed_us"],
                                                stage_in_flight_us=stage_sample["in_flight_us"],
                                                stage_sample_age_s=max(0.0, time.monotonic() -
                                                                       stage_sample["observed_monotonic"]))
                        snapshot["quality"]["stage_in_flight_source"] = "engine_pstat_host_span"
                    indices = list(getattr(svc, "gpu_indices", []) or [])
                    visibility = list(getattr(svc, "terminal_visibility_order", []) or [])
                    reported = (list(getattr(svc.engine, "terminal_stages", []) or [])
                                if svc.loaded() and not replica_engines else [])
                    stages = [{**stage, "device_index":
                               visibility[stage["engine_ordinal"]]
                               if stage["engine_ordinal"] < len(visibility) else None}
                              for stage in reported]
                    snapshot["topology"]["selected_devices"] = indices if replica_engines else visibility or indices
                    replica_devices = getattr(svc, "replica_gpu_groups", []) if replica_engines else []
                    snapshot["topology"]["replica_devices"] = [
                        {"replica": i, "devices": list(devices)}
                        for i, devices in enumerate(replica_devices[:16])]
                    replica_stages = []
                    for replica, child in enumerate((replica_engines or [])[:16]):
                        child_reported = (list(getattr(child, "terminal_stages", []) or [])
                                          if child.alive() else [])
                        spawn = getattr(child, "spawn", None)
                        child_env = spawn[4] if isinstance(spawn, tuple) and len(spawn) > 4 else None
                        child_visibility = visible_device_order(child_env, getattr(svc, "backend", None))
                        configured_cards = (set(replica_devices[replica])
                                            if replica < len(replica_devices) else set())
                        child_stages = []
                        for stage in child_reported:
                            ordinal = stage["engine_ordinal"]
                            card = (child_visibility[ordinal]
                                    if type(ordinal) is int and 0 <= ordinal < len(child_visibility) else None)
                            child_stages.append({**stage, "device_index": card if card in configured_cards else None})
                        replica_stages.append({"replica": replica, "stages": child_stages})
                    snapshot["topology"]["replica_stages"] = replica_stages
                    snapshot["topology"]["mode"] = ("layer split (engine reported)" if stages else
                                                     getattr(svc, "terminal_topology_mode", None))
                    snapshot["topology"]["configured_split"] = getattr(svc, "terminal_configured_split", None)
                    snapshot["topology"]["stages"] = stages
                    snapshot["topology"]["resolved"] = bool(stages) and all(
                        stage["device_index"] is not None for stage in stages)
                    snapshot["topology"]["source"] = "engine_start_log" if stages else None
                    snapshot["quality"]["placement"] = ("reported" if snapshot["topology"]["resolved"] else
                                                         "partial" if stages else "unavailable")
                    present = {d.get("index") for d in snapshot["devices"]}
                    for index in indices:
                        if index not in present:
                            snapshot["devices"].append({"index": index, "name": None, "mem_used": None,
                                                        "mem_total": None, "util": None, "temp": None, "power": None})
                    self._json(200, snapshot)
                return
            if path == "/api/requests" and svc.api_monitor:
                if self._authorized():
                    request_id = parse_qs(urlsplit(self.path).query).get("id", [None])[0]
                    records = svc.request_records(request_id)
                    self._json(404 if records is None else 200,
                               {"error": {"message": "request no longer retained"}} if records is None else
                               records if request_id else {"requests": records, "retention": 100, "persistent": False,
                                                          "loaded": svc.loaded(), "auto_load": hasattr(svc.engine, "restart")})
                return
            if path == "/api/expert-heat":
                if self._authorized():
                    try:
                        cfg = runconfig.load(svc.config_path) if svc.config_path else None
                    except (OSError, ValueError):
                        cfg = None
                    self._json(*expert_heat.view(cfg))
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/config":
                if self._authorized():
                    self._config_get()
                return
            if path == "/litor/swaps":
                if self._authorized():
                    try:
                        self._json(200, svc.swaps())
                    except ValueError as e:
                        self._json(404, {"error": {"message": str(e)}})
                return
            if path == "/litor/models":
                if self._authorized():
                    found = svc.catalog.models() if svc.catalog is not None else []
                    self._json(200, {"current": svc.model, "models": [
                        {"id": m.id, "file": m.path.name, "folder": str(m.path.parent), "size": m.size,
                         "arch": m.arch, "kind": getattr(m, "kind", "chat"), "why": m.why}
                        for m in found if m.size >= 100 << 20 or m.id == svc.model]})
                return
            if path == "/mcp":

                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "/api/runtime":
                if self._authorized():
                    self._json(200, svc.runtime_state())
                return
            if path == "/api/model-dirs":
                if self._authorized():
                    self._json(200, svc.model_dirs_state())
                return
            if path == "/api/update":
                if self._authorized():
                    qs = parse_qs(urlsplit(self.path).query)
                    force = qs.get("force", ["0"])[0] in ("1", "true", "yes")
                    self._json(200, svc.update_state(force=force))
                return
            if path == "/api/stats":
                if self._authorized():
                    self._json(200, svc.stats_state())
                return
            if path == "/api/jobs":
                if self._authorized():
                    self._json(200, {"jobs": svc.jobs.list_jobs()})
                return
            if path.startswith("/api/jobs/") and path.endswith("/events"):
                if self._authorized():
                    jid = unquote(path[len("/api/jobs/"):-len("/events")]).strip("/")
                    job = svc.jobs.get(jid)
                    if job is None:
                        self._json(404, {"error": {"message": "job not found"}})
                        return
                    qs = parse_qs(urlsplit(self.path).query)
                    try:
                        after = int((qs.get("after") or ["0"])[0])
                    except ValueError:
                        after = 0
                    self._sse()
                    try:
                        with job.cv:
                            if after <= 0 or (job.events and after < job.events[0][0] - 1):
                                snap = job.snapshot_locked()
                                cursor = snap["seq"]
                                done = snap["status"] != "running"
                            else:
                                snap = None
                                cursor = after
                                done = False
                        if snap is not None:
                            self.wfile.write(b"data: " + json.dumps(snap, ensure_ascii=False).encode() + b"\n\n")
                            self.wfile.flush()
                        if done:
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                            return
                        while True:
                            with job.cv:
                                pending = [(s, ev) for s, ev in job.events if s > cursor]
                                if not pending and job.status == "running":
                                    job.cv.wait(timeout=10.0)
                                    pending = [(s, ev) for s, ev in job.events if s > cursor]
                                finished = job.status != "running"
                            if not pending:
                                if finished:
                                    break
                                self.wfile.write(b": keep-alive\n\n")
                                self.wfile.flush()
                                continue
                            for s, ev in pending:
                                cursor = s
                                payload = {**ev, "seq": s}
                                self.wfile.write(b"data: " + json.dumps(payload, ensure_ascii=False).encode() + b"\n\n")
                            self.wfile.flush()
                            if finished and any(ev.get("type") == "done" for _, ev in pending):
                                break
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        return
                return
            if path.startswith("/api/sessions/"):
                if self._authorized():
                    sid = unquote(path[len("/api/sessions/"):]).strip()
                    p = ROOT / "data" / "sessions" / f"{_safe_session_name(sid)}.jsonl"
                    if not p.is_file():
                        self._json(404, {"error": {"message": "session not found"}})
                    else:
                        rows = []
                        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                            if ln.strip():
                                try:
                                    rows.append(json.loads(ln))
                                except ValueError:
                                    pass
                        self._json(200, {"session_id": sid, "turns": rows})
                return
            if path == "/api/search/config":
                if self._authorized():
                    from server import websearch
                    self._json(200, websearch.public_config(websearch.load_config(svc.search_config_path())))
                return
            if path == "/api/embed/status":
                if self._authorized():
                    self._json(200, svc.get_embedder().status())
                return
            if path == "/api/hf/search":
                if self._authorized():
                    from server import hf_hub
                    qs = parse_qs(urlsplit(self.path).query)
                    q = (qs.get("q") or [""])[0]
                    sort = (qs.get("sort") or ["trending"])[0]
                    preset = (qs.get("preset") or ["recommended"])[0]
                    try:
                        lim = int((qs.get("limit") or ["24"])[0])
                    except ValueError:
                        lim = 24
                    try:
                        res = hf_hub.search_models(q, sort=sort, preset=preset, limit=lim,
                                                   installed_files=set(svc.installed_gguf_map()))
                        self._json(200, res)
                    except Exception as e:
                        self._json(502, {"error": {"type": "server_error", "message": f"Hugging Face API error: {e}"}})
                return
            if path == "/api/hf/model":
                if self._authorized():
                    from server import hf_hub
                    qs = parse_qs(urlsplit(self.path).query)
                    repo = (qs.get("repo") or [""])[0]
                    try:
                        res = hf_hub.model_detail(repo, installed_map=svc.installed_gguf_map())
                        self._json(200, res)
                    except ValueError as e:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                    except Exception as e:
                        self._json(502, {"error": {"type": "server_error", "message": f"Hugging Face API error: {e}"}})
                return
            if path == "/api/hf/downloads":
                if self._authorized():
                    self._json(200, svc.get_hub_downloader().status())
                return
            if path.startswith("/api/preview/"):
                pid = path[len("/api/preview/"):].strip("/")
                raw = get_preview_html(pid) if pid and "/" not in pid else None
                if raw is None:
                    self._json(404, {"error": {"message": "preview not found or expired"}})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Security-Policy", PREVIEW_CSP)
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/panel":
                if self._authorized():
                    qs = parse_qs(urlsplit(self.path).query)
                    all_reqs = qs.get("all", ["0"])[0] in ("1", "true", "yes")
                    self._json(200, {
                        "metrics": svc.metrics(all_requests=all_reqs),
                        "runtime": svc.runtime_state(),
                        "status": svc.v1_status(),
                        "update": svc.update_state(),
                    })
                return
            if path in ("", "/full") or (path == "/api-monitor" and svc.api_monitor):
                body = (ROOT / "web" / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Security-Policy", PAGE_CSP)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/health", "/api/health"):
                self._json(200, {"status": "ok", "max_context": svc.reported_ctx(), "model": svc.model,
                                 "images": svc.vision is not None, "api_key": bool(svc.api_key),
                                 "image_generation": svc.images is not None,
                                 "embeddings": True,
                                 "loaded": svc.loaded(), "service": "litor"})
            elif path.startswith("/v1/images/files/"):
                if not self._authorized():
                    return
                f = svc.images.file(path[len("/v1/images/files/"):]) if svc.images is not None else None
                if f is None:
                    self._json(404, {"error": {"message": "not found (the server keeps the newest images only)"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/status":
                if not self._authorized():
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                self._json(200, s)
            elif path in ("/v1/models", "/models") or path.startswith(("/v1/models/", "/models/")):
                if self._authorized():
                    loaded = svc.loaded()
                    ctx = svc.reported_ctx()

                    model = {"id": svc.model, "object": "model", "status": {"value": "loaded"},
                             "max_model_len": ctx, "context_length": ctx, "max_context_length": ctx, "meta": {"n_ctx": ctx},
                             "architecture": {"input_modalities": ["text", "image"] if svc.vision is not None else ["text"],
                                              "output_modalities": ["text"]}}
                    if not loaded and (svc.idle_unload_s or getattr(svc.engine, "unloaded", False)):
                        model["status"] = {"value": "unloaded"}
                        loaded = True
                    if svc.aliases:
                        model["aliases"] = list(svc.aliases)
                    data = [model, *({**model, "id": x, "alias_of": svc.model} for x in svc.aliases)]
                    data = data if loaded else []
                    if svc.images is not None:
                        data.append({"id": svc.images.model, "object": "model", "status": {"value": "loaded"},
                                     "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]}})
                    found = svc.catalog.models() if svc.catalog is not None else []
                    emb_loaded_id = svc.embedder._model_id if (svc.embedder is not None and svc.embedder.loaded()) else None
                    for m in found:
                        if m.why or m.id in svc.model_names():
                            continue
                        if getattr(m, "kind", "chat") == "embed":
                            data.append({
                                "id": m.id,
                                "object": "model",
                                "status": {"value": "loaded" if emb_loaded_id == m.id else "unloaded"},
                                "architecture": {
                                    "input_modalities": ["text", "image", "video"],
                                    "output_modalities": ["embedding"],
                                },
                                "meta": {"path": str(m.path), "size": m.size, "arch": m.arch, "dim": m.embd or 1024},
                            })
                        else:
                            data.append({
                                "id": m.id,
                                "object": "model",
                                "status": {"value": "unloaded"},
                                "meta": {"path": str(m.path), "size": m.size, "mtp": m.mtp},
                            })
                    if path in ("/v1/models", "/models"):
                        self._json(200, {"object": "list", "data": data,
                                         "unsupported": [{"id": m.id, "path": str(m.path), "why": m.why}
                                                         for m in found if m.why]})
                    else:
                        head = "/v1/models/" if path.startswith("/v1/models/") else "/models/"
                        asked = unquote(path[len(head):])
                        item = next((m for m in data if m["id"] == asked), None)
                        if item is None:
                            self._json(404, {"error": {"message": f"The model '{asked}' does not exist",
                                                       "type": "invalid_request_error", "param": "model",
                                                       "code": "model_not_found"}})
                        else:
                            self._json(200, item)
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))

                        in_use = int(svc.status.get("prompt_tokens") or 0)
                    if getattr(svc.engine, "batch", 0) and hasattr(svc.engine, "slots_view"):

                        n_ctx = svc.reported_ctx()
                        slots = [{"id": s["slot"], "n_ctx": n_ctx, "is_processing": s["state"] != "idle",
                                  "n_prompt_tokens": int(s.get("prompt_tokens") or s.get("held_tokens") or 0)}
                                 for s in svc.engine.slots_view()]
                    else:
                        slots = [{"id": 0, "n_ctx": svc.reported_ctx(), "is_processing": busy,
                                  "n_prompt_tokens": in_use}]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                self._post()
            except BadBody as e:
                self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})

        def _post(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")
            path = V1_V1_ALIASES.get(path, path)
            if path.startswith("/v1/") and self._foreign_page():
                return
            if path == "/settings":
                self._settings()
                return
            if path == "/config":
                self._config_post()
                return
            if path in ("/unload", "/load", "/api/runtime", "/api/model-dirs", "/api/update", "/api/hf/delete") and not self._control_body():
                return

            if path in ("/unload", "/load", "/api/runtime", "/api/model-dirs", "/api/update", "/api/hf/delete") and not self._own_page("the runtime can be changed"):
                return

            if path == "/api/hf/delete":
                try:
                    body = json.loads(getattr(self, "control", b"") or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    res = svc.delete_model(str(body.get("id") or ""))
                    self._json(200, res)
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                except FileNotFoundError as e:
                    self._json(404, {"error": {"type": "not_found_error", "message": str(e)}})
                except GpuBusy as e:
                    self._json(409, {"error": {"type": "conflict_error", "message": str(e)}})
                except OSError as e:
                    self._json(500, {"error": {"type": "server_error", "message": str(e)}})
                return

            if path == "/api/update":
                try:
                    body = json.loads(getattr(self, "control", b"") or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    res = svc.handle_update_action(body)
                    self._json(200, res)
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                except (GpuBusy, EngineStarting, EngineDied, EngineStuck) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                except OSError as e:
                    self._json(500, {"error": {"type": "server_error", "message": str(e)}})
                return

            if path == "/api/model-dirs":
                try:
                    body = json.loads(getattr(self, "control", b"") or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    res = svc.update_model_dirs(body.get("action"), body.get("path"), body.get("dirs"))
                    self._json(200, res)
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                except OSError as e:
                    self._json(500, {"error": {"type": "server_error", "message": str(e)}})
                return

            if path == "/api/runtime":
                try:
                    body = json.loads(getattr(self, "control", b"") or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    res = svc.apply_runtime(
                        body.get("model"),
                        body.get("profile"),
                        body.get("ctx"),
                        body.get("parallel"),
                        body.get("turbo"),
                        body.get("kv_mode"),
                    )
                    self._json(200, res)
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                except (GpuBusy, EngineStarting, EngineDied, EngineStuck) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                except OSError as e:
                    self._json(500, {"error": {"type": "server_error", "message": str(e)}})
                return

            if path == "/api/search/config":
                if not self._own_page("search settings can be changed"):
                    return
                try:
                    from server import websearch
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    cfg = websearch.save_config(svc.search_config_path(), body)
                    self._json(200, websearch.public_config(cfg))
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return

            if path == "/api/search":
                if not self._own_page("web search can be run"):
                    return
                try:
                    from server import websearch
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    cfg = websearch.load_config(svc.search_config_path())
                    res = websearch.search(
                        str(body.get("query") or ""),
                        cfg,
                        provider=body.get("provider"),
                        max_results=body.get("max_results"),
                        fetch_pages=body.get("fetch_pages"),
                    )
                    self._json(200, res)
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return

            if path == "/api/context":
                if not self._own_page("context usage can be inspected"):
                    return
                try:
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    self._json(200, svc.count_chat_context(body))
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return

            if path == "/api/preview":
                if not self._own_page("HTML previews can be created"):
                    return
                try:
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    pid = store_preview_html(body.get("html"))
                    self._json(200, {"id": pid, "url": f"api/preview/{pid}"})
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return

            if path == "/api/embed/load":
                if not self._own_page("the embedding model can be loaded"):
                    return
                try:
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    self._json(200, svc.get_embedder().load(body.get("model")))
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                except (RuntimeError, OSError) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return

            if path == "/api/embed/unload":
                if not self._own_page("the embedding model can be unloaded"):
                    return
                self._json(200, svc.get_embedder().unload())
                return

            if path == "/api/embed/download":
                if not self._own_page("an embedding model can be downloaded"):
                    return
                try:
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    self._json(200, svc.get_embedder().start_download(str(body.get("id") or "")))
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return

            if path == "/api/embed/score":
                if not self._own_page("embeddings can be scored"):
                    return
                try:
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    res = svc.get_embedder().score(
                        body.get("queries"),
                        body.get("candidates"),
                        model_id=body.get("model"),
                        image_size=body.get("image_size", 448),
                        include_vectors=bool(body.get("include_vectors")),
                    )
                    self._json(200, res)
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                except (RuntimeError, OSError) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return

            if path == "/api/embed/catalog_chats":
                if not self._own_page("chats can be categorized"):
                    return
                try:
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    res = svc.get_embedder().catalog_chats(
                        body.get("chats"),
                        categories=body.get("categories"),
                        model_id=body.get("model"),
                    )
                    self._json(200, res)
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                except (RuntimeError, OSError) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return

            if path == "/api/embed/search_chats":
                if not self._own_page("chats can be searched"):
                    return
                try:
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    res = svc.get_embedder().search_chats(
                        str(body.get("query") or ""),
                        body.get("chats"),
                        model_id=body.get("model"),
                    )
                    self._json(200, res)
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                except (RuntimeError, OSError) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return

            if path == "/api/hf/download":
                if not self._own_page("models can be downloaded"):
                    return
                try:
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    job = svc.get_hub_downloader().start(
                        str(body.get("repo") or ""),
                        str(body.get("path") or ""),
                        str(body.get("url") or ""),
                        kind=str(body.get("kind") or "chat"),
                    )
                    self._json(200, job)
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return

            if path == "/api/hf/cancel":
                if not self._own_page("downloads can be cancelled"):
                    return
                try:
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    job = svc.get_hub_downloader().cancel(str(body.get("id") or ""))
                    self._json(200, job)
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return

            if path == "/api/jobs/start":
                if not self._own_page("a chat job can be started"):
                    return
                try:
                    body = json.loads(self._body() or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected JSON object")
                    chat_id = body.get("chat_id") or self.headers.get("X-Litor-Session") or ""
                    req_obj = body.get("request") if isinstance(body.get("request"), dict) else body
                    job = svc.jobs.start(svc, chat_id, req_obj, self._no_local_images)
                    self._json(200, {"job_id": job.job_id, "chat_id": job.chat_id})
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                except GpuBusy as e:
                    self._json(409, {"error": {"type": "conflict_error", "message": str(e)}})
                except (EngineStarting, EngineDied, EngineStuck) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return

            if path.startswith("/api/jobs/") and path.endswith("/stop"):
                if not self._own_page("a chat job can be stopped"):
                    return
                jid = unquote(path[len("/api/jobs/"):-len("/stop")]).strip("/")
                ok = svc.jobs.stop(jid)
                self._json(200 if ok else 404, {"ok": ok, "job_id": jid})
                return

            if path.startswith("/slots/") and not self._own_page("conversations can be saved or restored"):
                return
            if path == "/unload":
                try:
                    wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                         svc.UNLOAD_WAIT_S)
                    r = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":
                try:
                    body = json.loads(getattr(self, "control", b"") or b"{}")
                    svc.load(body.get("model") if isinstance(body, dict) else None, explicit=True)
                    self._json(200, {"status": "loaded", "model": svc.model})
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                except (GpuBusy, EngineStarting) as e:
                    ra = getattr(e, "retry_after", None)
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                               headers={"Retry-After": int(ra)} if ra else None)
                except EngineDied as e:
                    self._json(503, {"error": {"type": "server_error", "message": died_note(e)}})
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return
            reserved = False
            try:
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    reserved = svc.reserve_inference()
                    if reserved is None:
                        error = {"type": "server_error", "code": "server_draining",
                                 "message": "this instance is draining; retry against the next instance"}
                        body = responses_error_body(error["message"], "server_error", code=error["code"]) \
                            if path == "/v1/responses" else {"error": error}
                        self._json(503, body, retry_after=1)
                        return
                    if not reserved:
                        error = {"type": "rate_limit_error", "code": "admission_full",
                                 "message": "the inference admission limit is full; retry later"}
                        body = responses_error_body(error["message"], "server_error", code=error["code"]) \
                            if path == "/v1/responses" else {"error": error}
                        self._json(429, body, retry_after=1)
                        return
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if path.startswith("/v1/responses/"):
                    self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path in ("/v1/load", "/v1/unload"):
                    if not self._own_page("the model can be loaded or unloaded"):
                        return
                    switch = path == "/v1/load" and svc.other_model(req.get("model"))
                    if req.get("model") not in (None, *svc.model_names()) and not switch:
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    if path == "/v1/unload":
                        wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                             svc.UNLOAD_WAIT_S)
                        result = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    else:
                        if not svc.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with svc.status_lock:
                                if svc.status.get("busy") or svc.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            if switch:
                                svc.switch_model(req.get("model"))
                            svc.ensure_loaded()
                            svc.last_request_at = time.time()
                        finally:
                            svc.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **svc.v1_status()})
                    return
                if path == "/v1/vram":
                    if not self._own_page("the VRAM reserve can be changed"):
                        return
                    r = req.get("reserve_mib")
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    try:
                        self._json(200, svc.vram(r))
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path == "/litor/swaps":
                    if not self._own_page("the word swaps can be changed"):
                        return
                    from server import litor_swaps
                    try:
                        self._json(200, svc.swaps(litor_swaps.check_pairs(req.get("pairs"))))
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    self.record = svc.begin_request(path, req)
                if path == "/v1/responses":
                    self._responses(req)
                elif path.startswith("/slots/"):
                    query = parse_qs(self.path.partition("?")[2])
                    try:
                        code, body = svc.slot_action(path[len("/slots/"):], (query.get("action") or [""])[0],
                                                     req.get("filename"))
                    except EngineDied as e:
                        code, body = 500, {"error": {"code": 500, "message": str(e) + "; the next request starts "
                                                     "the engine again", "type": "server_error"}}
                    self._json(code, body)
                elif path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path == "/v1/messages/count_tokens":
                    self._count_tokens(req)
                elif path == "/v1/images/generations":
                    self._images(req)
                elif path == "/v1/embeddings":
                    try:
                        res = svc.get_embedder().embed(
                            req.get("input"),
                            model_id=req.get("model"),
                            image_size=req.get("image_size", 448),
                            dimensions=req.get("dimensions"),
                            encoding_format=str(req.get("encoding_format") or "float"),
                        )
                        self._json(200, res)
                    except (RuntimeError, OSError) as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except EngineNonFinite as e:
                print(f"[litor] 503: {e}", flush=True)
                self._json(503, responses_error_body(str(e), "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": str(e)}})
            except ValueError as e:
                print(f"[litor] 400 invalid request: {e}", flush=True)
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except QueueWaitExpired as e:
                error = {"type": "rate_limit_error", "code": "queue_wait_timeout", "message": str(e)}
                self._note(error=error)
                body = responses_error_body(str(e), "server_error", code="queue_wait_timeout") \
                    if path == "/v1/responses" else {"error": error}
                self._json(429, body, retry_after=1)
            except StructuredOutputError as e:
                self._json(502, {"error": {"type": "structured_output_failed", "code": "structured_output_failed",
                                          "message": str(e)}})
            except (GpuBusy, EngineStarting) as e:
                ra = getattr(e, "retry_after", None)
                self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                           headers={"Retry-After": int(ra)} if ra else None)
            except (TypeError, KeyError, AttributeError, IndexError, UnicodeError) as e:

                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[litor] 400 malformed request ({type(e).__name__}: {e}):\n" + traceback.format_exc(),
                      flush=True)
                body = {"error": {"type": "invalid_request_error",
                                  "message": "the request is malformed"}}
                self._json(400, responses_error_body(body["error"]["message"]) if path == "/v1/responses" else body)
            except EngineDied as e:
                self._json(503, {"error": {"type": "server_error", "message": died_note(e)}})
            except EngineStuck as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

            except ClientGone:
                self._note(outcome="disconnected")
            except (ConnectionError, TimeoutError):
                self._note(outcome="disconnected")
                raise
            except BadBody:
                raise
            except Exception as e:
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[litor] 500 internal error ({type(e).__name__}: {e}):\n" + traceback.format_exc(), flush=True)
                self._note(error=f"{type(e).__name__}: {e}")
                message = "internal server error"
                self._json(500, responses_error_body(message, "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": message}})
            finally:
                if reserved:
                    svc.release_inference()
                svc.drop_embeddings()
                if self.watch_done is not None:
                    self.watch_done.set()
                if self.cancel_event is not None:
                    with svc.status_lock:
                        svc.active_cancels.discard(self.cancel_event)
                record = self.record
                if record is not None:
                    with svc.status_lock:
                        record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
                        record["finished_at"] = time.time()
                        record["state"] = "error" if record.get("error") else record.get("outcome", "completed")
                    svc.request_trace.record = None

        def _images(self, req):
            gen = svc.images
            if gen is None:
                self._json(404, {"error": {"type": "invalid_request_error", "code": "images_not_set_up",
                                           "message": "image generation is not set up on this server (run setup "
                                                      "with --images qwen-image)"}})
                return
            job = images_api.parse_request(req, gen.cfg)
            svc.last_request_at = time.time()
            cancel = threading.Event()
            self._watch_client(cancel)
            print(f"[litor] image: {job['width']}x{job['height']}, n={job['n']}, {job['steps']} steps, "
                  f"seed {job['seed']}", flush=True)
            try:
                with images_api.gpu_turn(svc, gen, job, cancel) as policy:
                    images, figures = gen.run(job, cancel)
            except images_api.ImageJobFailed as e:
                self._json(500, {"error": {"type": "server_error", "code": "image_generation_failed",
                                           "message": str(e)}})
                return
            figures["gpu_policy"] = policy
            print(f"[litor] image done in {figures['seconds']:.1f} s ({policy})", flush=True)
            host = self.headers.get("Host") or f"{self.server.server_address[0]}:{self.server.server_address[1]}"
            self._json(200, gen.response(images, job, figures, f"http://{host}"))

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model not in svc.model_names():
                self._json(404, {"error": {"message": "model not found"}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            defaults = {**model_card_sampling(svc.model_arch, True, greedy=asks_greedy(svc.shared, svc.sampling_defaults)),
                        **svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.reported_ctx(), "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "batch", 0) or 0)),
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "chat_template_caps": svc.template.caps,
                     "modalities": {"vision": svc.vision is not None}, "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded()}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "Litor " + str(version)
            self._json(200, props)

        def _control_body(self) -> bool:
            if self._chunked():
                self.body_read = True
                try:
                    self.connection.settimeout(2.0)
                    self._read_chunked(65536, keep=False)
                except BadBody as e:
                    self._json(e.status, {"error": {"message": f"control request: {e}"}})
                    return False
                except OSError:
                    self._json(400, {"error": {"message": "incomplete control request body"}})
                    return False
                return True
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": {"message": "invalid Content-Length"}})
                return False
            if not 0 <= length <= 65536:
                self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(2.0)
                self.control = self.rfile.read(length)
                complete = len(self.control) == length
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
                self.body_read = True
            if not complete:
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _own_page(self, what) -> bool:
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            if self._foreign_origin():
                self._json(403, {"error": {"message": f"{what} only from Litor's own page (or an origin in the "
                                                      f"config's trusted_origins)"}})
                return False
            return True

        def _config_get(self):
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                cfg = runconfig.load(svc.config_path)
            except (OSError, ValueError) as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be read: {e}"}})
                return
            self._json(200, runconfig.view(cfg, svc.config_path))

        def _config_post(self):
            body = self._body()
            if not self._own_page("the run config can be changed"):
                return
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                req = json.loads(body or b"{}")
                with svc.config_lock:
                    cfg = runconfig.load(svc.config_path)
                    new, changed = runconfig.apply(cfg, req.get("set") if isinstance(req, dict) else None)
                    if changed:
                        bak = runconfig.save(svc.config_path, new)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            except OSError as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be written: {e}"}})
                return
            if changed:
                print(f"[litor] the Settings view changed {', '.join(changed)} in {Path(svc.config_path).name} "
                      f"(the earlier file: {bak.name}); used from the next start", flush=True)
            self._json(200, {**runconfig.view(new, svc.config_path), "changed": changed})
        def _foreign_origin(self) -> bool:
            origin = (self.headers.get("Origin") or "").strip().rstrip("/")
            if not origin:
                return False
            if origin in svc.trusted_origins:
                return False
            scheme, sep, rest = origin.lower().partition("://")
            if not sep or scheme not in ("http", "https"):
                return True
            return rest != (self.headers.get("Host") or "").strip().lower()

        def _no_local_images(self, messages):
            if self._foreign_origin() and any(not src.startswith(("data:", "http://", "https://"))
                                              for src in images_of(messages)):
                raise ValueError("a web page of another origin cannot have a file on this computer read as an "
                                 "image: send it as a data: URL (or add the page's origin to the config's "
                                 "trusted_origins)")

        def _settings(self):

            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or "defaults" not in req:
                    self._json(400, {"error": {"type": "invalid_request_error",
                                              "message": 'the body must be {"defaults": {...}} to set them, '
                                                         'or {"defaults": null} to clear them'}})
                    return
                shared = svc.set_shared(req["defaults"])
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[litor] other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[litor] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            self._note(http_status=200)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self._cors()
            self.end_headers()

            limits = [x for x in (STREAM_WRITE_TIMEOUT_S, self.timeout) if x]
            if limits:
                try:
                    self.connection.settimeout(min(limits))
                except OSError:
                    pass

        def _capture(self, items, api):
            if self.record is None:
                return items
            return self._captured(items, api)

        def _captured(self, items, api):
            try:
                for item in items:
                    if item is not None:
                        if api == "openai":
                            delta = item["choices"][0]["delta"]
                            content, reasoning = delta.get("content", ""), delta.get("reasoning_content", "")
                            usage, timings = item.get("usage"), item.get("timings")
                        elif api == "responses":
                            kind = item["type"]
                            content = item["delta"] if kind == "response.output_text.delta" else ""
                            reasoning = item["delta"] if kind == "response.reasoning_text.delta" else ""
                            usage, timings = (item.get("response") or {}).get("usage"), None
                        else:
                            _, event = item
                            delta = event.get("delta", {})
                            content, reasoning = delta.get("text", ""), delta.get("thinking", "")
                            usage, timings = event.get("usage"), None
                        with svc.status_lock:
                            for name, value in (("output", content), ("reasoning", reasoning)):
                                if value:
                                    combined = self.record[name] + value
                                    self.record[name] = combined[:262144]
                                    self.record[name + "_truncated"] |= len(combined) > 262144
                            if usage:
                                self.record["usage"] = usage
                            if timings:
                                self.record["timings"] = timings
                    yield item
            finally:
                items.close()

        def _openai(self, req):
            sid = (self.headers.get("X-Litor-Session") or req.get("session_id") or "").strip()[:80]
            req = svc.with_shared(req, "openai")
            if sid:
                req["_litor_session"] = sid
            bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
            messages, tools, kw = openai_to_messages(req)
            require_messages(messages)
            self._no_local_images(messages)
            if tool_choice_of(req.get("tool_choice"))[0] == "none":
                tools = None
            force = svc.force_text(forced_call(req.get("tool_choice"), tools))
            messages, validator = prepare_format(req.get("response_format"), messages, with_tools=bool(tools))
            if validator is not None and req.get("litor_mcp"):
                raise ValueError("structured response_format with MCP is not supported")
            svc.load(req.get("model"))
            limit_new = token_limit(req.get("max_completion_tokens"), "max_completion_tokens")
            limit_old = token_limit(req.get("max_tokens"), "max_tokens")
            max_req = max_new = limit_new or limit_old or 0

            refuse_for_split(svc.engine, req)
            if top_logprobs(req) is not None and batch_slots_on(svc.engine) and max_req != 1:

                raise ValueError('logprobs is available with "parallel" (batch slots) only for max_tokens 1; '
                                 'run the server without "--parallel" for longer replies')
            n_vocab = len(getattr(svc.tok, "tokens", ())) or None
            if top_logprobs(req) is not None and n_vocab:

                bad = [i for i in allowed_ids(req) if i >= n_vocab]
                if bad:
                    raise ValueError(f"allowed_token_ids: {bad[0]} is outside the vocabulary "
                                     f"(0..{n_vocab - 1})")
            bias_api.validate_request(req, svc.engine, len(getattr(svc.tok, "tokens", ())) or None)
            use_mcp = req.get("litor_mcp") is True and svc.mcp is not None
            own = {t.get("name") for t in tools or [] if isinstance(t, dict)}
            if use_mcp:
                if not self._own_page("MCP tools can be used"):
                    return
                svc.mcp.wait(10)
                extra = svc.mcp.template_tools(exclude=own)
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            if force and use_mcp:
                raise ValueError("a forced tool_choice with MCP tools is not supported")
            svc.reasoning_budget(req)
            stop_strings(req)
            check_request_sampling(req)
            cancel = threading.Event()
            self._watch_client(cancel)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force, req=req, cancel=cancel)
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                               {t["name"] for t in extra}) if use_mcp else None
            chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run, force=force)
            if validator is not None:
                chunks = structured_chunks(chunks, validator)
            chunks = self._capture(chunks, "openai")
            if not req.get("stream"):
                return self._json(200, openai_collect(chunks))
            self._sse()

            stream_options = req.get("stream_options")
            split_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))
            try:
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")
                    elif split_usage and c.get("usage") is not None:
                        head = {k: v for k, v in c.items() if k != "usage"}
                        tail = {"id": c["id"], "object": c["object"], "created": c["created"], "model": c["model"],
                                "choices": [], "usage": c["usage"]}
                        for part in (head, tail):
                            self.wfile.write(b"data: " + json.dumps(part, ensure_ascii=False).encode() + b"\n\n")
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel)
                chunks.close()
            except EngineDied as e:
                self._chat_failed(died_note(e))
            except QueueWaitExpired as e:
                self._chat_failed(str(e), "rate_limit_error", "queue_wait_timeout")
            except StructuredOutputError as e:
                self._chat_failed(str(e), "structured_output_failed", "structured_output_failed")
            except ValueError as e:
                self._chat_failed(str(e))
            except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:
                self._chat_failed(str(e))
            except ClientGone:
                raise
            except Exception:
                self._chat_failed(self._stream_crashed())

        def _stream_crashed(self):
            import traceback
            print("[litor] error in a started stream:\n" + traceback.format_exc(), flush=True)
            return "the server failed while answering; the server's log has the details"

        def _chat_failed(self, message, kind="server_error", code=None):
            error = {"type": kind, **({"code": code} if code else {}), "message": message}
            self._note(error=error)
            try:
                self.wfile.write(b"data: " + json.dumps({"error": error}).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")

        def _responses_ready(self, req, events):
            if not req.get("stream"):
                return self._json(200, responses_api.collect(events))
            self._sse()
            try:
                for e in events:
                    self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                     json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")

        def _responses(self, req):
            try:
                title = (responses_api.thread_title_events(req, svc.model_for(req))
                         if svc.codex_thread_titles else None)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            if title is not None:
                return self._responses_ready(req, title)
            cancel = threading.Event()
            self._watch_client(cancel)
            try:
                ids, thinking, tools, max_new, asm, validator, req, force = self._responses_prepare(req, cancel)
            except ClientGone:
                self._note(outcome="disconnected")
                return
            except ResponsesError as e:
                return self._json(e.status, e.body())
            except ModelBusy as e:
                return self._json(409, responses_error_body(str(e), "server_error", code="model_busy"))
            except (GpuBusy, EngineStarting, EngineStuck, EngineDied) as e:
                ra = getattr(e, "retry_after", None)
                return self._json(503, responses_error_body(str(e), "server_error", code="server_error"),
                                  headers={"Retry-After": int(ra)} if ra else None)

            def check(text, finish):
                return validated_json(text, validator, finish)

            def events():
                yield from asm.start()
                done = None
                for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force):
                    if kind == "ping":
                        yield None
                    elif kind == "event":
                        yield from asm.feed(x)
                    elif kind == "done":
                        done = x
                if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                    yield from asm.finish(done, check)
                elif cancel.is_set() or (done or {}).get("finish") == "cancel":

                    if svc.draining:
                        raise ServerStopping("this instance is draining; retry against the next instance")
                    raise ClientGone()
            items = self._capture(events(), "responses")
            if not req.get("stream"):
                try:
                    result = responses_api.collect(items)
                except StructuredOutputError as e:
                    return self._json(502, responses_error_body(str(e), "server_error",
                                                                code="structured_output_failed"))
                except QueueWaitExpired as e:
                    return self._json(429, responses_error_body(str(e), "server_error",
                                                                code="queue_wait_timeout"), retry_after=1)
                except ServerStopping as e:
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_draining"),
                                      retry_after=1)
                except EngineDied as e:
                    return self._json(503, responses_error_body(died_note(e), "server_error",
                                                                code="server_error"))
                except EngineNonFinite as e:
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))
                except ValueError as e:
                    return self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                return self._json(200, result)
            self._sse()
            last = time.monotonic()

            def send(e):
                self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                 json.dumps(e, ensure_ascii=False).encode() + b"\n\n")

            try:
                for e in items:
                    if e is None:

                        if time.monotonic() - last >= 15:
                            send(asm.in_progress())
                            last = time.monotonic()
                        else:
                            self.wfile.write(b": keep-alive\n\n")
                    else:
                        send(e)
                        last = time.monotonic()
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel)
                items.close()
            except EngineDied as e:
                self._responses_failed(asm, died_note(e), "server_error", send)
            except ServerStopping as e:
                self._responses_failed(asm, str(e), "server_error", send)
            except QueueWaitExpired as e:
                self._responses_failed(asm, str(e), "queue_wait_timeout", send)
            except StructuredOutputError as e:
                self._responses_failed(asm, str(e), "structured_output_failed", send)
            except ValueError as e:
                self._responses_failed(asm, str(e), "server_error", send)
            except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:
                self._responses_failed(asm, str(e), "server_error", send)
            except ClientGone:
                raise
            except Exception:
                self._responses_failed(asm, self._stream_crashed(), "server_error", send)

        def _responses_failed(self, asm, message, code, send):
            e = asm.failed(message, code)
            self._note(error=e["response"]["error"])
            try:
                send(e)
                self.wfile.flush()
            except OSError:
                pass

        def _responses_prepare(self, req, cancel=None):
            responses_api.check_request(req)
            messages = responses_api.input_messages(req)
            tools, names, skipped = responses_api.request_tools(req)
            force = svc.force_text(forced_call(req.get("tool_choice"), tools))
            kw = responses_api.template_kwargs(req, {"reasoning_effort": svc.effort_default()})
            try:
                self._no_local_images(messages)
            except ValueError as e:
                raise ResponsesError(str(e), "input") from None
            try:
                messages, validator = prepare_format(responses_api.text_format(req), messages, with_tools=bool(tools))
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            noted = svc.__dict__.setdefault("hosted_tools_noted", set())
            if set(skipped) - noted:
                print(f"[litor] /v1/responses: left out the hosted tools {', '.join(sorted(set(skipped) - noted))} "
                      f"(this server cannot run them)", flush=True)
                noted.update(skipped)
            if req.get("max_output_tokens") is None and "max_tokens" in svc.shared:
                req = {**req, "max_output_tokens": svc.shared["max_tokens"]}
            try:
                svc.reasoning_budget(req)
            except ValueError as e:
                raise ResponsesError(str(e), "reasoning_budget_tokens") from None
            try:
                stop_strings(req)
            except ValueError as e:
                raise ResponsesError(str(e), "stop") from None
            try:
                check_request_sampling(req)
            except ValueError as e:
                raise ResponsesError(str(e), str(e).partition(":")[0]) from None
            svc.load(req.get("model"))

            shown = responses_api.prompt_tools(req, tools) if svc.codex_compaction_cache else tools
            try:
                try:
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, int(req.get("max_output_tokens") or 0), force=force,
                                                          req=req, cancel=cancel)
                except ValueError:
                    if shown is tools:
                        raise
                    shown = tools
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, int(req.get("max_output_tokens") or 0), force=force,
                                                          req=req, cancel=cancel)
            except ResponsesError:
                raise
            except ValueError as e:
                raise ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None) \
                    from None
            if svc.codex_compaction_cache:
                responses_api.prompt_made(req, shown)
            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))

            found, found_names = responses_api.client_found_tools(req)
            if tools is not None and found:
                tools = tools + [t for t in found if t["name"] not in names]
                names = {**found_names, **names}
            include = req.get("include") if isinstance(req.get("include"), list) else []
            asm = responses_api.Assembler(req, svc.model_for(req), len(ids), names,
                                          "reasoning.encrypted_content" in include, validator is not None)

            return ids, thinking, tools, max_new, asm, validator, req, force

        def _count_tokens(self, req):
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            stop_strings(req)
            check_request_sampling(req)
            self._json(200, {"input_tokens": len(svc.encode_prompt(messages, tools, kw, store=False))})

        def _anthropic(self, req):
            svc.load(req.get("model"))
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            self._no_local_images(messages)
            callable_tools, deferred = anthropic_tools(req)
            if tool_choice_of(req.get("tool_choice"))[0] == "none":
                tools = callable_tools = None
            force = svc.force_text(forced_call(req.get("tool_choice"), tools, callable_tools))
            max_new = token_limit(req.get("max_tokens"), "max_tokens") or 0
            svc.reasoning_budget(req)
            stop_strings(req)
            check_request_sampling(req)
            cancel = threading.Event()
            self._watch_client(cancel)
            try:
                ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force, req=req, cancel=cancel)
            except ContextOverflow as e:
                raise ValueError(e.anthropic_text()) from None
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            events = anthropic_events(svc, req, ids, thinking, callable_tools, max_new, cancel, force=force,
                                      deferred=deferred)
            events = self._capture(events, "anthropic")
            if not req.get("stream"):
                return self._json(200, anthropic_collect(events))
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel)
                events.close()
            except EngineDied as e:
                err = {"type": "error", "error": {"type": "api_error", "message": died_note(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except QueueWaitExpired as e:
                err = {"type": "error", "error": {"type": "rate_limit_error", "code": "queue_wait_timeout",
                                                   "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:
                self._anthropic_failed(str(e), "overloaded_error" if isinstance(e, GpuBusy) else "api_error")
            except ClientGone:
                raise
            except Exception:
                self._anthropic_failed(self._stream_crashed(), "api_error")

        def _anthropic_failed(self, message, kind):
            err = {"type": "error", "error": {"type": kind, "message": message}}
            self._note(error=err["error"])
            try:
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except OSError:
                self._note(outcome="disconnected")

    return Handler

def lan_addresses() -> list[str]:
    import socket
    first, ips = None, set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)

def host_names_for(bind_host: str, allowed_hosts=(), trusted_origins=()) -> set[str]:
    names = set(LOOPBACK_NAMES)
    bind = host_name(bind_host)
    if bind and bind not in ("0.0.0.0", "::"):
        names.add(bind)
    if bind not in LOOPBACK_NAMES:
        try:
            pc = socket.gethostname().lower()
            names.update((pc, pc + ".local"))
        except OSError:
            pass
        names.update(("host.docker.internal", *lan_addresses()))
    names.update(x for x in allowed_hosts if x != "*")
    names.update(filter(None, (host_name(o.split("://", 1)[-1]) for o in trusted_origins)))
    return names

def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    svc.host_names = host_names_for(host, svc.allowed_hosts, svc.trusted_origins)
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    httpd.svc = svc
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd

def start_engine_or_fallback(cfg: dict, exe: str, effort_end: list[str] | None, env: dict, lazy: bool, tok, *, offline: bool = False,
                             batch_telemetry=None):
    fb = cfg.get("split_fallback")
    try:
        return LitorEngine(exe, engine_args(cfg, exe) + (effort_end or []), cwd=cfg.get("cwd"), log=cfg.get("log"), env=env, lazy=lazy,
                            retry_args=mtp_retry_args(cfg, exe, effort_end), retry_vram_args=nodraft_retry_args(cfg, exe, effort_end))
    except Exception as e:
        if not isinstance(fb, dict) or not fb.get("exe"):
            raise
        msg = str(e).strip()
        why = msg.splitlines()[0][:200] if msg else type(e).__name__

        own = next((ln.split("sfnx: failed: ", 1)[1].strip() for ln in reversed(msg.splitlines()) if "sfnx: failed: " in ln), "")
        if own:
            why = own[:300]
        log = cfg.get("log")
        if log:
            try:
                os.replace(log, str(log) + ".split-engine")
            except OSError:
                pass
        print(f"[litor] The all-cards split engine could not start ({why}). Starting the normal layer split instead.", flush=True)
    cfg2 = {k: v for k, v in cfg.items() if k not in SPLIT_KEYS + ("exe", "args", "env", "layer_split", "replicas", "user_args", "drafting")}
    cfg2.update(fb)
    cfg2 = with_component_engine(cfg2)
    if engine_component.is_reference(cfg2["exe"]):
        exe2 = _component_exe(cfg2["exe"], cfg2)
    else:
        exe2 = cfg2["exe"] if os.path.isabs(cfg2["exe"]) else os.path.abspath(os.path.join(cfg2.get("cwd") or ".", cfg2["exe"]))
    env2 = child_env(cfg2, offline=offline)
    configure_batch_telemetry_env(env2, cfg2, batch_telemetry)
    effort2 = effort_end_args(cfg2, exe2, tok)
    engine = LitorEngine(exe2, engine_args(cfg2, exe2) + (effort2 or []), cwd=cfg2.get("cwd"), log=cfg2.get("log"), env=env2, lazy=lazy,
                          retry_args=mtp_retry_args(cfg2, exe2, effort2), retry_vram_args=nodraft_retry_args(cfg2, exe2, effort2))
    engine.info["split_fallback"] = True
    return engine

def start_replicas(cfg: dict, groups: list[list[int]], exe: str, effort_end: list[str], lazy: bool,
                   *, offline: bool = False):
    from server import replicas as rp
    n = len(groups)
    cpus = rp.cpu_sets(n, cfg.get("replica_cpus") is not False)
    print(f"[litor] {n} replicas on the cards {' | '.join(','.join(map(str, g)) for g in groups)}"
          f"{' (own CPU cores each)' if cpus else ''}: requests go to the least busy one, a conversation back to its own",
          flush=True)
    engines: list = [None] * n
    errors: list = []
    arena, arena_note = rp.shared_arena_plan(cfg, n)
    if arena_note:
        print(f"[litor] {arena_note}", flush=True)

    def one(i: int):
        rc = rp.replica_cfg(cfg, i, groups[i])
        if arena:
            rc["args"] = list(rc["args"]) + ["--shared-expert-arena", arena]
        try:
            engines[i] = LitorEngine(exe, engine_args(rc, exe) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                      env=child_env(rc, offline=offline), lazy=lazy, cpus=cpus[i] if cpus else None,
                                      retry_args=mtp_retry_args(rc, exe, effort_end), retry_vram_args=nodraft_retry_args(rc, exe, effort_end))
        except BaseException as e:
            errors.append((i, e))
    rc0 = rp.replica_cfg(cfg, 0, groups[0])
    warn_budget_over_ram(engine_args(rc0, announce=False) if "args" in rc0 else [])
    if os.environ.get("LITOR_REPLICA_START", "") == "serial":
        for i in range(n):
            one(i)
    else:
        ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    if errors and arena and len(errors) < n:

        failed = sorted(i for i, _ in errors)
        errors.clear()
        print(f"[litor] replica(s) {', '.join(map(str, failed))} did not start; starting again on the shared expert arena",
              flush=True)
        for i in failed:
            one(i)
    if errors:
        for e in engines:
            if e is not None:
                try:
                    e.close()
                except Exception:
                    pass
        rp.remove_arena(arena)
        i, e = errors[0]
        if arena:
            print(f"[litor] replica {i} did not start with the shared expert arena ({e}); starting every replica with "
                  "its own copy of the experts instead", flush=True)
            return start_replicas({**cfg, "replica_shared_arena": False}, groups, exe, effort_end, lazy, offline=offline)
        raise SystemExit(f"[litor] replica {i} did not start: {e}")
    load = int(cfg.get("replica_load_tokens") or rp.LOAD_TOKENS)
    eng = rp.ReplicaEngine(engines, load_tokens=load)
    if arena:
        eng.__dict__["arena_file"] = arena
        import atexit
        atexit.register(rp.remove_arena, arena)
    return eng

def start_split(cfg: dict, spec: dict, exe: str, effort_end: list[str], lazy: bool, *, offline: bool = False):
    from server import split as sp
    sp.check_cfg(cfg, spec)
    arena, arena_note = sp.arena_path(cfg, spec)
    work = sp.session_dir(spec)
    print(f"[litor] split serving: the prompt is read on card {spec['prefill_gpu']}, the answer is made on card "
          f"{spec['decode_gpu']} (prompts with {spec['min_prompt_tokens']}+ new tokens are handed over); {arena_note}",
          flush=True)
    engines = {}
    try:
        for role in ("prefill", "decode"):
            rc = sp.role_cfg(cfg, spec, role)
            if arena:
                rc["args"] = list(rc["args"]) + ["--shared-expert-arena", arena]
            if role == "prefill":
                warn_budget_over_ram(engine_args(rc, announce=False) if "args" in rc else [])
            engines[role] = LitorEngine(exe, engine_args(rc, exe) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                         env=child_env(rc, offline=offline), lazy=lazy, retry_args=mtp_retry_args(rc, exe, effort_end), retry_vram_args=nodraft_retry_args(rc, exe, effort_end))
    except BaseException:
        for e in engines.values():
            try:
                e.close()
            except Exception:
                pass
        shutil.rmtree(work, ignore_errors=True)
        raise
    return sp.SplitEngine(engines["prefill"], engines["decode"], min_tokens=spec["min_prompt_tokens"], work_dir=work,
                          arena_file=arena)

VISION_ON_DEMAND_AMD_BY_DEFAULT = False

VISION_NO_RESERVE_BY_DEFAULT = True

def vision_on_demand_by_default(cfg: dict) -> bool:
    vis = cfg.get("vision")
    if not VISION_ON_DEMAND_BY_DEFAULT or not isinstance(vis, dict) or vis.get("gpu") is not True or "elastic" in vis:
        return False
    if vis.get("cuda_device") is not None or sys.platform == "darwin":
        return False
    backend = cfg.get("backend")
    if backend not in (None, "cuda", "hip"):
        return False
    args = [str(a) for a in (cfg.get("args") or [])]
    if len(gpu_list(cfg)) > 1 or parallel_slots(cfg) or any(a in args for a in _ON_DEMAND_NOT_WITH):
        return False
    name = re.split(r"[\\/:]", str(vis.get("exe") or ""))[-1].lower()
    if backend == "hip":
        return VISION_ON_DEMAND_AMD_BY_DEFAULT and name in (vision_reader.GPU_READER, vision_reader.GPU_READER + ".exe") and bool(vis.get("cpu_exe"))
    if vision_reader.shared_memory_nvidia_host():
        return False
    return name in (vision_reader.CPU_READER, vision_reader.CPU_READER + ".exe")

def apply_vision_defaults(cfg: dict) -> dict:
    if not vision_on_demand_by_default(cfg):
        return cfg
    cfg["vision"] = {**cfg["vision"], "elastic": True}
    if VISION_NO_RESERVE_BY_DEFAULT and cfg.get("backend") != "hip" and "vram_elastic" not in cfg:
        cfg["vram_elastic"] = True
        return cfg
    args = list(cfg.get("args") or [])
    if "--vram-reserve-mib" not in args[:-1]:
        args += ["--vram-reserve-mib", str(VISION_RESERVE_MIB)]
    elif args[args.index("--vram-reserve-mib") + 1] == "700":
        args[args.index("--vram-reserve-mib") + 1] = str(VISION_RESERVE_MIB)
    cfg["args"] = args
    return cfg

def main(argv=None, *, lifecycle_event=None, interrupt_exit_code: int = 0) -> int:
    quiet_crash_env()
    limit_own_arenas()
    arm_faulthandler()
    lease = None
    try:
        from litor_ctl import runtime as _runtime
        lease = _runtime.acquire_activity_lease(shared=True)
    except Exception:
        lease = None
    last_run = lastrun.begin(os.environ.get("LITOR_RUNTIME_PROFILE")) if lastrun.wants(argv) else None
    try:
        if os.environ.get("LITOR_BLOCKING_CONSOLE") == "1":
            return _main(argv, lifecycle_event=lifecycle_event, interrupt_exit_code=interrupt_exit_code)
        from server.nonblocking_out import decoupled_console
        with decoupled_console():
            return _main(argv, lifecycle_event=lifecycle_event, interrupt_exit_code=interrupt_exit_code)
    finally:
        lastrun.end(last_run)
        if lease is not None:
            try:
                os.close(lease)
            except OSError:
                pass

def _main(argv=None, *, lifecycle_event=None, interrupt_exit_code: int = 0) -> int:
    try:
        from litor_ctl import private_files as _pf
        _pf.adopt_user_defaults()
    except Exception:
        pass
    event_sink = lifecycle_event

    def notify_lifecycle(kind: str, payload: dict) -> None:
        nonlocal event_sink
        if event_sink is None:
            return
        try:
            event_sink(kind, payload)
        except (OSError, ValueError):

            event_sink = None

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "litor"], default="mock")
    ap.add_argument("--config", help="litor engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network, :: = all IPv6 interfaces (set an API key); also \"host\" in the config")
    ap.add_argument("--script-cycle", action="store_true",
                    help="with --script given more than once: repeat the scripts by position instead of advancing "
                         "to the last one and staying there, so extra requests a harness makes (a session title, "
                         "a re-ask after a tool result) cannot shift the sequence")
    ap.add_argument("--script-delay", type=float, default=0.0,
                    help="seconds to wait between the mock engine's tokens, so a turn stays live long enough for a "
                         "client to cancel it; the mock honours cancellation between tokens")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--ready-file", help="write a JSON instance record once the API is bound and model state is known")
    ap.add_argument("--owner-fd", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--shutdown-timeout", type=float, default=None,
                    help="opt-in graceful drain deadline in seconds (0..300) before owned requests are cancelled")
    ap.add_argument("--parallel", type=int, default=None,
                    help="request this many simultaneous engine slots without changing the saved config")
    ap.add_argument("--batch-groups", default=None,
                    help="pipeline groups: auto or a positive integer, without changing the saved config")
    ap.add_argument("--max-queue", type=int, default=None,
                    help="maximum inference calls waiting beyond effective engine slots; 0 refuses overload")
    ap.add_argument("--queue-timeout", type=float, default=None,
                    help="maximum seconds waiting for the first engine turn (0.1..600; off by default)")
    ap.add_argument("--batch-telemetry", action=argparse.BooleanOptionalAction, default=None,
                    help="opt in to low-rate engine decode-window samples for /v1/telemetry")
    ap.add_argument("--offline", action="store_true",
                    help="do not fetch remote image URLs or start MCP/tool subprocesses")
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(the default; kept so older scripts keep working)")
    ap.add_argument("--no-fit-max-tokens", action="store_true",
                    help="answer 400 when prompt + max_tokens does not fit the context, like llama.cpp "
                         "(also \"fit_max_tokens\": false in the config). A prompt that alone does not fit is always 400")
    ap.add_argument("--api-key", default=os.environ.get("LITOR_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); also $LITOR_API_KEY. "
                         "Several keys: separate them with commas (key1,key2), as llama.cpp does")
    ap.add_argument("--no-api-key", action="store_true",
                    help="serve on the network without an API key (anyone who can reach the port can use the model; "
                         "also \"api_key\": \"none\" in the config). Warns once, never refuses")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); the web app's chat can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--lazy", action="store_true", help="start the API unloaded (the engine and the vision encoder start with the first request)")
    ap.add_argument("--api-monitor", action="store_true",
                    help="the API request monitor at /api-monitor: keeps the last 100 requests' prompts and answers in "
                         "memory (also \"api_monitor\": true in the config; off by default)")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help="unload the model after this many seconds without requests, so other programs (games, other "
                         "model servers) can use the VRAM; the next request loads it again (also \"idle_unload_s\" "
                         "in the config; default: never)")
    ap.add_argument("--min-free-vram-mib", type=int, default=None,
                    help="load an unloaded model only when this much VRAM is free, else answer 503 (also "
                         "\"min_free_vram_mib\" in the config; default: always load)")
    ap.add_argument("--before-load", help="a command run before the model is loaded again (e.g. to unload another "
                                          "server's model; also \"before_load\" in the config, a string or a list)")
    ap.add_argument("--slot-save-path", default=None, metavar="DIR",
                    help="enable POST /slots/0?action=save|restore {\"filename\": NAME} (llama-server's API): the "
                         "conversation the engine holds, to or from DIR/NAME (also \"slot_save_path\" in the config)")
    ap.add_argument("--replicas", type=int, default=None, metavar="N",
                    help="data-parallel replicas (opt-in): cut the \"gpu\" list into N equal groups and run one engine on "
                         "each, requests spread over them (also \"replicas\" in the config: a number, or "
                         "[{\"gpus\": [0, 1]}, {\"gpus\": [2, 3]}])")
    ap.add_argument("--split-serve", default=None, metavar="PREFILL,DECODE",
                    help="split serving (opt-in): one engine on card PREFILL reads the prompt, a second on card DECODE makes "
                         "the answer, the session handed over in RAM (also \"split_serve\" in the config: "
                         "{\"prefill_gpu\": 0, \"decode_gpu\": 1}; docs/SPLIT_SERVE.md)")
    launch_args = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(launch_args)
    if a.engine == "litor" and (_rt := rttime_limit_note()):
        print("[litor] WARNING: " + _rt, flush=True)
    global OPENS_BROWSER
    OPENS_BROWSER = bool(a.open)

    termination = "sigint"
    finished = threading.Event()

    def request_stop(reason: str):
        nonlocal termination
        termination = reason
        if threading.current_thread() is threading.main_thread():
            raise KeyboardInterrupt
        import _thread
        _thread.interrupt_main()
    lifeline.install_stop_handlers(request_stop, finished)
    if a.owner_fd is not None:
        try:
            owner_guard.start(a.owner_fd, grace=(a.shutdown_timeout or 0) + 40)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
    if a.shutdown_timeout is not None and not 0 <= a.shutdown_timeout <= 300:
        ap.error("--shutdown-timeout must be in 0..300 seconds")
    config_bytes = Path(a.config).read_bytes() if a.config else b""
    cfg = parse_config_text(config_bytes.decode("utf-8-sig"), a.config) if a.config else {}
    split_joined_args(cfg)
    from litor_ctl import retired
    _ds = retired.config_reason(cfg) if a.config else None
    if _ds:
        print(retired.server_line(_ds), flush=True)
        return 2
    if a.config and a.engine == "litor":
        cfg = apply_saved_tuning(cfg)
    attestation_key = os.environ.pop("LITOR_OWNER_ATTEST_KEY", None)
    launch_attestation = None
    if a.owner_fd is not None:
        if attestation_key is None or not re.fullmatch(r"[0-9a-f]{64}", attestation_key):
            ap.error("owned server needs a private launch attestation key")
        launch_attestation = launch_identity.attestation(bytes.fromhex(attestation_key),
                                                          config_bytes, launch_args)
    if "batch_telemetry" in cfg and type(cfg["batch_telemetry"]) is not bool:
        ap.error("batch_telemetry must be true or false")
    try:
        ready_path = ready_file.preflight(a.ready_file) if a.ready_file else None
    except ValueError as e:
        ap.error(str(e))
    max_queue = a.max_queue if a.max_queue is not None else cfg.get("max_queue")
    if max_queue is not None and (isinstance(max_queue, bool) or not isinstance(max_queue, int)
                                  or not 0 <= max_queue <= 4096):
        ap.error("--max-queue / max_queue must be a whole number in 0..4096")
    queue_timeout = a.queue_timeout if a.queue_timeout is not None else cfg.get("queue_timeout")
    if queue_timeout is not None and (isinstance(queue_timeout, bool) or not isinstance(queue_timeout, (int, float))
                                      or not math.isfinite(queue_timeout) or not 0.1 <= queue_timeout <= 600):
        ap.error("--queue-timeout / queue_timeout must be finite seconds in 0.1..600")
    if queue_timeout is not None and max_queue is None:
        ap.error("--queue-timeout requires --max-queue / max_queue to bound pending calls")
    if a.parallel is not None:
        if a.parallel < 1 or a.parallel > 1024:
            ap.error("--parallel must be in 1..1024; the engine may reduce it to the supported count")
        if parallel_flag_conflicts(cfg):
            ap.error("--parallel conflicts with an explicit --batch/--slots in the saved engine args")
        cfg["parallel"] = a.parallel
    if a.batch_groups is not None:
        if a.batch_groups != "auto" and (not a.batch_groups.isdecimal() or int(a.batch_groups) < 1):
            ap.error("--batch-groups must be auto or a positive integer")
        if not cfg or "args" not in cfg:
            ap.error("--batch-groups needs an engine config")
        if "--batch-groups" in cfg["args"]:
            ap.error("--batch-groups conflicts with the saved engine args")
        cfg["args"] = [*cfg["args"], "--batch-groups", a.batch_groups]
    lift_reasoning_effort_arg(cfg)
    if a.replicas is not None:
        cfg["replicas"] = a.replicas
    if a.split_serve is not None:
        pair = [x.strip() for x in a.split_serve.split(",")]
        if len(pair) != 2 or not all(x.isdecimal() for x in pair):
            ap.error("--split-serve takes two card numbers: PREFILL,DECODE (for example 0,1)")
        cfg["split_serve"] = {**(cfg.get("split_serve") if isinstance(cfg.get("split_serve"), dict) else {}),
                              "prefill_gpu": int(pair[0]), "decode_gpu": int(pair[1])}
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    a.host = a.host or cfg.get("host") or "127.0.0.1"
    supplied_args = argv if argv is not None else sys.argv[1:]
    if ("LITOR_API_KEY" in os.environ and not os.environ["LITOR_API_KEY"].strip()) or \
            any((x == "--api-key" and i + 1 < len(supplied_args) and not supplied_args[i + 1].strip()) or
                x.strip() == "--api-key=" for i, x in enumerate(supplied_args)):
        print("[litor] an API key was given but it is empty: set a key, or leave it out", file=sys.stderr)
        return 2
    raw_key = a.api_key or cfg.get("api_key", "")
    no_key_chosen = bool(getattr(a, "no_api_key", False)) or explicit_no_key(raw_key)
    if explicit_no_key(raw_key):
        raw_key = ""
    try:
        preflight_api_key = api_key_of(raw_key)
    except ValueError as e:
        print(f"[litor] {e}: set a key, or leave it out", file=sys.stderr)
        return 2

    try:
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError as e:
        ap.error(listen_problem(a.host, a.port, e))
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tok = ByteTokenizer()
    tcfg = {}
    tpath = Path(a.tokenizer)
    if a.engine == "litor" and not (tpath / "vocab.json").exists():
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
    if (tpath / "vocab.json").exists():
        from server import litor_tokenizer as ST
        vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        merges = (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")
        types = json.loads((tpath / "token_type.json").read_text())
        try:
            tcfg = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        try:
            tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)
        except ST.UnknownPreTokenizer as e:
            ap.error(f"the model's tokenizer ({tpath}): {e}")
    hub = hub_from_config(cfg, a.mcp_config)
    if a.offline and (hub is not None or cfg.get("before_load") or a.before_load):
        ap.error("--offline requires MCP servers and before_load commands to be disabled in this profile")
    if a.offline:

        try:
            from litor_ctl import offline as offline_policy
            blocked = offline_policy.ensure_strictly_offline(cfg)
        except ImportError:
            blocked = []
        if blocked:
            ap.error("--offline cannot be strict for this profile: " + "; ".join(blocked))
    lazy = False
    if a.engine == "litor":
        if not cfg:
            ap.error("--engine litor needs --config")
        cfg = apply_vision_defaults(with_component_engine(cfg))
        vision = None

        env = child_env(cfg, offline=a.offline)
        configure_batch_telemetry_env(env, cfg, a.batch_telemetry)
        sampling_defaults = sampling_defaults_from_config(cfg)
        if sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
            print(f"[litor] sampling defaults from the config: {pretty}", flush=True)
        lazy = a.lazy or cfg.get("lazy_load") is True
        for line in card_roles_lines(cfg):
            print(line, flush=True)
        if cfg.get("vision"):
            elastic = cfg["vision"].get("elastic") is True
            print("the vision encoder starts with the first picture (elastic) ..." if elastic else
                  "loading the vision encoder ..." if not lazy else
                  "vision encoder unloaded; it starts with the model ...", flush=True)

            vcfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                        if k in ("exe", "mmproj", "model") and isinstance(v, str) and not os.path.isabs(v) else v)
                    for k, v in cfg["vision"].items() if not (k == "exe" and engine_component.is_reference(v))}
            if engine_component.is_reference(cfg["vision"].get("exe")):
                vcfg["exe"] = _component_exe(cfg["vision"]["exe"], cfg)
            if vcfg.get("elastic") is True and layer_split_of(cfg):

                print('[litor] images: on a layer split the expert cache cannot make room for the image encoder (the '
                      'engine turns --vram-elastic off); keep its VRAM free with "--vram-reserve-mib" on the '
                      "encoder's GPU, or the first picture may not get it", flush=True)
            vision = Vision(vcfg, log=appendlog.open_append(cfg["log"]) if cfg.get("log") else None,
                            env=vision_env(cfg, env), lazy=lazy)
        print("model unloaded; the first request loads it ..." if lazy else
              "loading the model (the first start takes a minute or two) ...", flush=True)
        warn_budget_over_ram(engine_args(cfg, announce=False) if "args" in cfg else [])
        note = card_note(cfg, env)
        if note:
            print(note, flush=True)
        arch_line = engine_arch_note(cfg)
        if arch_line:
            print(arch_line, flush=True)
        igpu_line = igpu_split_warning(cfg)
        if igpu_line:
            print(igpu_line, flush=True)
        if layer_split_of(cfg):
            try:
                split = layer_split_value(cfg)
            except ValueError as e:
                raise SystemExit(f"[litor] config {e}")
            print(f"[litor] layer split across GPUs {gpu_list(cfg)} ({split})", flush=True)
        elif len(gpu_list(cfg)) > 1:
            print(f"[litor] GPUs {gpu_list(cfg)}: the later card(s) serve as the peer expert tier (--peer-device)",
                  flush=True)

        if engine_component.is_reference(cfg["exe"]):
            exe = _component_exe(cfg["exe"], cfg)
        else:
            exe = cfg["exe"] if os.path.isabs(cfg["exe"]) else os.path.abspath(os.path.join(cfg.get("cwd") or ".", cfg["exe"]))
        try:
            silence = engine_silence_s(cfg)
            apply_ready_timeout(cfg)
        except ValueError as e:
            raise SystemExit(f"[litor] config {e}")
        try:
            effort_end = effort_end_args(cfg, exe, tok)
        except ValueError as e:
            raise SystemExit(f"[litor] config {e}")
        from server import replicas as rp
        try:
            groups = rp.gpu_groups(cfg)
        except rp.ReplicaConfigError as e:
            raise SystemExit(f"[litor] config {e}")
        from server import split as split_mod
        try:
            split = split_mod.split_spec(cfg)
            if split:
                split_mod.check_cfg(cfg, split)
        except split_mod.SplitConfigError as e:
            raise SystemExit(f"[litor] config {e}")
        if groups:
            engine = start_replicas(cfg, groups, exe, effort_end or [], lazy, offline=a.offline)
        elif split:
            engine = start_split(cfg, split, exe, effort_end or [], lazy, offline=a.offline)
        else:
            engine = start_engine_or_fallback(cfg, exe, effort_end, env, lazy, tok, offline=a.offline, batch_telemetry=a.batch_telemetry)
        engine.silence_s = silence
        warn_tight_ram(engine.info.get("arena_mib"))
        note = desktop_vram_note(cfg.get("backend"), engine.info.get("vram_free_mib"), engine.spawn[1],
                                 linux_desktop()) if not groups and not split else None
        if note:
            print(note, flush=True)
    else:
        effort_end = None
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."],
            cycle=getattr(a, "script_cycle", False),
            delay_s=getattr(a, "script_delay", 0.0) or 0.0), None, {}

    svc = Service(engine, tok, template_of(tpath, cfg.get("arch") if a.engine == "litor" else None),
                  model_name=default_model_name(cfg), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=a.fit_max_tokens or (not a.no_fit_max_tokens and cfg.get("fit_max_tokens") is not False))
    svc.launch_attestation = launch_attestation
    svc.offline = a.offline
    svc.max_queue = max_queue
    svc.queue_timeout_s = float(queue_timeout) if queue_timeout is not None else None
    if a.engine == "litor":
        svc.model_arch = cfg.get("arch") or "qwen4exp"
        svc.set_family("inkling2" if svc.model_arch in ("inkling2", "inkling2_loop") else None)
        requested = cfg.get("parallel")
        if requested is None:
            args = cfg.get("args", [])
            for flag in ("--batch", "--slots"):
                if flag in args and args.index(flag) + 1 < len(args):
                    try:
                        requested = int(args[args.index(flag) + 1])
                    except ValueError:
                        pass
        per_replica = requested if isinstance(requested, int) and not isinstance(requested, bool) and requested > 0 else 1
        svc.requested_slots = per_replica * len(groups) if groups else per_replica
    svc.answer_room = cfg.get("answer_room") is not False
    svc.reasoning_close_retry = cfg.get("reasoning_close_retry") is True
    if cfg.get("images"):
        icfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                    if k in ("exe", "diffusion_model", "vae", "llm", "out_dir") and isinstance(v, str)
                    and not os.path.isabs(v) else v)
                for k, v in cfg["images"].items()}
        try:
            svc.images = images_api.ImageGen(icfg, log=appendlog.open_append(cfg["log"]) if cfg.get("log") else None)
        except ValueError as e:
            raise SystemExit(f"[litor] config: {e}")
        gone = svc.images.missing()
        if gone:
            print(f"[litor] image generation: missing {', '.join(gone)} - requests fail until setup --images has run "
                  "again", flush=True)
        noise_problem = svc.images.noise_problem()
        if noise_problem:
            print(f"[litor] image generation: {noise_problem}", flush=True)
        vae_problem = svc.images.vae_problem()
        if vae_problem:
            print(f"[litor] image generation: {vae_problem}", flush=True)
        print(f"[litor] image generation: {svc.images.model} {icfg.get('quant') or ''} on "
              f"{icfg.get('backend') or '?'} (POST /v1/images/generations; GPU policy {svc.images.policy})", flush=True)
    if cfg.get("prevent_sleep") is not None and not isinstance(cfg["prevent_sleep"], bool):
        raise SystemExit(f"[litor] config \"prevent_sleep\" must be true or false, not {cfg['prevent_sleep']!r}")
    from server.keepawake import KeepAwake
    svc.keep_awake = KeepAwake.create(cfg.get("prevent_sleep") is True)
    if cfg.get("reasoning_effort") is not None:
        try:
            svc.config_effort = clean_shared_defaults({"reasoning_effort": cfg["reasoning_effort"]}).get("reasoning_effort")
        except ValueError as e:
            raise SystemExit(f"[litor] config {e}")
        if svc.config_effort:
            print(f"[litor] thinking level: {svc.config_effort} (reasoning_effort in the config; a request, or the "
                  "Chat settings shared with other apps, can set its own)", flush=True)
    svc.codex_thread_titles = cfg.get("codex_thread_titles") is True
    svc.codex_compaction_cache = cfg.get("codex_compaction_cache") is True
    try:
        svc.set_aliases(cfg.get("aliases"))
    except ValueError as e:
        raise SystemExit(f"[litor] config {e}")
    if svc.aliases:
        print(f"[litor] model aliases: {', '.join(svc.aliases)}", flush=True)
    svc.config_aliases = list(svc.aliases)
    if a.engine == "litor" and Path(exe).stem.lower().startswith(("litor-dense", "litor-engine")) and \
            cfg.get("model_switching", True) is not False and "-m" in engine.spawn[1]:
        args = engine.spawn[1]
        model_path = Path(args[args.index("-m") + 1])
        from server.models import auto_model_dirs, load_custom_model_dirs
        data_dir = Path(a.config).resolve().parent
        auto_entries = auto_model_dirs([("Litor", ROOT / "models"), ("Active", model_path.parent)])
        custom_dirs = load_custom_model_dirs(data_dir)
        cfg_dirs = [Path(d) for d in (cfg.get("model_dirs") or []) if d]
        family = "inkling2" if Path(exe).stem.lower().startswith("litor-engine") else "qwen35"
        svc.catalog = Catalog(
            model_path, svc.model, tpath, [model_path.parent, *cfg_dirs],
            data_dir / "models-cache", args, family,
            custom_dirs=custom_dirs, auto_entries=auto_entries,
        )
        svc.switch_on_request = cfg.get("switch_on_request", True) is not False
        svc.remember_model_in = cfg.get("remember_model_in")
        threading.Thread(target=svc.catalog.models, daemon=True).start()
        print("[litor] other models to switch to: " + ", ".join(str(d) for d in svc.catalog.dirs if d), flush=True)
    svc.api_key = preflight_api_key
    try:
        svc.telemetry_key = api_key_of(os.environ.get("LITOR_TELEMETRY_KEY") or cfg.get("telemetry_read_key", ""))
    except ValueError as e:
        print(f"[litor] invalid telemetry_read_key: {e}", file=sys.stderr)
        return 2
    if set(key_list(svc.api_key)) & set(key_list(svc.telemetry_key)):
        print("[litor] telemetry_read_key must differ from every inference API key", file=sys.stderr)
        return 2
    if not svc.api_key and "api_key" in cfg and not no_key_chosen:
        print("[litor] the api_key in the config is empty: this server has no API key (anyone who can reach it can "
              "use it); set one, or leave api_key out", file=sys.stderr, flush=True)
    svc.cors_origins = origins_of(cfg.get("cors_origins"), "cors_origins", wildcard=True)
    svc.trusted_origins = origins_of(cfg.get("trusted_origins"), "trusted_origins", wildcard=False)
    try:
        svc.allowed_hosts = allowed_hosts_of(cfg.get("allowed_hosts"), os.environ.get("LITOR_ALLOWED_HOSTS", ""))
    except ValueError as e:
        raise SystemExit(f"[litor] config {e}")
    if svc.allowed_hosts:
        print("[litor] Host check off: any name reaches this server (allowed_hosts \"*\")" if "*" in svc.allowed_hosts
              else f"[litor] also answers to the host names {', '.join(svc.allowed_hosts)} (allowed_hosts)", flush=True)
    svc.api_monitor = a.api_monitor or cfg.get("api_monitor") is True
    if svc.api_monitor:
        print("[litor] API request monitor on (/api-monitor): the last 100 requests' prompts and answers are kept in "
              "memory" + ("" if svc.api_key else "; anyone who can reach this server can read them (no API key)"),
              flush=True)
    if svc.cors_origins:
        print(f"[litor] CORS on /v1/* for {', '.join(svc.cors_origins)}"
              + ("" if svc.api_key or "*" not in svc.cors_origins else
                 " - WARNING: any web page may use the model (no API key)"), flush=True)
    svc.idle_unload_s = a.idle_unload if a.idle_unload is not None else float(cfg.get("idle_unload_s") or 0)
    svc.min_free_vram_mib = a.min_free_vram_mib if a.min_free_vram_mib is not None else \
        int(cfg.get("min_free_vram_mib") or 0)
    svc.before_load = a.before_load or cfg.get("before_load") or None
    try:
        svc.before_load_timeout_s = float(cfg.get("before_load_timeout_s") or svc.before_load_timeout_s)
    except (TypeError, ValueError):
        print("[litor] \"before_load_timeout_s\" in the config is not a number; using "
              f"{svc.before_load_timeout_s:g} s", flush=True)
    svc.before_load_ignore_failure = cfg.get("before_load_ignore_failure") is True
    svc.before_load_strict = cfg.get("before_load_strict") is True

    if a.slot_save_path or cfg.get("slot_save_path"):
        try:
            svc.slot_save_path = slot_save_dir(a.slot_save_path) if a.slot_save_path else \
                slot_save_dir(cfg["slot_save_path"], cfg.get("cwd"))
        except (ValueError, OSError) as e:
            raise SystemExit(f"[litor] {e}")
        print(f"[litor] slot save/restore on: {svc.slot_save_path} (session files are kept until deleted: "
              "about 1.2 GB per 63K-token conversation; restore only files this server wrote)", flush=True)
    mode = str(cfg.get("anthropic_thinking") or "model")
    if mode not in ("model", "on_request"):
        raise SystemExit(f"[litor] config anthropic_thinking must be \"model\" or \"on_request\", not {mode!r}")
    svc.anthropic_think_unasked = mode == "model"
    svc.tool_call_recovery = tool_call_recovery_setting(cfg)
    svc.undeclared_tool_calls = undeclared_tool_calls_setting(cfg)
    retry = cfg.get("tool_markup_retry", True)
    if not isinstance(retry, bool):
        raise SystemExit(f"[litor] config \"tool_markup_retry\" must be true or false, not {retry!r}")
    svc.tool_markup_retry = svc.tool_markup_retry and retry
    etu = cfg.get("env_to_user", False)
    if not isinstance(etu, bool):
        raise SystemExit(f"[litor] config \"env_to_user\" must be true or false, not {etu!r}")
    import server.frontend as _frontend
    _frontend.ENV_TO_USER = etu
    rs = cfg.get("repeat_stop_tokens", REPEAT_STOP_TOKENS)
    if isinstance(rs, bool) or not isinstance(rs, int) or rs < 0:
        raise SystemExit(f"[litor] config \"repeat_stop_tokens\" must be a whole number >= 0 (0 = off), not {rs!r}")
    svc.repeat_stop_tokens = rs
    svc.effort_end = bool(effort_end)
    if cfg.get("reasoning_budget_tokens") is not None:
        svc.reasoning_budget_configured = True
        try:
            svc.reasoning_budget_tokens = cfg["reasoning_budget_tokens"]
            budget = svc.reasoning_budget({})
        except ValueError as e:
            raise SystemExit(f"[litor] config {e}")
        if budget:
            print(f"[litor] thinking budget: {budget} tokens (reasoning_budget_tokens; a request can set its own)",
                  flush=True)
    recovery = cfg.get("reasoning_loop_recovery", "wrap")
    if recovery is True:
        recovery = "wrap"
    if recovery is not False and recovery not in ("stop", "recover", "wrap"):
        raise SystemExit("[litor] config \"reasoning_loop_recovery\" must be false, \"stop\", \"recover\" or \"wrap\", "
                         f"not {recovery!r}")
    svc.reasoning_loop_recovery = recovery
    svc.gpu_index = monitored_gpu(gpu_list(cfg), env if a.engine == "litor" else None, cfg.get("backend"))
    svc.gpu_indices = gpu_list(cfg)
    if a.engine == "litor" and groups:
        svc.gpu_indices = [c for g in groups for c in g]
        svc.gpu_index = svc.gpu_indices[0]
        svc.replica_gpu_groups = groups
    if a.engine == "litor" and split:
        svc.gpu_indices = [split["prefill_gpu"], split["decode_gpu"]]
        svc.gpu_index = split["decode_gpu"]
    if a.engine == "litor" and not groups and not split:
        roles = {}
        base = list(svc.gpu_indices or [svc.gpu_index])
        for card, role in helper_gpus(cfg, env):
            if card not in base:
                base.append(card)
                roles[card] = role
        if len(base) > len(svc.gpu_indices or []):
            svc.gpu_indices = base
            print("[litor] Monitor: watching " + ", ".join(
                f"GPU {c} ({roles.get(c, 'main')})" for c in base) + " (as nvidia-smi numbers them)", flush=True)
    svc.terminal_visibility_order = visible_device_order(env, cfg.get("backend")) if a.engine == "litor" else []
    svc.terminal_topology_mode = ("replicas (configured)" if a.engine == "litor" and groups
                                  else "split serve (configured)" if a.engine == "litor" and split
                                  else "layer split (configured)" if a.engine == "litor" and layer_split_of(cfg)
                                  else "single GPU or CPU" if a.engine == "litor" else "mock")
    svc.terminal_configured_split = (layer_split_value(cfg) if a.engine == "litor" and layer_split_of(cfg)
                                     else None)
    svc.backend = cfg.get("backend")
    if a.config:
        svc.config_path = a.config
    if a.config:
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        svc.shared = load_shared_settings(svc.shared_path)
        if svc.shared:
            print("[litor] other apps use the Chat settings: " +
                  ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
    if hub is not None:
        import atexit
        svc.mcp = hub

        hub.settings["image_results"] = resolve_image_results(hub.settings, svc.vision is not None)
        if hub.settings["image_results"]:
            hub.media_dir = Path(a.config).with_suffix(".tool-media") if a.config else Path.cwd() / ".tool-media"
        print(f"[litor] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for the web app's "
              f"chat: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)
    svc.relaunch_args = []
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        svc.relaunch_args.append("--red")
    if not a.open:
        svc.relaunch_args.append("--no-browser")
    svc.updater_manager().start_background_check()
    httpd = serve(svc, host=a.host, port=a.port)
    bound_port = httpd.server_address[1]
    svc.start_idle_unload()
    svc.start_vision_idle()
    here = "[::1]" if a.host == "::" else "127.0.0.1" if a.host in ("0.0.0.0", "") else f"[{a.host}]" if ":" in a.host else a.host
    print(f"ready: http://{here}:{bound_port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if vision else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    print(f"       open http://{here}:{bound_port}/ in a browser to chat; close this window to stop the model", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):

        ips = [f"[{a.host}]"] if ":" in a.host and a.host != "::" else [] if a.host == "::" else lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{bound_port}/   (API: http://{ip}:{bound_port}/v1)", flush=True)
        if not ips:
            address = "[<this PC's IPv6 address>]" if a.host == "::" else "<this PC's IP address>"
            print(f"       from other devices: http://{address}:{bound_port}/", flush=True)
        if not svc.api_key:
            print("       WARNING: " + open_server_warning(bound_port, tools=svc.mcp is not None),
                  flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Litor " + str(bound_port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(bound_port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    if a.open and cfg.get("open_browser") is not False:
        import webbrowser

        threading.Thread(target=webbrowser.open, daemon=True, name="litor-open-browser",
                         args=(f"http://{here}:{bound_port}/",)).start()
    if ready_path is not None or event_sink is not None:
        ready_host = f"[{here}]" if ":" in here and not here.startswith("[") else here
        record = {"schema_version": 1, "instance_id": svc.instance_id, "pid": os.getpid(),
                  "api_url": f"http://{ready_host}:{bound_port}", "bound_host": a.host, "bound_port": bound_port,
                  "model_id": svc.model, "model_state": "unloaded" if lazy else "ready",
                  "api_state": "ready", "created_at": time.time()}
    interrupted = False
    drained = True
    try:

        if ready_path is not None:
            try:
                ready_file.publish(ready_path, record)
            except OSError as e:
                print(f"[litor] could not write ready file ({type(e).__name__})", file=sys.stderr)
                return 6
        if event_sink is not None:
            notify_lifecycle("ready", record)
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        interrupted = True
        notify_lifecycle("stopping", {"reason": termination, "instance_id": svc.instance_id})
        print("\n[litor] stopping (Ctrl+C again to end the engine at once) ...", flush=True)
    finally:
        cancelled = 0
        if a.shutdown_timeout is not None:
            pending = svc.begin_drain()
            notify_lifecycle("draining", {"instance_id": svc.instance_id,
                                          "pending_requests": pending,
                                          "deadline_s": a.shutdown_timeout})
            if pending:
                print(f"[litor] draining {pending} inference call(s) for up to {a.shutdown_timeout:g} s ...",
                      flush=True)
            pending = svc.wait_for_drain(a.shutdown_timeout)
            if pending:
                cancelled = svc.cancel_owned_requests()
                print(f"[litor] drain deadline expired; cancelling {cancelled} owned request(s) ...", flush=True)
                svc.wait_for_drain(5)
                drained = False
        else:

            svc.begin_drain()
        closers =[httpd.shutdown, getattr(engine, "close", None), vision.shutdown if vision else None,
                   hub.close if hub is not None else None]
        try:
            for close in filter(None, closers):
                try:
                    close()
                except KeyboardInterrupt:
                    if getattr(engine, "proc", None):
                        engine.proc.kill()
                        try:
                            from server import cache_drop
                            cache_drop.drop_after_exit(engine)
                        except Exception as e:
                            print(f"[litor] could not release the model files' cache: {e}", flush=True)
        finally:
            if ready_path is not None:
                ready_file.remove_if_owned(ready_path, svc.instance_id)
            finished.set()
        if interrupted:
            print("[litor] stopped", flush=True)
    exit_code = (8 if not drained else
                 interrupt_exit_code if interrupted and termination == "sigint" else 0)
    notify_lifecycle("stopped", {"instance_id": svc.instance_id, "reason": termination if interrupted else "normal",
                                 "drained": drained, "cancelled_requests": cancelled,
                                 "exit_code": exit_code})
    return exit_code

if __name__ == "__main__":
    sys.exit(main())
