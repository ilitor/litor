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
import re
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

START_RETRIES = max(0, int(os.environ.get("LITOR_START_RETRIES", "3") or 0))

OPENS_BROWSER = False

EOS_IDS = {248044, 248046}

def configure_batch_telemetry_env(env: dict, cfg: dict, override: bool | None) -> None:
    choice = override if override is not None else cfg.get("batch_telemetry")
    if choice is True:
        env["LITOR_BATCH_TELEMETRY"] = "1"
    elif choice is False:
        env.pop("LITOR_BATCH_TELEMETRY", None)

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

def template_of(tpath: Path, arch: str | None = None) -> ChatTemplate:
    tpl = tpath / "chat_template.jinja"
    if tpl.exists():
        return ChatTemplate(tpl)
    if arch in ("inkling2", "inkling2_loop"):
        ink = ROOT / "server/chat_template_inkling2.jinja"
        if ink.exists():
            return ChatTemplate(ink)
    return ChatTemplate(ROOT / "server/chat_template.jinja")

def _last_user_text(messages: list[dict]) -> str:
    got = _recent_user_texts(messages, 1)
    return got[0] if got else ""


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

CHUNKED_BODY_MAX = 256 << 20

def body_limit() -> int:
    try:
        mib = int(os.environ.get("LITOR_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return mib << 20 if mib > 0 else CHUNKED_BODY_MAX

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

if __name__ == "__main__":
    sys.exit(main())
