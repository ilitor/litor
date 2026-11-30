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

def template_of(tpath: Path, arch: str | None = None) -> ChatTemplate:
    tpl = tpath / "chat_template.jinja"
    if tpl.exists():
        return ChatTemplate(tpl)
    if arch in ("inkling2", "inkling2_loop"):
        ink = ROOT / "server/chat_template_inkling2.jinja"
        if ink.exists():
            return ChatTemplate(ink)
    return ChatTemplate(ROOT / "server/chat_template.jinja")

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

if __name__ == "__main__":
    sys.exit(main())
