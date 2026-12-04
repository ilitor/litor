from __future__ import annotations

import collections
import os
import re
import sys
from pathlib import Path

PICTURE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF")

IM_END = "<|im_end|>"

IMAGE_PAD = "<|image_pad|>"

def rttime_limit_note() -> str:
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_RTTIME)
    except (ImportError, AttributeError, OSError, ValueError):
        return ""
    if hard == resource.RLIM_INFINITY:
        return ""
    return (f"This session has a real-time CPU limit (RLIMIT_RTTIME hard limit {hard}; the desktop's audio system sets "
            "it to 0 when rtkit is not installed). Linux can then end a program with signal 9 for no visible reason. "
            "Install rtkit, or start Litor outside the desktop session's limits, for example: "
            "systemd-run --user --collect -p LimitRTTIME=infinity -- litor serve ...")

LEFTOVER_SETTLE_S = 120.0

def listen_problem(host: str, port: int, e: OSError) -> str:
    import errno
    code = getattr(e, "winerror", None) or e.errno
    if code in (errno.EADDRINUSE, 10048):
        return (f"port {port} is already in use - is Litor (or another server) already running? "
                f"Close it, or start this one with a different --port")
    what = e.strerror or str(e)
    if code in (10013, errno.EACCES):
        if sys.platform == "win32":
            hint = ("Windows may keep this port for itself (see `netsh int ipv4 show excludedportrange protocol=tcp`) "
                    "or a firewall rule forbids it: start this one with a different --port")
        else:
            hint = ("This system does not allow it (on Linux and macOS, ports below 1024 need administrator rights): "
                    "start this one with a different --port")
    elif code in (10049, errno.EADDRNOTAVAIL):
        hint = f"{host} is not an address of this PC: check \"host\" in the model's litor-<model>.json or --host"
    else:
        hint = "check --host and --port"
    return f"cannot listen on {host}:{port}: {what} [{code}]. {hint}"

def write_temporary(path: Path, parts: list) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0) | getattr(os, "O_SHORT_LIVED", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as f:
        for part in parts:
            f.write(Path(part).read_bytes())

EFFORT_TURN = "<|im_start|>system\n{}<|im_end|>\n"

EFFORT_TEXT = {"low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
                      "conclusion without unnecessary elaboration.",
               "medium": "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary "
                         "elaboration.",

               "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
                        "clarity in the final answer."}

VISION_START = "<|vision_start|>"

REPEAT_STOP_TOKENS = 256

ANSWER_ROOM_MIN_CAP = 1024

ANSWER_RESERVE_MIN = 512

FIT_MIN_ROOM = 1024

def fit_floor(ctx: int) -> int:
    return max(1, min(FIT_MIN_ROOM, (ctx - CTX_SLACK) // 4))

REASONING_CLOSE = "\n</think>\n\n"

REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"

HOLD_KEY = "_litor_hold"

HIGH_EFFORT = EFFORT_TEXT["xhigh"]

LOW_EFFORT = EFFORT_TEXT["low"]

LOOP_CHECK_EVERY = 128

LOOP_COVERAGE = 0.25

LOOP_HISTORY_WORDS = 30000

LOOP_TAIL_CHARS = 2048

LOOP_TAIL_PERIOD = 64

def reasoning_repeat_coverage(text):
    tail = text[-6144:].lower()
    norm = re.sub(r"\d+", "#", tail)
    for src, reps in ((tail, 3), (norm, 4)):
        if len(src) >= LOOP_TAIL_CHARS and any(src[-LOOP_TAIL_CHARS + p:] == src[-LOOP_TAIL_CHARS:-p]
                                               for p in range(1, LOOP_TAIL_PERIOD + 1)):
            return 1.0
        if len(src) >= 160:
            anchor = src[-24:]
            pos = src.rfind(anchor, 0, len(src) - 24)
            while pos >= 0:
                p = len(src) - 24 - pos
                if p > 2048:
                    break
                if p >= 20 and len(src) >= reps * p:
                    seg = src[-p:]
                    if all(src[-(k + 1) * p:-k * p] == seg for k in range(1, reps)):
                        return 1.0
                pos = src.rfind(anchor, 0, pos)
    raw_lines = [ln.strip() for ln in tail.splitlines() if len(ln.strip()) >= 16][-40:]
    if len(raw_lines) >= 8:
        top_raw = collections.Counter(raw_lines).most_common(1)[0][1]
        if top_raw >= 4 or (len(raw_lines) >= 12 and (len(set(raw_lines)) / len(raw_lines)) < 0.42):
            return 1.0
    norm_lines = [re.sub(r"\d+", "#", ln) for ln in raw_lines]
    if len(norm_lines) >= 10:
        top_norm = collections.Counter(norm_lines).most_common(1)[0][1]
        if top_norm >= 6 or (len(norm_lines) >= 16 and (len(set(norm_lines)) / len(norm_lines)) < 0.35):
            return 1.0
    words = re.findall(r"\w+|[^\w\s]", tail)[-LOOP_HISTORY_WORDS:]
    width, window = 10, 600
    if len(words) < window:
        return 0.0
    grams = [tuple(words[i:i + width]) for i in range(len(words) - width + 1)]
    counts = collections.Counter(grams)
    start = max(0, len(words) - window)
    covered = set()
    for i in range(start, len(grams)):
        if counts[grams[i]] >= 3:
            covered.update(range(i, i + width))
    return len(covered) / (len(words) - start)

CONTENT_LOOP_CHECK_EVERY = 256
CONTENT_LOOP_COVERAGE = 0.72
_HTML_SVG_RE = re.compile(r"<svg\b[^>]*>.*?</svg>", re.S | re.I)
_HTML_TAG_ATTR_RE = re.compile(r"<([a-z][a-z0-9:_-]*)\b[^>]*>", re.I)

def _strip_markup_boilerplate(text: str) -> str:
    s = _HTML_SVG_RE.sub(" ", text)
    return _HTML_TAG_ATTR_RE.sub(" ", s)

def content_repeat_coverage(text):
    tail = text[-6144:].lower()
    if len(tail) >= LOOP_TAIL_CHARS and any(tail[-LOOP_TAIL_CHARS + p:] == tail[-LOOP_TAIL_CHARS:-p]
                                            for p in range(1, LOOP_TAIL_PERIOD + 1)):
        return 1.0
    if len(tail) >= 320:
        anchor = tail[-40:]
        pos = tail.rfind(anchor, 0, len(tail) - 40)
        while pos >= 0:
            p = len(tail) - 40 - pos
            if p > 2048:
                break
            if p >= 48 and len(tail) >= 3 * p and tail[-p:] == tail[-2 * p:-p] == tail[-3 * p:-2 * p]:
                if len(_strip_markup_boilerplate(tail[-p:]).strip()) >= 24:
                    return 1.0
            pos = tail.rfind(anchor, 0, pos)
    cleaned = _strip_markup_boilerplate(text[-32768:]).lower()
    words = re.findall(r"[a-z0-9_]+", cleaned)[-8000:]
    width, window = 18, 900
    if len(words) < window:
        return 0.0
    grams = [tuple(words[i:i + width]) for i in range(len(words) - width + 1)]
    counts = collections.Counter(grams)
    start = max(0, len(words) - window)
    covered = set()
    for i in range(start, len(grams)):
        if counts[grams[i]] >= 4:
            covered.update(range(i, i + width))
    return len(covered) / (len(words) - start)

def focused_recovery_prompt(tok, ids, generated):
    end = tok.encode(IM_END, parse_special=True)
    if len(end) != 1 or end[0] not in ids:
        return None
    head = ids[:ids.index(end[0])]
    if not tok.decode(head).startswith("<|im_start|>system\n"):
        return None
    old, new = tok.encode(HIGH_EFFORT, parse_special=False), tok.encode(LOW_EFFORT, parse_special=False)
    for i in range(len(head) - len(old) + 1):
        if head[i:i + len(old)] == old:
            return ids[:i] + new + ids[i + len(old):] + list(generated)
    return None

LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")

KEEPALIVE_S = 10.0

V1_V1_ALIASES = {"/v1/v1/messages": "/v1/messages", "/v1/v1/messages/count_tokens": "/v1/messages/count_tokens",
                 "/v1/v1/embeddings": "/v1/embeddings"}

CTX_SLACK = 8

class ContextOverflow(ValueError):

    def __init__(self, text, *, prompt, context, max_new=None, min_room=None):
        super().__init__(text)
        self.prompt, self.context, self.max_new, self.min_room = prompt, context, max_new, min_room

    def anthropic_text(self) -> str:
        if self.min_room:
            return f"prompt is too long: {self.prompt} tokens > {self.context - CTX_SLACK - self.min_room} maximum; {self}"
        if self.max_new is None or self.prompt > self.context - CTX_SLACK - 1:
            return f"prompt is too long: {self.prompt} tokens > {self.context - CTX_SLACK - 1} maximum; {self}"
        return f"input length and `max_tokens` exceed context limit: {self.prompt} + {self.max_new} > {self.context - CTX_SLACK}; {self}"

RATE_WINDOW_S = 2.0

RATE_MIN_SPAN_S = 0.25

ENGINE_SILENCE_S = 300.0

SESSION_WAIT_MAX_S = 3600

PP_CHUNK_MAX = 32768

PP_FLOOR_TOK_S = 50.0

PP_SLACK = 3.0

def _timeout_env(name: str, default: float) -> float | None:
    try:
        v = float(os.environ.get(name, default))
    except ValueError:
        v = default
    return None if v <= 0 else v

PAR_COUNTERS = os.environ.get("LITOR_PAR_COUNTERS") == "1"

COALESCE_PREFILL = max(0, int(os.environ.get("LITOR_COALESCE_PREFILL") or 0))

COALESCE_TOKENS = max(256, int(os.environ.get("LITOR_COALESCE_TOKENS") or 16384))

COALESCE_WAIT_MS = max(0, int(os.environ.get("LITOR_COALESCE_WAIT_MS") or 0))

COALESCE_MIN_REQS = max(2, int(os.environ.get("LITOR_COALESCE_MIN_REQS") or 3))

COALESCE_BURST_MS = max(10, int(os.environ.get("LITOR_COALESCE_BURST_MS") or 250))

STALL_CPU_EPS_S = 0.5

STALL_IO_EPS_B = 1 << 20

def engine_frozen(base: tuple[float, int], now: tuple[float, int]) -> bool:
    return (now[0] - base[0]) <= STALL_CPU_EPS_S and (now[1] - base[1]) <= STALL_IO_EPS_B
