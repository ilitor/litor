from __future__ import annotations

import codecs
import os
import re
from server.frontend import CALL_END, CALL_START, FUNC_END, FUNC_START, Event

from server.server_parts.base import RATE_MIN_SPAN_S

class Detokenizer:

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def pending(self) -> bool:
        if self.inc is not None:
            return bool(self.inc.getstate()[0])
        return self.tok.decode(self.ids).endswith("\ufffd")

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta

OPENAI_MAX_STOP = 4

SPLIT_REFUSED_FEATURES = ("logprobs", "logit_bias")

def top_logprobs(req: dict):
    lp = req.get("logprobs")
    if lp is True:
        k = req.get("top_logprobs")
        return max(0, min(20, k)) if isinstance(k, int) and not isinstance(k, bool) else 0
    if isinstance(lp, int) and not isinstance(lp, bool) and lp >= 0:
        return min(20, lp)
    return None

def allowed_ids(req: dict) -> list:
    ids = req.get("allowed_token_ids")
    if not isinstance(ids, (list, tuple)):
        return []
    return [x for x in ids if isinstance(x, int) and not isinstance(x, bool) and x >= 0]

def batch_slots_on(engine) -> bool:
    return any(int(getattr(e, "batch", 0) or 0) for e in (getattr(engine, "engines", None) or [engine]))

NO_LINE = object()

def token_limit(value, name: str):
    if value is None:
        return None
    if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value):
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and not value.is_integer()) \
            or value < -1:
        raise ValueError(f"{name} must be a whole number, 1 or more, or -1 or 0 for no cap")
    return int(value)

def stop_strings(req: dict) -> list[str]:
    req = req or {}
    if req.get("stop") is not None:
        stop = req["stop"]
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop must be a string or a list of strings")
        if len(stop) > OPENAI_MAX_STOP:
            raise ValueError(f"stop takes at most {OPENAI_MAX_STOP} strings")
    elif req.get("stop_sequences") is not None:
        stop = req["stop_sequences"]
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop_sequences must be a list of strings")
    else:
        return []
    return [x for x in stop if x]

class StopMatcher:

    def __init__(self, stops: list[str]):
        self.stops, self.held, self.hit = stops, "", None

    def push(self, text: str) -> str:
        if self.hit is not None:
            return ""
        buf = self.held + text
        first = None
        for s in self.stops:
            i = buf.find(s)
            if i >= 0 and (first is None or i < first[0]):
                first = (i, s)
        if first is not None:
            self.held, self.hit = "", first[1]
            return buf[:first[0]]
        keep = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(buf)), keep, -1):
                if buf.endswith(s[:k]):
                    keep = k
                    break
        self.held = buf[len(buf) - keep:] if keep else ""
        return buf[:len(buf) - keep]

    def flush(self) -> str:
        held, self.held = self.held, ""
        return held

_WIN_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$", *(f"com{i}" for i in "123456789\u00b9\u00b2\u00b3"),
                *(f"lpt{i}" for i in "123456789\u00b9\u00b2\u00b3")}

def slot_filename_problem(name) -> str | None:
    if not isinstance(name, str) or not name:
        return "must be a non-empty string"
    if len(name.encode("utf-8", "surrogatepass")) > 200:
        return "is too long (at most 200 bytes)"
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        return "must not contain control characters"
    if any(c in name for c in '/\\:*?"<>|'):
        return "must be a plain file name (no / \\ : * ? \" < > |)"
    if name.startswith("."):
        return "must not start with a dot"
    if name.endswith((".", " ")):
        return "must not end with a dot or a space"
    if name.split(".")[0].rstrip(" ").lower() in _WIN_DEVICES:
        return "names a Windows device"
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "is not valid Unicode"
    return None

def slot_save_dir(value, base: str | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("slot_save_path must be a directory path (a string)")
    if any(ord(c) < 32 for c in value):
        raise ValueError("slot_save_path must not contain control characters")
    path = os.path.abspath(os.path.join(base, value) if base and not os.path.isabs(value) else value)
    os.makedirs(path, mode=0o700, exist_ok=True)
    if not os.path.isdir(path):
        raise ValueError(f"slot_save_path {path} is not a directory")
    return path

def closest_declared(name: str, declared: list[str]) -> str | None:
    import difflib
    if not name or not declared:
        return None
    norm = lambda s: re.sub(r"[_\-.\s]", "", s.lower())
    n = norm(name)
    inside = [d for d in declared if norm(d) and (norm(d) in n or n in norm(d))]
    if len(inside) == 1:
        return inside[0]
    best = difflib.get_close_matches(name.lower(), [d.lower() for d in declared], n=1, cutoff=0.75)
    if best:
        return next(d for d in declared if d.lower() == best[0])
    return None

TOOL_RETRY_MIN_ROOM = 64

_MARKUP_OPENER = re.compile(r"<tool_call>|<function=")

def _line_start(s: str, i: int) -> bool:
    head = s[:i].rstrip(" \t")
    return not head or head.endswith("\n")

def dead_markup_tail(text: str) -> tuple[int, str] | None:
    s = text.rstrip()
    start, reason, end = None, None, len(s)
    while True:
        part = s[:end]
        iw = max((m.start() for m in re.finditer(re.escape(CALL_START), part) if _line_start(part, m.start())), default=-1)
        ib = max((m.start() for m in re.finditer(re.escape(FUNC_START), part) if _line_start(part, m.start())), default=-1)
        bare = ib > iw and (iw < 0 or CALL_END in part[iw:ib])
        i = ib if bare else iw
        if i < 0:
            break
        body = part[i:]
        closer = FUNC_END if bare else CALL_END
        k = body.find(closer)
        if k >= 0 and body[k + len(closer):].strip():
            break
        closed = k >= 0
        if reason is None:
            reason = "unreadable" if closed or body.endswith(FUNC_END) else "cut_off"
        elif not closed:
            break
        start, end = i, len(part[:i].rstrip())
    if start is None or s[:start].count("```") % 2:
        return None
    return start, reason

def markup_names(text: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(r"<function=([^<>\n]+?)>", text)]

def tool_retry_note(reason: str, names: list[str], declared: list[str], near: str | None) -> str:
    what = {"rejected": "it names " + ", ".join(f"`{x}`" for x in names) + ", which is not one of the tools you can call",
            "cut_off": "it was cut off before its end",
            "unreadable": "it is not in a form that can be read"}[reason]
    listed = ", ".join(declared[:40]) + (f" and {len(declared) - 40} more" if len(declared) > 40 else "")
    hint = f" Did you mean `{near}`?" if near else ""
    return (f"[Litor server] Your last reply ended with a tool call that was not run: {what}.{hint} The tools you can "
            f"call are: {listed}. Write the call again in this form, with a tool from that list:\n"
            f"{CALL_START}\n{FUNC_START}TOOL_NAME>\n<parameter=PARAMETER_NAME>\nvalue\n</parameter>\n{FUNC_END}\n{CALL_END}\n"
            "or answer in plain text if no tool is needed.")

class ToolMarkupHold:

    def __init__(self, armed: bool):
        self.armed = armed
        self.held: list[Event] = []
        self.text = ""
        self.closed = False
        self.sent: list[str] = []
        self.prev = ""
        self.fences = 0
        self.calls = False
        self.started: set = set()
        self.finished: set = set()

    def _send(self, ev: Event) -> Event:
        if ev.text:
            self.sent.append(ev.text)
            self.prev = (self.prev + ev.text)[-16:]
            self.fences += ev.text.count("```")
        return ev

    def _opener(self, text: str) -> int:
        for m in _MARKUP_OPENER.finditer(text):
            seen = self.prev + text[:m.start()]
            if _line_start(seen, len(seen)) and (self.fences + text[:m.start()].count("```")) % 2 == 0:
                return m.start()
        return -1

    def push(self, evs: list) -> list:
        out = []
        for ev in evs:
            if ev.kind != "content":
                if ev.kind in ("tool_start", "tool_call"):
                    self.calls = True
                    (self.started if ev.kind == "tool_start" else self.finished).add(ev.call.id)
                out += self.release()
                out.append(ev)
                continue
            text = ev.text or ""
            if not self.held:
                p = self._opener(text) if self.armed and text else -1
                if p < 0:
                    out.append(self._send(ev))
                    continue
                if p:
                    out.append(self._send(Event("content", text[:p])))
                ev, text = Event("content", text[p:]), text[p:]
            self.held.append(ev)
            self.text += text
            if not self.closed:
                near = self.text[-(len(text) + len(CALL_END)):]
                self.closed = CALL_END in near or FUNC_END in near
            if self.closed and text.strip() and dead_markup_tail(self.text) is None:
                out += self.release()
        return out

    def release(self) -> list:
        evs, self.held, self.text, self.closed = self.held, [], "", False
        return [self._send(ev) for ev in evs]

    def drop(self) -> str:
        text, self.held, self.text, self.closed = self.text, [], "", False
        return text

    def reply_text(self) -> str:
        return "".join(self.sent)

def prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:
    read = last.get("prompt_read")
    if read is None or last.get("finish") != "cancel":
        return prompt_tokens
    return min(prompt_tokens, int(last.get("reused") or 0) + int(read))

def carry_leg(carry: dict, leg: dict) -> None:
    for key in ("decode_ms", "generated"):
        previous, value = carry.get(key, 0), leg.get(key)
        carry[key] = previous + value if previous is not None and value is not None else None
    carry.setdefault("prompt_ms", float(leg.get("prompt_ms") or 0.0))
    if leg.get("prompt_read") is not None:
        carry.setdefault("prompt_read", int(leg["prompt_read"]))

def add_carry(carry: dict, last: dict) -> dict:
    out = {**last, "prompt_ms": max(float(last.get("prompt_ms") or 0.0), carry.get("prompt_ms", 0.0))}
    for key in ("decode_ms", "generated"):
        previous, value = carry.get(key, 0), last.get(key)
        out[key] = previous + value if previous is not None and value is not None else None
    if "prompt_read" in carry:
        out["prompt_read"] = carry["prompt_read"]
    return out

def answer_speed(last: dict, generated: int, wall_s: float | None = None) -> float | None:
    produced, decode_ms = last.get("generated"), last.get("decode_ms")
    if produced and produced >= 2 and decode_ms and decode_ms > 0:
        return round(produced / (decode_ms / 1000), 1)
    if generated and wall_s is not None and wall_s >= RATE_MIN_SPAN_S:
        return round(generated / wall_s, 1)
    return None

def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    if last.get("prompt_read") is not None and last.get("finish") != "cancel":

        cache_n = max(cache_n, max(0, prompt_tokens - int(last["prompt_read"])))
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), last.get("decode_ms")
    decoded = last.get("generated")
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1) if decode_ms is not None else None,
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded and decode_ms is not None else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms and decode_ms > 0 else None,

            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}

def request_stats(segments: list[dict]) -> dict:
    if not segments:
        return {}
    result = dict(segments[-1])
    for key in ("reused", "prompt_read", "chunk"):
        if key in segments[0]:
            result[key] = segments[0][key]
        else:
            result.pop(key, None)
    for key in ("prompt_ms", "decode_ms", "generated", "drafts_offered", "drafts_accepted",
                "hits", "lookups", "offloaded", "ram_blobs", "file_blobs", "file_mb", "experts_streamed"):
        if key in ("decode_ms", "generated") and any(segment.get(key) is None for segment in segments):
            result[key] = None
        elif any(segment.get(key) is not None for segment in segments):
            result[key] = sum(segment.get(key) or 0 for segment in segments)
    return result

def prefill_leg_stats(earlier: list[dict], last: dict, prompt_tokens: int) -> dict:
    legs = [*earlier, last]
    total = request_stats(legs)
    if all(leg.get("prompt_read") is not None for leg in legs):
        fresh = max(0, prompt_tokens - int(total.get("reused") or 0))
        total["prompt_read"] = min(fresh, sum(int(leg["prompt_read"]) for leg in legs))
    return total
