from __future__ import annotations

from array import array
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import re
import threading

from server.frontend import CALL_END, CALL_START, THINK_END
from server.server_parts.core import Detokenizer

MODEL, THINKING, TEXT = "<|message_model|>", "<|content_thinking|>", "<|content_text|>"
INVOKE, END, EOS = "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>"

IMAGE_START, IMAGE_PAD = "<|content_image|>", "<|unused_200054|>"

REASONING_CLOSE = f"{END}{MODEL}{TEXT}"
REASONING_WRAP_UP = f"\n\nI have thought about this long enough; time to give my answer.{END}{MODEL}{TEXT}"

_EFFORT_RE = re.compile(
    r"<\|message_system\|><\|content_text\|>Thinking effort level: ([0-9.]+)<\|end_message\|>"
)
_NON_ASST_HEADERS = ("<|message_system|>", "<|message_user|>", "<|message_tool|>")

EFFORT = {"low": "low", "medium": "medium", "xhigh": "high"}

def template_kwargs(kwargs: dict) -> dict:
    kw = {k: v for k, v in kwargs.items() if k not in ("enable_thinking", "reasoning_effort")}
    if kwargs.get("enable_thinking") is False:
        kw["reasoning_effort"] = "none"
    elif kwargs.get("reasoning_effort"):
        kw["reasoning_effort"] = EFFORT.get(kwargs["reasoning_effort"], kwargs["reasoning_effort"])
    return kw

def stop_ids(tok) -> set[int]:
    return {tok.ids[EOS]}

class InklingDetokenizer:

    def __init__(self, tok, thinking: bool):
        self.text = Detokenizer(tok)
        self.marks = {tok.ids[name]: name for name in (MODEL, THINKING, TEXT, INVOKE, END) if name in tok.ids}
        self.control = set(tok.special_tokens.values())
        self.thinking = thinking
        self.state = "idle"
        self.held = ""
        self.answered = False

    def pending(self) -> bool:
        return self.text.pending()

    def _close(self) -> str:
        if not self.thinking:
            return ""
        self.thinking = False
        return THINK_END

    def _call(self) -> str:
        try:
            call = json.loads(self.held)
            body = json.dumps({"name": call["name"], "arguments": call.get("args", call.get("arguments", {}))},
                              ensure_ascii=False)
        except (ValueError, KeyError, TypeError, AttributeError):
            body = self.held
        return f"{CALL_START}\n{body}\n{CALL_END}"

    def push(self, t: int) -> str:
        mark = self.marks.get(t)
        if mark is None:
            if t in self.control:
                return ""
            piece = self.text.push(t)
            if self.state == "invoke":
                self.held += piece
                return ""
            return piece if self.state in ("thinking", "text", "idle") else ""
        if mark == MODEL:
            self.state = "header"
            return ""
        if mark == THINKING:
            self.state = "thinking" if self.thinking else "skip"
            return ""
        if mark == TEXT:
            self.state = "text"
            lead, self.answered = ("\n\n" if self.answered else ""), True
            return self._close() + lead
        if mark == INVOKE:
            self.state, self.held = "invoke", ""
            return self._close()
        state, self.state = self.state, "idle"
        if state == "thinking":
            return self._close()
        return self._call() if state == "invoke" else ""

def _norm_content(content) -> str:
    if not content:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("type", "text") in ("text", "input_text", "output_text"):
                t = p.get("text")
                if isinstance(t, str):
                    parts.append(t)
        return "".join(parts).strip()
    return ""

def _norm_tool_calls(tool_calls) -> list[tuple[str, str]]:
    out = []
    for tc in tool_calls or ():
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        if not isinstance(name, str):
            continue
        args = fn.get("arguments")
        if args is None:
            args = fn.get("args", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        canon = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False) \
            if not isinstance(args, str) else args.strip()
        out.append((name, canon))
    return out

def assistant_fingerprint(content, tool_calls) -> str:
    payload = json.dumps([_norm_content(content), _norm_tool_calls(tool_calls)], ensure_ascii=False)
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()

def canonical_prefix_hash(ids: list[int] | tuple[int, ...], image_pad_id: int | None = None) -> bytes:
    if image_pad_id is not None and image_pad_id in ids:
        collapsed = []
        prev_pad = False
        for t in ids:
            if t == image_pad_id:
                if not prev_pad:
                    collapsed.append(t)
                prev_pad = True
            else:
                collapsed.append(t)
                prev_pad = False
        ids = collapsed
    return hashlib.blake2b(array("i", ids).tobytes(), digest_size=16).digest()

def split_marked_prompt(prompt: str) -> tuple[list[tuple[str, str]], str]:
    pairs, pos = [], 0
    while True:
        end = prompt.find(EOS, pos)
        if end < 0:
            return pairs, prompt[pos:]
        chunk = prompt[pos:end]
        h = max((chunk.rfind(tag) for tag in _NON_ASST_HEADERS), default=-1)
        if h >= 0:
            close = chunk.find(END, h)
            split_at = pos + close + len(END) if close >= 0 else pos
        else:
            split_at = pos
        pairs.append((prompt[pos:split_at], prompt[split_at : end + len(EOS)]))
        pos = end + len(EOS)

def _effort_header(effort_num: str) -> str:
    return f"<|message_system|><|content_text|>Thinking effort level: {effort_num}<|end_message|>"

@dataclass(frozen=True)
class _ReplayEntry:
    raw_ids: tuple[int, ...]
    reasoning_norm: str
    effort_num: str | None

class AssistantReplayCache:

    def __init__(self, max_entries: int = 256, max_chunks: int = 64):
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._max_chunks = max_chunks
        self._by_prefix: OrderedDict[tuple[bytes, str], _ReplayEntry] = OrderedDict()
        self._by_effortless: OrderedDict[tuple[bytes, str], tuple[str, _ReplayEntry]] = OrderedDict()
        self._chunks: OrderedDict[tuple[bytes, int, bool], tuple[int, ...]] = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._by_prefix.clear()
            self._by_effortless.clear()
            self._chunks.clear()

    def _encode_cached(self, text: str, changed: bool, encode_fn) -> tuple[int, ...]:
        if not text:
            return ()
        key = (hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest(), len(text), changed)
        with self._lock:
            hit = self._chunks.get(key)
            if hit is not None:
                self._chunks.move_to_end(key)
                return hit
        ids = tuple(encode_fn(text))
        with self._lock:
            self._chunks[key] = ids
            self._chunks.move_to_end(key)
            while len(self._chunks) > self._max_chunks:
                self._chunks.popitem(last=False)
        return ids

    def record(self, base_ids: list[int] | tuple[int, ...], raw_ids: list[int], content: str,
               reasoning: str, tool_calls: list[dict], tail_effort_ids: tuple[int, ...] = (),
               effort_num: str | None = None, effortless_hash: bytes | None = None,
               image_pad_id: int | None = None) -> None:
        if not raw_ids or (not _norm_content(content) and not _norm_tool_calls(tool_calls)):
            return
        ph = canonical_prefix_hash(base_ids, image_pad_id)
        fp = assistant_fingerprint(content, tool_calls)
        entry = _ReplayEntry(tuple(tail_effort_ids) + tuple(raw_ids), (reasoning or "").strip(), effort_num)
        with self._lock:
            self._by_prefix[(ph, fp)] = entry
            self._by_prefix.move_to_end((ph, fp))
            while len(self._by_prefix) > self._max_entries:
                self._by_prefix.popitem(last=False)
            if effortless_hash is not None and effort_num is not None:
                ek = (effortless_hash, fp)
                self._by_effortless[ek] = (effort_num, entry)
                self._by_effortless.move_to_end(ek)
                while len(self._by_effortless) > self._max_entries:
                    self._by_effortless.popitem(last=False)

    def encode_prompt(self, marked_prompt: str, messages: list[dict], changed: bool, encode_fn,
                      tok, image_pad_id: int | None = None) -> tuple[list[int] | None, dict]:
        asst_msgs = [m for m in messages if m.get("role") == "assistant"]
        eff_match = _EFFORT_RE.search(marked_prompt)
        req_eff = eff_match.group(1) if eff_match else None
        if not asst_msgs:

            eh = None
            if eff_match is not None:
                stripped = marked_prompt[:eff_match.start()] + marked_prompt[eff_match.end():]
                eh = canonical_prefix_hash(self._encode_cached(stripped, changed, encode_fn), image_pad_id)
            return None, {"replayed": 0, "tail_effort_ids": (), "effort_num": req_eff, "effortless_hash": eh}

        pairs, tail = split_marked_prompt(marked_prompt)
        if len(pairs) != len(asst_msgs):
            return None, {"replayed": 0, "tail_effort_ids": (), "effort_num": req_eff, "effortless_hash": None}

        p0, a0 = pairs[0]
        p0_ids = self._encode_cached(p0, changed, encode_fn)
        fp0 = assistant_fingerprint(asst_msgs[0].get("content"), asst_msgs[0].get("tool_calls"))
        eff0 = _EFFORT_RE.search(p0)
        eff0_num = eff0.group(1) if eff0 else req_eff
        eff0_hash = None

        with self._lock:
            hit0 = self._by_prefix.get((canonical_prefix_hash(p0_ids, image_pad_id), fp0))
        if hit0 is None and eff0 is not None:
            stripped0 = p0[:eff0.start()] + p0[eff0.end():]
            eff0_hash = canonical_prefix_hash(self._encode_cached(stripped0, changed, encode_fn), image_pad_id)
            with self._lock:
                ef_hit = self._by_effortless.get((eff0_hash, fp0))
            if ef_hit is not None and ef_hit[0] != eff0_num:
                orig_eff = ef_hit[0]
                p0 = p0[:eff0.start()] + _effort_header(orig_eff) + p0[eff0.end():]
                p0_ids = self._encode_cached(p0, changed, encode_fn)
                eff0_num = orig_eff

        out: list[int] = []
        replayed = 0
        active_eff = eff0_num
        for idx, ((pre, asst_str), msg) in enumerate(zip(pairs, asst_msgs)):
            out.extend(p0_ids if idx == 0 else self._encode_cached(pre, changed, encode_fn))
            ph = canonical_prefix_hash(out, image_pad_id)
            fp = fp0 if idx == 0 else assistant_fingerprint(msg.get("content"), msg.get("tool_calls"))
            with self._lock:
                entry = self._by_prefix.get((ph, fp))
                if entry is not None:
                    self._by_prefix.move_to_end((ph, fp))
            req_rc = (msg.get("reasoning_content") or "").strip() if isinstance(msg.get("reasoning_content"), str) else ""
            if entry is not None and (not req_rc or req_rc == entry.reasoning_norm):
                out.extend(entry.raw_ids)
                replayed += 1
                if entry.effort_num is not None:
                    active_eff = entry.effort_num
            else:
                out.extend(self._encode_cached(asst_str, changed, encode_fn))

        out.extend(self._encode_cached(tail, changed, encode_fn))
        tail_effort_ids: tuple[int, ...] = ()
        if req_eff is not None and active_eff is not None and active_eff != req_eff:
            tail_effort_ids = tuple(tok.encode(_effort_header(req_eff), parse_special=True))
            out.extend(tail_effort_ids)
        return out, {
            "replayed": replayed,
            "tail_effort_ids": tail_effort_ids,
            "effort_num": req_eff,
            "effortless_hash": eff0_hash,
        }
