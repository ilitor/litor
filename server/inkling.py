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

