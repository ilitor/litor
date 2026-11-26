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

