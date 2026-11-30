from __future__ import annotations

import re
from dataclasses import dataclass

_ALLOC = re.compile(r"allocating (\d+(?:\.\d+)?) MiB on device (\d+): (?:cuda|hip)Malloc failed: out of memory", re.I)
_BUFFER = re.compile(r"failed to allocate (?:CUDA|ROCm|HIP|MUSA)(\d+) buffer of size (\d+)", re.I)
_GENERIC = re.compile(r"(?:cuda|hip)Malloc failed: out of memory", re.I)

READER_NEEDS_MIB = 1536
READER_NEEDS_AT_LIMIT_MIB = 3674
READER_LIMIT_DEFAULT = 1024
READER_LIMIT_LARGEST = 16384

def reader_needs_mib(max_tokens: int | None = None) -> float:
    limit = READER_LIMIT_DEFAULT if max_tokens is None else int(max_tokens)
    if limit == 0:
        limit = READER_LIMIT_LARGEST
    limit = min(max(limit, READER_LIMIT_DEFAULT), READER_LIMIT_LARGEST)
    return READER_NEEDS_MIB + (limit - READER_LIMIT_DEFAULT) * (READER_NEEDS_AT_LIMIT_MIB - READER_NEEDS_MIB) / (READER_LIMIT_LARGEST - READER_LIMIT_DEFAULT)

def whole_need_mib(failed_mib: float | None, max_tokens: int | None = None) -> float:
    return max(float(failed_mib or 0.0), reader_needs_mib(max_tokens))

@dataclass(frozen=True)
class NoRoom:
    device: int | None = None
    need_mib: float | None = None

def find(text_or_lines) -> NoRoom | None:
    lines = text_or_lines.splitlines() if isinstance(text_or_lines, str) else [str(x) for x in text_or_lines or []]
    alloc = buffer = None
    generic = False
    for line in lines:
        m = _ALLOC.search(line)
        if m:
            alloc = NoRoom(int(m.group(2)), float(m.group(1)))
            continue
        m = _BUFFER.search(line)
        if m:
            buffer = NoRoom(int(m.group(1)), int(m.group(2)) / 1048576.0)
            continue
        if _GENERIC.search(line):
            generic = True
    return alloc or buffer or (NoRoom() if generic else None)

def physical_card(device: int | None, visible) -> int | None:
    if device is None:
        return None
    if isinstance(visible, str):
        visible = [x for x in re.split(r"[,\s]+", visible.strip()) if x]
    if visible:
        try:
            return int(str(visible[device]).strip())
        except (IndexError, ValueError):
            return None
    return device

def _gb(mib: float) -> str:
    gb = mib / 1024.0
    return f"{gb:.1f} GB" if gb >= 0.05 else "less than 0.1 GB"

def _facts(need_mib: float | None, free_mib: float | None) -> str:
    parts = []
    if need_mib:
        parts.append(f"it needs about {_gb(need_mib)}")
    if free_mib is not None:
        parts.append(f"{_gb(free_mib)} are free")
    return " (" + "; ".join(parts) + ")" if parts else ""

def _card(card: int | None) -> str:
    return f"graphics card {card}" if card is not None else "the graphics card"

def on_processor(card: int | None = None, need_mib: float | None = None, free_mib: float | None = None) -> str:
    return (f"Pictures are read on the processor, which is slower: {_card(card)} has no room for the picture reader{_facts(need_mib, free_mib)}. "
            "To read them on the card, close the other programs that use it and start again.")

def not_started_on_processor(card: int | None = None, log_path: str | None = None) -> str:
    where = f" on graphics card {card}" if card is not None else ""
    why = f" The reason is in the engine's log: {log_path}." if log_path else ""
    return f"Pictures are read on the processor, which is slower: the picture reader could not start{where}.{why}"

def could_not_start(card: int | None = None, need_mib: float | None = None, free_mib: float | None = None) -> tuple[str, str]:
    return (f"The picture reader could not start: {_card(card)} has no room for it{_facts(need_mib, free_mib)}.",
            "Close the other programs that use the card and start again, or add --vision off to start without pictures.")
