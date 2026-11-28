from __future__ import annotations

import math
import unicodedata
from typing import Any

from litor_cli import nav
from litor_cli.client import card_link, complete_slots

VIEWS = ("overview", "serving", "requests", "engine", "hardware", "logs")

def activity_continuity_notice(snapshot: dict) -> str | None:
    state = snapshot.get("activity_continuity") or {}
    if not isinstance(state, dict):
        return None
    if state.get("regressed") is True:
        return "Activity sequence reset without an instance change"
    gap = state.get("gap") or {}
    if not isinstance(gap, dict):
        return None
    start, end = gap.get("from_seq"), gap.get("to_seq")
    if type(start) is int and type(end) is int and 0 < start <= end:
        return f"Missed activity #{start}-{end} (retention gap)"
    if state.get("restarted") is True:
        return "Serving restarted; activity sequence reset"
    return None

def group_occupancy(work: dict) -> dict[int, tuple[int, int]] | None:
    slots = complete_slots(work)
    if slots is None:
        return None
    groups: dict[int, tuple[int, int]] = {}
    reported_count = work.get("groups")
    for row in slots:
        group = row.get("group")
        if (not isinstance(group, int) or isinstance(group, bool) or group < 0 or
                isinstance(reported_count, int) and not isinstance(reported_count, bool) and
                reported_count > 0 and group >= reported_count):
            return None
        busy, total = groups.get(group, (0, 0))
        groups[group] = (busy + (row["state"] != "idle"), total + 1)
    return groups

def _emoji(char: str) -> bool:
    code = ord(char)
    return 0x1F000 <= code <= 0x1FAFF or 0x2600 <= code <= 0x27BF

def _regional_indicator(char: str) -> bool:
    return 0x1F1E6 <= ord(char) <= 0x1F1FF

def _clusters(value: Any):
    current = ""
    join_emoji = False
    for char in unicodedata.normalize("NFC", str(value) if value is not None else "--"):
        category = unicodedata.category(char)
        if char == "\u200d":
            if current and any(_emoji(piece) for piece in current):
                current += char
                join_emoji = True
            continue
        if not char.isprintable() or category in ("Cf", "Cc", "Cs"):
            continue
        mark = category in ("Mn", "Mc", "Me") or 0x1F3FB <= ord(char) <= 0x1F3FF
        if mark:
            if current:
                current += char
            continue
        if join_emoji:
            join_emoji = False
            if _emoji(char):
                current += char
                continue
            yield current.rstrip("\u200d")
            current = char
            continue
        if _regional_indicator(char) and len(current) == 1 and _regional_indicator(current):
            current += char
            continue
        if current:
            yield current
        current = char
    if current:
        yield current.rstrip("\u200d")

def _cluster_width(cluster: str) -> int:
    if "\u200d" in cluster or "\ufe0f" in cluster:
        return 2
    if len(cluster) == 2 and all(_regional_indicator(char) for char in cluster):
        return 2
    width = 0
    for char in cluster:
        if unicodedata.category(char) in ("Mn", "Mc", "Me") or 0x1F3FB <= ord(char) <= 0x1F3FF:
            continue
        width += 2 if unicodedata.east_asian_width(char) in ("W", "F") or \
                      0x1F000 <= ord(char) <= 0x1FAFF else 1
    return width

def display_width(value: str) -> int:
    return sum(_cluster_width(cluster) for cluster in _clusters(value))

def safe(value: Any, width: int = 80) -> str:
    cells = 0
    out = []
    for cluster in _clusters(value):
        needed = _cluster_width(cluster)
        if cells + needed > max(0, width):
            break
        out.append(cluster)
        cells += needed
    return "".join(out)

def field(value: Any, width: int) -> str:
    text = safe(value, width)
    return text + " " * max(0, width - display_width(text))

def number(value: Any, unit: str = "", digits: int = 0) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "--"
    return f"{value:,.{digits}f}{unit}" if digits else f"{value:,.0f}{unit}"

def _line(text: str, width: int) -> str:
    return safe(text, width)

def _queue_wait(row: dict, sampled_at: Any) -> float | None:
    queued = row.get("queued_at")
    if not isinstance(queued, (int, float)) or isinstance(queued, bool) or not math.isfinite(queued):
        return None
    admitted = row.get("admitted_at")
    end = admitted if isinstance(admitted, (int, float)) and not isinstance(admitted, bool) and math.isfinite(admitted) else sampled_at
    if not isinstance(end, (int, float)) or isinstance(end, bool) or not math.isfinite(end):
        return None
    return max(0.0, end - queued)

def _request_work(row: dict) -> str:
    read = row.get("prompt_read")
    if row.get("state") == "reading":
        return f"read {number(read)} new" if read is not None else "read --"
    return f"out {number(row.get('generated'))}"

def _replica_prefix(row: dict) -> str:
    replica = row.get("replica")
    return f"Replica {replica}   " if type(replica) is int and 0 <= replica < 16 else ""

def _replica_short(row: dict) -> str:
    replica = row.get("replica")
    return f"r{replica} " if type(replica) is int and 0 <= replica < 16 else ""

def _request_detail(row: dict, sampled_at: Any, width: int) -> list[str]:
    return ["", "REQUEST DETAIL  (read only)",
            _line(f"ID {safe(row.get('id'), 24)}   State {safe(row.get('state'), 16)}", width),
            _line(f"{_replica_prefix(row)}Slot {number(row.get('slot'))}   Group {number(row.get('group'))}   Queue wait {number(_queue_wait(row, sampled_at), ' s', 1)}", width),
            _line(f"Prompt {number(row.get('prompt_tokens'))} tokens   {_request_work(row)}", width),
            _line(f"First engine token {number(row.get('first_engine_token_s'), ' s', 3)} [since queue entry]  |  No prompt text", width)]

def _recent_detail(row: dict, width: int) -> list[str]:
    return ["", "RECENT REQUEST DETAIL  (read only)",
            _line(f"ID {safe(row.get('id'), 24)}   Finish {safe(row.get('finish'), 16)}", width),
            _line(f"Prompt {number(row.get('prompt_tokens'))}   Cached {number(row.get('reused'))}   Output {number(row.get('output_tokens'))} tokens", width),
            _line(f"Duration {number(row.get('duration_s'), ' s', 2)}   Prompt {number(row.get('prompt_ms'), ' ms', 1)}   Decode {number(row.get('decode_ms'), ' ms', 1)}", width),
            _line(f"First engine token {number(row.get('first_engine_token_s'), ' s', 3)} [since queue entry]  |  No prompt text", width)]

def request_rows(snapshot: dict, filter_text: str = "", *, limit: int | None = None) -> tuple[list[dict], list[dict]]:
    work = snapshot.get("work") or {}
    live = (work.get("requests") or [])[:limit]
    recent = (snapshot.get("recent") or [])[:limit]
    needle = filter_text.lower()
    if needle:

        live = [row for row in live if needle in (safe(row.get("id")) + " " + safe(row.get("state")) + " live").lower()]
        recent = [row for row in recent if needle in (safe(row.get("id")) + " " + safe(row.get("finish")) + " done").lower()]
    return live, recent

def no_requests_text(filter_text: str = "") -> str:
    if not filter_text:
        return "No request summaries"
    return f"No requests match this filter ({safe(filter_text, 30)}). It looks at the id, the state, and live or done. Esc clears it."

def activity_rows(snapshot: dict, filter_text: str = "") -> list[dict]:
    rows = (snapshot.get("activity") or {}).get("events") or []
    needle = filter_text.lower()
    return [row for row in rows if isinstance(row, dict) and
            (not needle or needle in (safe(row.get("request_id")) + " " + safe(row.get("event")) +
                                      " " + safe(row.get("outcome"))).lower())]

def short_gpu(name: str | None) -> str:
    if not name:
        return "graphics card"
    for prefix in ("NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "AMD ", "Intel(R) ", "Intel "):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name

def shares_memory(name: object) -> bool:
    low = str(name or "").lower()
    return any(k in low for k in ("apple", "gb10", "strix halo", "8060s", "8050s", "8040s", "gfx1151"))

def _device(row: dict, width: int) -> str:
    idx = row.get("index")
    label = f"GPU {idx if idx is not None else '?'}"
    used, total = row.get("mem_used"), row.get("mem_total")
    unified = shares_memory(row.get("name")) and used is None and total is None
    mem = "shared memory" if unified else f"{number(used / 2**30 if isinstance(used, (int, float)) else None, '', 1)}/{number(total / 2**30 if isinstance(total, (int, float)) else None, ' GiB', 1)}"
    if width < 80:
        return _line(f"{label:<7} {mem:<17} util {number(row.get('util'), '%')}", width)
    name = short_gpu(row.get("name")) if row.get("name") else None
    link = "" if shares_memory(row.get("name")) else card_link(row)
    base = (f"{label:<7} {field(name, 20)} {mem:<17} {number(row.get('util'), '%'):>5}  {number(row.get('temp'), ' C'):>6}"
            f"  {number(row.get('power'), ' W'):>7}")

    if link and len(link) > width - len(base) - 2:
        link = card_link(row, gap=False)
    return _line(base + (f"  {link:>8}" if link else ""), width)

def _device_stage(topology: dict, index: Any, width: int) -> str:
    if str(topology.get("mode") or "").startswith("replicas"):
        for row in topology.get("replica_devices") or []:
            if index in row.get("devices", []):
                replica = row["replica"]
                plan = next((entry for entry in topology.get("replica_stages") or []
                             if entry["replica"] == replica), None)
                assigned = [stage for stage in plan["stages"] if stage.get("device_index") == index] if plan else []
                if assigned:
                    ranges = ", ".join(f"{stage['stage']}:{stage['layer_start']}-{stage['layer_end']}"
                                       for stage in assigned)
                    return _line(f"Replica R{replica} stage/layers {ranges} [engine log]", width)
                cards = ",".join(str(device) for device in row["devices"])
                return _line(f"Replica R{replica} [configured cards {cards}; stage map unavailable]", width)
        return "Replica card assignment unavailable"
    stages = topology.get("stages") or []
    if topology.get("resolved") is True and stages:
        assigned = [row for row in stages if row.get("device_index") == index]
        if assigned:
            ranges = ", ".join(f"{number(row.get('stage'))}:{number(row.get('layer_start'))}-{number(row.get('layer_end'))}"
                               for row in assigned)
            return _line(f"Stage/layers {ranges} [engine log]", width)
        return "Selected card is not an engine stage"
    return ("Engine stage ranges reported; card mapping unavailable" if stages else
            "Stage/layer mapping unavailable")

def _batch_window(work: dict, width: int) -> str:
    replica_batches = work.get("replica_batches") or []
    if replica_batches:
        shown = sorted(replica_batches, key=lambda row: row["replica"])[:2]
        parts = [f"R{row['replica']} {number(row.get('effective_rows_window'), '', 1)}/"
                 f"{number(row.get('batch_active_rows_window'), '', 1)}"
                 + (f" age {number(row.get('batch_sample_age_s'), 's', 1)}" if width >= 80 else "")
                 for row in shown]
        extra = max(0, len(replica_batches) - len(shown))
        return _line("Batch rows/window processed/active " + "  ".join(parts)
                     + (f" +{extra} replicas" if extra else ""), width)
    rows = work.get("effective_rows_window")
    if not isinstance(rows, (int, float)):
        return _line("Batch rows/window --" if width < 60 else
                     "Batch rows/window -- [no engine batch sample]", width)
    active = work.get("batch_active_rows_window")
    if width < 60:
        return _line(f"Batch {number(rows, '', 1)} processed / {number(active, '', 1)} active", width)
    windows = work.get("batch_sample_windows")
    span = work.get("batch_sample_span_s")
    age = work.get("batch_sample_age_s")
    return _line(f"Batch rows/window {number(rows, '', 1)} processed / {number(active, '', 1)} active "
                 f"[{number(windows)} windows/{number(span, 's', 1)}, {number(age, 's', 1)} old]", width)

def _stage_in_flight(work: dict, width: int) -> str:
    replica_samples = work.get("replica_stage_samples") or []
    if replica_samples:
        parts = []
        for row in replica_samples[:2]:
            stages = row.get("stage_in_flight") or []
            values = " ".join(f"S{stage['stage']} {number(stage['percent'], '%', 0)}"
                              for stage in stages)
            parts.append(f"R{row['replica']} {values or '--'}")
        extra = max(0, len(replica_samples) - 2)
        return _line("Replica host span " + "  ".join(parts)
                     + (f" +{extra} see Engine" if extra else "") + " [not GPU util]", width)
    stages = work.get("stage_in_flight") or []
    if not stages:
        return _line("Stage in-flight -- [no pipeline sample]", width)
    values = " ".join(f"S{row['stage']} {number(row['percent'], '%', 0)}" for row in stages)
    if width < 60:
        compact = "/".join(number(row["percent"], "", 0) for row in stages)
        return _line(f"Stages {compact}% in-flight [host]", width)
    span, age = work.get("stage_sample_span_s"), work.get("stage_sample_age_s")
    return _line(f"Stage in-flight {values} [host, {number(span, 's', 1)}, {number(age, 's', 1)} old]", width)

def _device_detail(row: dict, topology: dict, width: int) -> list[str]:
    used, total = row.get("mem_used"), row.get("mem_total")
    used_gib = used / 2**30 if isinstance(used, (int, float)) else None
    total_gib = total / 2**30 if isinstance(total, (int, float)) else None
    unified = shares_memory(row.get("name"))
    return ["DEVICE DETAIL  (read only)",
            _line(f"GPU {number(row.get('index'))}   {safe(row.get('name'), 30)}", width),
            _line((f"Memory shared with the computer   Util {number(row.get('util'), '%')}" if unified and used_gib is None and total_gib is None else
                   f"VRAM {number(used_gib, ' GiB', 1)} / {number(total_gib, ' GiB', 1)}   Util {number(row.get('util'), '%')}"), width),
            _line(f"Temperature {number(row.get('temp'), ' C')}   Power {number(row.get('power'), ' W')}" +

                  (f" of {number(row.get('power_limit'), ' W')}" if row.get("power_limit") is not None else "") +
                  ("   PCIe not used (memory is shared)" if unified else f"   Link {card_link(row)}" if card_link(row) else ""), width),
            _line(f"Placement {safe(topology.get('mode'), 24)}; split {safe(topology.get('configured_split'), 24)}", width),
            _device_stage(topology, row.get("index"), width)]

def _slot_detail(row: dict, width: int) -> list[str]:
    return ["", "SLOT DETAIL  (read only)",
            _line(f"{_replica_prefix(row)}Slot {number(row.get('slot'))}   Group {number(row.get('group'))}   State {safe(row.get('state'), 16)}", width),
            _line(f"Request {safe(row.get('request_id'), 24)}   Held {number(row.get('held_tokens'))} tokens", width),
            _line(f"Prompt {number(row.get('prompt_tokens'))}   New read {number(row.get('prompt_read'))}   Output {number(row.get('generated'))}", width),
            _line(f"Elapsed {number(row.get('elapsed_s'), ' s', 1)}   Slot rate {number(row.get('tok_s'), ' tok/s', 1)}", width),
            "Group is a pipeline batch group, not a GPU assignment"]

def _row_window(rows: list[dict], selected: int, capacity: int) -> tuple[int, int, int]:
    index = min(max(0, selected), max(0, len(rows) - 1))
    start = min(max(0, index - capacity // 2), max(0, len(rows) - capacity))
    return index, start, min(start + capacity, len(rows))

def render_view(snapshot: dict, view: str, width: int = 80, height: int = 24,
                selected: int = 0, frozen: bool = False, filter_text: str = "",
                glyphs: str = "ascii", connection: str = "", serving_pane: str = "devices",
                detail: bool = False, connection_state: str | None = None, connect: bool = False) -> str:
    out = _render_view(snapshot, view, width, height, selected, frozen, filter_text, glyphs, connection, serving_pane, detail, connection_state, connect)
    if glyphs != "unicode":
        return out
    return "\n".join(("─" * len(line.rstrip()) if len(line.strip()) >= 20 and set(line.strip()) == {"-"} else line) for line in out.split("\n"))

