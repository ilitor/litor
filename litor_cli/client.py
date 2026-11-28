from __future__ import annotations

import json
import math
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

MAX_BODY = 2 * 1024 * 1024

def complete_slots(work: dict) -> list[dict] | None:
    slots, effective = work.get("slots"), work.get("slots_effective")
    if (not isinstance(slots, list) or not isinstance(effective, int) or
            isinstance(effective, bool) or effective <= 0 or len(slots) != effective):
        return None
    identities: set[int] = set()
    for row in slots:
        if not isinstance(row, dict):
            return None
        index, state = row.get("slot"), row.get("state")
        if (not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < effective or
                index in identities or state not in ("idle", "reading", "decoding")):
            return None
        identities.add(index)
    return slots

class ClientError(Exception):
    def __init__(self, message: str, exit_code: int = 3, *, http_status: int | None = None):
        super().__init__(message)
        self.exit_code = exit_code
        self.http_status = http_status

def this_computer(host: str) -> bool:
    host = (host or "").strip("[]").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        from litor_cli.launch import access
        return host in {a.lower() for a in access.local_addresses()}
    except Exception:
        return False

def server_url(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("URL must be an http(s) server root")
    u = urllib.parse.urlsplit(raw)
    if u.scheme not in ("http", "https") or not u.hostname or "@" in u.netloc:
        raise ValueError("URL must be an http(s) server root without embedded credentials")
    if u.path not in ("", "/") or u.query or u.fragment:
        raise ValueError("URL must be the server root, without a path, query or fragment")
    try:
        port = u.port
    except ValueError as e:
        raise ValueError("invalid server port") from e
    host = u.hostname.lower()
    local = this_computer(host)
    if u.scheme != "https" and not local:
        raise ValueError("remote monitoring requires HTTPS or a local SSH tunnel")
    authority = f"[{host}]" if ":" in host else host
    return f"{u.scheme}://{authority}{':' + str(port) if port is not None else ''}"

def url_prefix(value: str) -> str:
    if not isinstance(value, str) or len(value) > 256:
        raise ValueError("connection prefix must be a short URL path")
    if value in ("", "/"):
        return ""
    parts = value.split("/")
    if parts[0] or len(parts) < 2 or any(not re.fullmatch(r"[A-Za-z0-9._~-]+", part) or part in (".", "..")
                                               for part in parts[1:]):
        raise ValueError("connection prefix must use simple /path segments without traversal")
    return value

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None

@dataclass(frozen=True)
class Endpoint:
    root: str
    credential: str | None = None
    timeout: float = 3.0
    prefix: str = ""

    def __post_init__(self):
        object.__setattr__(self, "root", server_url(self.root))
        object.__setattr__(self, "prefix", url_prefix(self.prefix))
        if not 0 < self.timeout <= 30:
            raise ValueError("timeout must be between 0 and 30 seconds")

    @property
    def base_url(self) -> str:
        return self.root + self.prefix

    def get(self, path: str) -> dict[str, Any]:
        if path not in ("/v1/telemetry", "/v1/status", "/metrics", "/health"):
            raise ValueError("endpoint is not part of the read-only telemetry contract")
        headers = {"Accept": "application/json", "User-Agent": "Litor-Terminal/0.1"}
        if self.credential:
            headers["Authorization"] = "Bearer " + self.credential
        req = urllib.request.Request(self.base_url + path, headers=headers)
        direct = [urllib.request.ProxyHandler({})] if this_computer(urllib.parse.urlsplit(self.base_url).hostname or "") else []
        opener = urllib.request.build_opener(_NoRedirect, *direct)
        try:
            with opener.open(req, timeout=self.timeout) as response:
                content_type = response.headers.get("Content-Type", "")
                if "application/json" not in content_type:
                    raise ClientError("server did not return JSON telemetry")
                body = response.read(MAX_BODY + 1)
                if len(body) > MAX_BODY:
                    raise ClientError("telemetry response exceeds the 2 MiB limit")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise ClientError("telemetry authentication or permission failed", 4, http_status=e.code) from e
            if e.code in (301, 302, 303, 307, 308):
                raise ClientError("telemetry endpoint redirected; use the final server root",
                                  http_status=e.code) from e
            raise ClientError(f"telemetry request failed: HTTP {e.code}", http_status=e.code) from e
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as e:
            raise ClientError(f"cannot reach Litor server: {type(e).__name__}") from e
        try:
            data = json.loads(body)
        except (ValueError, UnicodeDecodeError, RecursionError) as e:
            raise ClientError("server returned malformed JSON telemetry") from e
        if not isinstance(data, dict):
            raise ClientError("server returned a non-object telemetry response")
        return data

    def snapshot(self) -> dict[str, Any]:
        try:
            snapshot = self.get("/v1/telemetry")
        except ClientError as e:
            if e.http_status != 404:
                raise
        else:
            if snapshot.get("schema_version") != 1:
                raise ClientError("incompatible telemetry schema version", 5)
            return sanitize_telemetry(snapshot)
        try:
            metrics = self.get("/metrics")
        except ClientError as e:
            if e.http_status != 404:
                raise
            return sanitize_telemetry(normalize_status_only(self.get("/v1/status")))
        status = self.get("/v1/status")
        return sanitize_telemetry(normalize_legacy(metrics, status))

def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return value

def _short(value: Any, limit: int = 120) -> str | None:
    if not isinstance(value, str):
        return None

    return "".join(c if c.isprintable() and c not in "\x1b\x7f" else " " for c in value)[:limit]

def _object(value: Any) -> dict:
    return value if isinstance(value, dict) else {}

def _rows(value: Any, fields: tuple[str, ...], limit: int) -> list[dict]:
    if not isinstance(value, list):
        return []
    out = []
    for item in value[:limit]:
        if not isinstance(item, dict):
            continue
        out.append({key: _short(item.get(key)) if key in ("id", "request_id", "state", "name", "finish")
                    else _number(item.get(key)) for key in fields})
    return out

def card_link(row: Any, gap: bool = True, show_gen: bool = True) -> str:
    if not isinstance(row, dict):
        return ""
    gen = _number(row.get("pcie_gen"))
    if gen is None:
        gen = _number(row.get("pcie_gen_max"))
    if gen is None:
        return ""
    width, cap = _number(row.get("pcie_width")), _number(row.get("pcie_width_max"))
    if not show_gen:
        return f"x{int(width)}" if width else ""
    return (f"Gen{int(gen)}" + (f" x{int(width)}" if width else "")
            + (f" of x{int(cap)}" if gap and width and cap and cap > width else ""))

def _selected_devices(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    selected: list[int] = []
    for index in value[:16]:
        if type(index) is int and 0 <= index <= 65535 and index not in selected:
            selected.append(index)
    return selected

def _replica_devices(value: Any) -> list[dict]:
    if not isinstance(value, list):
        return []
    rows, seen_replicas, seen_devices = [], set(), set()
    for entry in value[:16]:
        if not isinstance(entry, dict):
            continue
        replica = entry.get("replica")
        raw = entry.get("devices")
        devices = _selected_devices(raw)
        if (type(replica) is not int or not 0 <= replica < 16 or replica in seen_replicas or
                not isinstance(raw, list) or not devices or len(devices) != len(raw) or
                any(device in seen_devices for device in devices)):
            continue
        rows.append({"replica": replica, "devices": devices})
        seen_replicas.add(replica)
        seen_devices.update(devices)
    return rows

def _replica_stages(value: Any, devices: list[dict]) -> list[dict]:
    if not isinstance(value, list):
        return []
    cards = {row["replica"]: set(row["devices"]) for row in devices}
    rows, seen = [], set()
    for raw in value[:16]:
        if not isinstance(raw, dict):
            continue
        replica = raw.get("replica")
        if type(replica) is not int or not 0 <= replica < 16 or replica in seen:
            continue
        seen.add(replica)
        stages = _stage_rows(raw.get("stages"))
        allowed = cards.get(replica, set())
        for stage in stages:
            if stage["device_index"] not in allowed:
                stage["device_index"] = None
        rows.append({"replica": replica, "stages": stages,
                     "resolved": bool(stages) and all(stage["device_index"] is not None for stage in stages)})
    return rows

_ACTIVITY_EVENTS = frozenset(("queued", "admitted", "reading", "first_token", "finished",
                              "cancelled", "disconnected", "timeout", "error"))
_ACTIVITY_OUTCOMES = frozenset(("stop", "length", "cancel", "disconnect", "timeout", "error"))

def _activity(value: Any) -> dict:
    if not isinstance(value, dict) or type(value.get("last_seq")) is not int or value["last_seq"] < 0 \
            or not isinstance(value.get("events"), list):
        return {"available": False, "last_seq": None, "events": []}
    last_seq = value["last_seq"]
    events = []
    previous = 0
    for row in value["events"][-32:]:
        if not isinstance(row, dict):
            continue
        seq, at, request_id, event = (row.get(k) for k in ("seq", "at", "request_id", "event"))
        if (type(seq) is not int or seq <= previous or seq > last_seq or
                not isinstance(at, (int, float)) or isinstance(at, bool) or not math.isfinite(at) or
                not 0 <= at <= 4_102_444_800 or
                not isinstance(request_id, str) or not re.fullmatch(r"[0-9a-f]{12}", request_id) or
                not isinstance(event, str) or event not in _ACTIVITY_EVENTS):
            continue
        outcome = row.get("outcome")
        if outcome is not None and (not isinstance(outcome, str) or outcome not in _ACTIVITY_OUTCOMES):
            continue
        events.append({"seq": seq, "at": at, "request_id": request_id,
                       "event": event, "outcome": outcome})
        previous = seq
    return {"available": True, "last_seq": last_seq, "events": events}

def _stage_rows(value: Any) -> list[dict]:
    if not isinstance(value, list) or not 2 <= len(value) <= 16:
        return []
    out, next_layer = [], 0
    for i, row in enumerate(value):
        if not isinstance(row, dict):
            return []
        stage, first, last = row.get("stage"), row.get("layer_start"), row.get("layer_end")
        ordinal, device = row.get("engine_ordinal"), row.get("device_index")
        if (not all(isinstance(v, int) and not isinstance(v, bool) for v in (stage, first, last, ordinal))
                or stage != i or first != next_layer or last < first or last > 65535
                or not 0 <= ordinal <= 15
                or (device is not None and (not isinstance(device, int) or isinstance(device, bool)
                                            or not 0 <= device <= 65535))):
            return []
        out.append({"stage": stage, "layer_start": first, "layer_end": last,
                    "engine_ordinal": ordinal, "device_index": device})
        next_layer = last + 1
    return out

def _batch_sample(work: dict) -> dict | None:
    windows, rows, active = (work.get(k) for k in
                             ("batch_sample_windows", "batch_sample_rows", "batch_sample_active_rows"))
    age = _number(work.get("batch_sample_age_s"))
    span = _number(work.get("batch_sample_span_s"))
    if (not all(type(v) is int for v in (windows, rows, active)) or
            not 1 <= windows <= 1_000_000_000 or not 1 <= active <= rows <= windows * 8 or
            age is None or not 0 <= age <= 86_400 or span is None or not 0 < span <= 86_400):
        return None
    return {"effective_rows_window": rows / windows, "batch_active_rows_window": active / windows,
            "batch_sample_windows": windows, "batch_sample_rows": rows,
            "batch_sample_active_rows": active, "batch_sample_span_s": span,
            "batch_sample_age_s": age}

def _replica_batches(value: Any) -> list[dict]:
    if not isinstance(value, list):
        return []
    rows, seen = [], set()
    for raw in value[:16]:
        if not isinstance(raw, dict):
            continue
        replica = raw.get("replica")
        if type(replica) is not int or not 0 <= replica < 16 or replica in seen:
            continue
        seen.add(replica)
        rows.append({"replica": replica, **(_batch_sample(raw) or {})})
    return rows

def _stage_sample(work: dict, known_stages: int) -> dict | None:
    elapsed = work.get("stage_sample_elapsed_us")
    busy = work.get("stage_in_flight_us")
    age = _number(work.get("stage_sample_age_s"))
    if type(elapsed) is not int or not 1 <= elapsed <= 86_400_000_000 or \
            not isinstance(busy, list) or not 2 <= len(busy) <= 16 or \
            (known_stages and len(busy) != known_stages) or \
            age is None or not 0 <= age <= 86_400 or \
            any(type(value) is not int or not 0 <= value <= elapsed for value in busy):
        return None
    return {"stage_in_flight": [
                {"stage": i, "percent": round(100.0 * value / elapsed, 1),
                 "in_flight_ms": round(value / 1000.0, 3)}
                for i, value in enumerate(busy)],
            "stage_sample_span_s": elapsed / 1_000_000.0,
            "stage_sample_age_s": age}

def _replica_stage_samples(value: Any, replica_stages: list[dict]) -> list[dict]:
    if not isinstance(value, list):
        return []
    counts = {row["replica"]: len(row["stages"]) for row in replica_stages}
    rows, seen = [], set()
    for raw in value[:16]:
        if not isinstance(raw, dict):
            continue
        replica = raw.get("replica")
        if type(replica) is not int or not 0 <= replica < 16 or replica in seen:
            continue
        seen.add(replica)
        rows.append({"replica": replica, **(_stage_sample(raw, counts.get(replica, 0)) or {})})
    return rows

