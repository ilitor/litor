from __future__ import annotations

import json
import sys
from typing import Any

from litor_cli.client import ClientError, Endpoint
from litor_cli.render import activity_label

def _emit(record: dict[str, Any], machine: bool) -> None:
    if machine:
        print(json.dumps({"schema_version": 1, **record}, ensure_ascii=False, allow_nan=False), flush=True)
    elif record["type"] == "activity":
        print(activity_label(record, 120), flush=True)
    elif record["type"] == "gap":
        print(f"Activity #{record['from_seq']}–#{record['to_seq']} is absent from this bounded feed", flush=True)
    elif record["type"] == "instance_change":
        print("Serving instance changed; activity sequence restarted", flush=True)

def activity_delta(snapshot: dict, instance_id: str | None, cursor: int | None) -> tuple[list[dict], str, int]:
    current_id = (snapshot.get("instance") or {}).get("id")
    activity = snapshot.get("activity") or {}
    if not current_id or not activity.get("available"):
        raise ClientError("request activity is unavailable on this server", 5)
    latest = activity["last_seq"]
    if type(latest) is not int:
        raise ClientError("invalid request activity sequence", 5)
    rows = activity["events"]
    changed = instance_id is not None and current_id != instance_id
    if changed:
        cursor = None
    elif cursor is not None and latest < cursor:
        raise ClientError("request activity sequence moved backwards without an instance change", 5)
    out: list[dict] = []
    if changed:
        out.append({"type": "instance_change", "from_instance_id": instance_id,
                    "instance_id": current_id})
    next_seq = 1 if cursor is None else cursor + 1
    for row in rows:
        seq = row["seq"]
        if seq < next_seq:
            continue
        if seq > next_seq:
            out.append({"type": "gap", "instance_id": current_id,
                        "from_seq": next_seq, "to_seq": seq - 1})
        out.append({"type": "activity", "instance_id": current_id, **row})
        next_seq = seq + 1
    if latest >= next_seq:
        out.append({"type": "gap", "instance_id": current_id,
                    "from_seq": next_seq, "to_seq": latest})
    return out, current_id, latest

class ActivityContinuity:

    def __init__(self) -> None:
        self.instance_id: str | None = None
        self.cursor: int | None = None
        self.gap: dict[str, int] | None = None
        self.restarted = False
        self.regressed = False

    def add(self, snapshot: dict) -> None:
        instance_id = (snapshot.get("instance") or {}).get("id")
        activity = snapshot.get("activity") or {}
        if not isinstance(instance_id, str) or not instance_id or not activity.get("available"):
            return
        latest = activity.get("last_seq")
        if type(latest) is not int:
            return
        if self.instance_id is None:

            self.instance_id, self.cursor = instance_id, latest
            return
        try:
            events, current_id, cursor = activity_delta(snapshot, self.instance_id, self.cursor)
        except ClientError:
            self.regressed = True
            return
        if current_id != self.instance_id:
            self.gap = None
            self.restarted = True
            self.regressed = False
        gaps = [event for event in events if event["type"] == "gap"]
        if gaps:
            self.gap = {"from_seq": gaps[-1]["from_seq"], "to_seq": gaps[-1]["to_seq"]}
        self.instance_id, self.cursor = current_id, cursor

    def status(self) -> dict:
        return {"gap": dict(self.gap) if self.gap else None,
                "restarted": self.restarted, "regressed": self.regressed}

