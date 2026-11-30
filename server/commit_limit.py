from __future__ import annotations

import re

_LINE = re.compile(
    r"WARNING the Windows commit limit is (?P<limit>[0-9]+(?:\.[0-9]+)?) GiB \(RAM \+ page file\) and (?P<left>[0-9]+(?:\.[0-9]+)?) GiB of it is left, "
    r"but this run plans (?P<planned>[0-9]+(?:\.[0-9]+)?) GiB of host allocations and keeps (?P<floor>[0-9]+(?:\.[0-9]+)?) GiB free")

def commit_warning(log_text: str) -> dict | None:
    found = None
    for line in (log_text or "").splitlines():
        m = _LINE.search(line)
        if m:
            found = m
    if found is None:
        return None
    return {"limit_gib": float(found.group("limit")), "left_gib": float(found.group("left")),
            "planned_gib": float(found.group("planned")), "floor_gib": float(found.group("floor"))}
