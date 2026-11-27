from __future__ import annotations

import os

SELF_CGROUP = "/proc/self/cgroup"
CGROUP_ROOT = "/sys/fs/cgroup"
MEMINFO = "/proc/meminfo"

def _levels(root: str, group: str) -> list[str]:
    levels = [root]
    at = root
    for part in [p for p in group.split("/") if p]:
        if part in (".", ".."):
            return []
        at = os.path.join(at, part)
        if not os.path.isdir(at):
            break
        levels.append(at)
    return levels if os.path.isdir(root) else []

def memory_limit(self_cgroup: str = SELF_CGROUP, root: str = CGROUP_ROOT) -> int | None:
    limits = [limit for limit, _, _ in limited_levels(self_cgroup, root)]
    return min(limits) if limits else None

