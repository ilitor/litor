from __future__ import annotations
import sys
if sys.platform == "win32":

    sys.modules["_wmi"] = None

import argparse
import os
from pathlib import Path
import sys

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instances", type=int)
    parser.add_argument("--exclude-pid", type=int, action="append", default=[])
    options = parser.parse_args()
    try:
        reserved: set[int] = set()
        for pid in options.exclude_pid:
            try:
                reserved.update(os.sched_getaffinity(pid))
            except ProcessLookupError:
                continue
        groups = partition_cpu_sets(options.instances, os.sched_getaffinity(0), reserved)
    except (OSError, ValueError) as error:
        print(f"CPU affinity: {error}", file=sys.stderr)
        return 1
    for group in groups:
        print(",".join(str(cpu) for cpu in group))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
