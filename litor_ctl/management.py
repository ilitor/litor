from __future__ import annotations
import sys
if sys.platform == "win32":

    sys.modules["_wmi"] = None

import contextlib
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from litor_ctl import doctor, journal, models, profiles, runtime
from litor_ctl.profiles import ProfileError

MAX_REQUEST_BYTES = 64 * 1024
def _seconds(value: object, low: float, high: float, label: str) -> float:
    if (type(value) not in (int, float) or not math.isfinite(value) or
            not low <= value <= high):
        raise ProfileError(f"{label} must be finite seconds in {low:g}..{high:g}")
    return float(value)

def _boolean(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise ProfileError(f"{label} must be true or false")
    return value

def _optional_revision(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ProfileError(f"{label} must be a 64-character lowercase SHA-256")
    return value

def _profile_revision(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{16}", value):
        raise ProfileError("if_profile_revision must be a 16-character lowercase revision")
    return value

def _optional_identity(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ProfileError(f"{label} must be a 32-character lowercase ID")
    return value

def _local_report_path(value: object, label: str) -> Path:
    if not isinstance(value, str) or len(value) > 1024 or not Path(value).is_absolute() or \
            any(ord(char) < 32 or ord(char) == 127 or
                0x202a <= ord(char) <= 0x202e or 0x2066 <= ord(char) <= 0x2069 for char in value):
        raise ProfileError(f"{label} must be an absolute local report path under 1024 characters")
    return Path(value)

def _calibration_report(profile: str, value: object, label: str) -> tuple[Path, dict]:
    from litor_ctl import calibration
    path = _local_report_path(value, label)
    report = calibration.load_report(path)
    return path, report

def main() -> int:
    try:
        payload = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
        if not payload or len(payload) > MAX_REQUEST_BYTES:
            raise ProfileError("management request must be 1..65536 bytes")
        request = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_pairs,
                             parse_constant=_reject_constant)
        with contextlib.redirect_stdout(sys.stderr):
            response = dispatch(request)
        code = 0 if response.get("ok") else response.get("exit_code", 6)
        if code != 0 and "exit_code" not in response:
            response = {**response, "exit_code": code}
    except (ProfileError, ValueError, UnicodeError) as exc:
        code = getattr(exc, "exit_code", 2)
        response = {"schema_version": 1, "ok": False, "error": str(exc), "exit_code": code}
    except OSError as exc:
        code = 6
        response = {"schema_version": 1, "ok": False,
                    "error": f"local operation failed ({type(exc).__name__})", "exit_code": code}
    except KeyboardInterrupt:
        code = 130
        response = {"schema_version": 1, "ok": False,
                    "error": "operation interrupted; completion must be checked in the journal",
                    "exit_code": code}
    print(json.dumps(response, ensure_ascii=False, allow_nan=False))
    return code

if __name__ == "__main__":
    raise SystemExit(main())
