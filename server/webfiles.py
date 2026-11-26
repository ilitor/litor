from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"

LOCALE = re.compile(r"^/web/locales/(?P<name>[a-z]{2,3}(?:-[A-Z]{2})?\.json)$")

VENDOR_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".woff2": "font/woff2"}
VENDOR_PREFIX = "/web/vendor/katex/"

def subtree_file(path: str, web: Path = WEB):
    if any(c in path for c in ("\\", ":", "%", "\0")) or ".." in path:
        return None
    m = LOCALE.match(path)
    if m:
        f = web / "locales" / m.group("name")
        return (f, "application/json; charset=utf-8") if f.is_file() else None
    if path.startswith(VENDOR_PREFIX):
        vendor = (web / "vendor" / "katex").resolve()
        f = (vendor / path[len(VENDOR_PREFIX):]).resolve()
        ctype = VENDOR_TYPES.get(f.suffix)
        if ctype and f.is_relative_to(vendor) and f.is_file():
            return f, ctype
    return None
