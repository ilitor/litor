import json
import threading

class StructuredOutputError(RuntimeError):
    pass

class _ObjectOnly:

    def iter_errors(self, value):
        if not isinstance(value, dict):
            yield _ObjectError()

class _ObjectError:
    absolute_path = ()
    message = "the answer is not a JSON object"

class _Repairing:
    repair_escapes = True

    def __init__(self, inner):
        self.inner = inner

    def iter_errors(self, value):
        return self.inner.iter_errors(value)

_HEX = "0123456789abcdefABCDEF"

def repair_latex_escapes(text: str) -> str:
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1] if i + 1 < n else ""
        if nxt in ("\\", '"', "/", "b", "f", "n", "r", "t"):
            out.append(ch + nxt)
            i += 2
        elif nxt == "u" and len(text) >= i + 6 and all(c in _HEX for c in text[i + 2:i + 6]):
            out.append(text[i:i + 6])
            i += 6
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)

_jsonschema = None
_jsonschema_lock = threading.Lock()

def jsonschema_modules():
    global _jsonschema
    with _jsonschema_lock:
        if _jsonschema is None:
            try:
                from jsonschema import validators
                from jsonschema.exceptions import SchemaError
                from referencing import Registry
                from referencing.exceptions import NoSuchResource
                _jsonschema = (validators, SchemaError, Registry, NoSuchResource)
            except ImportError:
                _jsonschema = False
                print('[litor] response_format json_schema: the Python package jsonschema is not installed, so '
                      'answers are only checked to be one JSON object (python -m pip install "jsonschema>=4.23,<5")',
                      flush=True)
        return _jsonschema or None

def extract_json(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    if s.startswith("```"):
        first = s.find("\n")
        if first != -1:
            end = s.find("```", first + 1)
            if end != -1:
                s = s[first + 1:end].strip()
    start = s.find("{")
    if start == -1:
        return s
    for i, ch in enumerate(s[:start]):
        if ch != "[":
            continue
        if not s[i + 1:start].replace("[", "").strip():
            return s[i:]
        try:
            value, end = json.JSONDecoder().raw_decode(s, i)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, list) and end > start:
            return s[i:end]
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "\"":
                in_str = False
        else:
            if ch == "\"":
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
    return s[start:]

