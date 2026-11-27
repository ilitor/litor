from __future__ import annotations

import json
import math
import logging
import os
import re
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

LOGGER = logging.getLogger(__name__)

class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    pass

class _GenerationTag(jinja2.ext.Extension):
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)

TEXT_PARTS = ("text", "input_text", None)

def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   TEXT_PARTS)

IMAGE_PARTS = ("image_url", "input_image", "image")

EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}

_EFFORT_QWEN = dict(EFFORT)

def use_family(family: str | None) -> None:
    EFFORT.clear()
    EFFORT.update(_EFFORT_QWEN)

def budget_effort(tokens) -> dict:
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "medium" if n < 8192 else EFFORT["high"]}

def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS for p in content)

ANTHROPIC_BLOCKS = ("text",) + IMAGE_PARTS + ("thinking", "tool_use", "tool_result", "redacted_thinking",
                                               "tool_addition")

def _check_parts(content, path: str, kinds):
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"{path} must be a string or an array of content parts")
    out = content
    for j, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in TEXT_PARTS and "text" in part and not isinstance(part["text"], str):
            raise ValueError(f"{path}[{j}].text must be a string")
        if kind == "refusal":
            if out is content:
                out = list(content)
            refusal = part.get("refusal") or ""
            if not isinstance(refusal, str):
                raise ValueError(f"{path}[{j}].refusal must be a string")
            out[j] = {"type": "text", "text": refusal}
        elif kind not in kinds:
            LOGGER.debug("%s[%d].type: content part of type %r is not read by this server; left out of the prompt",
                         path, j, kind)
    return out

THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}

VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}

TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
THINK_MARKS = {v: k for k, v in LITERAL_TAGS.items()}
CONTROL_MARK0 = 0xF0E10

def literal_tags(controls) -> dict[str, str]:
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))

def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
    for tag, mark in tags.items():
        text = text.replace(tag, mark)
    return text

def _mark_deep(v, tags: dict[str, str] = LITERAL_TAGS):
    if isinstance(v, str):
        return _mark(v, tags)
    if isinstance(v, dict):
        return {k: _mark_deep(x, tags) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x, tags) for x in v]
    return v

def _has_tag(v, tags: dict[str, str] = LITERAL_TAGS) -> bool:
    if isinstance(v, str):
        return any(tag in v for tag in tags)
    if isinstance(v, dict):
        return any(_has_tag(x, tags) for x in v.values())
    if isinstance(v, list):
        return any(_has_tag(x, tags) for x in v)
    return False

_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"

def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS):
    if not _has_tag(messages, tags) and not _has_tag(tools, tags):
        return messages, tools, False
    out = []
    own = {t: v for t, v in tags.items() if t not in TOOL_LITERAL_TAGS}
    for m in messages:
        m = dict(m)
        content = m.get("content")
        mine = own if m.get("role") == "assistant" else tags
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep(v, mine)
        if m.get("role") == "user":
            kept = _keep_tool_result_wrap(content, tags)
            if kept is not None:
                m["content"] = kept
        if m.get("role") == "assistant" and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = (content[:i] + _mark(content[i:j], own) + "</think>" +
                            _mark(content[j + len("</think>"):], own))
        out.append(m)
    return out, _mark_deep(tools, tags), True

_THINK_MARK_RE = re.compile("|".join(THINK_MARKS))

def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    marks = THINK_MARKS if tags is LITERAL_TAGS else {v: k for k, v in tags.items()}
    mark_re = _THINK_MARK_RE if tags is LITERAL_TAGS else re.compile("|".join(map(re.escape, marks)))
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), spans

ENV_TO_USER = False
_ENV_BLOCK = re.compile(r"(?:[^\n]*environment you are running in:\n)?<env>\n.*?\n</env>\n?", re.S)

def _late_system_to_user(messages: list[dict]) -> list[dict]:
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]

def _object_list(value, name: str) -> list[dict]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value

_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64

def _stable_tool_order(tools: list[dict], name_of) -> list[dict]:
    if len(tools) < 2:
        return tools
    names = [name_of(t) for t in tools]
    if len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {n: k for k, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[name_of(t)])

def _tool_list(value, wrapper: str | None) -> list[dict]:
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools")
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        schema = fn.get(key)
        if schema is not None and not isinstance(schema, dict):

            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
                             f"parameters), not {type(schema).__name__}")
    return _stable_tool_order(tools, lambda t: (t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t)["name"])

def declared_parameters(tools, name):
    for t in tools if isinstance(tools, list) else ():
        if not isinstance(t, dict):
            continue
        fn = t["function"] if isinstance(t.get("function"), dict) else t
        if isinstance(t.get("tools"), list):
            found = declared_parameters(t["tools"], name)
            if found is not None:
                return found
        if isinstance(name, str) and name and (fn.get("name") == name or (isinstance(fn.get("name"), str) and name.endswith("." + fn["name"]))):
            schema = fn.get("parameters") or fn.get("input_schema")
            props = schema.get("properties") if isinstance(schema, dict) else None
            return set(props) if isinstance(props, dict) else set()
    return None

def require_messages(messages: list) -> None:
    if not messages:
        raise ValueError("messages must be a non-empty list: send at least one message")

BILLING_HEADER = "x-anthropic-billing-header:"

def pin_billing_stamp(system: str) -> str:
    if not system.startswith(BILLING_HEADER):
        return system
    s = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            s[v:end] = "f" * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                s[tail:end] = "f" * (end - tail)
    return "".join(s)

def _anthropic_tool(t: dict) -> dict:
    return {"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}

def anthropic_tools(req: dict) -> tuple[list[dict] | None, bool]:
    tools = _anthropic_callables(req)
    return [_anthropic_tool(t) for t in tools] or None, any(t.get("defer_loading") for t in tools)

def _anthropic_callables(req: dict) -> list[dict]:
    tools = list(_tool_list(req.get("tools"), None))
    names = {t["name"] for t in tools}
    for d in _tool_additions(req):
        if d["name"] not in names:
            names.add(d["name"])
            tools.append(d)
    return tools

def _tool_addition(block) -> dict | None:
    tool = block.get("tool") if isinstance(block, dict) else None
    if not isinstance(tool, dict) or tool.get("type") != "tool_definition":
        return None
    d = tool.get("definition")
    if (isinstance(d, dict) and isinstance(d.get("name"), str) and d["name"]
            and isinstance(d.get("input_schema", {}), dict) and isinstance(d.get("description", ""), str)):
        return d
    return None

def _tool_additions(req: dict) -> list[dict]:
    out = []
    messages = req.get("messages")
    for m in messages if isinstance(messages, list) else []:
        if not isinstance(m, dict) or m.get("role") != "system":
            continue
        content = m.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_addition":
                d = _tool_addition(block)
                if d is not None:
                    out.append(d)
    return out

def _tool_references(content, deferred: dict):
    if not isinstance(content, list):
        return content
    return [{"type": "text", "text": "<tools>\n" + json.dumps(deferred[p.get("tool_name")], ensure_ascii=False) + "\n</tools>"}
            if isinstance(p, dict) and p.get("type") == "tool_reference" and isinstance(p.get("tool_name"), str)
            and p["tool_name"] in deferred else p
            for p in content]

@dataclass
class Event:
    kind: str
    text: str = ""
    call: ToolCall | None = None

THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
FUNCTION_CALLS_START = "<function_calls>"
FUNCTION_CALLS_END = "</function_calls>"

PARAM_END = "</parameter>"
FUNC_START = "<function="
FUNC_END = "</function>"

_LOOSE_OPEN = re.compile(r"<\s*(?:function\s*[=:]\s*|=\s*)?([A-Za-z0-9_.\-]+)\s*>")

_MISSING_FUNC_OPEN = re.compile(r"function\s*=\s*([A-Za-z0-9_.\-]+)\s*>")
_PREFIX_LOOKBACK = 256

_PREFIX_SPACED = re.compile(r"(<function=\s*(?:tools|functions|default_api)[ \t]+)([^<>\s]+)\s*>")
_PREFIX_PART = re.compile(r"<function=\s*(?:tools|functions|default_api)[ \t]+[^<>\s]{0,80}\s*$")
_PREFIX_BARE = re.compile(r"(<tool_call>\s*)<function=\s*(tools|functions|default_api)\s*>(.*?)</function>", re.S)
_PREFIX_BARE_OPEN = re.compile(r"<tool_call>\s*<function=\s*(tools|functions|default_api)\s*>(?!.*</function>)", re.S)

_MISSPELT_OPEN = re.compile(r"<tool-?call>(\s*)<function=(\s*[^<>\s]+\s*)>")
_MISSPELT_PART = re.compile(r"<tool-?call>\s*<function=[^<>]{0,80}$|<tool-?call>\s*(?:<(?:f(?:u(?:n(?:c(?:t(?:i(?:o(?:n)?)?)?)?)?)?)?)?)?$")

_INVOKE_OPEN = re.compile(r'<invoke\s+name="([^"<>\n]+)"\s*>')
_INVOKE_PART = re.compile(r'<(?:i(?:n(?:v(?:o(?:k(?:e(?:\s+(?:n(?:a(?:m(?:e(?:=(?:"[^"<>\n]*"?)?)?)?)?)?)?)?)?)?)?)?)?)?\s*$')
_INVOKE_PARAM = re.compile(r'((?:<invoke\s+name="[^"<>\n]+"\s*>|</parameter>)\s*)<parameter\s+name="([^"<>\n]+)"\s*>')

_INVOKE_END = re.compile(r'(?:</parameter>|<invoke\s+name="[^"<>\n]+"\s*>)\s*</invoke>')

def invoke_to_template(raw: str) -> str:
    m = _INVOKE_OPEN.match(raw.lstrip())
    body = raw.lstrip()
    body = _INVOKE_PARAM.sub(lambda p: p.group(1) + PARAM_START + p.group(2) + ">", body)
    body = _INVOKE_PARAM.sub(lambda p: p.group(1) + PARAM_START + p.group(2) + ">", body)
    body = FUNC_START + m.group(1) + ">" + body[m.end():]
    return body[:len(body) - len("</invoke>")] + FUNC_END if body.endswith("</invoke>") else body

_LOOSE_PART = re.compile(r"<\s*(?:function[ \t]*[=:]?\s*|=\s*)?[A-Za-z0-9_.\-]*\s*$")

_QUOTED_OPEN = re.compile(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)")

CLOSE_LOOKAHEAD_CHARS = 1500

def _close_verdict(after: str, final: bool) -> str:
    m = re.match(r"(?:</function>)?\s*</tool_call>", after)
    if not m:
        tail = after[len(FUNC_END):].lstrip() if after.startswith(FUNC_END) else after
        if not final and CALL_END.startswith(tail):
            return "hold"
        if not after.startswith(FUNC_END) or tail.startswith((CALL_START, FUNC_START)):
            return "end"
        if not final and (CALL_START.startswith(tail) or FUNC_START.startswith(tail)):
            return "hold"

        if PARAM_END in tail or FUNC_END in tail or CALL_END in tail:
            return "continue"
        if final or len(tail) > CLOSE_LOOKAHEAD_CHARS:
            return "end"
        return "hold"
    rest = after[m.end():].lstrip()
    if not rest:
        return "end" if final else "hold"
    if rest.startswith(CALL_START):
        return "end"
    if not final and CALL_START.startswith(rest):
        return "hold"
    if CALL_START in rest:
        return "end"
    if PARAM_END in rest or CALL_END in rest or FUNC_END in rest:
        return "continue"
    if final or len(rest) > CLOSE_LOOKAHEAD_CHARS:
        return "end"
    return "hold"

def _nested_close(text: str, at: int) -> bool:
    opens = [m.start() for m in re.finditer(re.escape(PARAM_START), text[:at])]
    if len(opens) <= text.count(PARAM_END, 0, at):
        return False
    return "\n" not in text[opens[-1]:at]

def close_len(text: str, at: int, closer: str | None = None) -> int:
    if text.startswith(PARAM_END, at):
        return len(PARAM_END)
    if closer and text.startswith(closer, at):
        return len(closer)
    return 0

FOLLOWERS = ("</<", "</invoke>", "<parameter name=")
_DAMAGED_OPENER = re.compile(r"<=[^<>\s]+>")
_STRAY_CLOSER = re.compile(r"</(?!parameter>|function>|tool_call>)[^<>\s=/]+>\s*")

def _follower_form(after: str):
    if _DAMAGED_OPENER.match(after):
        return True
    if re.fullmatch(r"<=[^<>\s]*", after):
        return None
    m = _STRAY_CLOSER.match(after)
    if m:
        rest = after[m.end():]
        if rest.startswith(CALL_END):
            return True
        return None if not rest or CALL_END.startswith(rest) else False
    return None if re.fullmatch(r"</(?!parameter>|function>|tool_call>)[^<>\s=/]*", after) else False

_STUB = re.compile(r"(?:</?[ \t]*\n|<[/=]?[^<>\s=/]+>[ \t]*\n)\s*")
_STUB_NEXT = (PARAM_END, "<parameter=", "</function>", "</tool_call>") + ("</<", "</invoke>", "<parameter name=")

def _stub_follows(after: str):
    if after.startswith(PARAM_END):
        return True
    m = _STUB.match(after)
    if m:
        rest = after[m.end():]
        if rest.startswith(_STUB_NEXT):
            return True
        return None if not rest or any(t.startswith(rest) for t in _STUB_NEXT) else False
    return None if re.fullmatch(r"</?[ \t]*|<[/=]?[^<>\s=/]*>?[ \t]*", after) else False

NOT_PARAMS = ("function", "think", "parameter")

def param_name(opener: str) -> str | None:
    name = re.split(r"[\s<>]", opener.lstrip(), 1)[0]
    if not name or name in NOT_PARAMS or name.lower() in ("null", "none"):
        return None
    return name

ARGS_START = "<arguments>"

def json_args(s: str, props=None, notes: list | None = None):
    t = s[len(ARGS_START):]
    body = t.lstrip()
    try:
        obj, end = json.JSONDecoder().raw_decode(body)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    tail = re.match(r"\s*(?:</arguments>|" + re.escape(PARAM_END) + r")?", body[end:])
    args = {}
    for k, v in obj.items():
        declared = declared_type((props or {}).get(k))
        if isinstance(v, str) and declared is not None and not _declares(declared, "string"):
            v = coerce_value(v, declared, notes)
            if v is _SKIP:
                continue
        args[k] = v
    return args, len(ARGS_START) + len(t) - len(body) + end + tail.end()

_COLON_OPENER = re.compile(r"<parameter=([^<>\s:=]+):[ \t]*([^\n<>]*)\n")
_BARE_OPENER = re.compile(r"<(?:/|=)?([^<>\s=/]+)>")

_NAMED_OPENER = re.compile(r'<parameter\s+name\s*=\s*"?([^"<>\s]+)"?\s*>')

def call_end(text: str, final: bool = False, hold: bool = True, names=None) -> int:
    seen = set()
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith("<function="):
        return text.find(CALL_END) if not "<function=".startswith(s) else -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)

        got = opener_at(s, set(names) - seen, final) if names and not s.startswith(FUNC_END) else None
        if got == "pending":
            return -1
        if got is not None and got[2] is not None:
            seen.add(got[0])
            pos += got[1]
        elif s.startswith("<parameter=") and got is None:
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            pname = param_name(text[pos:gt].split("=", 1)[1])
            end = param_end(text[gt + 1:], final, pname, hold, allow_reopen=True,
                            names=(set(names) - seen - {pname}) if names else None)
            if end < 0:
                return -1
            seen.add(pname)
            pos = gt + 1 + end + close_len(text[gt + 1:], end)
        elif got is not None:
            pname, length, _ = got
            closer = "</%s>" % pname if pname and s.startswith("<%s>" % pname) else None
            end = param_end(text[pos + length:], final, pname, hold, allow_reopen=True,
                            names=set(names) - seen - {pname}, closer=closer)
            if end < 0:
                return -1
            seen.add(pname)
            pos = pos + length + end + close_len(text[pos + length:], end, closer)
        elif s.startswith(FUNC_END):
            rest = text[pos + len(FUNC_END):]
            s = rest.lstrip()
            if s.startswith(CALL_END):
                return pos + len(FUNC_END) + len(rest) - len(s)
            return -1 if CALL_END.startswith(s) else text.find(CALL_END, pos)
        elif not s or "<parameter=".startswith(s) or FUNC_END.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)

PARAM_START = "<parameter="

def function_end(text: str) -> int:
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith(FUNC_START):
        return -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith(PARAM_START):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = param_end(text[gt + 1:], name=param_name(text[pos:gt].split("=", 1)[1]), hold=False, allow_reopen=True)
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            return pos + len(FUNC_END)
        else:
            return -1

_JSON_FENCE = re.compile(r"```[ \t]*(?:json)?[ \t]*\r?\n\s*", re.I)

LENIENT_MAX = 1 << 20

def declared_type(prop, depth: int = 0):
    if not isinstance(prop, dict) or depth > 8:
        return None
    t = prop.get("type")
    if t is not None:
        return t
    for key in ("anyOf", "oneOf"):
        branches = prop.get(key)
        if isinstance(branches, list) and branches:
            out = []
            for b in branches:
                bt = declared_type(b, depth + 1)
                if bt is None:
                    return None
                for x in bt if isinstance(bt, list) else [bt]:
                    if x not in out:
                        out.append(x)
            return out[0] if len(out) == 1 else out
    return None

_SKIP = object()

def _declares(declared, kind: str) -> bool:
    return declared == kind or (isinstance(declared, list) and kind in declared)

def unwrap_arguments(args: dict, props: dict) -> bool:
    return list(args) == ["arguments"] and isinstance(args["arguments"], dict) and "arguments" not in props

RCALL_MAX = 32768

class JsonOutputParser(OutputParser):

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        super().__init__(thinking=thinking, tools=tools, stream_tools=stream_tools, recover=True,
                         declared_only=declared_only, deferred=deferred)

