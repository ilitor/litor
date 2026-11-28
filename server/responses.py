from __future__ import annotations

import base64
import copy
import json
import re
import uuid

from server.frontend import Event, _late_system_to_user, _parts_of, cut_arguments, declared_parameters, effort_kwargs

ENCRYPTED_PREFIX = "litor.r1:"
HOSTED_TOOLS = ("web_search", "web_search_preview", "file_search", "computer_use_preview", "computer_use",
                "code_interpreter", "image_generation", "local_shell", "mcp", "tool_search")
CLIENT_TOOL_SEARCH = "tool_search"
CALL_ITEMS = ("function_call", "custom_tool_call", "tool_search_call")

class ResponsesError(ValueError):

    def __init__(self, message, param=None, code=None, status=400, kind="invalid_request_error"):
        super().__init__(message)
        self.param, self.code, self.status, self.kind = param, code, status, kind

    def body(self):
        return error_body(str(self), self.kind, self.param, self.code)

def error_body(message, kind="invalid_request_error", param=None, code=None) -> dict:
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}

def _content(content, param):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ResponsesError("expected a string or an array of content parts", param)
    parts = []
    for j, part in enumerate(content):
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            raise ResponsesError("expected a content part object", f"{param}[{j}]")
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text", "summary_text", "reasoning_text"):
            parts.append({"type": "text", "text": part.get("text") or ""})
        elif kind == "refusal":
            parts.append({"type": "text", "text": part.get("refusal") or ""})
        elif kind in ("input_image", "image_url"):
            if not part.get("image_url"):
                raise ResponsesError("only images given as image_url (a data: or http(s) URL) are supported; "
                                     "this server keeps no files", f"{param}[{j}]", "unsupported_parameter")
            parts.append({"type": "input_image", "image_url": part["image_url"]})
        else:
            raise ResponsesError(f"content parts of type {kind!r} are not supported (text and images are)",
                                 f"{param}[{j}].type", "unsupported_parameter")
    return _parts_of(parts)

def _arguments(raw, param, declared=None) -> dict:
    if isinstance(raw, dict):
        return raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if not isinstance(raw, str):
        raise ResponsesError("function_call arguments must be a JSON string", param)
    try:
        value = json.loads(raw)
    except ValueError:
        if declared is None or "arguments" not in declared:
            cut = cut_arguments(raw)
            if cut is not None:
                return cut
        return {"arguments": raw}
    return value if isinstance(value, dict) else {"arguments": value}

def _tool_output(item, param):
    out = item.get("output")
    if isinstance(out, dict):
        return json.dumps(out, ensure_ascii=False)
    return out if isinstance(out, str) else _content(out, param + ".output")

_FOREIGN_CIPHERTEXT = re.compile(r"gAAAAA[A-Za-z0-9_\-]{60,}={0,2}")
_UNREADABLE_PAYLOAD = "[this part was encrypted by another server and cannot be read here]"

def _agent_message(item, param) -> str:
    raw = item.get("content")
    parts = [{"type": "input_text", "text": raw}] if isinstance(raw, str) else raw if isinstance(raw, list) else []
    texts = []
    for j, part in enumerate(parts):
        if not isinstance(part, dict):
            raise ResponsesError("expected a content part object", f"{param}.content[{j}]")
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text"):
            text = part.get("text")
            texts.append(text if isinstance(text, str) else "")
        elif kind == "encrypted_content":
            texts.append(_agent_payload(part.get("encrypted_content")))
        else:
            raise ResponsesError(f"agent_message parts of type {kind!r} are not supported (text and encrypted_content are)",
                                 f"{param}.content[{j}].type", "unsupported_parameter")
    body = "".join(texts)
    if body.startswith("Message Type:"):
        return body
    author = item.get("author") if isinstance(item.get("author"), str) and item.get("author") else "another agent"
    recipient = item.get("recipient") if isinstance(item.get("recipient"), str) and item.get("recipient") else "this agent"
    return f"Message from {author} to {recipient}:\n{body}"

def _declare(tool, param, tools, names, namespace=None, ns_description=""):
    kind = tool.get("type")
    name = CLIENT_TOOL_SEARCH if kind == "tool_search" else tool.get("name")
    if not isinstance(name, str) or not name:
        raise ResponsesError("a tool needs a name", param + ".name")
    flat = f"{namespace}.{name}" if namespace else name
    description = tool.get("description") or ""
    if ns_description:
        description = ns_description + ("\n\n" + description if description else "")
    if kind in ("function", "tool_search"):
        params = tool.get("parameters") or {"type": "object", "properties": {}}
    else:
        fmt = tool.get("format") or {}
        if isinstance(fmt, dict) and fmt.get("type") == "grammar" and fmt.get("definition"):
            description += f"\n\nThe input must follow this {fmt.get('syntax', '')} grammar:\n{fmt['definition']}"
        params = {"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}},
                  "required": ["input"]}
    tools.append({"name": flat, "description": description, "parameters": params})
    names[flat] = (namespace, name, kind)

def _declare_tools(given, prefix, tools, names, skipped, ns_descriptions=None):
    for i, tool in enumerate(given):
        param = f"{prefix}[{i}]"
        if not isinstance(tool, dict):
            raise ResponsesError("expected a tool object", param)
        kind = tool.get("type")
        if kind in ("function", "custom"):
            _declare(tool, param, tools, names)
        elif kind == "namespace":
            ns_description = tool.get("description") or ""
            if ns_descriptions is not None:
                if ns_description:
                    ns_descriptions.setdefault(tool.get("name"), ns_description)
                ns_description = ""
            for j, member in enumerate(tool.get("tools") or []):
                if not isinstance(member, dict) or member.get("type", "function") not in ("function", "custom"):
                    raise ResponsesError("a namespace holds function tools", f"{param}.tools[{j}]")
                _declare({"type": "function", **member}, f"{param}.tools[{j}]", tools, names, tool.get("name"),
                         ns_description)
        elif kind == "tool_search" and tool.get("execution") == "client":

            if CLIENT_TOOL_SEARCH not in names:
                _declare(tool, param, tools, names)
        elif kind in HOSTED_TOOLS or isinstance(kind, str):
            skipped.append(kind)
        else:
            raise ResponsesError("a tool needs a type", param + ".type")

def request_tools(req: dict):
    tools, names, skipped = [], {}, []
    given = req.get("tools") or []
    if not isinstance(given, list):
        raise ResponsesError("tools must be an array", "tools")

    extra = [t for item in (req.get("input") if isinstance(req.get("input"), list) else [])
             if isinstance(item, dict) and item.get("type") == "additional_tools" and isinstance(item.get("tools"), list)
             for t in item["tools"]]
    _declare_tools(list(given) + extra, "tools", tools, names, skipped)
    choice = req.get("tool_choice")
    if choice == "none":
        return None, names, skipped
    return tools or None, names, skipped

def _found_tools(item, param):
    tools, names, ns_descriptions = [], {}, {}
    found = item.get("tools")
    _declare_tools(found if isinstance(found, list) else [], param + ".tools", tools, names, [], ns_descriptions)
    return tools, names, ns_descriptions

def client_found_tools(req: dict):
    tools, names = [], {}
    for i, item in enumerate(req.get("input") if isinstance(req.get("input"), list) else []):
        if isinstance(item, dict) and item.get("type") == "tool_search_output":
            found, found_names, _ = _found_tools(item, f"input[{i}]")
            tools += [t for t in found if t["name"] not in names]
            names = {**found_names, **names}
    return tools, names

def _turn_body(req: dict):
    meta = req.get("client_metadata")
    raw = meta.get("x-codex-turn-metadata") if isinstance(meta, dict) else None
    try:
        turn = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        return None
    return turn if isinstance(turn, dict) else None

def _title_text(req: dict) -> str:
    parts = []
    items = req.get("input")
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict) or item.get("role") != "user":
                continue
            content = item.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for piece in content:
                    if isinstance(piece, dict) and isinstance(piece.get("text"), str):
                        parts.append(piece["text"])
    text = "\n".join(parts)
    if "User prompt:" in text:
        text = text.split("User prompt:", 1)[1]
    line = next((x.strip() for x in text.splitlines() if x.strip()), "Untitled")
    line = line.strip(" \"'`")
    while line and line[-1] in ".。!！?？,，;；:：":
        line = line[:-1].rstrip()
    return line[:36].rstrip() or "Untitled"

_kept_prompt_tools = (None, None)

def _codex_turn(req: dict):
    meta = req.get("client_metadata")
    raw = meta.get("x-codex-turn-metadata") if isinstance(meta, dict) else None
    try:
        turn = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        turn = None
    if not isinstance(turn, dict):
        return None, None
    conversation = (turn.get("session_id"), turn.get("thread_id"))
    return turn.get("request_kind"), conversation if all(isinstance(x, str) and x for x in conversation) else None

def prompt_tools(req: dict, tools):
    kind, conversation = _codex_turn(req)
    owner, kept = _kept_prompt_tools
    if kind != "compaction" or conversation is None or owner != conversation or kept is None or req.get("tools"):
        return tools
    return json.loads(kept)

def prompt_made(req: dict, tools):
    global _kept_prompt_tools
    if (_turn_body(req) or {}).get("thread_source") == "thread_title":
        return
    kind, conversation = _codex_turn(req)
    if conversation is not None and kind != "compaction":
        _kept_prompt_tools = (conversation, json.dumps(tools) if tools else None)

def text_format(req: dict):
    text = req.get("text")
    if text is None:
        return None
    if not isinstance(text, dict):
        raise ResponsesError("text must be an object", "text")
    fmt = text.get("format")
    if fmt is None:
        return None
    if not isinstance(fmt, dict):
        raise ResponsesError("text.format must be an object", "text.format")
    kind = fmt.get("type")
    if kind in (None, "text"):
        return None
    extra = {"repair_latex_escapes": True} if fmt.get("repair_latex_escapes") is True else {}
    if kind == "json_object":
        return {"type": "json_object", **extra}
    if kind == "json_schema":
        spec = {k: fmt[k] for k in ("name", "schema", "strict", "description") if k in fmt}
        return {"type": "json_schema", "json_schema": spec, **extra}
    raise ResponsesError("text.format.type must be text, json_object or json_schema", "text.format.type")

def template_kwargs(req: dict, shared: dict) -> dict:
    effort = (req.get("reasoning") or {}).get("effort")
    if effort is None:
        effort = shared.get("reasoning_effort")
    try:
        return effort_kwargs(effort)
    except ValueError as e:
        raise ResponsesError(str(e), "reasoning.effort") from None

def collect(events) -> dict:
    last = None
    for e in events:
        if e is not None:
            last = e
    if last.get("timings"):
        return {**last["response"], "timings": last["timings"]}
    return last["response"]
