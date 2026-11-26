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

def _tool_output(item, param):
    out = item.get("output")
    if isinstance(out, dict):
        return json.dumps(out, ensure_ascii=False)
    return out if isinstance(out, str) else _content(out, param + ".output")

_FOREIGN_CIPHERTEXT = re.compile(r"gAAAAA[A-Za-z0-9_\-]{60,}={0,2}")
_UNREADABLE_PAYLOAD = "[this part was encrypted by another server and cannot be read here]"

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
