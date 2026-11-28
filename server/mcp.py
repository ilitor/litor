from __future__ import annotations
import sys
if sys.platform == "win32":

    sys.modules["_wmi"] = None

import collections
import base64
import hashlib
from pathlib import Path
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import urllib.error
import urllib.request

from server import lifeline

PROTOCOL = "2025-06-18"

DEFAULTS = {"timeout_s": 60.0, "max_result_chars": 20000, "max_rounds": 8, "start_timeout_s": 120.0, "image_results": None}

def resolve_image_results(settings: dict, has_picture_reader: bool) -> bool:
    value = settings.get("image_results")
    return value if isinstance(value, bool) else bool(has_picture_reader)

class McpError(RuntimeError):
    pass

class McpTimeout(McpError):
    pass

class McpCancelled(McpError):
    pass

class _Slot:

    def __init__(self):
        self.done = threading.Event()
        self.msg = None
        self.error = None

class McpSessionGone(McpError):
    pass

_SESSION_WORD = re.compile(r"\bsession", re.I)
_GONE_WORD = re.compile(r"unknown|invalid|expired|not found|no valid|missing|terminated|reinitiali[sz]e", re.I)

def _session_gone_text(body: str) -> bool:
    try:
        parsed = json.loads(body)
    except ValueError:
        return False
    for m in parsed if isinstance(parsed, list) else [parsed]:
        if isinstance(m, dict) and isinstance(m.get("error"), dict) and _session_gone_error(m["error"]):
            return True
    return False

def result_text(result: dict) -> str:
    parts = []
    for block in result.get("content") or []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind == "resource":
            res = block.get("resource") or {}
            parts.append(str(res["text"]) if "text" in res else f"[resource {res.get('uri', '')} "
                                                                  f"({res.get('mimeType', 'binary')}), not shown]")
        elif kind == "resource_link":
            parts.append(f"[resource link: {block.get('name') or ''} {block.get('uri', '')}]".replace("  ", " "))
        elif kind in ("image", "audio"):
            size = len(block.get("data") or "") * 3 // 4
            parts.append(f"[{kind} ({block.get('mimeType', '?')}, {size:,} bytes): not shown to the model]")
        else:
            parts.append(json.dumps(block, ensure_ascii=False))
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return "\n".join(parts)

def _clean(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(name)) or "x"

def _check_server(name, cfg, where) -> dict:
    if not isinstance(cfg, dict):
        raise SystemExit(f"[litor] {where}: MCP server {name!r} must be an object with \"command\" or \"url\"")
    if cfg.get("url"):
        if cfg.get("type") == "sse":
            raise SystemExit(f"[litor] {where}: MCP server {name!r} uses the old SSE transport (\"type\": \"sse\"); "
                             "Litor speaks Streamable HTTP - most servers offer it at /mcp")
        if not isinstance(cfg.get("headers") or {}, dict):
            raise SystemExit(f"[litor] {where}: MCP server {name!r}: \"headers\" must be an object")
        return cfg
    if not isinstance(cfg.get("command"), str) or not cfg["command"].strip():
        raise SystemExit(f"[litor] {where}: MCP server {name!r} needs \"command\" (a program to start) or \"url\"")
    if not isinstance(cfg.get("args") or [], list):
        raise SystemExit(f"[litor] {where}: MCP server {name!r}: \"args\" must be a list")
    if not isinstance(cfg.get("env") or {}, dict):
        raise SystemExit(f"[litor] {where}: MCP server {name!r}: \"env\" must be an object")
    return cfg

def servers_from(block, where: str) -> dict[str, dict]:
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise SystemExit(f"[litor] {where}: the MCP servers must be an object {{\"name\": {{...}}}}")
    return {str(n): _check_server(n, c, where) for n, c in block.items()
            if not (isinstance(c, dict) and c.get("disabled") is True)}

def hub_from_config(cfg: dict, mcp_config_path: str | None = None) -> McpHub | None:
    servers = {}
    servers.update(servers_from(cfg.get("mcp_servers"), "config mcp_servers"))
    servers.update(servers_from(cfg.get("mcpServers"), "config mcpServers"))
    if mcp_config_path:
        try:
            with open(mcp_config_path, encoding="utf-8-sig") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            raise SystemExit(f"[litor] --mcp-config {mcp_config_path}: {e}") from None
        block = data.get("mcpServers", data.get("mcp_servers")) if isinstance(data, dict) else None
        if block is None:
            raise SystemExit(f"[litor] --mcp-config {mcp_config_path}: expected {{\"mcpServers\": {{...}}}}")
        servers.update(servers_from(block, f"--mcp-config {mcp_config_path}"))
    if not servers:
        return None
    return McpHub(servers, settings_from(cfg))

if __name__ == "__main__":
    hub = hub_from_config(json.load(open(sys.argv[1], encoding="utf-8-sig")) if len(sys.argv) > 1 else {},
                          sys.argv[2] if len(sys.argv) > 2 else None)
    if hub is None:
        sys.exit("no MCP servers configured")
    hub.start(wait=True)
    print(json.dumps(hub.status(), indent=1))
    hub.close()
