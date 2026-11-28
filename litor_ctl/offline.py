from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping
from urllib.parse import urlparse

OFFLINE_ENV: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "PIP_NO_INDEX": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "NO_PROXY": "*",
    "no_proxy": "*",
    "HTTP_PROXY": "",
    "HTTPS_PROXY": "",
    "http_proxy": "",
    "https_proxy": "",
    "LITOR_OFFLINE": "1",
}

LOCAL_SCHEMES = ("file", "data", "blob")

LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0")

@dataclass(frozen=True)
class Decision:

    allowed: bool
    reason: str

    def __bool__(self) -> bool:
        return self.allowed

class OfflineViolation(RuntimeError):

    def __init__(self, url: str, reason: str) -> None:
        super().__init__(f"offline policy forbids fetching {url!r}: {reason}")
        self.url = url
        self.reason = reason

def check_url(url: str, *, offline: bool) -> Decision:
    if not offline:
        return Decision(True, "not offline")
    if not url:
        return Decision(False, "no URL")
    parsed = urlparse(str(url))
    scheme = (parsed.scheme or "").lower()
    if scheme in LOCAL_SCHEMES:
        return Decision(True, f"the {scheme} scheme is local")
    if scheme in ("", "http", "https"):
        host = (parsed.hostname or "").lower()
        if scheme == "" and not host:

            return Decision(True, "a local path, not a URL")
        if host in LOCAL_HOSTS:
            return Decision(True, f"{host} is this machine")
        return Decision(False, f"{scheme or 'http'} to {host or 'an unnamed host'} would leave this machine")
    return Decision(False, f"the {scheme} scheme is not local")

def require_url(url: str, *, offline: bool) -> None:
    decision = check_url(url, offline=offline)
    if not decision.allowed:
        raise OfflineViolation(url, decision.reason)

def child_environment(*, offline: bool, base: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(base if base is not None else os.environ)
    if offline:
        env.update(OFFLINE_ENV)
    else:

        for key in OFFLINE_ENV:
            env.pop(key, None)
    return env

def profile_requirements(cfg: Mapping[str, Any]) -> list[str]:
    needs: list[str] = []
    servers = cfg.get("mcp_servers") or cfg.get("mcpServers")
    if servers:
        count = len(servers) if hasattr(servers, "__len__") else 1
        needs.append(f"the profile declares {count} MCP server(s), which are started as subprocesses "
                     "and may fetch tools")
    for key in ("before_load", "beforeLoad"):
        if cfg.get(key):
            needs.append(f"the profile declares a {key} command, which runs before the model loads")
    for key in ("images", "vision"):
        section = cfg.get(key)
        if isinstance(section, dict):
            for field in ("remote_sources", "allowed_hosts", "url"):
                if section.get(field):
                    needs.append(f"the profile's {key}.{field} permits network sources")
    return needs

def ensure_strictly_offline(cfg: Mapping[str, Any]) -> list[str]:
    return profile_requirements(cfg)

def limits() -> list[str]:
    return [
        "a child that ignores the environment and opens a socket directly is not stopped; that needs "
        "an OS sandbox, which this product does not have on all three platforms",
        "a library already loaded with its own network stack is not intercepted",
        "DNS resolution is not blocked, so a lookup may still occur before a connection fails",
    ]

def report(*, offline: bool, cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    requirements = profile_requirements(cfg or {})
    return {
        "strict_offline": bool(offline),
        "runtime_only_no_download": True,
        "child_environment": sorted(OFFLINE_ENV) if offline else [],
        "profile_needs_network": requirements,
        "enforced": (["our own fetches go through check_url",
                      "every child is given the offline environment"] if offline else
                     ["serving itself fetches nothing; downloads elsewhere are permitted"]),
        "not_enforced": limits() if offline else [],
    }
