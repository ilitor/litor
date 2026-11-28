from __future__ import annotations

import http.client
import hmac
import ipaddress
import json
import os
import re
import socket
class ReadinessError(Exception):
    pass

def _address(ready: dict, expected_host: str) -> tuple[str, int]:
    host = ready.get("bound_host")
    port = ready.get("bound_port")
    if host != expected_host or type(port) is not int or not 1 <= port <= 65535:
        raise ReadinessError("ready_endpoint_mismatch")
    if host in ("", "0.0.0.0"):
        return "127.0.0.1", port
    if host == "::":
        return "::1", port
    if host == "localhost":
        return host, port
    try:
        ipaddress.ip_address(host)
    except ValueError:
        raise ReadinessError("ready_endpoint_not_numeric") from None
    return host, port

def _credential(source_bytes: bytes) -> str | None:
    from server.server import api_key_of, key_list

    cfg = json.loads(source_bytes.decode("utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError("run config must be an object")
    raw = os.environ.get("LITOR_API_KEY") or cfg.get("api_key", "")
    if str(raw).strip().lower() == "none":
        return None
    keys = key_list(api_key_of(raw))
    return keys[0] if keys else None

def _telemetry_credential(cfg: dict, key: str | None) -> str | None:
    if key is not None:
        return key
    from server.server import api_key_of, key_list

    keys = key_list(api_key_of(os.environ.get("LITOR_TELEMETRY_KEY") or cfg.get("telemetry_read_key", "")))
    return keys[0] if keys else None

def _request(host: str, port: int, method: str, path: str, key: str | None,
             timeout: float, body: dict | None = None) -> dict:
    payload = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    headers = {"Accept": "application/json"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if key is not None:
        headers["Authorization"] = "Bearer " + key
    connection = http.client.HTTPConnection(host, port, timeout=max(0.1, timeout))
    try:
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read(512 * 1024 + 1)
        if len(raw) > 512 * 1024:
            raise ReadinessError("probe_response_too_large")
        if response.status != 200:
            raise ReadinessError(f"probe_http_{response.status}")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ReadinessError("probe_invalid_response")
        return result
    except (OSError, socket.timeout, http.client.HTTPException):
        raise ReadinessError("probe_transport_failed") from None
    except (UnicodeError, ValueError):
        raise ReadinessError("probe_invalid_response") from None
    finally:
        connection.close()

