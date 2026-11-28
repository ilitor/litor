from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys

from litor_cli.client import ClientError, Endpoint
from litor_cli import connections

def _connection(p: argparse.ArgumentParser) -> None:
    p.add_argument("--url", help="Litor server root; remote connections require HTTPS")
    p.add_argument("--connection", metavar="NAME", help="saved read-only connection")
    p.add_argument("--credential-env", metavar="NAME",
                   help="environment variable containing the server credential")
    p.add_argument("--timeout", type=float, help="bounded request timeout in seconds (default 3)")

def add_status(sp: argparse._SubParsersAction) -> None:
    status = sp.add_parser("status", help="one read-only telemetry snapshot")
    _connection(status)
    status.add_argument("--output", choices=("human", "json"), default="human")
    status.add_argument("--json", action="store_true", help="alias for --output json")
    status.add_argument("--quiet", action="store_true", help="suppress human informational output")

def running_launch() -> dict | None:
    if os.environ.get("LITOR_URL") or os.environ.get("LITOR_CONNECTION"):
        return None
    try:
        from litor_cli.launch.cmd import launch_info
        info = launch_info()
    except Exception:
        return None
    return info if info and info.get("running") and info.get("url") else None

def add_connections(sp: argparse._SubParsersAction) -> None:
    connection = sp.add_parser("connection", help="save monitor endpoints without storing credential values")
    actions = connection.add_subparsers(dest="connection_command", required=True)
    create = actions.add_parser("create", help="save a named server endpoint")
    create.add_argument("name")
    create.add_argument("--url", required=True)
    create.add_argument("--prefix", default="", help="reverse-proxy path prefix, e.g. /litor")
    create.add_argument("--credential-env", default="LITOR_TELEMETRY_KEY")
    show = actions.add_parser("show", help="show a saved connection without its credential")
    show.add_argument("name")
    actions.add_parser("list", help="list saved connections")
    set_command = actions.add_parser("set", help="edit one URL, prefix or credential reference")
    set_command.add_argument("name")
    set_command.add_argument("assignment", metavar="KEY=VALUE")
    set_command.add_argument("--plan", action="store_true")
    set_command.add_argument("--if-revision", metavar="REVISION")
    for command in (create, show, actions.choices["list"], set_command):
        command.add_argument("--output", choices=("human", "json"), default="human")
        command.add_argument("--json", action="store_true", help="alias for --output json")
        command.add_argument("--quiet", action="store_true", help="suppress human informational output")

    config = sp.add_parser("config", help="inspect effective client connection settings")
    config_actions = config.add_subparsers(dest="config_command", required=True)
    effective = config_actions.add_parser("show", help="show connection and credential origins")
    effective.add_argument("--effective", action="store_true", help="show resolved settings (default)")
    _connection(effective)
    effective.add_argument("--output", choices=("human", "json"), default="human")
    effective.add_argument("--json", action="store_true", help="alias for --output json")
    effective.add_argument("--quiet", action="store_true", help="suppress human informational output")

def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="litor-monitor", description="Read-only Litor serving client")
    sp = ap.add_subparsers(dest="command", required=True)
    add_status(sp)
    add_monitor(sp)
    add_logs(sp)
    add_connections(sp)
    return ap

def _file_words(exc: BaseException) -> str:
    try:
        from litor_ctl import longpath
    except ImportError:
        return f"local file operation failed ({type(exc).__name__})"
    return longpath.file_words(exc)

def _error(message: str, code: int, machine: bool) -> int:
    if machine:
        print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": code, "message": message}}))
    else:
        print(f"litor: {message}", file=sys.stderr)
    return code

def _local_command(a: argparse.Namespace, machine: bool) -> int:
    if a.command == "config":
        resolved = connections.resolve(url=a.url, connection=a.connection,
                                       credential_env=a.credential_env, timeout=a.timeout)
        payload = {"schema_version": 1, "ok": True, "effective": resolved}
        print(json.dumps(payload if machine else resolved, indent=None if machine else 2,
                         ensure_ascii=False))
        return 0
    action = a.connection_command
    if action == "list":
        rows = connections.list_connections()
        payload = {"schema_version": 1, "ok": True, "connections": rows}
    elif action == "show":
        value, revision = connections.load(a.name)
        payload = {"schema_version": 1, "ok": True, "connection": value, "revision": revision}
    elif action == "create":
        value, revision = connections.create(a.name, a.url, prefix=a.prefix,
                                             credential_env=a.credential_env)
        payload = {"schema_version": 1, "ok": True, "connection": value, "revision": revision}
    else:
        value, revision = connections.propose(a.name, a.assignment)
        if a.if_revision is not None and a.if_revision != revision:
            raise connections.ConnectionError("connection changed since preview; inspect it again", 6)
        if a.plan:
            payload = {"schema_version": 1, "ok": True, "connection": value,
                       "revision": revision, "would_save": value != connections.load(a.name)[0]}
        else:
            saved, new_revision = connections.save(a.name, value, expected_revision=revision)
            payload = {"schema_version": 1, "ok": True, "connection": saved,
                       "previous_revision": revision, "revision": new_revision}
    print(json.dumps(payload if machine else {k: v for k, v in payload.items() if k not in ("schema_version", "ok")},
                     indent=None if machine else 2, ensure_ascii=False))
    return 0

def main(argv: list[str] | None = None) -> int:
    return run(parser().parse_args(argv))
