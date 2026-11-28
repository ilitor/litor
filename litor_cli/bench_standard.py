from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
import threading
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from litor_cli import bench_facts as facts
from litor_cli.bench import _private_mkdir, _write_new
from litor_ctl.profiles import ProfileError

FORMAT = "litor-standard-benchmark"
SCHEMA_VERSION = 1
PROTOCOL_ID = "litor-qwen38-thinking-v1-draft.1"
PROFILE = "qwen3.8-flash-next-thinking"
SUITE = "standard-v1"

MODEL_CARD_REVISION: str | None = None
MODEL_CARD_URL = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next"

REQUEST_TIMEOUT_S = 1800.0

REUSE_SLACK_TOKENS = 8
LENGTH_TOLERANCE = 0.02

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
            "repetition_penalty": 1.0, "reasoning_effort": "xhigh"}
TEMPLATE_KWARGS = {"enable_thinking": True, "preserve_thinking": True}
PHASES = ("warmup", "performance", "sanity", "concurrency")
PLANNED = {"warmup": 1, "performance": 9, "sanity": 12, "concurrency": 12}
PERFORMANCE_CASES = ("short", "prompt-4k", "prompt-16k")
METRICS = (("prompt_tps", "tokens/s"), ("decode_tps", "tokens/s"), ("ttft_s", "s"),
           ("first_answer_s", "s"), ("total_s", "s"))
HEX64 = re.compile(r"^[0-9a-f]{64}$")

class CorpusError(ProfileError):
    pass

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None

def _count(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        if isinstance(value, float) and value.is_integer() and value >= 0 and math.isfinite(value):
            return int(value)
        return None
    return value

class Corpus:
    def __init__(self, sha256: str, specs: list[dict], build: dict, manifest: bytes, directory: Path):
        self.sha256, self.specs, self.build, self.manifest, self.directory = sha256, specs, build, manifest, directory

def corpus_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "bench" / "prompts" / SUITE

def load_corpus(directory: Path | None = None) -> Corpus:
    root = Path(directory) if directory else corpus_dir()
    try:
        manifest = (root / "MANIFEST.sha256").read_bytes()
        lines = manifest.decode("utf-8").splitlines()
    except (OSError, UnicodeError):
        raise CorpusError("the standard benchmark fixtures are missing (bench/prompts/standard-v1/MANIFEST.sha256)", 5) from None
    entries: dict[str, str] = {}
    for line in lines:
        digest, _, name = line.partition("  ")
        if not HEX64.match(digest) or not name or name.startswith(("/", "\\")) or ".." in Path(name).parts:
            raise CorpusError("the fixture manifest is malformed", 5)
        entries[name] = digest
    for name, digest in entries.items():
        try:
            data = (root / name).read_bytes()
        except OSError:
            raise CorpusError(f"fixture file missing: {name}", 5) from None
        if hashlib.sha256(data).hexdigest() != digest:
            raise CorpusError(f"fixture file changed: {name} (line endings converted? bench/prompts is hashed byte for byte)", 5)
    extra = {p.relative_to(root).as_posix() for p in (root / "requests").glob("*.json")} - set(entries)
    if extra:
        raise CorpusError(f"fixture file not in the manifest: {sorted(extra)[0]}", 5)
    try:
        build = json.loads((root / "build.json").read_text(encoding="utf-8"))
        specs = [json.loads((root / "requests" / f"{row['id']}.json").read_text(encoding="utf-8")) for row in build["requests"]]
    except (OSError, ValueError, KeyError, TypeError):
        raise CorpusError("the fixture bundle is unreadable", 5) from None
    counts = {p: sum(1 for s in specs if s.get("phase") == p) for p in PHASES}
    if counts != PLANNED or len({s["id"] for s in specs}) != len(specs) or build.get("protocol_id") != PROTOCOL_ID:
        raise CorpusError("the fixture bundle does not match this protocol", 5)
    return Corpus(hashlib.sha256(manifest).hexdigest(), specs, build, manifest, root)

class Target:
    def __init__(self, root: str, key: str | None):
        parts = urllib.parse.urlsplit(root)
        self.scheme, self.host = parts.scheme, parts.hostname or ""
        self.port = parts.port or (443 if parts.scheme == "https" else 80)
        self.key = key
        self.root = root.rstrip("/")

    @property
    def loopback(self) -> bool:
        return self.host in facts.LOOPBACK

    def connection(self, timeout: float) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=timeout)

    def headers(self, extra: dict | None = None) -> dict:
        out = {"User-Agent": "Litor-Bench/1", "Accept": "application/json", "Connection": "close", **(extra or {})}
        if self.key:
            out["Authorization"] = "Bearer " + self.key
        return out

    def get(self, path: str, timeout: float = 10) -> dict | None:
        conn = self.connection(timeout)
        try:
            conn.request("GET", path, headers=self.headers())
            response = conn.getresponse()
            body = response.read(8 << 20)
            if response.status != 200:
                return None
            value = json.loads(body)
            return value if isinstance(value, dict) else None
        except (OSError, http.client.HTTPException, ValueError):
            return None
        finally:
            conn.close()

def payload_of(spec: dict, model: str | None) -> dict:
    body = {"model": model or "litor", "messages": spec["messages"], "stream": True,
            "stream_options": {"include_usage": True}, "max_tokens": spec["max_output_tokens"], "seed": spec["seed"],
            **SAMPLING, "reasoning_budget_tokens": 0, "chat_template_kwargs": dict(TEMPLATE_KWARGS)}
    if spec.get("tools"):
        body["tools"] = spec["tools"]
        body["tool_choice"] = spec.get("tool_choice") or "auto"
    return body

def strict_json(text: str):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError(f"duplicate key {key!r}")
            out[key] = value
        return out

    def constant(name):
        raise ValueError(f"{name} is not JSON")
    return json.loads(text.strip(" \t\r\n\x0b\x0c"), object_pairs_hook=pairs, parse_constant=constant)

def same_json(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_json(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_json(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b

def evaluate(spec: dict, status: str, answer: str, calls: list[dict]) -> dict:
    expected = spec["expected"]
    category = spec["category"]

    def verdict(passed: bool, reason: str) -> dict:
        return {"category": category, "passed": passed, "reason": reason}
    if status != "completed":
        return verdict(False, {"truncated": "the output cap was reached before the answer was complete",
                               "failed": "the request failed", "skipped": "the request was skipped"}[status])
    kind = expected["kind"]
    if kind == "tool_call":
        if len(calls) != 1:
            return verdict(False, f"expected one structured tool call, got {len(calls)}")
        call = calls[0]
        if call["name"] != expected["name"]:
            return verdict(False, f"wrong function {call['name']!r}")
        try:
            arguments = strict_json(call["arguments"] or "{}")
        except ValueError as exc:
            return verdict(False, f"the tool arguments are not strict JSON ({exc})")
        if not isinstance(arguments, dict) or not same_json(arguments, expected["arguments"]):
            return verdict(False, "the tool arguments differ from the expected values")
        return verdict(True, "the expected tool call")
    if kind == "text":
        text = answer.strip(" \t\r\n\x0b\x0c")
        return verdict(text == expected["value"],
                       "the exact expected text" if text == expected["value"] else "the answer text differs from the expected text")
    try:
        value = strict_json(answer)
    except ValueError as exc:
        return verdict(False, f"the answer is not one strict JSON value ({exc})")
    return verdict(same_json(value, expected["value"]),
                   "the expected JSON value" if same_json(value, expected["value"]) else "the JSON value differs from the expected value")

def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)

def skipped_record(spec: dict, reason: str) -> tuple[dict, dict, dict]:
    record = {"id": spec["id"], "phase": spec["phase"], "case_id": spec["case_id"], "repetition": spec["repetition"],
              "seed": spec["seed"], "max_output_tokens": spec["max_output_tokens"], "concurrency": spec["concurrency"],
              "round": spec["round"], "status": "skipped", "finish_reason": None,
              "error": {"kind": "skipped", "message": reason},
              "tokens": {k: None for k in ("input_tokens", "cached_tokens", "read_tokens", "output_tokens", "decode_tokens")},
              "timings": {k: None for k in ("prompt_s", "decode_s", "ttft_s", "first_answer_s", "total_s")},
              "metrics": {"prompt_tps": None, "decode_tps": None},
              "sources": {k: None for k in ("input_tokens", "cached_tokens", "read_tokens", "output_tokens", "decode_tokens",
                                            "engine_timings", "client_timings")},
              "first_delta_kind": None, "token_accounting_note": None, "evaluation": None}
    if spec["phase"] == "sanity":
        record["evaluation"] = {"category": spec["category"], "passed": False, "reason": "the request was skipped: " + reason}
    return record, {"request_id": spec["id"], "skipped": reason}, {"unexpected_payload_reuse": False,
                                                                     "length_outside_tolerance": False}

def summaries_of(records: list[dict], extras: dict, phase: str, cases: tuple[str, ...], concurrency: int) -> list[dict]:
    rows = []
    for case in cases:
        group = [r for r in records if r["phase"] == phase and r["case_id"] == case]
        for metric, unit in METRICS:
            included, excluded, values = [], [], []
            for r in group:
                reason = None
                if r["status"] == "skipped":
                    reason = "skipped: " + r["error"]["message"]
                elif r["status"] == "failed":
                    reason = "failed: " + r["error"]["kind"]
                elif extras[r["id"]]["unexpected_payload_reuse"]:
                    reason = (f"unexpected cache reuse: {r['tokens']['cached_tokens']} cached tokens exceed the "
                              f"{extras[r['id']]['max_shared_prefix_tokens']}-token shared template prefix")
                else:
                    value = r["metrics"].get(metric) if metric in ("prompt_tps", "decode_tps") else r["timings"].get(metric)
                    if value is None:
                        reason = f"{metric} is not available for this request"
                    else:
                        values.append(value)
                        included.append(r["id"])
                if reason:
                    excluded.append({"request_id": r["id"], "reason": reason})
            rows.append({"phase": phase, "case_id": case, "concurrency": concurrency, "metric": metric, "unit": unit,
                         "median": _round(statistics.median(values)) if values else None,
                         "min": _round(min(values)) if values else None, "max": _round(max(values)) if values else None,
                         "n": len(values), "included_request_ids": included, "excluded": excluded})
    return rows

def counts_of(records: list[dict], phase: str, planned: int) -> dict:
    rows = [r for r in records if r["phase"] == phase]
    tally = {s: sum(r["status"] == s for r in rows) for s in ("completed", "truncated", "failed", "skipped")}
    attempted = tally["completed"] + tally["truncated"] + tally["failed"]
    return {"planned": planned, "attempted": attempted, **tally}

def quality_of(records: list[dict]) -> dict:
    sanity = [r for r in records if r["phase"] == "sanity"]
    cats = {name: {"passed": sum(r["evaluation"]["passed"] for r in sanity if r["evaluation"]["category"] == name),
                   "total": 4} for name in ("instruction", "retrieval", "tool_call")}
    return {"passed": sum(c["passed"] for c in cats.values()), "total": 12, "categories": cats}

def scan_nulls(value, path: str = ""):
    if value is None:
        yield path
    elif isinstance(value, dict):
        for key, item in value.items():
            if path == "" and key in ("missing", "extensions"):
                continue
            yield from scan_nulls(item, path + facts.pointer(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from scan_nulls(item, path + facts.pointer(index))

def engine_log_since(console_log: Path, run_log: Path | None, offset: int) -> Path:
    try:
        if run_log is not None and run_log.is_file() and run_log.stat().st_size > offset:
            with run_log.open("rb") as stream:
                stream.seek(offset)
                data = stream.read()
            if data.strip():
                merged = console_log.with_name("engine-run.log")
                merged.write_bytes(data)
                return merged
    except OSError:
        pass
    return console_log

@contextlib.contextmanager
def term_is_interrupt():
    import signal
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum, frame):
        raise KeyboardInterrupt

    saved = []
    for name in ("SIGTERM", "SIGBREAK"):
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            saved.append((number, signal.signal(number, handler)))
        except (ValueError, OSError):
            pass
    try:
        yield
    finally:
        for number, old in saved:
            try:
                signal.signal(number, old)
            except (ValueError, OSError, TypeError):
                pass

def stop_engine(proc) -> str | None:
    if proc is None:
        return None
    problem = None
    try:
        if proc.poll() is None:
            if os.name == "nt":

                if getattr(proc, "_litor_job", False):
                    from server import winjob
                    winjob.terminate()
                    try:
                        proc.wait(10)
                    except subprocess.TimeoutExpired:
                        pass
                if proc.poll() is None:
                    try:
                        done = subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=60)
                        if done.returncode != 0 and proc.poll() is None:
                            said = (done.stderr or done.stdout or b"").decode("utf-8", errors="replace").strip()
                            problem = f"taskkill for process {proc.pid} failed (exit {done.returncode}){': ' + said[:200] if said else ''}"
                    except subprocess.TimeoutExpired:
                        problem = f"taskkill for process {proc.pid} did not finish in 60 s"
                    except OSError as error:
                        problem = f"taskkill could not run for process {proc.pid}: {error}"
                if proc.poll() is None:
                    try:
                        proc.kill()
                    except OSError:
                        pass
            else:
                import signal
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    proc.terminate()
                try:
                    proc.wait(90)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        proc.kill()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                pass
            if proc.poll() is None:
                problem = (problem + "; " if problem else "") + f"process {proc.pid} is still running 30 s after it was told to stop"
            else:
                problem = None
    finally:
        handle = getattr(proc, "_litor_log", None)
        if handle is not None:
            handle.close()
    return problem

def slug(text: str, limit: int = 40) -> str:
    cleaned = re.sub(r"(?i)\b(nvidia|geforce|amd|radeon|intel|graphics|corporation)\b", " ", text or "")
    return re.sub(r"[^a-z0-9]+", "-", cleaned.lower()).strip("-")[:limit].strip("-") or "unknown"

def no_server_text(address: str, profile: str | None = None) -> str:
    if not profile:
        return f"No Litor server answers at {address}."
    return (f"No Litor server answers at {address} (this profile's address). If you started the model with litor launch, use its profile "
            f"launch-<preset> (see litor profile list), or set the port: litor profile set {profile} port=N.")

def _span(row: dict | None, digits: int = 1) -> str:
    if not row or row["n"] == 0:
        return "not measured"
    return f"{row['median']:.{digits}f} ({row['min']:.{digits}f}-{row['max']:.{digits}f}) n={row['n']}"

def _find(doc: dict, phase: str, case: str, metric: str) -> dict | None:
    return next((s for s in doc["summaries"] if s["phase"] == phase and s["case_id"] == case and s["metric"] == metric), None)

def _minutes(seconds: float | None) -> str:
    if seconds is None:
        return "not measured"
    return f"{int(seconds // 60)} min {int(seconds % 60)} s"

SHORT_PROMPT_NOTE = ("short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not "
                     "shown; read prompt speed from prompt-4k and prompt-16k")
def capped(doc: dict, phase: str, case: str) -> str:
    rows = [r for r in doc["requests"] if r["phase"] == phase and r["case_id"] == case]
    return f"{sum(1 for r in rows if r['status'] == 'truncated')}/{len(rows)}"

def prompt_cell(doc: dict, phase: str, case: str, digits: int = 1) -> str:
    return "n/a" if case == "short" else _span(_find(doc, phase, case, "prompt_tps"), digits)

def table_lines(doc: dict, phase: str, cases: tuple[str, ...]) -> list[str]:
    head = ["Case", "Prompt tok/s", "Decode tok/s", "TTFT s", "Total s", "Capped"]
    rows = [head]
    for case in cases:
        rows.append([case, prompt_cell(doc, phase, case), _span(_find(doc, phase, case, "decode_tps")),
                     _span(_find(doc, phase, case, "ttft_s"), 2), _span(_find(doc, phase, case, "total_s"), 1),
                     capped(doc, phase, case)])
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    return (["  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip() for row in rows]
            + ["  " + SHORT_PROMPT_NOTE + ".", "  " + CAP_NOTE + "."])

def load(path: Path) -> dict:
    target = path / "results.json" if path.is_dir() else path
    try:
        if target.stat().st_size > 64 << 20:
            raise ProfileError("benchmark result is larger than 64 MiB", 5)
        doc = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        raise ProfileError("cannot read the benchmark result", 5) from None
    problems = validate(doc)
    if problems:
        raise ProfileError("not a valid standard benchmark result: " + problems[0], 5)
    return doc

def load_if_standard(path: Path) -> dict | None:
    target = path / "results.json" if path.is_dir() else path
    try:
        head = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    if not isinstance(head, dict) or head.get("format") != FORMAT:
        return None
    return load(path)

COMPARED = (("prompt_tps", "Prompt tok/s", 1, True), ("decode_tps", "Decode tok/s", 1, True), ("ttft_s", "TTFT s", 2, False), ("total_s", "Total s", 1, False))

def compare(base: dict, cand: dict) -> dict:
    rows = []
    for case in PERFORMANCE_CASES:
        for metric, label, digits, higher in COMPARED:
            if metric == "prompt_tps" and case == "short":
                continue
            a, b = _find(base, "performance", case, metric), _find(cand, "performance", case, metric)
            am = a["median"] if a and a["n"] else None
            bm = b["median"] if b and b["n"] else None
            change = round((bm - am) / am * 100, 1) if am and bm is not None else None
            better = None if not change else ("candidate" if (change > 0) == higher else "baseline")
            rows.append({"case_id": case, "metric": metric, "label": label, "digits": digits, "baseline": am, "candidate": bm,
                         "change_pct": change, "better": better})

    def side(doc: dict) -> dict:
        return {"run_id": doc["run"]["id"], "model": doc["model"]["id"], "quantization": doc["model"]["quantization"],
                "engine_version": doc["software"]["engine_version"], "context_tokens": doc["configuration"]["context_tokens"],
                "status": doc["run"]["status"]}
    sides = {"baseline": side(base), "candidate": side(cand)}
    notes = [f"the {name} differs between the two runs ({sides['baseline'][key]} and {sides['candidate'][key]})"
             for key, name in (("model", "model"), ("quantization", "quantization"), ("engine_version", "engine version"), ("context_tokens", "context size"))
             if sides["baseline"][key] != sides["candidate"][key]]
    notes += [f"the {w} run is not complete (status {sides[w]['status']}): its numbers cover less than a full run" for w in ("baseline", "candidate")
              if sides[w]["status"] != "complete"]
    return {"format": FORMAT + ".comparison", "baseline": sides["baseline"], "candidate": sides["candidate"], "rows": rows, "notes": notes}

def _cell(value: float | None, digits: int) -> str:
    return "not measured" if value is None else f"{value:.{digits}f}"

def format_comparison(result: dict) -> str:
    b, c = result["baseline"], result["candidate"]
    lines = [f"Litor standard benchmark comparison", f"Baseline: {b['model'] or 'unknown model'}, engine {b['engine_version'] or 'unknown'} (run {b['run_id']}).",
             f"Candidate: {c['model'] or 'unknown model'}, engine {c['engine_version'] or 'unknown'} (run {c['run_id']}).", "",
             "Median of each speed measurement (baseline, candidate, change; the better side is named):"]
    table = [["Case", "Metric", "Baseline", "Candidate", "Change", "Better"]]
    for r in result["rows"]:
        change = "n/a" if r["change_pct"] is None else f"{r['change_pct']:+.1f} %"
        table.append([r["case_id"], r["label"], _cell(r["baseline"], r["digits"]), _cell(r["candidate"], r["digits"]), change, r["better"] or "-"])
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    lines += ["  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip() for row in table]
    if result["notes"]:
        lines += ["", "Read with care:"] + [f"  - {n}" for n in result["notes"]]
    return "\n".join(lines)

def markdown_comparison(result: dict) -> str:
    b, c = result["baseline"], result["candidate"]
    lines = ["# Litor standard benchmark comparison", "", f"- Baseline: {b['model'] or 'unknown model'}, engine {b['engine_version'] or 'unknown'} (run {b['run_id']})",
             f"- Candidate: {c['model'] or 'unknown model'}, engine {c['engine_version'] or 'unknown'} (run {c['run_id']})", "",
             "| Case | Metric | Baseline | Candidate | Change | Better |", "| --- | --- | --- | --- | --- | --- |"]
    for r in result["rows"]:
        change = "n/a" if r["change_pct"] is None else f"{r['change_pct']:+.1f} %"
        lines.append(f"| {r['case_id']} | {r['label']} | {_cell(r['baseline'], r['digits'])} | {_cell(r['candidate'], r['digits'])} | {change} | {r['better'] or '-'} |")
    lines += [""] + [f"- {n}" for n in result["notes"]]
    return "\n".join(lines).rstrip() + "\n"
