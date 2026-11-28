from __future__ import annotations

import getpass
import glob
import hashlib
import json
import os
import platform
from litor_ctl import sysinfo
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
HEX40 = re.compile(r"^[0-9a-f]{40}$")
MODEL_SUFFIXES = (".gguf", ".safetensors", ".pack", ".bin")
SECRET_KEY = re.compile(r"(?i)key|token|secret|password|auth")

class Why(dict):

    def add(self, pointer: str, reason: str) -> None:
        self[pointer] = reason

def pointer(*parts) -> str:
    return "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in parts)

def usable_key(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if not text or text.lower() == "none" else text

def redactor(key: str = ""):
    subs: list[tuple[re.Pattern, str, bool]] = []

    def add(value, label, word=False, exact=False, name=False):
        if value and len(str(value)) >= 4:
            text = str(value)
            for form in sorted({text, text.replace("\\", "/"), text.replace("/", "\\")}, key=len, reverse=True):
                pattern = re.escape(form)
                if word and exact:
                    pattern = r"(?<!\w)" + pattern + r"(?!\w)"
                elif word:
                    pattern = r"(?<![\w<-])" + pattern + r"(?![\w>-])"
                subs.append((re.compile(pattern, 0 if exact else re.I), label, name))

    add(ROOT, "<litor>")
    add(Path.home(), "<home>")
    add(tempfile.gettempdir(), "<tmp>")
    try:
        add(getpass.getuser(), "<user>", True, name=True)
    except Exception:
        pass
    add(socket.gethostname(), "<host>", True, name=True)
    add(sysinfo.node(), "<host>", True, name=True)
    add(usable_key(key), "<key>", word=True, exact=True)
    subs.sort(key=lambda item: -len(item[0].pattern))
    path_user = re.compile(r"(?i)([A-Za-z]:)?([\\/])(Users|home)([\\/])(?!<)[^\\/\s\"':;,]+")
    private_ip = re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])"
                            r"|169\.254)\.\d{1,3}\.\d{1,3}\b")
    bearer = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")

    def clean(text, names=True):
        if not isinstance(text, str):
            return text
        for pattern, label, is_name in subs:
            if names or not is_name:
                text = pattern.sub(label, text)
        text = path_user.sub(lambda m: f"{m.group(1) or ''}{m.group(2)}{m.group(3)}{m.group(4)}<user>", text)
        text = bearer.sub(r"\1<key>", text)
        return private_ip.sub("<ip>", text)
    clean.structural = lambda text: clean(text, names=False)
    return clean

def redact_values(value, clean):
    if isinstance(value, dict):
        return {k: redact_values(v, clean) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_values(v, clean) for v in value]
    return clean(value) if isinstance(value, str) else value

def redact_document(doc: dict, clean) -> dict:
    structural = getattr(clean, "structural", clean)
    out = redact_object(doc, structural)
    for block in ("hardware", "model", "configuration"):
        if block in doc:
            out[block] = redact_values(doc[block], clean)
    for i, record in enumerate(doc.get("requests") or []):
        if isinstance(record, dict) and isinstance(record.get("error"), dict):
            out["requests"][i]["error"] = {**out["requests"][i]["error"],
                                           "message": redact_values(record["error"].get("message"), clean)}
    extensions = doc.get("extensions")
    if isinstance(extensions, dict):
        for field in ("other_engine_options", "request_checks"):
            if field in extensions:
                out["extensions"][field] = redact_values(extensions[field], clean)
    return out

def redact_object(value, clean):
    if isinstance(value, dict):
        return {clean(k) if isinstance(k, str) else k: redact_object(v, clean) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_object(v, clean) for v in value]
    return clean(value) if isinstance(value, str) else value

def run_cmd(cmd: list[str], timeout: float = 15) -> str:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
        return done.stdout if done.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""

def powershell(script: str, timeout: float = 20) -> str:
    return run_cmd(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], timeout)

def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def ram_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    if sys.platform == "darwin":
        out = run_cmd(["sysctl", "-n", "hw.memsize"]).strip()
        return int(out) if out.isdigit() else None
    return None

def cpu_name() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        out = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        if out:
            return out
    if os.name == "nt":
        out = powershell("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name").strip()
        if out:
            return out
    return sysinfo.processor() or None

def lsblk_disk(data: dict) -> list[dict] | None:
    def disks(item):
        if item.get("type") == "disk":
            yield item
        for child in item.get("children") or []:
            yield from disks(child)

    for device in data.get("blockdevices") or []:
        for item in disks(device):
            rotational = str(item.get("rota")).lower() in ("1", "true")
            bus = str(item.get("tran") or "unknown").lower()
            return [{"kind": "hdd" if rotational else ("nvme" if bus == "nvme" else "ssd"),
                     "model": str(item.get("model") or "unknown").strip(), "bus": bus}]
    return None

def gpu_selection(config: dict | None, argv: list[str] | None) -> list[int]:
    def parse(value):
        if value is None or value == "":
            return []
        items = value if isinstance(value, (list, tuple)) else str(value).split(",")
        return [int(x) for x in (str(i).strip() for i in items) if x.isdigit()]
    chosen = parse((config or {}).get("gpu"))
    if not chosen and argv and "--gpu" in argv and argv.index("--gpu") + 1 < len(argv):
        chosen = parse(argv[argv.index("--gpu") + 1])
    return chosen

def hardware(why: Why, *, selected: list[int], served_gpu: str | None, model_dir: Path | None,
             declared_background: list[str]) -> tuple[dict, dict]:
    cards, driver, cuda = nvidia_gpus()
    if not cards:
        cards, driver = other_gpus()
    if selected:
        cards = [c for c in cards if c["device_index"] in selected] or cards
    elif len(cards) > 1 and served_gpu:
        named = [c for c in cards if c["name"] == served_gpu]
        cards = named[:1] or cards[:1]
    served = [n for n in (served_gpu or "").split(" + ") if n and n != "?"]

    stub = re.compile(r"(?i)^(amd radeon|advanced micro devices(,? inc\.?)?|nvidia( corporation)?|intel"
                      r"( corporation)?)( graphics)?$")
    if served and cards and not all(stub.match(n) for n in served) \
            and not all(n in {c["name"] for c in cards} for n in served):

        cards = [{"device_index": i, "name": n, "memory_bytes": None, "memory_kind": "dedicated", "power_limit_w": None}
                 for i, n in enumerate(served)]
        driver = cuda = None
    if not cards and served:
        cards = [{"device_index": i, "name": n, "memory_bytes": None, "memory_kind": "dedicated", "power_limit_w": None}
                 for i, n in enumerate(served)]
    gpus = []
    for i, card in enumerate(cards):
        gpus.append({k: card.get(k) for k in ("device_index", "name", "memory_bytes", "memory_kind", "power_limit_w")})
        if gpus[-1]["memory_bytes"] is None:
            why.add(pointer("hardware", "gpus", i, "memory_bytes"), "the local tools did not report this card's memory")
        if gpus[-1]["power_limit_w"] is None:
            why.add(pointer("hardware", "gpus", i, "power_limit_w"), "no power limit available for this card from the local tools")
    ram = ram_bytes()
    cpu = cpu_name()
    drive = storage_of(model_dir)
    block = {"gpus": gpus, "cpu": cpu, "ram_bytes": ram, "storage": drive,
             "background_workloads": declared_background or None}
    if not gpus:
        why.add(pointer("hardware", "gpus"), "no GPU was found by the local tools or reported by the server")
    if cpu is None:
        why.add(pointer("hardware", "cpu"), "the CPU model could not be read")
    if ram is None:
        why.add(pointer("hardware", "ram_bytes"), "installed memory could not be read")
    if drive is None:
        why.add(pointer("hardware", "storage"), "the drive holding the model files could not be identified")
    if not declared_background:
        why.add(pointer("hardware", "background_workloads"),
                "the runner does not inspect other programs; none were declared with --background")

    rocm = rocm_version() if (sys.platform.startswith("linux") and cards and not cuda) else None
    return block, {"driver": driver, "cuda": cuda, "rocm": rocm}

def os_info() -> dict:
    if os.name == "nt":
        return {"name": "Windows", "version": sysinfo.version()}
    if sys.platform == "darwin":
        return {"name": "macOS", "version": platform.mac_ver()[0] or sysinfo.release()}
    name = None
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                name = line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return {"name": name or sysinfo.system(), "version": sysinfo.release()}

def git_commit(folder: Path = ROOT) -> str | None:
    if (folder / ".git").exists():
        out = run_cmd(["git", "-C", str(folder), "rev-parse", "HEAD"]).strip().lower()
        if HEX40.match(out):
            return out
    try:
        text = (folder / "COMMIT").read_text(encoding="utf-8").strip().lower()
    except OSError:
        return None
    return text if HEX40.match(text) else None

QUANT = re.compile(r"(?i)(?:^|[-_.])((?:UD-)?(?:IQ\d_[A-Z]+|Q\d_[A-Z0-9_]+|Q\d_K(?:_[A-Z]+)?|IQ\d_?[A-Z]*|BF16|F16|NVFP4|Q\d))(?=[-_.]|$)")
SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$")

def model_files_from(paths: list[str]) -> list[Path]:
    found: dict[str, Path] = {}
    for raw in paths:
        try:
            path = Path(raw)
            if not path.is_file() or path.suffix.lower() not in MODEL_SUFFIXES:
                continue
        except (OSError, ValueError):
            continue
        found[str(path.resolve())] = path
        match = SHARD.match(path.name)
        if match:
            total = int(match.group(3))
            for index in range(1, total + 1):
                sibling = path.with_name(f"{match.group(1)}-{index:05d}-of-{match.group(3)}{match.group(4)}")
                if sibling.is_file():
                    found[str(sibling.resolve())] = sibling
    return sorted(found.values(), key=lambda p: p.name)

GROUPS = (
    ("kv_cache", ("--kv",)),
    ("expert_cache", ("--expert",)),
    ("offloading", ("--gpu", "--layer-split", "--low-ram", "--offload", "--split", "--vram", "--pcie", "--host-core",
                    "--pool", "--numa", "--unmap", "--cpu-expert", "--tail-skip")),
    ("prefill", ("--prefill",)),
    ("mtp", ("--mtp", "--spec", "--draft", "--batch-mtp")),
    ("calibration", ("--calib",)),
    ("experimental_options", ("--experimental", "--exp-")),
)

def parse_options(argv: list[str]) -> dict:
    options: dict = {}
    i = 0
    while i < len(argv):
        token = str(argv[i])
        if token.startswith("--"):
            name, value = (token.split("=", 1) + [None])[:2] if "=" in token else (token, None)
            if value is None:
                nxt = argv[i + 1] if i + 1 < len(argv) else None
                if nxt is not None and not (str(nxt).startswith("--") and not re.fullmatch(r"-?\d+(\.\d+)?", str(nxt))):
                    value, i = str(nxt), i + 1
                else:
                    value = True
            value = base_if_path(value)
            if name in options:
                options[name] = [*(options[name] if isinstance(options[name], list) else [options[name]]), value]
            else:
                options[name] = value
        i += 1
    return options

