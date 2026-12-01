from __future__ import annotations

import hashlib
import json
import re
import shutil
import stat
import tarfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

SCHEMA_VERSION = 1

from litor_ctl.targets import BACKEND_MATRIX, ComponentError, backend_supported, host_platform
from litor_ctl import atomic as _atomic_mod

KINDS = ("application", "runtime", "agent-runtime", "tuning", "engine", "prepared-data")

class UnsafeArchive(ComponentError):
    pass

@dataclass
class Artifact:

    name: str
    url: str | None
    sha256: str
    bytes: int
    format: str = "tar.gz"
    unpack_to: str | None = None

    def verify_bytes(self, payload: bytes) -> None:
        actual = hashlib.sha256(payload).hexdigest()
        if actual != self.sha256:
            raise ComponentError(
                f"the downloaded {self.name} does not match its manifest: expected "
                f"{self.sha256[:16]}…, got {actual[:16]}…")
        if self.bytes and len(payload) != self.bytes:
            raise ComponentError(
                f"{self.name} is {len(payload)} bytes, the manifest declares {self.bytes}")

    def verify_file(self, path: Path) -> None:
        digest = hashlib.sha256()
        size = 0
        with Path(path).open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
                size += len(block)
        if digest.hexdigest() != self.sha256:
            raise ComponentError(
                f"{path.name} does not match its manifest: expected {self.sha256[:16]}…, "
                f"got {digest.hexdigest()[:16]}…")
        if self.bytes and size != self.bytes:
            raise ComponentError(f"{path.name} is {size} bytes, the manifest declares {self.bytes}")

@dataclass
class Component:

    id: str
    version: str
    kind: str
    backend: str | None
    platforms: tuple[str, ...]
    artifacts: tuple[Artifact, ...]
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    license: str = ""
    notes: str = ""

    entrypoint: str | None = None

    @property
    def cache_key(self) -> str:
        joined = "|".join(f"{a.name}:{a.sha256}" for a in sorted(self.artifacts, key=lambda a: a.name))
        return hashlib.sha256(f"{self.id}@{self.version}|{joined}".encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["schema_version"] = SCHEMA_VERSION
        data["cache_key"] = self.cache_key
        return data

def parse_manifest(payload: str | bytes | dict) -> Component:
    if isinstance(payload, (str, bytes)):
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as e:
            raise ComponentError(f"the component manifest is not valid JSON: {e}") from None
    else:
        data = payload
    if not isinstance(data, dict):
        raise ComponentError("the component manifest must be a JSON object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ComponentError(
            f"unsupported manifest schema_version {data.get('schema_version')!r}; expected "
            f"{SCHEMA_VERSION}")

    for required in ("id", "version", "kind", "artifacts"):
        if not data.get(required):
            raise ComponentError(f"the component manifest has no {required!r}")
    if data["kind"] not in KINDS:
        raise ComponentError(
            f"unknown component kind {data['kind']!r}; expected one of {', '.join(KINDS)}")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", str(data["id"])):
        raise ComponentError(f"the component id {data['id']!r} is not a plain lowercase name")

    artifacts: list[Artifact] = []
    for raw in data["artifacts"]:
        if not isinstance(raw, dict):
            raise ComponentError("every artifact must be a JSON object")
        for required in ("name", "sha256", "bytes"):
            if raw.get(required) in (None, ""):
                raise ComponentError(f"an artifact has no {required!r}: {raw.get('name')!r}")
        digest = str(raw["sha256"]).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ComponentError(
                f"an artifact's sha256 is not a 64-character hex digest: {raw['sha256']!r}")
        try:
            size = int(raw["bytes"])
        except (TypeError, ValueError):
            raise ComponentError(f"an artifact's bytes is not a number: {raw['bytes']!r}") from None
        if size <= 0:
            raise ComponentError(f"an artifact declares {size} bytes, which cannot be a real file")

        if "/" in str(raw["name"]) or "\\" in str(raw["name"]) or str(raw["name"]) in (".", ".."):
            raise ComponentError(f"an artifact name is a path, which is not allowed: {raw['name']!r}")
        artifacts.append(Artifact(
            name=str(raw["name"]), url=raw.get("url"), sha256=digest, bytes=size,
            format=str(raw.get("format", "tar.gz")),
            unpack_to=raw.get("unpack_to")))
    if not artifacts:
        raise ComponentError("the component manifest lists no artifacts")

    platforms = data.get("platforms")
    if platforms is None:
        raise ComponentError(
            "the component manifest does not say which platforms it supports; an unstated platform "
            "would be treated as every platform")
    if not isinstance(platforms, (list, tuple)) or not platforms:
        raise ComponentError("the component's platforms must be a non-empty list")

    return Component(
        id=str(data["id"]), version=str(data["version"]), kind=str(data["kind"]),
        backend=data.get("backend"), platforms=tuple(str(p) for p in platforms),
        artifacts=tuple(artifacts), requires=tuple(data.get("requires") or ()),
        provides=tuple(data.get("provides") or ()), license=str(data.get("license") or ""),
        notes=str(data.get("notes") or ""), entrypoint=data.get("entrypoint"))

def check_compatible(component: Component, *, target: str | None = None,
                     backend: str | None = None) -> list[str]:
    target = target or host_platform()
    reasons: list[str] = []
    if target not in component.platforms:
        reasons.append(
            f"{component.id} {component.version} supports {', '.join(component.platforms)}, not {target}")
    if component.backend and backend is not None and component.backend != backend:
        reasons.append(
            f"{component.id} is built for the {component.backend} backend, not {backend}")
    if component.backend:
        supported, why = backend_supported(component.backend, target)
        if not supported:
            reasons.append(why)
    return reasons

def _is_unsafe_member(name: str) -> str | None:
    if not name or name in (".", "./"):
        return "an empty member name"
    if "\x00" in name:
        return "a NUL byte in the name"

    normalised = name.replace("\\", "/")
    if normalised.startswith("/"):
        return "an absolute path"
    if re.match(r"^[A-Za-z]:", normalised):
        return "a drive-letter path"
    if normalised.startswith("//"):
        return "a UNC path"
    parts = PurePosixPath(normalised).parts
    if any(part == ".." for part in parts):
        return "a '..' segment"
    return None

def _check_member_within(destination: Path, member_name: str) -> Path:
    unsafe = _is_unsafe_member(member_name)
    if unsafe:
        raise UnsafeArchive(f"the archive contains {unsafe}: {member_name!r}")
    target = (destination / member_name.replace("\\", "/")).resolve()
    root = destination.resolve()
    if target != root and root not in target.parents:
        raise UnsafeArchive(f"the archive member {member_name!r} would land outside the destination")
    return target

def safe_extract(archive: Path, destination: Path, *, fmt: str | None = None) -> list[str]:
    archive = Path(archive)
    destination = Path(destination)
    fmt = fmt or _format_of(archive)
    members = _members(archive, fmt)

    for name, kind in members:
        _check_member_within(destination, name)
        if kind in ("symlink", "hardlink", "device", "fifo"):

            raise UnsafeArchive(
                f"the archive contains a {kind} member ({name!r}); links are not accepted because a "
                "link can point outside the destination")
        if kind == "other":
            raise UnsafeArchive(f"the archive contains an unsupported member type ({name!r})")

    destination.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    if fmt in ("tar.gz", "tar.xz", "tar.bz2", "tar"):
        with tarfile.open(archive, _tar_mode(fmt)) as tar:
            for member in tar.getmembers():
                target = _check_member_within(destination, member.name)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                if source is None:
                    continue
                with target.open("wb") as out:
                    shutil.copyfileobj(source, out)

                mode = member.mode & 0o777
                if mode:
                    target.chmod(mode | (stat.S_IXUSR if mode & 0o100 else 0))
                written.append(member.name)
    elif fmt == "zip":
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                target = _check_member_within(destination, info.filename)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as source, target.open("wb") as out:
                    shutil.copyfileobj(source, out)
                written.append(info.filename)
    else:
        raise ComponentError(f"unsupported archive format {fmt!r}")
    return written

def _format_of(archive: Path) -> str:
    name = archive.name.lower()
    for suffix, fmt in ((".tar.gz", "tar.gz"), (".tgz", "tar.gz"), (".tar.xz", "tar.xz"),
                        (".txz", "tar.xz"), (".tar.bz2", "tar.bz2"), (".zip", "zip"),
                        (".tar", "tar")):
        if name.endswith(suffix):
            return fmt
    raise ComponentError(f"cannot tell the archive format of {archive.name!r} from its name")

def _tar_mode(fmt: str) -> str:
    return {"tar.gz": "r:gz", "tar.xz": "r:xz", "tar.bz2": "r:bz2", "tar": "r:"}[fmt]

def _members(archive: Path, fmt: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if fmt == "zip":
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                out.append((info.filename, "dir" if info.is_dir() else "file"))
        return out
    with tarfile.open(archive, _tar_mode(fmt)) as tar:
        for member in tar.getmembers():
            if member.isdir():
                kind = "dir"
            elif member.isfile():
                kind = "file"
            elif member.issym():
                kind = "symlink"
            elif member.islnk():
                kind = "hardlink"
            elif member.ischr() or member.isblk():
                kind = "device"
            elif member.isfifo():
                kind = "fifo"
            else:
                kind = "other"
            out.append((member.name, kind))
    return out

@dataclass
class InstalledComponent:

    id: str
    version: str
    cache_key: str
    path: str
    installed_at: float
    artifact_sha256: tuple[str, ...] = ()
    active: bool = False

class ComponentStore:

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        for part in ("cache", "active", "previous", "partial"):
            (self.root / part).mkdir(parents=True, exist_ok=True)

    @property
    def state_path(self) -> Path:
        return self.root / "state.json"

    def state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"schema_version": SCHEMA_VERSION, "components": {}}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:

            return {"schema_version": SCHEMA_VERSION, "components": {}}
        if data.get("schema_version") != SCHEMA_VERSION:
            return {"schema_version": SCHEMA_VERSION, "components": {}}
        return data

    def _save_state(self, data: dict[str, Any]) -> None:
        temp = self.state_path.parent / (self.state_path.name + ".tmp")
        temp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        _atomic_mod.replace(temp, self.state_path)

    def cached(self, component: Component) -> Path | None:
        path = self.root / "cache" / component.cache_key
        marker = path / ".complete"
        return path if marker.exists() else None

    def install(self, component: Component, *, source: Path | None = None,
                payloads: dict[str, bytes] | None = None,
                target: str | None = None, backend: str | None = None) -> Path:
        reasons = check_compatible(component, target=target, backend=backend)
        if reasons:
            raise ComponentError("; ".join(reasons), 2)

        existing = self.cached(component)
        if existing is not None and source is None and payloads is None:
            return existing

        destination = self.root / "cache" / component.cache_key
        if destination.exists() and (destination / ".complete").exists():
            return destination

        staging = self.root / "cache" / f".{component.cache_key}.partial"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)

        try:
            for artifact in component.artifacts:
                data = self._obtain(artifact, source=source, payloads=payloads)
                artifact.verify_bytes(data)
                into = staging / (artifact.unpack_to or "")
                into.mkdir(parents=True, exist_ok=True)
                if artifact.format in ("tar.gz", "tar.xz", "tar.bz2", "tar", "zip"):
                    temp_archive = staging / f".{artifact.name}.archive"
                    temp_archive.write_bytes(data)
                    try:
                        safe_extract(temp_archive, into, fmt=artifact.format)
                    finally:
                        temp_archive.unlink(missing_ok=True)
                else:
                    (into / artifact.name).write_bytes(data)
                    if artifact.name.endswith((".sh", ".bin")):
                        (into / artifact.name).chmod(0o755)
            (staging / ".complete").write_text(
                json.dumps({"cache_key": component.cache_key, "id": component.id,
                            "version": component.version, "installed_at": time.time()},
                           indent=1) + "\n", encoding="utf-8")
            if destination.exists():
                shutil.rmtree(destination, ignore_errors=True)
            _atomic_mod.replace(staging, destination)
        except BaseException:

            shutil.rmtree(staging, ignore_errors=True)
            raise

        state = self.state()
        state["components"].setdefault(component.id, {})["installed"] = (
            state["components"].get(component.id, {}).get("installed") or {})
        state["components"][component.id]["installed"][component.version] = asdict(InstalledComponent(
            id=component.id, version=component.version, cache_key=component.cache_key,
            path=str(destination), installed_at=time.time(),
            artifact_sha256=tuple(a.sha256 for a in component.artifacts)))
        self._save_state(state)
        return destination

    def _obtain(self, artifact: Artifact, *, source: Path | None,
                payloads: dict[str, bytes] | None) -> bytes:
        if payloads and artifact.name in payloads:
            return payloads[artifact.name]
        if source is not None:
            candidate = Path(source)
            if candidate.is_dir():
                candidate = candidate / artifact.name
            if not candidate.exists():
                raise ComponentError(f"the artifact {artifact.name} is not at {candidate}")
            return candidate.read_bytes()
        if artifact.url:
            return self._fetch(artifact)
        raise ComponentError(
            f"{artifact.name} has no url and no local source was given, so it cannot be obtained")

    def _fetch(self, artifact: Artifact) -> bytes:
        from litor_ctl import acquisition
        acquisition.require(f"the download of {artifact.name}", "litor install")
        import urllib.error
        import urllib.request
        from litor_ctl import tls
        tls.install()
        partial = self.root / "partial" / artifact.name
        have = partial.stat().st_size if partial.exists() else 0
        if have > artifact.bytes:
            partial.unlink()
            have = 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        request = urllib.request.Request(artifact.url, headers=headers)
        mode = "ab" if have else "wb"
        try:
            from litor_ctl import netpolicy
            try:
                answer = netpolicy.open_url(netpolicy.urlopen, request)
            except netpolicy.NetFailure as failure:
                raise ComponentError(failure.headline("the " + artifact.name) + " " + failure.next_step()) from None
            with answer as response:
                if have and response.status != 206:

                    have, mode = 0, "wb"
                with partial.open(mode) as out:
                    while True:
                        block = response.read(1 << 20)
                        if not block:
                            break
                        out.write(block)
        except (urllib.error.URLError, OSError) as e:
            if tls.is_certificate_error(e):
                raise ComponentError(f"the download of {artifact.name} stopped. " + tls.explain(tls.host_of(artifact.url))) from e
            raise ComponentError(
                f"the download of {artifact.name} was interrupted after "
                f"{partial.stat().st_size if partial.exists() else 0} of {artifact.bytes} bytes; "
                f"the partial file is kept and a later attempt resumes it ({e})") from e
        data = partial.read_bytes()
        if len(data) != artifact.bytes:
            raise ComponentError(
                f"the download of {artifact.name} is {len(data)} bytes but the manifest declares "
                f"{artifact.bytes}; the partial file is kept so a later attempt can resume it")
        partial.unlink(missing_ok=True)
        return data

    def active_path(self, component_id: str) -> Path:
        return self.root / "active" / component_id

    def activate(self, component: Component, *, target: str | None = None,
                 backend: str | None = None) -> dict[str, Any]:
        reasons = check_compatible(component, target=target, backend=backend)
        if reasons:
            raise ComponentError("; ".join(reasons), 2)
        source = self.cached(component)
        if source is None:
            raise ComponentError(
                f"{component.id} {component.version} is not installed; install it before activating")
        active = self.active_path(component.id)
        previous = self.root / "previous" / component.id

        moved_aside: str | None = None
        if active.exists():
            if previous.exists():
                shutil.rmtree(previous, ignore_errors=True)
            _atomic_mod.replace(active, previous)
            moved_aside = str(previous)

        state = self.state()
        entry = state["components"].setdefault(component.id, {})
        displaced = dict(entry.get("active") or {})
        if moved_aside and displaced:
            entry["rollback"] = {"version": displaced.get("version"),
                                 "cache_key": displaced.get("cache_key"), "path": moved_aside}
        self._save_state(state)

        active.parent.mkdir(parents=True, exist_ok=True)
        incoming = active.parent / f".{component.id}.incoming"
        if incoming.exists():
            shutil.rmtree(incoming, ignore_errors=True)
        shutil.copytree(source, incoming, symlinks=False)
        _atomic_mod.replace(incoming, active)

        state = self.state()
        entry = state["components"].setdefault(component.id, {})
        entry["active"] = {"version": component.version, "cache_key": component.cache_key,
                           "activated_at": time.time(), "from": str(source)}
        self._save_state(state)
        return {"id": component.id, "version": component.version, "active": str(active),
                "moved_aside": moved_aside}

    def rollback(self, component_id: str) -> dict[str, Any]:
        previous = self.root / "previous" / component_id
        if not previous.exists():
            raise ComponentError(
                f"there is no previous version of {component_id} to restore", 2)
        active = self.active_path(component_id)
        if active.exists():
            abandoned = self.root / "previous" / f"{component_id}.replaced"
            if abandoned.exists():
                shutil.rmtree(abandoned, ignore_errors=True)
            _atomic_mod.replace(active, abandoned)
        _atomic_mod.replace(previous, active)
        state = self.state()
        entry = state["components"].get(component_id, {})
        restored = entry.get("rollback", {})
        entry["active"] = {"version": restored.get("version"), "cache_key": restored.get("cache_key"),
                           "activated_at": time.time(), "restored": True}
        entry.pop("rollback", None)
        self._save_state(state)
        return {"id": component_id, "restored": restored.get("version"), "active": str(active)}

    def installed(self, component_id: str) -> list[InstalledComponent]:
        entry = self.state().get("components", {}).get(component_id, {})
        out: list[InstalledComponent] = []
        active = (entry.get("active") or {}).get("cache_key")
        for version, data in (entry.get("installed") or {}).items():
            out.append(InstalledComponent(
                id=component_id, version=version, cache_key=data.get("cache_key", ""),
                path=data.get("path", ""), installed_at=data.get("installed_at", 0.0),
                artifact_sha256=tuple(data.get("artifact_sha256") or ()),
                active=data.get("cache_key") == active))
        return sorted(out, key=lambda c: c.installed_at)

    def prune_cache(self, *, keep: Iterable[str] = ()) -> list[str]:
        keep_keys = set(keep)
        state = self.state()
        for entry in state.get("components", {}).values():
            for key in (entry.get("active") or {}, entry.get("rollback") or {}):
                if key.get("cache_key"):
                    keep_keys.add(key["cache_key"])
        removed: list[str] = []
        cache = self.root / "cache"
        for path in cache.iterdir() if cache.exists() else []:
            if not path.is_dir() or path.name.startswith("."):
                continue
            if path.name not in keep_keys:
                shutil.rmtree(path, ignore_errors=True)
                removed.append(path.name)
        return removed
