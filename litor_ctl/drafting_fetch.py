from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from litor_ctl import acquisition, drafting, transfer
from litor_ctl import feed as feedmod

Progress = Callable[[str, int, int], None]

class DraftingError(RuntimeError):
    pass

class OfflineError(DraftingError):
    files_note: str = ""

def _mb(size: int) -> str:
    return f"{size / 1e6:.0f} MB"

def offline_files_phrase(*, tuned: bool = False, variant: str | None = None, engine_reads_q4: bool | None = None) -> str:
    if tuned:
        pin = drafting.tuned_pack(variant)
        files = [(pin.name, pin.size)]
    else:
        files = [(drafting.PACK_NAME, drafting.PACK_BYTES)]
        if (drafting.engine_has_selector_q4() if engine_reads_q4 is None else engine_reads_q4):
            files.append((drafting.CONVERTED_NAME, drafting.CONVERTED_BYTES))
    if len(files) == 1:
        return f"this file: {files[0][0]} ({_mb(files[0][1])})"
    return f"one of these files: {files[0][0]} ({_mb(files[0][1])}), or the smaller {files[1][0]} ({_mb(files[1][1])})"

def offline_files_note(data_dir: str | Path | None, *, tuned: bool = False, variant: str | None = None, engine_reads_q4: bool | None = None) -> str:
    folder = (Path(data_dir) / drafting.FOLDER) if data_dir else Path(drafting.FOLDER)
    what = offline_files_phrase(tuned=tuned, variant=variant, engine_reads_q4=engine_reads_q4)
    return f"To use it without internet, copy {what} into the folder {folder} (from a computer that has it) and start again."

def plan(data_dir: str | Path, engine: str | os.PathLike[str] | None = None, *, model_name: str | None = None, backend: str | None = None, archs=None,
         args: list | None = None, vram_mib: float | None = None) -> dict:
    tuned = drafting.tuned_applies(backend, model_name, archs, args=args, vram_mib=vram_mib)
    variant = drafting.tuned_variant(backend, model_name)
    pin = drafting.tuned_pack(variant)
    ready = drafting.tuned_ok(data_dir, variant) if tuned else drafting.pack_ready(data_dir)
    gb = 0.0 if ready else (pin.gb if tuned else drafting.DOWNLOAD_GB)
    if ready:
        text = "The DFlash2 drafter is already on this computer."
    elif tuned:
        text = (f"The DFlash2 drafter is {pin.gb:.2f} GB to download, from Litor's signed update feed, Apache-2.0 (a copy of {drafting.REPO} that Litor tuned). "
                f"It needs about {drafting.vram_gb(data_dir, engine):.1f} GB of graphics memory, less than the MTP's layer, which is not loaded beside it.")
    else:
        text = (f"The DFlash2 drafter is {drafting.DOWNLOAD_GB:.1f} GB to download (it is packed to {drafting.PACK_GB:.2f} GB for the engine and the "
                f"download is removed), from {drafting.REPO}, {drafting.LICENSE}. It needs about {drafting.vram_gb(data_dir, engine):.1f} GB of graphics memory, "
                "less than the MTP's layer, which is not loaded beside it.")
    return {"ready": ready, "gb": gb, "drafter_gb": pin.gb if tuned else drafting.DOWNLOAD_GB, "tuned": tuned, "file": pin.name if tuned else drafting.PACK_NAME,
            "vram_gb": drafting.vram_gb(data_dir, engine), "selq4": drafting.uses_selector_q4(data_dir, engine), "pack": str(drafting.pack_path(data_dir, model_name=model_name, backend=backend)), "repo": drafting.REPO, "revision": drafting.REVISION, "text": text}

def _packer():
    path = Path(__file__).resolve().parents[1] / "tools" / "dflash2_pack.py"
    if not path.is_file():
        raise DraftingError("The packing tool is missing from this installation. Update Litor, then try again.")
    spec = importlib.util.spec_from_file_location("litor_dflash2_pack", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("litor_dflash2_pack", module)
    spec.loader.exec_module(module)
    return module

REACH_SECONDS = 6.0

def online(url: str, timeout: float = REACH_SECONDS) -> bool:
    try:
        transfer.check_url_policy(url)
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "litor-drafting/1"})
        with transfer._opener.open(request, timeout=timeout):
            return True
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, OSError, TimeoutError, ValueError, transfer.TransferError) as exc:
        from litor_ctl import tls
        return bool(tls.is_certificate_error(exc))

def _hub_snapshots() -> list[Path]:
    roots: list[Path] = []
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(name):
            roots.append(Path(os.environ[name]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return [r / ("models--" + drafting.REPO.replace("/", "--")) / "snapshots" / drafting.REVISION for r in roots]

def _present(folders: list[Path], spec) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for name, size, sha in spec:
        for folder in folders:
            candidate = folder / name
            try:
                if candidate.is_file() and candidate.stat().st_size == size and transfer.sha256_file(candidate) == sha:
                    found[name] = candidate
                    break
            except OSError:
                continue
    return found

def convert_selector(data_dir: str | Path, *, progress: Progress | None = None, source_bytes: int | None = None, source_sha256: str | None = None,
                     size: int | None = None, sha256: str | None = None) -> Path | None:
    report = progress or (lambda *_: None)
    want_size = drafting.CONVERTED_BYTES if size is None else size
    want_sha = drafting.CONVERTED_SHA256 if sha256 is None else sha256
    if drafting.converted_ok(data_dir, size=want_size, sha256=want_sha):
        return drafting.converted_path(data_dir)
    src = drafting.target_path(data_dir)
    out = drafting.converted_path(data_dir)
    tmp = out.with_suffix(".tmp")
    try:
        if not src.is_file():
            return None
        pinned_bytes = drafting.PACK_BYTES if source_bytes is None else source_bytes
        pinned_sha = drafting.PACK_SHA256 if source_sha256 is None else source_sha256
        if src.stat().st_size != pinned_bytes or transfer.sha256_file(src) != pinned_sha:
            return None
        report("Preparing the DFlash2 drafter's smaller selector…", 0, 1)
        _packer().convert_selector_q4(str(src), str(tmp), say=lambda *_: None)
        if tmp.stat().st_size != want_size or transfer.sha256_file(tmp) != want_sha:
            tmp.unlink(missing_ok=True)
            return None
        os.replace(tmp, out)
        out.with_name(out.name + ".ok").unlink(missing_ok=True)
        if not drafting.converted_ok(data_dir, size=want_size, sha256=want_sha):
            return None
        report("The DFlash2 drafter's smaller selector is ready.", 1, 1)
        return out
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return None

FEED_TIMEOUT = 8.0
RETRY_AFTER_S = drafting.RETRY_AFTER_S
MISS_MARK = drafting.MISS_MARK
_recent_miss = drafting.recent_miss

def _note_miss(data_dir: str | Path, missed: bool) -> None:
    mark = Path(data_dir) / drafting.FOLDER / MISS_MARK
    try:
        if missed:
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.write_text(time.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")
        else:
            mark.unlink(missing_ok=True)
    except OSError:
        pass

def _feed_source(feed: str | None = None) -> str:
    if feed:
        return feed
    from litor_cli import update_cmd
    return os.environ.get(update_cmd.ENV_FEED) or update_cmd.default_feed()

def _accepted_sequence(components: str | Path | None = None) -> tuple[int | None, Path | None]:
    try:
        from litor_cli import update_cmd
        from litor_ctl import engine_component as ec, updater
        root = Path(components) if components else update_cmd.default_components_dir(ec)
        state = updater.State(root)
        value = (state.data.get("feed") or {}).get("sequence")
        return (int(value), state.path) if isinstance(value, int) and not isinstance(value, bool) else (None, None)
    except Exception:
        return None, None

def tuned_from_feed(*, feed: str | None = None, backend: str | None = None, size: int | None = None, sha256: str | None = None, name: str | None = None,
                    variant: str | None = None, components: str | Path | None = None) -> tuple[str, int, str] | None:
    from litor_ctl import signing, updater
    pin = drafting.tuned_pack(variant)
    want_size = pin.size if size is None else size
    want_sha = pin.sha256 if sha256 is None else sha256
    want_name = name or pin.name
    source = _feed_source(feed)
    last, state_file = _accepted_sequence(components)
    try:
        loaded = feedmod.fetch(source, signing.load_trusted_keys(), timeout=FEED_TIMEOUT, channel="stable", last_sequence=last)
    except feedmod.FeedDowngrade as exc:
        words = updater.downgrade_words(exc.sequence, exc.accepted, state_file) if state_file is not None else str(exc)
        raise DraftingError(f"The update feed could not be trusted: {words}") from None
    except feedmod.FeedError as exc:
        if isinstance(exc, feedmod.FeedUnreachable) or exc.exit_code == 6 or "trusts no update key" in str(exc):
            return None
        raise DraftingError(f"The update feed could not be trusted: {exc}") from None
    for entry in loaded.drafters:
        if entry.name == want_name and (backend or drafting.TUNED_BACKEND) in entry.backends:
            if entry.size != want_size or entry.sha256 != want_sha:
                return None
            return loaded.url(entry.url), entry.size, entry.sha256
    return None

def tuned_offered(*, feed: str | None = None, backend: str | None = None, variant: str | None = None, components: str | Path | None = None) -> bool | None:
    from litor_ctl import signing
    pin = drafting.tuned_pack(variant)
    last, _state = _accepted_sequence(components)
    try:
        loaded = feedmod.fetch(_feed_source(feed), signing.load_trusted_keys(), timeout=FEED_TIMEOUT, channel="stable", last_sequence=last)
    except Exception:
        return None
    return any(e.name == pin.name and (backend or drafting.TUNED_BACKEND) in e.backends and e.size == pin.size and e.sha256 == pin.sha256 for e in loaded.drafters)

def _reachable(location: str) -> bool:
    return transfer.kind_of(location) in ("path", "file") or online(location)

def provide_licence(data_dir: str | Path) -> bool:
    source = Path(__file__).resolve().parents[1] / drafting.TUNED_LICENCE_FOLDER
    target = Path(data_dir) / drafting.FOLDER
    try:
        for name, out in (("LICENSE", "LICENSE-dflash2-tuned"), ("NOTICE.md", "NOTICE-dflash2-tuned.md")):
            text = (source / name).read_bytes()
            target.mkdir(parents=True, exist_ok=True)
            if not (target / out).is_file() or (target / out).read_bytes() != text:
                (target / out).write_bytes(text)
        return True
    except OSError:
        return False

def ensure_tuned(data_dir: str | Path, *, progress: Progress | None = None, cancel: threading.Event | None = None, url: str | None = None,
                 size: int | None = None, sha256: str | None = None, name: str | None = None, feed: str | None = None, throttle: bool = False, backend: str | None = None, variant: str | None = None) -> Path | None:
    report = progress or (lambda *_: None)
    pin = drafting.tuned_pack(variant)
    want_size = pin.size if size is None else size
    want_sha = pin.sha256 if sha256 is None else sha256
    file_name = name or pin.name
    out = Path(data_dir) / drafting.FOLDER / file_name
    if drafting.converted_ok(data_dir, size=want_size, sha256=want_sha, name=file_name):
        provide_licence(data_dir)
        return out
    acquisition.require("the tuned DFlash2 drafter", "litor drafting fetch")
    location = url or os.environ.get(drafting.TUNED_URL_ENV, "").strip()
    if location:
        if not _reachable(location):
            return None
    else:
        if throttle and _recent_miss(data_dir):
            return None
        found = tuned_from_feed(feed=feed, backend=backend, size=want_size, sha256=want_sha, name=file_name, variant=variant)
        _note_miss(data_dir, found is None)
        if found is None:
            return None
        location = found[0]
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".part")
    try:
        transfer.download(location, partial, size=want_size, sha256=want_sha, cancel=cancel, what="the tuned DFlash2 drafter",
                          progress=lambda d, _s: report("Downloading the tuned DFlash2 drafter…", d, want_size))
    except transfer.Unreachable as exc:
        raise DraftingError(str(exc)) from None
    except transfer.ChecksumMismatch:
        raise DraftingError("The tuned DFlash2 drafter did not pass the safety check, so it was deleted.") from None
    except transfer.Cancelled:
        raise
    except transfer.TransferError as exc:
        if exc.resumable:
            raise DraftingError(f"The tuned DFlash2 download did not finish: {exc}. Try again; it continues where it stopped.") from None
        return None
    os.replace(partial, out)
    out.with_name(out.name + ".ok").unlink(missing_ok=True)
    if not drafting.converted_ok(data_dir, size=want_size, sha256=want_sha, name=file_name):
        out.unlink(missing_ok=True)
        raise DraftingError("The tuned DFlash2 drafter did not pass the safety check, so it was deleted.")
    provide_licence(data_dir)
    drafting.provide_vocab(data_dir)
    report("The tuned DFlash2 drafter is ready.", want_size, want_size)
    return out

def ensure_for(data_dir: str | Path, *, model_name: str | None, backend: str | None, progress: Progress | None = None,
               cancel: threading.Event | None = None, feed: str | None = None, throttle: bool = False, archs=None, args: list | None = None,
               vram_mib: float | None = None) -> Path | None:
    if drafting.tuned_applies(backend, model_name, archs, args=args, vram_mib=vram_mib):
        tuned_error: DraftingError | None = None
        try:
            got = ensure_tuned(data_dir, progress=progress, cancel=cancel, feed=feed, throttle=throttle, backend=backend, variant=drafting.tuned_variant(backend, model_name))
        except DraftingError as exc:
            got, tuned_error = None, exc
        if got is not None:
            return got
        if drafting.pack_ready(data_dir):
            if tuned_error is not None:
                raise tuned_error
            return drafting.pack_path(data_dir)
        try:
            return ensure(data_dir, progress=progress, cancel=cancel)
        except OfflineError:
            if tuned_error is not None:
                raise tuned_error from None
            return None
    return ensure(data_dir, progress=progress, cancel=cancel)

def ensure(data_dir: str | Path, *, progress: Progress | None = None, cancel: threading.Event | None = None,
           base_url: str | None = None, files=None) -> Path:
    report = progress or (lambda *_: None)
    out = drafting.target_path(data_dir)
    if drafting.pack_ready(data_dir):
        drafting.provide_vocab(data_dir)
        if files is None and drafting.engine_has_selector_q4():
            convert_selector(data_dir, progress=report)
        report("The DFlash2 drafter is ready.", 1, 1)
        return drafting.pack_path(data_dir)
    acquisition.require("the DFlash2 drafter", "litor drafting fetch")
    folder = out.parent
    src = folder / "src"
    spec = tuple(files if files is not None else drafting.FILES)
    have = _present([src, *(_hub_snapshots() if files is None else [])], spec)
    if len(have) < len(spec) and not online(base_url or drafting.base_url()):
        offline = OfflineError("There is no internet connection, so the DFlash2 drafter can't be downloaded now.")
        offline.files_note = offline_files_note(data_dir)
        raise offline
    src.mkdir(parents=True, exist_ok=True)
    total = sum(size for _n, size, _h in spec)
    done_before = 0
    for name, size, sha in spec:
        if name not in have:
            base = done_before
            partial = src / (name + ".part")
            try:
                transfer.download((base_url or drafting.base_url()) + name, partial, size=size, sha256=sha, cancel=cancel, what="the DFlash2 drafter",
                                  progress=lambda d, _s, base=base: report("Downloading the DFlash2 drafter…", base + d, total))
            except transfer.Unreachable as exc:
                raise DraftingError(str(exc)) from None
            except transfer.ChecksumMismatch:
                raise DraftingError("The downloaded DFlash2 file did not pass the safety check, so it was deleted. Try again; if it keeps "
                                    "happening, use MTP for now.") from None
            except transfer.TransferError as exc:
                raise DraftingError(f"The DFlash2 download did not finish: {exc}. Try again; it continues where it stopped.") from None
            os.replace(partial, src / name)
            have[name] = src / name
        done_before += size
    report("Packing the DFlash2 drafter for the engine…", total, total)
    tmp = out.with_suffix(".tmp")
    try:
        _packer().pack(str(have["model.safetensors"]), str(have["config.json"]), str(tmp), say=lambda *_: None, q4=True)
        if files is None:
            if tmp.stat().st_size != drafting.PACK_BYTES or transfer.sha256_file(tmp) != drafting.PACK_SHA256:
                tmp.unlink(missing_ok=True)
                raise DraftingError("The DFlash2 drafter was prepared but did not pass the safety check, so it was deleted. The model keeps using the MTP. "
                                    "Try again; if it keeps happening, update Litor.")
        os.replace(tmp, out)
    except DraftingError:
        raise
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise DraftingError("The DFlash2 drafter could not be prepared on this computer. The model keeps using the MTP.") from exc
    for name, _size, _sha in spec:
        if have[name].parent == src:
            have[name].unlink(missing_ok=True)
    try:
        src.rmdir()
    except OSError:
        pass
    drafting.provide_vocab(data_dir)
    if files is None and drafting.engine_has_selector_q4():
        convert_selector(data_dir, progress=report)
    report("The DFlash2 drafter is ready.", total, total)
    return out
