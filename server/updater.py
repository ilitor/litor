from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import threading
import time
import urllib.parse
import zipfile
from pathlib import Path

DEFAULT_REPO = "ilitor/litor"
CACHE_TTL_S = 6 * 3600
ALLOWED_DOWNLOAD_HOSTS = (
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "codeload.github.com",
)
PRESERVED_TOP_DIRS = frozenset({"data", "models", ".git", ".venv"})
PORTABLE_RUNTIME_BINS = ("cublasLt64_12.dll", "cublas64_12.dll", "cudart64_12.dll", "litor-vision.exe")
VER_NUM_RE = re.compile(r"\d+")
SHA256_LINE_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")


def current_version(root: Path) -> str:
    vf = root / "VERSION"
    try:
        raw = vf.read_text(encoding="utf-8").strip()
        if raw:
            return raw.lstrip("vV").strip()
    except OSError:
        pass
    return "0.0.5"


def parse_version(tag: str | None) -> tuple[int, ...]:
    s = str(tag or "").strip().lstrip("vV")
    if not s:
        return (0,)
    core = s.split("-", 1)[0].split("+", 1)[0]
    nums = [int(x) for x in VER_NUM_RE.findall(core)]
    return tuple(nums) if nums else (0,)


def is_newer(latest: str | None, current: str | None) -> bool:
    if not latest or not current:
        return False
    a = parse_version(latest)
    b = parse_version(current)
    n = max(len(a), len(b))
    a_pad = a + (0,) * (n - len(a))
    b_pad = b + (0,) * (n - len(b))
    return a_pad > b_pad


def detect_install_mode(root: Path) -> str:
    if (root / ".git").exists():
        return "git"
    if (root / "python" / "python.exe").is_file() or (root / "engine" / "litor-engine.exe").is_file():
        return "portable"
    return "source"


def has_portable_runtime(root: Path) -> bool:
    eng = root / "engine"
    return (root / "python" / "python.exe").is_file() and all((eng / b).is_file() for b in PORTABLE_RUNTIME_BINS)


def safe_download_url(url: str | None) -> bool:
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        u = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return False
    if u.scheme.lower() != "https" or not u.hostname:
        return False
    host = u.hostname.lower().rstrip(".")
    return any(host == h or host.endswith("." + h) for h in ALLOWED_DOWNLOAD_HOSTS)


def pick_release_asset(release: dict, prefer_delta: bool = False) -> tuple[dict | None, dict | None]:
    assets = release.get("assets") if isinstance(release.get("assets"), list) else []
    full_zip = None
    delta_zip = None
    sha_by_name: dict[str, dict] = {}
    any_sha = None
    for a in assets:
        if not isinstance(a, dict):
            continue
        name = str(a.get("name") or "")
        low = name.lower()
        if low.endswith(".zip") and ("win64" in low or "cuda" in low or "litor" in low):
            if "-update-" in low or low.endswith("-update.zip"):
                delta_zip = a
            elif full_zip is None or "win64" in low:
                full_zip = a
        elif low.endswith(".sha256"):
            sha_by_name[low] = a
            any_sha = a
    chosen = (delta_zip or full_zip) if prefer_delta else (full_zip or delta_zip)
    if not chosen:
        return None, any_sha
    zlow = str(chosen.get("name") or "").lower()
    return chosen, sha_by_name.get(zlow + ".sha256") or any_sha


def extract_sha256_from_text(text: str | None, asset_name: str = "") -> str | None:
    if not text:
        return None
    if asset_name:
        pat = re.compile(r"\b([0-9a-fA-F]{64})\s+\*?" + re.escape(asset_name))
        m = pat.search(text)
        if m:
            return m.group(1).lower()
    m = SHA256_LINE_RE.search(text)
    return m.group(1).lower() if m else None


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        for info in infos:
            raw = info.filename.replace("\\", "/")
            if raw.startswith("/") or ":" in raw:
                raise ValueError(f"unsafe archive path: {info.filename}")
            if any(p in ("..", ".") for p in raw.split("/")):
                raise ValueError(f"path traversal in archive: {info.filename}")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError(f"symlinks not allowed in update archive: {info.filename}")
        top_names = set()
        for info in infos:
            norm = info.filename.replace("\\", "/").strip("/")
            if norm:
                top_names.add(norm.split("/", 1)[0])
        top = next(iter(top_names)) if len(top_names) == 1 else ""
        strip_prefix = (
            top + "/"
            if top
            and top.lower() not in PRESERVED_TOP_DIRS
            and any(i.filename.replace("\\", "/").startswith(top + "/") for i in infos)
            else ""
        )
        for info in infos:
            raw = info.filename.replace("\\", "/")
            rel = raw[len(strip_prefix):] if (strip_prefix and raw.startswith(strip_prefix)) else raw
            rel = rel.lstrip("/")
            if not rel:
                continue
            parts = [p for p in rel.split("/") if p]
            if any(p in ("..", ".") for p in parts):
                raise ValueError(f"path traversal in archive: {info.filename}")
            if parts[0].lower() in PRESERVED_TOP_DIRS:
                continue
            target = (dest_dir / Path(*parts)).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"path escapes destination: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    return dest_dir


def _fetch_release_web_fallback(repo: str, timeout: float = 5.0) -> dict:
    import requests

    hdrs = {"User-Agent": "LITOR-Updater"}
    r = requests.head(f"https://github.com/{repo}/releases/latest", headers=hdrs, allow_redirects=False, timeout=timeout)
    loc = r.headers.get("Location") or ""
    if "/releases/tag/" not in loc:
        return {}
    tag = urllib.parse.unquote(loc.rsplit("/releases/tag/", 1)[-1].split("?", 1)[0].strip("/"))
    if not tag:
        return {}
    html_url = f"https://github.com/{repo}/releases/tag/{tag}"
    assets = []
    try:
        ea = requests.get(f"https://github.com/{repo}/releases/expanded_assets/{tag}", headers=hdrs, timeout=timeout)
        if ea.status_code == 200:
            pat = re.compile(r'href="(/' + re.escape(repo) + r'/releases/download/[^"]+)"')
            seen = set()
            for href in pat.findall(ea.text):
                name = urllib.parse.unquote(href.rsplit("/", 1)[-1])
                if name in seen:
                    continue
                seen.add(name)
                assets.append({
                    "name": name,
                    "browser_download_url": "https://github.com" + href,
                    "size": 0,
                })
    except Exception:
        pass
    body = ""
    try:
        pg = requests.get(html_url, headers=hdrs, timeout=timeout)
        if pg.status_code == 200:
            lines = []
            for a in assets:
                zname = str(a.get("name") or "")
                if zname.lower().endswith(".zip"):
                    sha = extract_sha256_from_text(pg.text, zname)
                    if sha:
                        lines.append(f"{sha}  {zname}")
            body = "\n".join(lines)
    except Exception:
        pass
    return {
        "tag_name": tag,
        "name": f"LITOR {tag}",
        "html_url": html_url,
        "published_at": "",
        "body": body,
        "assets": assets,
        "draft": False,
        "prerelease": False,
    }


def fetch_latest_release(repo: str = DEFAULT_REPO, timeout: float = 5.0) -> dict:
    import requests

    url = f"https://api.github.com/repos/{repo}/releases/latest"
    hdrs = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "LITOR-Updater",
    }
    r = requests.get(url, headers=hdrs, timeout=timeout)
    if r.status_code == 404:
        return {}
    if r.status_code in (403, 429):
        return _fetch_release_web_fallback(repo, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, dict) else {}


def _stream_verified_get(url: str, timeout: float = 30.0):
    import requests

    cur = url
    hdrs = {"User-Agent": "LITOR-Updater"}
    for _ in range(7):
        if not safe_download_url(cur):
            raise ValueError(f"blocked download host: {cur}")
        r = requests.get(cur, headers=hdrs, stream=True, allow_redirects=False, timeout=timeout)
        if r.status_code in (301, 302, 303, 307, 308):
            loc = r.headers.get("Location") or ""
            r.close()
            if not loc:
                raise ValueError("empty redirect location")
            cur = urllib.parse.urljoin(cur, loc)
            continue
        r.raise_for_status()
        return r
    raise ValueError("too many redirects")


def build_apply_script(
    root: Path,
    staged_dir: Path,
    zip_path: Path | None,
    server_pid: int,
    relaunch_args: list[str],
) -> str:
    root_s = str(root.resolve())
    staged_s = str(staged_dir.resolve())
    zip_s = str(zip_path.resolve()) if zip_path else ""
    extra = " ".join(relaunch_args)
    lines = [
        "@echo off",
        "setlocal",
        "chcp 65001 >nul",
        f'set "ROOT={root_s}"',
        f'set "STAGED={staged_s}"',
        f'set "ZIPF={zip_s}"',
        f"set /a WAIT=0",
        ":wait_pid",
        f'tasklist /FI "PID eq {int(server_pid)}" 2>nul | find "{int(server_pid)}" >nul',
        "if not errorlevel 1 (",
        "  set /a WAIT+=1",
        "  if %WAIT% LSS 20 (",
        "    timeout /t 1 /nobreak >nul",
        "    goto wait_pid",
        "  )",
        f"  taskkill /F /PID {int(server_pid)} >nul 2>nul",
        ")",
        "timeout /t 1 /nobreak >nul",
        'robocopy "%STAGED%" "%ROOT%" /E /R:5 /W:1 /NFL /NDL /NJH /NJS /NP /XD data models .git .venv >nul',
        "if errorlevel 8 (",
        "  echo [LITOR] Update copy failed.",
        "  exit /b 1",
        ")",
        'rmdir /S /Q "%STAGED%" >nul 2>nul',
        'if not "%ZIPF%"=="" del /F /Q "%ZIPF%" >nul 2>nul',
        f'start "" /D "%ROOT%" cmd /c "{("LITOR.bat --rapido " + extra).strip()}"',
        'del /F /Q "%~f0" >nul 2>nul',
    ]
    return "\r\n".join(lines) + "\r\n"


class UpdateManager:
    def __init__(self, root: Path, data_dir: Path, repo: str | None = None, fetcher=None):
        self.root = Path(root).resolve()
        self.data_dir = Path(data_dir).resolve()
        self.repo = (repo or os.environ.get("LITOR_UPDATE_REPO") or DEFAULT_REPO).strip()
        self.fetcher = fetcher or fetch_latest_release
        self.state_file = self.data_dir / "update_state.json"
        self.updates_dir = self.data_dir / "updates"
        self.lock = threading.RLock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._prefs = self._load_prefs()
        self._job: dict = {
            "state": "idle",
            "bytes_done": 0,
            "bytes_total": 0,
            "pct": 0.0,
            "speed_bps": 0.0,
            "staged_dir": "",
            "zip_path": "",
            "target_tag": "",
            "error": "",
            "message": "",
        }

    def _load_prefs(self) -> dict:
        base = {
            "auto_check": os.environ.get("LITOR_NO_UPDATE_CHECK", "").strip() not in ("1", "true", "yes"),
            "skipped_version": "",
            "last_checked": 0.0,
            "cached_release": None,
        }
        try:
            if self.state_file.is_file():
                raw = json.loads(self.state_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    base.update({k: raw[k] for k in base if k in raw})
        except (OSError, ValueError):
            pass
        return base

    def _save_prefs(self) -> None:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(json.dumps(self._prefs, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _summarize_release(self, rel: dict | None) -> dict:
        if not isinstance(rel, dict) or not rel.get("tag_name"):
            return {}
        prefer_delta = has_portable_runtime(self.root)
        zip_a, sha_a = pick_release_asset(rel, prefer_delta=prefer_delta)
        asset_name = str(zip_a.get("name") or "") if zip_a else ""
        asset_url = str(zip_a.get("browser_download_url") or "") if zip_a else ""
        asset_size = int(zip_a.get("size") or 0) if zip_a else 0
        body = str(rel.get("body") or "")
        sha = extract_sha256_from_text(body, asset_name)
        return {
            "tag": str(rel.get("tag_name") or ""),
            "name": str(rel.get("name") or rel.get("tag_name") or ""),
            "published_at": str(rel.get("published_at") or ""),
            "html_url": str(rel.get("html_url") or f"https://github.com/{self.repo}/releases"),
            "notes": body[:8000],
            "asset_name": asset_name,
            "asset_url": asset_url if safe_download_url(asset_url) else "",
            "asset_size": asset_size,
            "asset_sha256": sha or "",
            "sha_url": str(sha_a.get("browser_download_url") or "") if sha_a else "",
            "delta_mode": prefer_delta,
        }

    def status(self, force: bool = False) -> dict:
        if force:
            self.check(force=True)
        with self.lock:
            cur = current_version(self.root)
            rel = self._prefs.get("cached_release") if isinstance(self._prefs.get("cached_release"), dict) else {}
            latest = str(rel.get("tag") or "").lstrip("vV")
            avail = bool(latest and is_newer(latest, cur))
            skipped = str(self._prefs.get("skipped_version") or "").lstrip("vV")
            is_skipped = bool(avail and skipped and parse_version(skipped) == parse_version(latest))
            mode = detect_install_mode(self.root)
            can_auto_update = bool(avail and mode == "portable" and rel.get("asset_url"))
            can_git_pull = bool(avail and mode == "git")
            job = dict(self._job)
            return {
                "repo": self.repo,
                "current": cur,
                "latest": latest or cur,
                "latest_tag": rel.get("tag") or f"v{cur}",
                "available": avail,
                "skipped": is_skipped,
                "skipped_version": skipped,
                "auto_check": bool(self._prefs.get("auto_check", True)),
                "checked_at": float(self._prefs.get("last_checked") or 0.0),
                "install_mode": mode,
                "can_auto_update": can_auto_update,
                "can_git_pull": can_git_pull,
                "release_name": rel.get("name") or "",
                "release_url": rel.get("html_url") or f"https://github.com/{self.repo}/releases",
                "published_at": rel.get("published_at") or "",
                "notes": rel.get("notes") or "",
                "asset_name": rel.get("asset_name") or "",
                "asset_size": int(rel.get("asset_size") or 0),
                "asset_sha256": rel.get("asset_sha256") or "",
                "state": job["state"],
                "bytes_done": int(job["bytes_done"]),
                "bytes_total": int(job["bytes_total"]),
                "pct": float(job["pct"]),
                "speed_bps": float(job["speed_bps"]),
                "error": job["error"],
                "message": job["message"],
                "ready_to_apply": bool(job["state"] == "ready" and job["staged_dir"] and Path(job["staged_dir"]).is_dir()),
            }

    def check(self, force: bool = False, timeout: float = 5.0) -> dict:
        now = time.time()
        use_cache = False
        with self.lock:
            last = float(self._prefs.get("last_checked") or 0.0)
            cached = self._prefs.get("cached_release")
            prefer_delta = has_portable_runtime(self.root)
            has_cache = isinstance(cached, dict) and cached.get("delta_mode", prefer_delta) == prefer_delta
            use_cache = bool(not force and has_cache and (now - last) < CACHE_TTL_S)
        if use_cache:
            return self.status(force=False)
        err = ""
        summary = None
        try:
            rel = self.fetcher(self.repo, timeout=timeout)
            if rel and not rel.get("draft") and not rel.get("prerelease"):
                summary = self._summarize_release(rel)
            else:
                summary = {}
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        with self.lock:
            if summary is not None:
                self._prefs["cached_release"] = summary
                self._prefs["last_checked"] = time.time()
                self._save_prefs()
                if self._job["state"] in ("idle", "error"):
                    self._job["error"] = ""
                    if self._job["state"] == "error":
                        self._job["state"] = "idle"
            elif force and err:
                self._job["error"] = err
        return self.status(force=False)

    def start_background_check(self) -> None:
        if not self._prefs.get("auto_check", True):
            return
        if os.environ.get("LITOR_NO_UPDATE_CHECK", "").strip() in ("1", "true", "yes"):
            return
        threading.Thread(target=self.check, kwargs={"force": False, "timeout": 4.0}, daemon=True, name="litor-update-check").start()

    def set_prefs(self, auto_check=None, skip_version: str | None = None, clear_skip: bool = False) -> dict:
        with self.lock:
            if isinstance(auto_check, bool):
                self._prefs["auto_check"] = auto_check
            if clear_skip:
                self._prefs["skipped_version"] = ""
            elif isinstance(skip_version, str) and skip_version.strip():
                self._prefs["skipped_version"] = skip_version.strip().lstrip("vV")
            self._save_prefs()
        return self.status(force=False)

    def cancel_download(self) -> dict:
        self._cancel.set()
        with self.lock:
            if self._job["state"] in ("downloading", "extracting", "verifying"):
                self._job["state"] = "idle"
                self._job["error"] = ""
                self._job["message"] = "cancelled"
        return self.status(force=False)

    def start_download(self) -> dict:
        st = self.status(force=False)
        if not st["available"]:
            raise ValueError("already up to date")
        if st["install_mode"] == "git":
            return self.git_pull_update()
        rel = self._prefs.get("cached_release") if isinstance(self._prefs.get("cached_release"), dict) else {}
        asset_url = str(rel.get("asset_url") or "")
        asset_name = str(rel.get("asset_name") or "")
        tag = str(rel.get("tag") or "")
        if not asset_url or not safe_download_url(asset_url):
            raise ValueError("no portable release archive available; download manually from GitHub")
        already_running = False
        with self.lock:
            if self._thread and self._thread.is_alive():
                already_running = True
            else:
                self._cancel.clear()
                self._job.update(
                    state="downloading",
                    bytes_done=0,
                    bytes_total=int(rel.get("asset_size") or 0),
                    pct=0.0,
                    speed_bps=0.0,
                    staged_dir="",
                    zip_path="",
                    target_tag=tag,
                    error="",
                    message="",
                )
                t = threading.Thread(
                    target=self._download_worker,
                    args=(tag, asset_name, asset_url, str(rel.get("asset_sha256") or ""), str(rel.get("sha_url") or "")),
                    daemon=True,
                    name="litor-update-dl",
                )
                self._thread = t
                t.start()
        if already_running:
            return self.status(force=False)
        return self.status(force=False)

    def _download_worker(self, tag: str, asset_name: str, asset_url: str, expected_sha: str, sha_url: str) -> None:
        safe_tag = re.sub(r"[^a-zA-Z0-9._-]", "_", tag or "latest")
        self.updates_dir.mkdir(parents=True, exist_ok=True)
        part = self.updates_dir / f"{safe_tag}.zip.part"
        final_zip = self.updates_dir / f"{safe_tag}.zip"
        staged = self.updates_dir / f"staged-{safe_tag}"
        try:
            if not expected_sha and sha_url and safe_download_url(sha_url):
                try:
                    sr = _stream_verified_get(sha_url, timeout=15.0)
                    expected_sha = extract_sha256_from_text(sr.text, asset_name) or ""
                    sr.close()
                except Exception:
                    pass
            r = _stream_verified_get(asset_url, timeout=60.0)
            total = int(r.headers.get("Content-Length") or 0)
            h = hashlib.sha256()
            done = 0
            t0 = time.monotonic()
            with open(part, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if self._cancel.is_set():
                        r.close()
                        part.unlink(missing_ok=True)
                        return
                    if not chunk:
                        continue
                    fh.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    dt = max(time.monotonic() - t0, 0.05)
                    with self.lock:
                        self._job["bytes_done"] = done
                        if total > 0:
                            self._job["bytes_total"] = total
                            self._job["pct"] = round(min(100.0, 100.0 * done / total), 1)
                        self._job["speed_bps"] = done / dt
            r.close()
            with self.lock:
                self._job["state"] = "verifying"
            got_sha = h.hexdigest().lower()
            if expected_sha and got_sha != expected_sha.lower():
                part.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch (expected {expected_sha[:12]}, got {got_sha[:12]})")
            if final_zip.exists():
                final_zip.unlink()
            part.replace(final_zip)
            with self.lock:
                self._job["state"] = "extracting"
            safe_extract_zip(final_zip, staged)
            if not (staged / "VERSION").is_file() and tag:
                (staged / "VERSION").write_text(tag.lstrip("vV") + "\n", encoding="utf-8")
            with self.lock:
                self._job["state"] = "ready"
                self._job["pct"] = 100.0
                self._job["staged_dir"] = str(staged)
                self._job["zip_path"] = str(final_zip)
                self._job["error"] = ""
        except Exception as e:
            part.unlink(missing_ok=True)
            with self.lock:
                self._job["state"] = "error"
                self._job["error"] = str(e)

    def apply_staged(self, server_pid: int, relaunch_args: list[str] | None = None) -> dict:
        with self.lock:
            if self._job["state"] != "ready":
                raise ValueError("no staged update ready to apply")
            staged = Path(self._job["staged_dir"])
            zip_p = Path(self._job["zip_path"]) if self._job["zip_path"] else None
            if not staged.is_dir():
                raise ValueError("staged update directory missing")
            script = build_apply_script(self.root, staged, zip_p, server_pid, list(relaunch_args or ()))
            cmd_path = self.updates_dir / "apply_update.cmd"
            cmd_path.write_text(script, encoding="utf-8")
            self._job["state"] = "applying"
        flags = 0
        if os.name == "nt":
            flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(["cmd.exe", "/c", str(cmd_path)], cwd=str(self.updates_dir), creationflags=flags, close_fds=True)
        return self.status(force=False)

    def git_pull_update(self) -> dict:
        if detect_install_mode(self.root) != "git":
            raise ValueError("not a git checkout")
        st = subprocess.run(["git", "-C", str(self.root), "status", "--porcelain"], capture_output=True, text=True, timeout=15)
        if st.returncode != 0:
            raise ValueError(st.stderr.strip() or "git status failed")
        if st.stdout.strip():
            raise ValueError("working tree has uncommitted changes; commit or stash before updating")
        before = subprocess.run(["git", "-C", str(self.root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
        pl = subprocess.run(["git", "-C", str(self.root), "pull", "--ff-only"], capture_output=True, text=True, timeout=60)
        if pl.returncode != 0:
            raise ValueError((pl.stderr or pl.stdout or "git pull failed").strip())
        after = subprocess.run(["git", "-C", str(self.root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
        engine_changed = False
        if before and after and before != after:
            df = subprocess.run(["git", "-C", str(self.root), "diff", "--name-only", f"{before}..{after}"], capture_output=True, text=True, timeout=15)
            engine_changed = any(ln.startswith("engine/") for ln in df.stdout.splitlines())
        with self.lock:
            self._job["state"] = "updated"
            self._job["error"] = ""
            self._job["message"] = "rebuild engine" if engine_changed else "relaunch"
        out = self.status(force=False)
        out["engine_changed"] = engine_changed
        return out
