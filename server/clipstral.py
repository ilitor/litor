from __future__ import annotations

import base64
import heapq
import io
import ipaddress
import json
import math
import os
import shutil
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import regex
from PIL import Image

from litor_ctl.childenv import quiet_crash_env
from server.litor_tokenizer import BYTE_TO_UNICODE

GRID_UNIT = 28
DEFAULT_IMAGE_SIZE = 448
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
MAX_IMAGE_BYTES = 20 << 20
MAX_IMAGE_PIXELS = 64_000_000
MAX_TEXT_TOKENS = 2048
MAX_BATCH_ITEMS = 64
MAX_VIDEO_FRAMES = 64
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:138.0) Gecko/20100101 Firefox/138.0"

CLIPSTRAL_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

TOKENIZER_URLS = (
    "https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/resolve/main/tokenizer.json",
    "https://huggingface.co/AtomicChat/Mistral-Multimodal-Embed-1B-GGUF/resolve/main/tokenizer.json",
)

CHAT_CATEGORIES = (
    {"id": "code", "label": "Código", "tone": "sky", "prompt": "programming source code Python C++ JavaScript Rust algorithm parser debugging software engineering"},
    {"id": "web", "label": "Web / UI", "tone": "amber", "prompt": "HTML CSS frontend web app single file interactive game canvas landing page browser UI design"},
    {"id": "gpu", "label": "CUDA / GPU", "tone": "ok", "prompt": "CUDA GPU kernels VRAM RTX NVIDIA Tensor Cores quantization profiling Nsight compute"},
    {"id": "ai", "label": "IA / Modelos", "tone": "purple", "prompt": "artificial intelligence LLM transformer MoE GGUF embeddings Hugging Face machine learning"},
    {"id": "finance", "label": "Finanzas", "tone": "warn", "prompt": "finance economy dollar exchange rate crypto stocks inflation Argentina market prices"},
    {"id": "sys", "label": "Sistemas", "tone": "soft", "prompt": "Linux Windows server networking Docker shell terminal DevOps hardware operating system"},
    {"id": "general", "label": "General", "tone": "muted", "prompt": "everyday casual conversation greeting travel food recipes personal question daily life"},
)

CLIPSTRAL_CATALOG = (
    {
        "id": "Mistral-Multimodal-Embed-1B-Q4_0.gguf",
        "label": "Mistral-Multimodal-Embed-1B Q4_0",
        "quant": "Q4_0",
        "size_mb": 701,
        "note": "Compacto y veloz (~0.9 GB VRAM, recomendado)",
        "url": "https://huggingface.co/AtomicChat/Mistral-Multimodal-Embed-1B-GGUF/resolve/main/Mistral-Multimodal-Embed-1B-Q4_0.gguf",
    },
    {
        "id": "Mistral-Multimodal-Embed-1B-Q8_0.gguf",
        "label": "Mistral-Multimodal-Embed-1B Q8_0",
        "quant": "Q8_0",
        "size_mb": 1321,
        "note": "Máxima fidelidad 8-bit (~1.5 GB VRAM)",
        "url": "https://huggingface.co/AtomicChat/Mistral-Multimodal-Embed-1B-GGUF/resolve/main/Mistral-Multimodal-Embed-1B-Q8_0.gguf",
    },
    {
        "id": "mistral-multimodal-embed-1B-Q4_K_M.gguf",
        "label": "Mistral-Multimodal-Embed-1B Q4_K_M",
        "quant": "Q4_K_M",
        "size_mb": 856,
        "note": "Equilibrado K-quant (~1.1 GB VRAM)",
        "url": "https://huggingface.co/notnotsamuel/mistral-multimodal-embed-1B-GGUF/resolve/main/mistral-multimodal-embed-1B-Q4_K_M.gguf",
    },
    {
        "id": "mistral-multimodal-embed-1B-Q5_K_M.gguf",
        "label": "Mistral-Multimodal-Embed-1B Q5_K_M",
        "quant": "Q5_K_M",
        "size_mb": 965,
        "note": "Alta precisión 5-bit (~1.2 GB VRAM)",
        "url": "https://huggingface.co/notnotsamuel/mistral-multimodal-embed-1B-GGUF/resolve/main/mistral-multimodal-embed-1B-Q5_K_M.gguf",
    },
    {
        "id": "Mistral-Multimodal-Embed-1B-Q3_K.gguf",
        "label": "Mistral-Multimodal-Embed-1B Q3_K",
        "quant": "Q3_K",
        "size_mb": 569,
        "note": "Ultra liviano 3-bit (~0.75 GB VRAM)",
        "url": "https://huggingface.co/AtomicChat/Mistral-Multimodal-Embed-1B-GGUF/resolve/main/Mistral-Multimodal-Embed-1B-Q3_K.gguf",
    },
)


class ClipstralTokenizer:

    HEAP_MIN = 64
    CACHE_MAX = 100_000

    def __init__(self, path: Path):
        doc = json.loads(path.read_text(encoding="utf-8"))
        model = doc.get("model") or {}
        vocab = model.get("vocab") or {}
        if not vocab:
            raise ValueError(f"tokenizer.json at {path} has empty vocab")
        self.vocab: dict[str, int] = {str(k): int(v) for k, v in vocab.items()}
        self.ignore_merges = bool(model.get("ignore_merges", True))
        self.bos_id = int(self.vocab.get("<s>", 1))
        self.eos_id = int(self.vocab.get("</s>", 2))
        self.pad_id = int(self.vocab.get("<pad>", 11))

        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(model.get("merges") or ()):
            if isinstance(m, (list, tuple)) and len(m) == 2:
                self.ranks[(m[0], m[1])] = i
            elif isinstance(m, str):
                parts = m.split(" ")
                if len(parts) == 2:
                    self.ranks[(parts[0], parts[1])] = i

        self.specials: dict[str, int] = {}
        for tok in doc.get("added_tokens") or ():
            if isinstance(tok, dict) and tok.get("content") is not None and tok.get("id") is not None:
                self.specials[str(tok["content"])] = int(tok["id"])

        core_specials = [s for s in self.specials if not s.startswith("<SPECIAL_")]
        self._core_special_re = (
            regex.compile("|".join(regex.escape(s) for s in sorted(core_specials, key=len, reverse=True)))
            if core_specials else None
        )
        self._all_special_re = None
        self._split_re = regex.compile(CLIPSTRAL_PATTERN)
        self._piece_cache: dict[str, list[int]] = {}
        self._lock = threading.Lock()

    def _bpe(self, word: str) -> list[str]:
        if len(word) > self.HEAP_MIN:
            return self._bpe_heap(word)
        ranks_get = self.ranks.get
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = ranks_get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    def _bpe_heap(self, word: str) -> list[str]:
        parts: list[str | None] = list(word)
        n = len(parts)
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        ranks = self.ranks
        heap = []
        for i in range(n - 1):
            r = ranks.get((parts[i], parts[i + 1]))
            if r is not None:
                heap.append((r, i, parts[i], parts[i + 1]))
        heapq.heapify(heap)
        while heap:
            _, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if parts[i] != left or j < 0 or parts[j] != right:
                continue
            parts[i] = left + right
            parts[j] = None
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                r2 = ranks.get((parts[i], parts[k]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, parts[i], parts[k]))
            p = prv[i]
            if p >= 0:
                r2 = ranks.get((parts[p], parts[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, parts[p], parts[i]))
        return [s for s in parts if s is not None]

    def _split_isolated(self, text: str) -> list[str]:
        out: list[str] = []
        pos = 0
        for m in self._split_re.finditer(text):
            if m.start() > pos:
                out.append(text[pos:m.start()])
            out.append(m.group())
            pos = m.end()
        if pos < len(text):
            out.append(text[pos:])
        return out

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        cache = self._piece_cache
        vocab = self.vocab
        b2u = BYTE_TO_UNICODE
        for piece in self._split_isolated(text):
            got = cache.get(piece)
            if got is None:
                word = "".join(b2u[b] for b in piece.encode("utf-8"))
                if self.ignore_merges and word in vocab:
                    got = [vocab[word]]
                else:
                    got = [vocab[t] for t in self._bpe(word) if t in vocab]
                if len(cache) < self.CACHE_MAX:
                    cache[piece] = got
            out.extend(got)
        return out

    def encode(self, text: str, max_tokens: int = MAX_TEXT_TOKENS) -> list[int]:
        with self._lock:
            ids: list[int] = []
            if text:
                sp_re = None
                if "<SPECIAL_" in text:
                    if self._all_special_re is None:
                        self._all_special_re = regex.compile(
                            "|".join(regex.escape(s) for s in sorted(self.specials, key=len, reverse=True))
                        )
                    sp_re = self._all_special_re
                elif ("<" in text or "[" in text) and self._core_special_re is not None:
                    sp_re = self._core_special_re

                if sp_re is None:
                    ids = self._encode_plain(text)
                else:
                    pos = 0
                    for m in sp_re.finditer(text):
                        if m.start() > pos:
                            ids.extend(self._encode_plain(text[pos:m.start()]))
                        ids.append(self.specials[m.group()])
                        pos = m.end()
                    if pos < len(text):
                        ids.extend(self._encode_plain(text[pos:]))
            limit = max(2, int(max_tokens))
            if len(ids) > limit - 2:
                ids = ids[:limit - 2]
            return [self.bos_id, *ids, self.eos_id]


def _public_url_ok(url: str) -> bool:
    from server import websearch
    return websearch.is_safe_public_url(url)


def decode_image_source(src) -> bytes:
    if isinstance(src, dict):
        src = src.get("url") or src.get("data") or src.get("base64") or ""
    if not isinstance(src, str) or not src.strip():
        raise ValueError("empty image source")
    s = src.strip()
    if s.startswith("data:"):
        comma = s.find(",")
        if comma < 0:
            raise ValueError("malformed data URI")
        head, body = s[:comma], s[comma + 1:]
        if ";base64" not in head.lower():
            raise ValueError("image data URI must be base64")
        raw = base64.b64decode(body, validate=False)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("image exceeds 20 MB limit")
        return raw
    if s.startswith(("http://", "https://")):
        from server import websearch
        if not websearch.is_safe_public_url(s):
            raise ValueError("image URL blocked (private or unreachable host)")
        req = urllib.request.Request(s, headers={"User-Agent": USER_AGENT, "Accept": "image/*,*/*;q=0.8"})
        with websearch.safe_public_urlopen(req, timeout=15) as r:
            raw = r.read(MAX_IMAGE_BYTES + 1)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("remote image exceeds 20 MB limit")
        return raw
    try:
        raw = base64.b64decode(s, validate=True)
        if raw:
            if len(raw) > MAX_IMAGE_BYTES:
                raise ValueError("image exceeds 20 MB limit")
            return raw
    except Exception:
        pass
    raise ValueError("unsupported image source (use data: URI, base64, or public http(s) URL)")


def _rounded_grid(side: float) -> int:
    return ((max(round(side), 1) + GRID_UNIT - 1) // GRID_UNIT) * GRID_UNIT


def normalize_image_size(size) -> int:
    if size is None:
        return DEFAULT_IMAGE_SIZE
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError("image_size must be an integer multiple of 28")
    if size < GRID_UNIT or size > 1344 or size % GRID_UNIT != 0:
        raise ValueError("image_size must be a multiple of 28 between 28 and 1344")
    return size


def preprocess_image_bytes(raw: bytes, size: int = DEFAULT_IMAGE_SIZE, target_hw: tuple[int, int] | None = None) -> np.ndarray:
    size = normalize_image_size(size)
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        if w <= 0 or h <= 0 or w * h > MAX_IMAGE_PIXELS:
            raise ValueError(f"invalid image dimensions {w}x{h}")
        rgb_im = im.convert("RGB")
        if target_hw is not None:
            new_h, new_w = target_hw
        else:
            scale = size / max(h, w)
            new_w = _rounded_grid(w * scale)
            new_h = _rounded_grid(h * scale)
        resample = Image.Resampling.BOX if (new_w <= w and new_h <= h) else Image.Resampling.BICUBIC
        if (new_w, new_h) != (w, h):
            rgb_im = rgb_im.resize((new_w, new_h), resample=resample)
        arr = np.asarray(rgb_im, dtype=np.float32) / np.float32(255.0)
    arr = (arr - MEAN) / STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=np.float32)


def preprocess_video_sources(frames: list, size: int = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    if not isinstance(frames, list) or not frames:
        raise ValueError("video_frames requires a non-empty list of frames")
    if len(frames) > MAX_VIDEO_FRAMES:
        raise ValueError(f"at most {MAX_VIDEO_FRAMES} video frames per clip")
    first = preprocess_image_bytes(decode_image_source(frames[0]), size=size)
    target_hw = (int(first.shape[1]), int(first.shape[2]))
    out = [first]
    for src in frames[1:]:
        out.append(preprocess_image_bytes(decode_image_source(src), size=size, target_hw=target_hw))
    return np.ascontiguousarray(np.stack(out, axis=0), dtype=np.float32)


def ensure_tokenizer_file(model_path: Path | None, cache_dir: Path) -> Path:
    if model_path is not None:
        near = model_path.parent / "tokenizer.json"
        if near.is_file() and near.stat().st_size > 100_000:
            return near
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "tokenizer.json"
    if dest.is_file() and dest.stat().st_size > 100_000:
        return dest
    last_err = None
    for url in TOKENIZER_URLS:
        part = dest.with_name("tokenizer.json.part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60, context=ssl.create_default_context()) as r:
                with open(part, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            part.replace(dest)
            return dest
        except Exception as e:
            last_err = e
            try:
                part.unlink()
            except OSError:
                pass
    raise RuntimeError(f"could not download Clipstral tokenizer.json: {last_err}")


class ClipstralService:

    def __init__(self, engine_exe: str | Path, models_dir: Path, data_dir: Path, catalog=None, env: dict | None = None,
                 on_before_load=None, on_after_unload=None):
        self.engine_exe = str(engine_exe)
        self.models_dir = Path(models_dir)
        self.data_dir = Path(data_dir)
        self.catalog = catalog
        self.env = env
        self.on_before_load = on_before_load
        self.on_after_unload = on_after_unload

        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._model_id: str | None = None
        self._model_path: Path | None = None
        self._info: dict = {}
        self._loading = False
        self._last_error = ""
        self._tok: ClipstralTokenizer | None = None
        self._tok_path: Path | None = None
        self._reserved_vram_mib = 0
        self._cat_cache: tuple[str, tuple[str, ...], np.ndarray] | None = None

        self._dl_lock = threading.Lock()
        self._dl_state: dict = {"active": False, "id": "", "done": 0, "total": 0, "pct": 0.0, "speed_mbs": 0.0, "error": ""}

    def discover_models(self) -> list[dict]:
        found = []
        seen = set()
        if self.catalog is not None:
            for m in self.catalog.models():
                if m.arch == "mistral_contrastive":
                    key = os.path.normcase(str(m.path.resolve()))
                    seen.add(key)
                    found.append({
                        "id": m.id,
                        "file": m.path.name,
                        "path": str(m.path),
                        "folder": str(m.path.parent),
                        "size": m.size,
                        "why": m.why,
                    })
        if self.models_dir.is_dir():
            from server import models as mdl
            for p in sorted(self.models_dir.glob("*.gguf")):
                key = os.path.normcase(str(p.resolve()))
                if key in seen:
                    continue
                m = mdl.read(p, "inkling2")
                if m.arch == "mistral_contrastive":
                    seen.add(key)
                    found.append({
                        "id": p.stem,
                        "file": p.name,
                        "path": str(p),
                        "folder": str(p.parent),
                        "size": m.size,
                        "why": m.why,
                    })
        return found

    def _resolve_model(self, model_id: str | None) -> dict:
        avail = [m for m in self.discover_models() if not m.get("why")]
        if not avail:
            raise ValueError("no Mistral-Multimodal-Embed-1B GGUF model found; download one from the Embeddings tab")
        if not model_id or model_id in ("mistral-multimodal-embed-1b", "clipstral", "default", "auto"):
            if self._model_id:
                cur = next((m for m in avail if m["id"] == self._model_id), None)
                if cur is not None:
                    return cur
            return avail[0]
        hit = next((m for m in avail if m["id"] == model_id or m["file"] == model_id), None)
        if hit is None:
            low = model_id.lower()
            hit = next((m for m in avail if low in m["id"].lower()), None)
        if hit is None:
            raise ValueError(f"embedding model not found: {model_id}")
        return hit

    def loaded(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _ensure_tokenizer(self) -> ClipstralTokenizer:
        tok_path = ensure_tokenizer_file(self._model_path, self.data_dir / "clipstral")
        if self._tok is None or self._tok_path != tok_path:
            self._tok = ClipstralTokenizer(tok_path)
            self._tok_path = tok_path
        return self._tok

    def _kill_proc_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._info = {}
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.wait(timeout=3)
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass

    def _spawn_locked(self, target: dict) -> None:
        self._kill_proc_locked()
        path = Path(target["path"])
        env = quiet_crash_env(dict(os.environ if self.env is None else self.env))
        stream_on = env.get("LITOR_CLIPSTRAL_STREAM", "1") != "0"
        need_mib = 256 if stream_on else int(path.stat().st_size >> 20) + 384
        if self.on_before_load is not None:
            try:
                self._reserved_vram_mib = int(self.on_before_load(need_mib) or 0)
            except Exception:
                self._reserved_vram_mib = 0

        self._loading = True
        self._last_error = ""
        stderr_lines: list[str] = []
        try:
            cmd = [self.engine_exe, "-m", str(path), "--serve"]
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=flags,
            )

            def drain_err():
                assert proc.stderr is not None
                for ln in proc.stderr:
                    s = ln.rstrip()
                    if s:
                        stderr_lines.append(s)
                        if len(stderr_lines) > 40:
                            stderr_lines.pop(0)
                        print(f"[clipstral] {s}", flush=True)

            threading.Thread(target=drain_err, daemon=True).start()

            info: dict = {}
            ready = False
            assert proc.stdout is not None
            while True:
                line = proc.stdout.readline()
                if not line:
                    rc = proc.wait(timeout=5)
                    tail = " | ".join(stderr_lines[-5:])
                    raise RuntimeError(f"clipstral engine exited ({rc}): {tail or 'unknown error'}")
                s = line.strip()
                if s.startswith("INFO "):
                    for part in s[5:].split():
                        if "=" in part:
                            k, v = part.split("=", 1)
                            try:
                                info[k] = float(v) if "." in v else int(v)
                            except ValueError:
                                info[k] = v
                elif s.startswith("READY "):
                    ready = True
                    break
            if not ready:
                raise RuntimeError("clipstral engine did not signal READY")
            self._proc = proc
            self._model_id = target["id"]
            self._model_path = path
            self._info = info
            self._ensure_tokenizer()
        except Exception as e:
            self._last_error = str(e)
            self._kill_proc_locked()
            if self._reserved_vram_mib and self.on_after_unload is not None:
                try:
                    self.on_after_unload()
                except Exception:
                    pass
                self._reserved_vram_mib = 0
            raise
        finally:
            self._loading = False

    def load(self, model_id: str | None = None) -> dict:
        with self._lock:
            target = self._resolve_model(model_id)
            if self.loaded() and self._model_path == Path(target["path"]):
                return self.status_unlocked()
            self._spawn_locked(target)
            return self.status_unlocked()

    def unload(self) -> dict:
        with self._lock:
            was_loaded = self.loaded()
            self._kill_proc_locked()
            if (was_loaded or self._reserved_vram_mib) and self.on_after_unload is not None:
                try:
                    self.on_after_unload()
                except Exception:
                    pass
            self._reserved_vram_mib = 0
            return self.status_unlocked()

    def close(self) -> None:
        with self._lock:
            self._kill_proc_locked()

    def status_unlocked(self) -> dict:
        models = self.discover_models()
        installed = {m["file"].lower() for m in models}
        catalog = [{**c, "installed": c["id"].lower() in installed} for c in CLIPSTRAL_CATALOG]
        with self._dl_lock:
            dl = dict(self._dl_state)
        ls = float(self._info.get("logit_scale", 2.659260036932778))
        return {
            "loaded": self.loaded(),
            "loading": self._loading,
            "model": self._model_id if self.loaded() else (models[0]["id"] if models else None),
            "arch": "mistral_contrastive",
            "dim": int(self._info.get("dim", 1024)),
            "logit_scale": round(ls, 6),
            "temperature": round(math.exp(ls), 4),
            "vision": bool(self._info.get("vision", 1)),
            "temporal": bool(self._info.get("temporal", 1)),
            "stream": bool(self._info.get("stream", 1)),
            "weights_mib": int(self._info.get("weights_mib", 0)),
            "host_mib": int(self._info.get("host_mib", 0)),
            "vram_free_mib": int(self._info.get("vram_free_mib", 0)),
            "error": self._last_error,
            "models": models,
            "catalog": catalog,
            "download": dl,
        }

    def status(self) -> dict:
        with self._lock:
            return self.status_unlocked()

    def _send_cmd_locked(self, cmd: str) -> list[float]:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdout is None:
            raise RuntimeError("clipstral engine is not running")
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            self._kill_proc_locked()
            raise RuntimeError("clipstral engine closed unexpectedly")
        s = line.strip()
        if s.startswith("ERR "):
            raise ValueError(s[4:])
        if not s.startswith("VEC "):
            raise RuntimeError(f"unexpected clipstral response: {s[:80]}")
        return [float(x) for x in s[4:].split()]

    def _ensure_ready_locked(self, model_id: str | None) -> None:
        if model_id:
            target = self._resolve_model(model_id)
            if not self.loaded() or self._model_path != Path(target["path"]):
                self._spawn_locked(target)
        elif not self.loaded():
            target = self._resolve_model(None)
            self._spawn_locked(target)

    def _embed_one_locked(self, item, image_size: int) -> tuple[list[float], int, str]:
        if isinstance(item, str):
            item = {"type": "text", "text": item}
        if not isinstance(item, dict):
            raise ValueError("each embedding input must be a string or object")
        kind = str(item.get("type") or "").strip().lower()
        if not kind:
            if "text" in item:
                kind = "text"
            elif "image_url" in item or "image" in item:
                kind = "image_url"
            elif "frames" in item or "video_frames" in item:
                kind = "video_frames"
        if kind == "text":
            text = str(item.get("text") or "")
            tok = self._ensure_tokenizer()
            ids = tok.encode(text)
            vec = self._send_cmd_locked("EMBED_TEXT " + ",".join(str(i) for i in ids))
            return vec, len(ids), "text"
        if kind in ("image", "image_url"):
            src = item.get("image_url") if "image_url" in item else item.get("image")
            arr = preprocess_image_bytes(decode_image_source(src), size=image_size)
            _, h, w = arr.shape
            fd, tmp = tempfile.mkstemp(prefix="litor_cs_img_", suffix=".f32")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(arr.tobytes())
                vec = self._send_cmd_locked(f"EMBED_IMG {h} {w} {tmp}")
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            return vec, (h // 28) * (w // 28), "image"
        if kind in ("video", "video_frames"):
            frames = item.get("frames") if "frames" in item else item.get("video_frames")
            arr = preprocess_video_sources(frames, size=image_size)
            nf, _, h, w = arr.shape
            fd, tmp = tempfile.mkstemp(prefix="litor_cs_vid_", suffix=".f32")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(arr.tobytes())
                vec = self._send_cmd_locked(f"EMBED_VID {nf} {h} {w} {tmp}")
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            return vec, nf * (h // 28) * (w // 28), "video"
        raise ValueError(f"unsupported embedding input type: {kind or '?'}")

    def embed(self, inputs, model_id: str | None = None, image_size: int = DEFAULT_IMAGE_SIZE,
              dimensions: int | None = None, encoding_format: str = "float") -> dict:
        image_size = normalize_image_size(image_size)
        if isinstance(inputs, (str, dict)):
            items = [inputs]
        elif isinstance(inputs, list) and inputs:
            items = inputs
        else:
            raise ValueError("input must be a non-empty string, object, or list")
        if len(items) > MAX_BATCH_ITEMS:
            raise ValueError(f"at most {MAX_BATCH_ITEMS} inputs per request")
        if encoding_format not in ("float", "base64"):
            raise ValueError("encoding_format must be 'float' or 'base64'")
        if dimensions is not None:
            if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0 or dimensions > 1024:
                raise ValueError("dimensions must be an integer between 1 and 1024")

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_ready_locked(model_id)
            used_model = self._model_id or "mistral-multimodal-embed-1b"
            data = []
            total_tokens = 0
            modalities = []
            for idx, item in enumerate(items):
                vec, n_tok, mod = self._embed_one_locked(item, image_size)
                if dimensions is not None and dimensions < len(vec):
                    sub = vec[:dimensions]
                    norm = math.sqrt(sum(v * v for v in sub)) or 1e-12
                    vec = [v / norm for v in sub]
                total_tokens += n_tok
                modalities.append(mod)
                if encoding_format == "base64":
                    enc = base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode("ascii")
                else:
                    enc = vec
                data.append({"object": "embedding", "index": idx, "embedding": enc})
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "object": "list",
            "data": data,
            "model": used_model,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
            "litor_meta": {"elapsed_ms": elapsed_ms, "modalities": modalities, "dim": dimensions or 1024},
        }

    def score(self, queries: list, candidates: list, model_id: str | None = None,
              image_size: int = DEFAULT_IMAGE_SIZE, include_vectors: bool = False) -> dict:
        if not isinstance(queries, list) or not queries:
            raise ValueError("queries must be a non-empty list")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("candidates must be a non-empty list")
        if len(queries) + len(candidates) > MAX_BATCH_ITEMS:
            raise ValueError(f"queries + candidates must not exceed {MAX_BATCH_ITEMS}")
        image_size = normalize_image_size(image_size)
        t0 = time.perf_counter()
        with self._lock:
            self._ensure_ready_locked(model_id)
            used_model = self._model_id or "mistral-multimodal-embed-1b"
            ls = float(self._info.get("logit_scale", 2.659260036932778))
            temp = math.exp(ls)
            q_vecs, q_mods = [], []
            for item in queries:
                v, _, m = self._embed_one_locked(item, image_size)
                q_vecs.append(v)
                q_mods.append(m)
            c_vecs, c_mods = [], []
            for item in candidates:
                v, _, m = self._embed_one_locked(item, image_size)
                c_vecs.append(v)
                c_mods.append(m)

        q_mat = np.asarray(q_vecs, dtype=np.float32)
        c_mat = np.asarray(c_vecs, dtype=np.float32)
        cos = (q_mat @ c_mat.T).tolist()
        probs = []
        for row in cos:
            logits = [x * temp for x in row]
            mx = max(logits)
            exps = [math.exp(x - mx) for x in logits]
            s = sum(exps) or 1.0
            probs.append([round(e / s, 6) for e in exps])
        cos_rounded = [[round(float(x), 6) for x in row] for row in cos]
        out = {
            "model": used_model,
            "dim": int(q_mat.shape[1]),
            "logit_scale": round(ls, 6),
            "temperature": round(temp, 4),
            "query_modalities": q_mods,
            "candidate_modalities": c_mods,
            "cosine": cos_rounded,
            "probabilities": probs,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if include_vectors:
            out["query_vectors"] = q_vecs
            out["candidate_vectors"] = c_vecs
        return out

    def catalog_chats(self, chats: list, categories: list | None = None, model_id: str | None = None) -> dict:
        if not isinstance(chats, list) or not chats:
            raise ValueError("chats must be a non-empty list")
        if len(chats) > MAX_BATCH_ITEMS:
            chats = chats[:MAX_BATCH_ITEMS]
        cats = [c for c in (categories or CHAT_CATEGORIES) if isinstance(c, dict) and c.get("id") and c.get("prompt")]
        if not cats:
            cats = list(CHAT_CATEGORIES)
        t0 = time.perf_counter()
        with self._lock:
            self._ensure_ready_locked(model_id)
            used_model = self._model_id or "mistral-multimodal-embed-1b"
            ls = float(self._info.get("logit_scale", 2.659260036932778))
            temp = math.exp(ls)
            cat_key = tuple(str(c["prompt"]) for c in cats)
            if self._cat_cache is not None and self._cat_cache[0] == used_model and self._cat_cache[1] == cat_key:
                c_mat = self._cat_cache[2]
            else:
                c_vecs = [self._embed_one_locked({"type": "text", "text": str(c["prompt"])}, DEFAULT_IMAGE_SIZE)[0] for c in cats]
                c_mat = np.asarray(c_vecs, dtype=np.float32)
                self._cat_cache = (used_model, cat_key, c_mat)

            chat_ids = []
            q_vecs = []
            for ch in chats:
                if not isinstance(ch, dict):
                    continue
                cid = str(ch.get("id") or "").strip()
                txt = str(ch.get("text") or "").strip()[:1200]
                if not cid or not txt:
                    continue
                v, _, _ = self._embed_one_locked({"type": "text", "text": txt}, DEFAULT_IMAGE_SIZE)
                chat_ids.append(cid)
                q_vecs.append(v)

        results: dict[str, dict] = {}
        if q_vecs:
            q_mat = np.asarray(q_vecs, dtype=np.float32)
            cos = (q_mat @ c_mat.T).tolist()
            for cid, row in zip(chat_ids, cos):
                best_i = max(range(len(row)), key=lambda i: row[i])
                logits = [x * temp for x in row]
                mx = max(logits)
                exps = [math.exp(x - mx) for x in logits]
                s = sum(exps) or 1.0
                cat = cats[best_i]
                results[cid] = {
                    "id": str(cat["id"]),
                    "label": str(cat.get("label") or cat["id"]),
                    "tone": str(cat.get("tone") or "muted"),
                    "cosine": round(float(row[best_i]), 4),
                    "confidence": round(exps[best_i] / s, 4),
                }
        return {
            "model": used_model,
            "categories": [{"id": c["id"], "label": c.get("label") or c["id"], "tone": c.get("tone") or "muted"} for c in cats],
            "results": results,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def search_chats(self, query: str, chats: list, model_id: str | None = None) -> dict:
        q = (query or "").strip()
        if not q:
            raise ValueError("query is required")
        if not isinstance(chats, list) or not chats:
            return {"query": q, "ranked": [], "elapsed_ms": 0.0}
        chats = chats[:MAX_BATCH_ITEMS]
        t0 = time.perf_counter()
        with self._lock:
            self._ensure_ready_locked(model_id)
            used_model = self._model_id or "mistral-multimodal-embed-1b"
            qv, _, _ = self._embed_one_locked({"type": "text", "text": q}, DEFAULT_IMAGE_SIZE)
            ids, vecs = [], []
            for ch in chats:
                if not isinstance(ch, dict):
                    continue
                cid = str(ch.get("id") or "").strip()
                txt = str(ch.get("text") or "").strip()[:1200]
                if not cid or not txt:
                    continue
                v, _, _ = self._embed_one_locked({"type": "text", "text": txt}, DEFAULT_IMAGE_SIZE)
                ids.append(cid)
                vecs.append(v)
        ranked = []
        if vecs:
            import unicodedata

            def _norm_words(s: str) -> set[str]:
                nf = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
                return {w for w in regex.findall(r"[a-z0-9]{2,}", nf) if w not in ("de", "la", "el", "en", "un", "una", "del", "los", "las", "por", "con", "para", "que", "the", "and", "for", "with")}

            q_words = _norm_words(q)
            q_arr = np.asarray(qv, dtype=np.float32)
            c_mat = np.asarray(vecs, dtype=np.float32)
            scores = (c_mat @ q_arr).tolist()
            txt_by_id = {str(ch.get("id") or "").strip(): str(ch.get("text") or "") for ch in chats if isinstance(ch, dict)}
            for cid, sc in zip(ids, scores):
                lex = 0.0
                if q_words:
                    c_words = _norm_words(txt_by_id.get(cid, ""))
                    if c_words:
                        lex = len(q_words & c_words) / len(q_words)
                hybrid = 0.72 * float(sc) + 0.28 * lex
                ranked.append({"id": cid, "score": round(hybrid, 4), "semantic": round(float(sc), 4), "lexical": round(lex, 4)})
            ranked.sort(key=lambda x: -x["score"])
        return {"model": used_model, "query": q, "ranked": ranked, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    def start_download(self, preset_id: str) -> dict:
        entry = next((c for c in CLIPSTRAL_CATALOG if c["id"] == preset_id), None)
        if entry is None:
            raise ValueError(f"unknown Clipstral download preset: {preset_id}")
        with self._dl_lock:
            if self._dl_state.get("active"):
                raise ValueError(f"download already in progress: {self._dl_state['id']}")
            self._dl_state = {
                "active": True,
                "id": entry["id"],
                "done": 0,
                "total": entry["size_mb"] << 20,
                "pct": 0.0,
                "speed_mbs": 0.0,
                "error": "",
            }

        def worker():
            dest = self.models_dir / entry["id"]
            part = dest.with_name(dest.name + ".part")
            try:
                self.models_dir.mkdir(parents=True, exist_ok=True)
                ensure_tokenizer_file(None, self.data_dir / "clipstral")
                have = part.stat().st_size if part.exists() else 0
                headers = {"User-Agent": USER_AGENT}
                if have:
                    headers["Range"] = f"bytes={have}-"
                req = urllib.request.Request(entry["url"], headers=headers)
                with urllib.request.urlopen(req, timeout=60, context=ssl.create_default_context()) as r:
                    if have and r.status != 206:
                        have = 0
                    total = have + int(r.headers.get("Content-Length", 0))
                    free = shutil.disk_usage(self.models_dir).free
                    if total > have and (total - have) > free:
                        raise OSError("insufficient disk space for model download")
                    t0 = time.monotonic()
                    done = have
                    with open(part, "ab" if have else "wb") as f:
                        while True:
                            chunk = r.read(2 << 20)
                            if not chunk:
                                break
                            f.write(chunk)
                            done += len(chunk)
                            dt = max(time.monotonic() - t0, 1e-3)
                            with self._dl_lock:
                                self._dl_state.update(
                                    done=done,
                                    total=total or done,
                                    pct=round(100.0 * done / max(total, 1), 1),
                                    speed_mbs=round((done - have) / dt / (1 << 20), 2),
                                )
                part.replace(dest)
                with self._dl_lock:
                    self._dl_state.update(active=False, pct=100.0, error="")
            except Exception as e:
                with self._dl_lock:
                    self._dl_state.update(active=False, error=str(e))

        threading.Thread(target=worker, daemon=True).start()
        with self._dl_lock:
            return dict(self._dl_state)
