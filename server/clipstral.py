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


