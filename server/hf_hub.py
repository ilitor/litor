from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HF_API = "https://huggingface.co/api"
HF_WEB = "https://huggingface.co"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:138.0) Gecko/20100101 Firefox/138.0"

REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
SPLIT_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)
QUANT_RE = re.compile(
    r"(UD-[A-Z0-9_]+|AD-[A-Z0-9_]+|NVFP4|MXFP4|PTQ[0-9]_[A-Z0-9_]+|PQ[0-9]_[A-Z0-9_]+|IQ[0-9]_[A-Z0-9]+|Q[0-9]_[A-Z0-9_]+|BF16|F16|F32)",
    re.I,
)

VERIFIED_AUTHORS = {
    "unsloth", "mistralai", "ggml-org", "lmstudio-community", "bartowski",
    "liquidai", "atomicchat", "thinkingmachines", "notnotsamuel", "huihui-ai",
    "prism-ml", "ukisai",
}

SUPPORTED_CHAT_ARCHS = {"inkling2", "inkling2_loop", "lfm2moe", "lfm2", "qwen35", "qwen4exp"}
SUPPORTED_EMBED_ARCHS = {"mistral_contrastive"}
INKLING_BAD_QUANTS = {"IQ3_S", "IQ1_M"}
LFM2_BAD_QUANTS = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "NVFP4", "MXFP4"}
QWEN35_OK_QUANTS = {"Q2_0", "PQ2_0", "PTQ1_0", "Q4_0"}
SPLIT_PARTS_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)

EXPAND_PARAMS = (
    "expand[]=gguf&expand[]=downloads&expand[]=likes&expand[]=lastModified"
    "&expand[]=tags&expand[]=gated&expand[]=pipeline_tag&expand[]=createdAt"
    "&expand[]=cardData&expand[]=trendingScore&expand[]=safetensors"
)

PINNED_MODELS = (
    {
        "id": "ukisai/Swift-Qwen4-35B-A3B-GGUF",
        "arch": "qwen4exp",
        "preset": "qwen4",
        "recommended_quant": "IQ3_XXS",
        "recommended_file": "Swift-Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf",
        "hw_tier": "12 GB VRAM (IQ2_XXS / IQ3_XXS) · 16-24 GB+",
        "e2e_key": "hub.pin.swift_qwen4",
        "pipeline_tag": "text-generation",
        "context_length": 262144,
    },
    {
        "id": "unsloth/Qwen4-35B-A3B-GGUF",
        "arch": "qwen4exp",
        "preset": "qwen4",
        "recommended_quant": "UD-IQ3_XXS",
        "recommended_file": "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
        "hw_tier": "12 GB VRAM (UD-IQ2_XXS / UD-IQ3_XXS) · 24 GB+",
        "e2e_key": "hub.pin.qwen4",
        "pipeline_tag": "text-generation",
        "context_length": 262144,
    },
    {
        "id": "unsloth/Inkling-2-Mini-GGUF",
        "arch": "inkling2_loop",
        "preset": "inkling",
        "recommended_quant": "UD-Q2_K_XL",
        "recommended_file": "Inkling-2-Mini-UD-Q2_K_XL.gguf",
        "hw_tier": "8-12 GB VRAM (UD-Q2_K_XL) · 16-24 GB",
        "e2e_key": "hub.pin.inkling",
        "pipeline_tag": "image-text-to-text",
        "context_length": 262144,
    },
    {
        "id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        "arch": "qwen35",
        "preset": "qwen35",
        "recommended_quant": "Q2_0",
        "recommended_file": "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
        "hw_tier": "8-12 GB VRAM (Q2_0-mtp / PTQ1_0)",
        "e2e_key": "hub.pin.bonsai",
        "pipeline_tag": "text-generation",
        "context_length": 131072,
    },
    {
        "id": "AtomicChat/Mistral-Multimodal-Embed-1B-GGUF",
        "arch": "mistral_contrastive",
        "preset": "embed",
        "recommended_quant": "Q4_0",
        "recommended_file": "Mistral-Multimodal-Embed-1B-Q4_0.gguf",
        "hw_tier": "2-4 GB VRAM (Q4_0 701 MB / Q8_0 1.32 GB)",
        "e2e_key": "hub.pin.clipstral",
        "pipeline_tag": "multimodal-embedding",
        "context_length": 32768,
    },
)

PINNED_BY_ID = {
    entry["id"].lower(): {**entry, "rank": idx}
    for idx, entry in enumerate(PINNED_MODELS)
}

RECOMMENDED_QUERIES = (
    ("Swift-Qwen4-35B-A3B", 6),
    ("Qwen4-35B-A3B", 6),
    ("Inkling-2-Mini", 8),
    ("Ternary-Bonsai", 4),
    ("Mistral-Multimodal-Embed-1B", 4),
    ("LFM2", 4),
)

_cache_lock = threading.Lock()
_cache: dict[str, tuple[float, object]] = {}
CACHE_TTL_S = 120.0


def _cache_get(key: str):
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_TTL_S:
            return hit[1]
    return None


def _cache_set(key: str, val) -> None:
    with _cache_lock:
        if len(_cache) > 128:
            _cache.clear()
        _cache[key] = (time.monotonic(), val)


def _fetch_bytes(url: str, timeout: int = 18, max_bytes: int = 2 << 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json,text/plain,*/*"})
    with urllib.request.urlopen(req, timeout=timeout, context=ssl.create_default_context()) as r:
        return r.read(max_bytes)


def _fetch_json(url: str, timeout: int = 18):
    return json.loads(_fetch_bytes(url, timeout=timeout).decode("utf-8", "replace"))


def _infer_arch(repo_id: str, gguf: dict, tags: list[str]) -> str:
    arch = str((gguf or {}).get("architecture") or "").strip().lower()
    if arch:
        return arch
    low = repo_id.lower()
    tset = {str(t).lower() for t in (tags or ())}
    if "qwen4" in low or "qwen3.8-flash-next" in low or "qwen4_moe" in tset or "qwen4exp" in tset:
        return "qwen4exp"
    if "mistral-multimodal-embed" in low or "clipstral" in low or "mistral_contrastive" in tset:
        return "mistral_contrastive"
    if "inkling-2" in low or "inkling2" in low:
        return "inkling2_loop"
    if "ternary-bonsai" in low or "qwen35" in low or "qwen3.5" in low:
        return "qwen35"
    if "lfm2" in low:
        return "lfm2moe" if ("moe" in low or "a" in low.split("lfm2")[-1][:6]) else "lfm2"
    return ""


def _arch_compat(arch: str) -> tuple[bool, str]:
    if arch in SUPPORTED_EMBED_ARCHS:
        return True, "embed"
    if arch in SUPPORTED_CHAT_ARCHS:
        return True, "chat"
    return False, "chat"


def _extract_params(doc: dict) -> int:
    gguf = doc.get("gguf") or {}
    if isinstance(gguf.get("total"), (int, float)) and gguf["total"] > 0:
        return int(gguf["total"])
    st = doc.get("safetensors") or {}
    if isinstance(st.get("total"), (int, float)) and st["total"] > 0:
        return int(st["total"])
    return 0


def _extract_license(doc: dict) -> str:
    cd = doc.get("cardData") or {}
    lic = cd.get("license")
    if isinstance(lic, list) and lic:
        lic = lic[0]
    if isinstance(lic, str) and lic.strip():
        return lic.strip()
    for t in doc.get("tags") or ():
        s = str(t)
        if s.startswith("license:"):
            return s.split(":", 1)[1]
    return ""


def _extract_base_model(doc: dict) -> str:
    cd = doc.get("cardData") or {}
    bm = cd.get("base_model")
    if isinstance(bm, list) and bm:
        bm = bm[0]
    if isinstance(bm, str) and bm.strip():
        return bm.strip()
    for t in doc.get("tags") or ():
        s = str(t)
        if s.startswith("base_model:") and s.count(":") == 1:
            return s.split(":", 1)[1]
    return ""


def _quant_tag(filename: str) -> str:
    m = QUANT_RE.search(filename)
    return m.group(1).upper() if m else "GGUF"


def _resolve_repo_url(url: str, repo_id: str) -> str:
    u = (url or "").strip()
    if not u:
        return ""
    if u.startswith(("http://", "https://")):
        return u
    if u.startswith("//"):
        return "https:" + u
    clean = u.lstrip("./").lstrip("/")
    if not clean or not repo_id:
        return ""
    return f"{HF_WEB}/{repo_id}/resolve/main/{urllib.parse.quote(clean, safe='/')}"


def _clean_readme(md: str, repo_id: str = "") -> str:
    s = md.lstrip("\ufeff").replace("\r\n", "\n").replace("\x00", "")
    if s.startswith("---\n"):
        m = re.match(r"^---\n[\s\S]*?\n---\n?", s)
        if m:
            s = s[m.end():]

    code_blocks: list[str] = []

    def stash_code(m: re.Match) -> str:
        code_blocks.append(m.group(0))
        return f"\x00CODE{len(code_blocks) - 1}\x00"

    s = re.sub(r"```[\s\S]*?```", stash_code, s)
    s = re.sub(r"<!--[\s\S]*?-->", "", s)

    def attr(tag: str, name: str) -> str:
        m = re.search(rf'\b{name}\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s>]+))', tag, flags=re.I)
        return (m.group(1) or m.group(2) or m.group(3) or "").strip() if m else ""

    def repl_anchor(m: re.Match) -> str:
        href = _resolve_repo_url(m.group(1), repo_id)
        inner = m.group(2)
        if not href:
            return ""
        img_m = re.search(r"<img\b[^>]*>", inner, flags=re.I)
        if img_m:
            src = _resolve_repo_url(attr(img_m.group(0), "src"), repo_id)
            alt = attr(img_m.group(0), "alt") or urllib.parse.urlsplit(href).hostname or "link"
            alt = re.sub(r"[\[\]\r\n]+", " ", alt).strip()
            if src:
                return f"[![{alt}]({src})]({href}) "
            return f"[{alt}]({href}) "
        txt = re.sub(r"<[^>]+>", "", inner)
        txt = re.sub(r"\s+", " ", txt).strip()
        if not txt:
            txt = urllib.parse.urlsplit(href).hostname or "link"
        return f"[{txt}]({href})"

    s = re.sub(r'<a\b[^>]*href\s*=\s*["\']([^"\']+)["\'][^>]*>([\s\S]*?)</a>', repl_anchor, s, flags=re.I)

    def repl_img(m: re.Match) -> str:
        tag = m.group(0)
        src = _resolve_repo_url(attr(tag, "src"), repo_id)
        if not src:
            return ""
        alt = re.sub(r"[\[\]\r\n]+", " ", attr(tag, "alt") or "image").strip()
        return f"![{alt}]({src}) "

    s = re.sub(r"<img\b[^>]*>", repl_img, s, flags=re.I)

    def repl_md_img(m: re.Match) -> str:
        alt = m.group(1)
        src = _resolve_repo_url(m.group(2), repo_id)
        return f"![{alt}]({src})" if src else ""

    s = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)", repl_md_img, s)

    s = re.sub(r"<(?:em|i)\b[^>]*>([\s\S]*?)</(?:em|i)>", lambda m: f"*{re.sub(r'\\s+', ' ', m.group(1)).strip()}*", s, flags=re.I)
    s = re.sub(r"<(?:strong|b)\b[^>]*>([\s\S]*?)</(?:strong|b)>", lambda m: f"**{re.sub(r'\\s+', ' ', m.group(1)).strip()}**", s, flags=re.I)
    s = re.sub(r"<code\b[^>]*>([\s\S]*?)</code>", lambda m: f"`{m.group(1).strip()}`", s, flags=re.I)
    s = re.sub(r"<h[1-3]\b[^>]*>([\s\S]*?)</h[1-3]>", lambda m: f"\n### {re.sub(r'\\s+', ' ', m.group(1)).strip()}\n", s, flags=re.I)
    s = re.sub(r"<h[4-6]\b[^>]*>([\s\S]*?)</h[4-6]>", lambda m: f"\n#### {re.sub(r'\\s+', ' ', m.group(1)).strip()}\n", s, flags=re.I)
    s = re.sub(r"<li\b[^>]*>([\s\S]*?)</li>", lambda m: f"\n- {re.sub(r'\\s+', ' ', m.group(1)).strip()}", s, flags=re.I)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"<hr\s*/?>", "\n---\n", s, flags=re.I)
    s = re.sub(r"</?(?:div|p|span|center|picture|source|figure|figcaption|section|article|header|footer|ul|ol|details|summary|sup|sub|small|font|video|iframe)\b[^>]*>", "\n", s, flags=re.I)

    lines = [ln.strip() if ln.strip().startswith(("[![", "![", "|", "#", "- ", "* ")) else ln.rstrip() for ln in s.split("\n")]
    merged: list[str] = []
    for ln in lines:
        if ln.startswith("[![") and merged and merged[-1].startswith("[!["):
            merged[-1] = merged[-1].rstrip() + " " + ln
        elif ln.startswith("![") and merged and merged[-1].startswith("!["):
            merged[-1] = merged[-1].rstrip() + " " + ln
        else:
            merged.append(ln)
    s = "\n".join(merged)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return re.sub(r"\x00CODE(\d+)\x00", lambda m: code_blocks[int(m.group(1))], s)


def _pinned_fallback_doc(pin: dict) -> dict:
    return {
        "id": pin["id"],
        "downloads": 0,
        "likes": 0,
        "trendingScore": 0.0,
        "pipeline_tag": pin.get("pipeline_tag") or "",
        "gguf": {
            "architecture": pin["arch"],
            "context_length": int(pin.get("context_length") or 0),
        },
        "tags": [pin["arch"], "gguf"],
    }


def _pinned_for_preset(preset: str) -> list[dict]:
    if preset == "recommended":
        return list(PINNED_MODELS)
    if preset in ("qwen4", "inkling", "qwen35", "embed", "lfm2"):
        return [p for p in PINNED_MODELS if p["preset"] == preset]
    return []


def _summarize_repo(doc: dict, installed_lower: set[str]) -> dict:
    rid = str(doc.get("id") or doc.get("modelId") or "")
    pin = PINNED_BY_ID.get(rid.lower())
    author, _, name = rid.partition("/")
    gguf = doc.get("gguf") or {}
    tags = [str(t) for t in (doc.get("tags") or ())]
    arch = _infer_arch(rid, gguf, tags) or (pin["arch"] if pin else "")
    compat, kind = _arch_compat(arch)
    cd = doc.get("cardData") or {}
    pipeline = str(doc.get("pipeline_tag") or cd.get("pipeline_tag") or (pin.get("pipeline_tag") if pin else "") or "")
    if kind == "embed" and not pipeline:
        pipeline = "multimodal-embedding"
    name_low = name.lower().replace("-gguf", "")
    has_local = any(name_low and name_low in f for f in installed_lower)
    return {
        "id": rid,
        "name": name or rid,
        "author": author,
        "verified": author.lower() in VERIFIED_AUTHORS,
        "downloads": int(doc.get("downloads") or 0),
        "likes": int(doc.get("likes") or 0),
        "trending": float(doc.get("trendingScore") or 0.0),
        "last_modified": str(doc.get("lastModified") or ""),
        "created_at": str(doc.get("createdAt") or ""),
        "arch": arch,
        "params": _extract_params(doc),
        "context_length": int(gguf.get("context_length") or (pin.get("context_length") if pin else 0) or 0),
        "license": _extract_license(doc),
        "base_model": _extract_base_model(doc),
        "pipeline": pipeline,
        "library": str(doc.get("library_name") or cd.get("library_name") or ""),
        "tags": [t for t in tags if not t.startswith(("base_model:", "license:", "arxiv:", "dataset:", "region:"))][:10],
        "gated": bool(doc.get("gated")),
        "compatible": compat,
        "kind": kind,
        "installed": has_local,
        "pinned": pin is not None,
        "pin_rank": int(pin["rank"]) if pin else 999,
        "e2e_tested": pin is not None,
        "recommended_quant": pin["recommended_quant"] if pin else "",
        "recommended_file": pin["recommended_file"] if pin else "",
        "hw_tier": pin["hw_tier"] if pin else "",
        "e2e_key": pin["e2e_key"] if pin else "",
        "url": f"{HF_WEB}/{rid}",
    }


def search_models(query: str = "", sort: str = "trendingScore", preset: str = "recommended",
                  limit: int = 24, installed_files: set[str] | None = None) -> dict:
    installed_lower = {f.lower() for f in (installed_files or set())}
    sort_map = {
        "trending": "trendingScore",
        "trendingScore": "trendingScore",
        "downloads": "downloads",
        "likes": "likes",
        "recent": "lastModified",
        "lastModified": "lastModified",
    }
    hf_sort = sort_map.get(sort or "trending", "trendingScore")
    limit = max(4, min(40, int(limit or 24)))
    q = (query or "").strip()
    preset = (preset or "recommended").strip().lower()

    cache_key = f"search|{q}|{hf_sort}|{preset}|{limit}"
    cached = _cache_get(cache_key)
    if cached is not None:
        items = [_summarize_repo(d, installed_lower) for d in cached]
        return {"query": q, "preset": preset, "sort": hf_sort, "models": items}

    docs: list[dict] = []
    seen: set[str] = set()

    def pull(sq: str, lim: int, s_key: str) -> list[dict]:
        params = f"filter=gguf&sort={urllib.parse.quote(s_key)}&direction=-1&limit={lim}&{EXPAND_PARAMS}"
        if sq:
            params = f"search={urllib.parse.quote(sq)}&" + params
        return _fetch_json(f"{HF_API}/models?{params}")

    if q:
        docs = pull(q, limit, hf_sort)
    elif preset == "recommended":
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(pull, sq, lim, hf_sort) for sq, lim in RECOMMENDED_QUERIES]
            for f in futs:
                try:
                    for d in f.result():
                        rid = str(d.get("id") or "")
                        if rid and rid.lower() not in seen:
                            seen.add(rid.lower())
                            docs.append(d)
                except Exception:
                    pass
    elif preset == "qwen4":
        for sq, lim in (("Swift-Qwen4-35B-A3B", 8), ("Qwen4-35B-A3B", limit)):
            try:
                for d in pull(sq, lim, hf_sort):
                    rid = str(d.get("id") or "")
                    if rid and rid.lower() not in seen:
                        seen.add(rid.lower())
                        docs.append(d)
            except Exception:
                pass
    elif preset == "inkling":
        docs = pull("Inkling-2", limit, hf_sort)
    elif preset == "qwen35":
        docs = pull("Ternary-Bonsai", limit, hf_sort)
    elif preset == "embed":
        docs = pull("Mistral-Multimodal-Embed-1B", limit, hf_sort)
    elif preset == "lfm2":
        docs = pull("LFM2", limit, hf_sort)
    else:
        docs = pull("", limit, hf_sort)

    if not q:
        present = {str(d.get("id") or "").lower() for d in docs}
        for pin in _pinned_for_preset(preset):
            pid = pin["id"].lower()
            if pid in present:
                continue
            try:
                doc = _fetch_json(f"{HF_API}/models/{pin['id']}?{EXPAND_PARAMS}", timeout=8)
                if not isinstance(doc, dict) or not doc.get("id"):
                    doc = _pinned_fallback_doc(pin)
            except Exception:
                doc = _pinned_fallback_doc(pin)
            docs.append(doc)
            present.add(pid)

    _cache_set(cache_key, docs)
    items = [_summarize_repo(d, installed_lower) for d in docs]
    if not q and preset in ("recommended", "qwen4", "inkling", "qwen35", "embed", "lfm2"):
        items.sort(
            key=lambda x: (
                not x["pinned"],
                x["pin_rank"],
                not x["compatible"],
                -(x["trending"] or 0.0),
                -x["downloads"],
            )
        )
    return {"query": q, "preset": preset, "sort": hf_sort, "models": items}


def _classify_gguf_file(path: str, size: int, arch: str, repo_compat: bool, kind: str,
                        installed_map: dict[str, str], repo_id: str) -> dict:
    filename = path.rsplit("/", 1)[-1]
    low = filename.lower()
    quant = _quant_tag(filename)
    role = "model"
    compat = repo_compat
    why = ""

    if low.startswith("mmproj"):
        role = "mmproj"
        compat = arch in ("inkling2", "inkling2_loop")
        why = "" if compat else "proyector de visión (solo modelos Inkling-2)"
    elif "imatrix" in low:
        role = "aux"
        compat = False
        why = "matriz de importancia auxiliar (no es el modelo principal)"
    elif low.startswith(("dspark", "dflash", "mtp-")):
        role = "draft"
        compat = False
        why = "archivo auxiliar de draft/MTP (no es el modelo principal)"
    elif SPLIT_RE.search(filename):
        m_sp = SPLIT_PARTS_RE.match(filename)
        if arch == "qwen4exp" and m_sp and int(m_sp.group(2)) == 1:
            role = "model"
            compat = repo_compat
            why = ""
        else:
            role = "split"
            compat = False
            why = "GGUF dividido en múltiples partes (se descarga desde la parte 1 en Qwen4)"
    elif not repo_compat:
        compat = False
        why = f"arquitectura {arch or 'desconocida'} aún no soportada por litor-engine"
    elif arch in ("inkling2", "inkling2_loop") and quant in INKLING_BAD_QUANTS:
        compat = False
        why = f"expertos en {quant} no soportados por litor-engine"
    elif arch in ("lfm2moe", "lfm2") and quant in LFM2_BAD_QUANTS:
        compat = False
        why = f"cuantización {quant} no soportada en LFM2"
    elif arch == "qwen35" and quant not in QWEN35_OK_QUANTS:
        compat = False
        why = f"cuantización {quant} no soportada en qwen35 (usá PTQ1_0, PQ2_0, Q2_0 o Q4_0)"

    local_id = installed_map.get(filename.lower())
    url = f"{HF_WEB}/{repo_id}/resolve/main/{urllib.parse.quote(path, safe='/')}"
    return {
        "path": path,
        "filename": filename,
        "size": int(size or 0),
        "quant": quant,
        "role": role,
        "kind": kind,
        "compatible": compat,
        "why": why,
        "installed": local_id is not None,
        "local_id": local_id,
        "url": url,
    }


def model_detail(repo_id: str, installed_map: dict[str, str] | None = None) -> dict:
    rid = (repo_id or "").strip()
    if not REPO_RE.fullmatch(rid):
        raise ValueError(f"invalid Hugging Face repo id: {rid!r}")
    imap = {k.lower(): v for k, v in (installed_map or {}).items()}
    cache_key = f"detail|{rid}"
    raw = _cache_get(cache_key)
    if raw is None:
        meta_url = f"{HF_API}/models/{rid}"
        tree_url = f"{HF_API}/models/{rid}/tree/main?recursive=true"
        readme_url = f"{HF_WEB}/{rid}/raw/main/README.md"
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_meta = ex.submit(_fetch_json, meta_url, 18)
            f_tree = ex.submit(_fetch_json, tree_url, 18)
            f_readme = ex.submit(_fetch_bytes, readme_url, 15, 128 << 10)
            meta = f_meta.result()
            try:
                tree = f_tree.result()
            except Exception:
                tree = []
            try:
                readme = _clean_readme(f_readme.result().decode("utf-8", "replace"), rid)
            except Exception:
                readme = ""
        raw = (meta, tree, readme)
        _cache_set(cache_key, raw)

    meta, tree, readme = raw
    summary = _summarize_repo(meta, set(imap))
    split_sizes: dict[tuple[str, int], int] = {}
    for entry in (tree or ()):
        if entry.get("type") != "file":
            continue
        p = str(entry.get("path") or "")
        if not p.lower().endswith(".gguf"):
            continue
        fn_only = p.rsplit("/", 1)[-1]
        m_sp = SPLIT_PARTS_RE.match(fn_only)
        if m_sp:
            parent = p.rsplit("/", 1)[0] if "/" in p else ""
            key = (f"{parent}/{m_sp.group(1)}".lstrip("/"), int(m_sp.group(3)))
            sz = int(entry.get("size") or (entry.get("lfs") or {}).get("size") or 0)
            split_sizes[key] = split_sizes.get(key, 0) + sz
    files = []
    for entry in (tree or ()):
        if entry.get("type") != "file":
            continue
        p = str(entry.get("path") or "")
        if not p.lower().endswith(".gguf"):
            continue
        fn_only = p.rsplit("/", 1)[-1]
        m_sp = SPLIT_PARTS_RE.match(fn_only)
        if summary["arch"] == "qwen4exp" and m_sp and int(m_sp.group(2)) > 1:
            continue
        sz = int(entry.get("size") or (entry.get("lfs") or {}).get("size") or 0)
        if summary["arch"] == "qwen4exp" and m_sp and int(m_sp.group(2)) == 1:
            parent = p.rsplit("/", 1)[0] if "/" in p else ""
            sz = split_sizes.get((f"{parent}/{m_sp.group(1)}".lstrip("/"), int(m_sp.group(3))), sz)
        files.append(_classify_gguf_file(p, sz, summary["arch"], summary["compatible"], summary["kind"], imap, rid))

    def file_rank(f: dict):
        role_ord = {"model": 0, "mmproj": 1, "draft": 2, "aux": 3, "split": 4}.get(f["role"], 5)
        return (role_ord, not f["installed"], not f["compatible"], f["size"])

    files.sort(key=file_rank)
    pin = PINNED_BY_ID.get(rid.lower())
    marked_rec = False
    for f in files:
        is_rec = False
        if pin and not marked_rec and f["role"] == "model" and f["compatible"]:
            rf = (pin.get("recommended_file") or "").lower()
            if rf and rf in f["filename"].lower():
                is_rec = True
                marked_rec = True
        f["recommended"] = is_rec
    if pin and not marked_rec:
        rq = (pin.get("recommended_quant") or "").upper()
        for f in files:
            if f["role"] == "model" and f["compatible"] and f["quant"].upper() == rq:
                f["recommended"] = True
                break
    if len(readme) > 48_000:
        readme = readme[:48_000] + "\n\n…"
    return {**summary, "files": files, "readme": readme}


class HubDownloader:

    def __init__(self, models_dir: Path, data_dir: Path):
        self.models_dir = Path(models_dir)
        self.data_dir = Path(data_dir)
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._cancels: dict[str, threading.Event] = {}

    def start(self, repo: str, path: str, url: str, kind: str = "chat") -> dict:
        repo = (repo or "").strip()
        path = (path or "").strip().lstrip("/")
        if not REPO_RE.fullmatch(repo):
            raise ValueError("invalid Hugging Face repo id")
        if not path or ".." in path or "\\" in path or not path.lower().endswith(".gguf"):
            raise ValueError("invalid GGUF file path")
        filename = path.rsplit("/", 1)[-1]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.gguf", filename, re.I):
            raise ValueError("invalid GGUF filename")
        resolved_models = self.models_dir.resolve()
        resolved_dest = (self.models_dir / filename).resolve()
        if not resolved_dest.is_relative_to(resolved_models):
            raise ValueError("invalid GGUF destination")
        expected_url = f"{HF_WEB}/{repo}/resolve/main/{urllib.parse.quote(path, safe='/')}"
        if url and not str(url).startswith(f"{HF_WEB}/{repo}/resolve/"):
            raise ValueError("download URL must match the Hugging Face repository")
        dl_url = expected_url
        job_id = filename
        cancel_ev = threading.Event()

        with self._lock:
            cur = self._jobs.get(job_id)
            if cur and cur.get("status") == "downloading":
                return dict(cur)
            job = {
                "id": job_id,
                "repo": repo,
                "path": path,
                "filename": filename,
                "kind": kind,
                "done": 0,
                "total": 0,
                "pct": 0.0,
                "speed_mbs": 0.0,
                "status": "downloading",
                "error": "",
                "started_at": time.time(),
            }
            self._jobs[job_id] = job
            self._cancels[job_id] = cancel_ev

        def _probe_sizes(dl_items: list[tuple[str, str]], websearch_mod) -> list[int]:
            known: dict[str, int] = {}
            cached = _cache_get(f"detail|{repo}")
            if cached is not None:
                _, tree, _ = cached
                for entry in (tree or ()):
                    if entry.get("type") == "file":
                        ep = str(entry.get("path") or "")
                        sz = int(entry.get("size") or (entry.get("lfs") or {}).get("size") or 0)
                        if ep and sz > 0:
                            known[ep] = sz
            sizes: list[int] = []
            for ipath, _ in dl_items:
                sz = known.get(ipath, 0)
                if sz <= 0 and len(dl_items) > 1:
                    iurl = f"{HF_WEB}/{repo}/resolve/main/{urllib.parse.quote(ipath, safe='/')}"
                    try:
                        hreq = urllib.request.Request(iurl, headers={"User-Agent": USER_AGENT}, method="HEAD")
                        with websearch_mod.safe_public_urlopen(hreq, timeout=20) as hr:
                            sz = int(hr.headers.get("Content-Length", 0))
                    except Exception:
                        sz = 0
                sizes.append(sz)
            return sizes

        def worker():
            m_sp = SPLIT_PARTS_RE.match(filename)
            if m_sp and int(m_sp.group(2)) == 1 and int(m_sp.group(3)) > 1:
                parent = path.rsplit("/", 1)[0] if "/" in path else ""
                stem, total_parts = m_sp.group(1), int(m_sp.group(3))
                items = [
                    (
                        f"{parent}/{stem}-{idx:05d}-of-{total_parts:05d}.gguf".lstrip("/"),
                        f"{stem}-{idx:05d}-of-{total_parts:05d}.gguf",
                    )
                    for idx in range(1, total_parts + 1)
                ]
            else:
                items = [(path, filename)]
            try:
                self.models_dir.mkdir(parents=True, exist_ok=True)
                if kind == "embed":
                    from server.clipstral import ensure_tokenizer_file
                    ensure_tokenizer_file(None, self.data_dir / "clipstral")
                from server import websearch
                expected_sizes = _probe_sizes(items, websearch)
                known_all = len(items) > 1 and all(s > 0 for s in expected_sizes)
                if known_all:
                    need_bytes = 0
                    for (_, iname), exp_sz in zip(items, expected_sizes):
                        dpath = self.models_dir / iname
                        ppath = dpath.with_name(dpath.name + ".part")
                        if dpath.is_file() and dpath.stat().st_size == exp_sz:
                            continue
                        have_p = ppath.stat().st_size if ppath.exists() else 0
                        need_bytes += max(0, exp_sz - min(have_p, exp_sz))
                    free = shutil.disk_usage(self.models_dir).free
                    if need_bytes > free:
                        raise OSError(f"espacio insuficiente en disco ({need_bytes / (1 << 30):.1f} GB requeridos, {free / (1 << 30):.1f} GB libres)")
                total_known = sum(expected_sizes) if known_all else 0
                pending_renames: list[tuple[Path, Path]] = []
                done_prev = 0
                session_bytes = 0
                t0 = time.monotonic()
                for idx, (item_path, item_name) in enumerate(items):
                    exp_sz = expected_sizes[idx]
                    dest = self.models_dir / item_name
                    part = dest.with_name(dest.name + ".part")
                    if dest.is_file() and dest.stat().st_size > 0 and (exp_sz <= 0 or dest.stat().st_size == exp_sz):
                        done_prev += dest.stat().st_size
                        continue
                    have = part.stat().st_size if part.exists() else 0
                    if exp_sz > 0 and have == exp_sz:
                        pending_renames.append((part, dest))
                        done_prev += exp_sz
                        continue
                    if exp_sz > 0 and have > exp_sz:
                        have = 0
                    item_url = f"{HF_WEB}/{repo}/resolve/main/{urllib.parse.quote(item_path, safe='/')}"
                    headers = {"User-Agent": USER_AGENT}
                    if have:
                        headers["Range"] = f"bytes={have}-"
                    req = urllib.request.Request(item_url, headers=headers)
                    try:
                        resp = websearch.safe_public_urlopen(req, timeout=60)
                    except urllib.error.HTTPError as he:
                        if he.code == 416 and have:
                            have = 0
                            req = urllib.request.Request(item_url, headers={"User-Agent": USER_AGENT})
                            resp = websearch.safe_public_urlopen(req, timeout=60)
                        else:
                            raise
                    with resp as r:
                        if have and r.status != 206:
                            have = 0
                        item_total = have + int(r.headers.get("Content-Length", 0))
                        if exp_sz <= 0:
                            expected_sizes[idx] = item_total
                        free = shutil.disk_usage(self.models_dir).free
                        if item_total > have and (item_total - have) > free:
                            raise OSError(f"espacio insuficiente en disco ({(item_total - have) / (1 << 30):.1f} GB requeridos, {free / (1 << 30):.1f} GB libres)")
                        tot_all = total_known if known_all else (done_prev + item_total)
                        with self._lock:
                            self._jobs[job_id]["total"] = tot_all
                            self._jobs[job_id]["done"] = done_prev + have
                        done_cur = have
                        with open(part, "ab" if have else "wb") as f:
                            while True:
                                if cancel_ev.is_set():
                                    with self._lock:
                                        self._jobs[job_id]["status"] = "cancelled"
                                        self._jobs[job_id]["speed_mbs"] = 0.0
                                    return
                                chunk = r.read(2 << 20)
                                if not chunk:
                                    break
                                f.write(chunk)
                                done_cur += len(chunk)
                                session_bytes += len(chunk)
                                dt = max(time.monotonic() - t0, 1e-3)
                                tot_cur = done_prev + done_cur
                                tot_est = total_known if known_all else (done_prev + (item_total or done_cur))
                                with self._lock:
                                    self._jobs[job_id].update(
                                        done=tot_cur,
                                        total=tot_est,
                                        pct=round(100.0 * tot_cur / max(tot_est, 1), 1),
                                        speed_mbs=round(session_bytes / dt / (1 << 20), 2),
                                    )
                    pending_renames.append((part, dest))
                    done_prev += part.stat().st_size
                for part, dest in reversed(pending_renames):
                    part.replace(dest)
                with self._lock:
                    self._jobs[job_id].update(status="done", pct=100.0, speed_mbs=0.0, error="")
            except Exception as e:
                with self._lock:
                    if self._jobs[job_id]["status"] != "cancelled":
                        self._jobs[job_id].update(status="error", speed_mbs=0.0, error=str(e))

        threading.Thread(target=worker, daemon=True).start()
        with self._lock:
            return dict(self._jobs[job_id])

    def cancel(self, job_id: str) -> dict:
        with self._lock:
            ev = self._cancels.get(job_id)
            if ev is not None:
                ev.set()
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError("download job not found")
            if job.get("status") == "downloading":
                job["status"] = "cancelled"
                job["speed_mbs"] = 0.0
            return dict(job)

    def status(self) -> dict:
        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            disk_free = shutil.disk_usage(self.models_dir).free
        except OSError:
            disk_free = 0
        with self._lock:
            jobs = sorted((dict(j) for j in self._jobs.values()), key=lambda x: -float(x.get("started_at") or 0))
        return {"disk_free_bytes": disk_free, "models_dir": str(self.models_dir), "jobs": jobs[:12]}
