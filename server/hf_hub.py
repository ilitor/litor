from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import ssl
import threading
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
    r"(UD-[A-Z0-9_]+|AD-[A-Z0-9_]+|NVFP4|MXFP4|PTQ[0-9]_[A-Z0-9_]+|IQ[0-9]_[A-Z0-9]+|Q[0-9]_[A-Z0-9_]+|BF16|F16|F32)",
    re.I,
)

VERIFIED_AUTHORS = {
    "unsloth", "mistralai", "ggml-org", "lmstudio-community", "bartowski",
    "liquidai", "atomicchat", "thinkingmachines", "notnotsamuel", "huihui-ai",
    "prism-ml",
}

SUPPORTED_EMBED_ARCHS = {"mistral_contrastive"}
INKLING_BAD_QUANTS = {"IQ3_S", "IQ1_M"}
LFM2_BAD_QUANTS = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "NVFP4", "MXFP4"}
EXPAND_PARAMS = (
    "expand[]=gguf&expand[]=downloads&expand[]=likes&expand[]=lastModified"
    "&expand[]=tags&expand[]=gated&expand[]=pipeline_tag&expand[]=createdAt"
    "&expand[]=cardData&expand[]=trendingScore&expand[]=safetensors"
)

RECOMMENDED_QUERIES = (
    ("Inkling-2-Mini", 8),
    ("Ternary-Bonsai", 4),
    ("Mistral-Multimodal-Embed-1B", 4),
    ("LFM2", 4),
)

_cache_lock = threading.Lock()
_cache: dict[str, tuple[float, object]] = {}
CACHE_TTL_S = 120.0


def _fetch_bytes(url: str, timeout: int = 18, max_bytes: int = 2 << 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json,text/plain,*/*"})
    with urllib.request.urlopen(req, timeout=timeout, context=ssl.create_default_context()) as r:
        return r.read(max_bytes)


def _fetch_json(url: str, timeout: int = 18):
    return json.loads(_fetch_bytes(url, timeout=timeout).decode("utf-8", "replace"))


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


def _summarize_repo(doc: dict, installed_lower: set[str]) -> dict:
    rid = str(doc.get("id") or doc.get("modelId") or "")
    author, _, name = rid.partition("/")
    gguf = doc.get("gguf") or {}
    tags = [str(t) for t in (doc.get("tags") or ())]
    arch = _infer_arch(rid, gguf, tags)
    compat, kind = _arch_compat(arch)
    cd = doc.get("cardData") or {}
    pipeline = str(doc.get("pipeline_tag") or cd.get("pipeline_tag") or "")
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
        "context_length": int(gguf.get("context_length") or 0),
        "license": _extract_license(doc),
        "base_model": _extract_base_model(doc),
        "pipeline": pipeline,
        "library": str(doc.get("library_name") or cd.get("library_name") or ""),
        "tags": [t for t in tags if not t.startswith(("base_model:", "license:", "arxiv:", "dataset:", "region:"))][:10],
        "gated": bool(doc.get("gated")),
        "compatible": compat,
        "kind": kind,
        "installed": has_local,
        "url": f"{HF_WEB}/{rid}",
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
    files = []
    for entry in (tree or ()):
        if entry.get("type") != "file":
            continue
        p = str(entry.get("path") or "")
        if not p.lower().endswith(".gguf"):
            continue
        sz = int(entry.get("size") or (entry.get("lfs") or {}).get("size") or 0)
        files.append(_classify_gguf_file(p, sz, summary["arch"], summary["compatible"], summary["kind"], imap, rid))

    def file_rank(f: dict):
        role_ord = {"model": 0, "mmproj": 1, "draft": 2, "split": 3}.get(f["role"], 4)
        return (role_ord, not f["installed"], not f["compatible"], f["size"])

    files.sort(key=file_rank)
    if len(readme) > 48_000:
        readme = readme[:48_000] + "\n\n…"
    return {**summary, "files": files, "readme": readme}


