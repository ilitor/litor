from __future__ import annotations

import base64
import concurrent.futures
import datetime
import gzip
import html as html_lib
import ipaddress
import json
import re
import socket
import ssl
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0"
WIKI_UA = "LitorStudio/1.0 (+https://localhost/litor)"
PROVIDERS = ("auto", "bing", "duckduckgo", "brave", "dev", "gnews", "wikipedia", "tavily", "searxng")
PROVIDER_META = [
    {"id": "auto", "label": "Auto", "needs_key": False, "desc": "Brave/Tavily/SearXNG si están configurados; si no, URL directa + Bing Web + Dev/News/Wiki/DDG filtrados"},
    {"id": "bing", "label": "Bing Web", "needs_key": False, "desc": "Búsqueda web completa en tiempo real (HTML + filtro de relevancia)"},
    {"id": "duckduckgo", "label": "DuckDuckGo", "needs_key": False, "desc": "Instant Answer API + respaldo relevante si limita HTML"},
    {"id": "brave", "label": "Brave Search", "needs_key": True, "desc": "Brave Search API oficial (2.000 gratis/mes con API key)"},
    {"id": "dev", "label": "Dev / Docs", "needs_key": False, "desc": "StackOverflow + MDN + GitHub + Hacker News sin API key"},
    {"id": "gnews", "label": "Google News", "needs_key": False, "desc": "Noticias y actualidad en tiempo real vía RSS oficial"},
    {"id": "wikipedia", "label": "Wikipedia", "needs_key": False, "desc": "API oficial de Wikipedia (ES + EN) sin API key"},
    {"id": "tavily", "label": "Tavily", "needs_key": True, "desc": "Tavily Search API optimizada para LLMs (requiere API key)"},
    {"id": "searxng", "label": "SearXNG", "needs_key": False, "needs_url": True, "desc": "Instancia SearXNG propia o local (URL JSON)"},
]

DEFAULT_CONFIG = {
    "provider": "auto",
    "max_results": 5,
    "fetch_pages": True,
    "brave_api_key": "",
    "tavily_api_key": "",
    "searxng_url": "",
}

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
STRIP_BLOCKS_RE = re.compile(r"<(script|style|noscript|svg|iframe|nav|footer|header|aside)\b[^>]*>[\s\S]*?</\1>", re.I)
CAPTCHA_RE = re.compile(r"captcha|anomaly-modal|bot-detect|verify you are human|cf-turnstile|unusual traffic", re.I)
FULL_URL_RE = re.compile(r"https?://[^\s<>\"'()]+", re.I)
BARE_DOMAIN_RE = re.compile(
    r"(?<![@/\w.-])\b([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:com\.ar|org\.ar|gob\.ar|edu\.ar|com\.mx|com\.es|co\.uk|"
    r"com|org|net|io|dev|ai|ar|es|gov|edu|co|app|xyz|info|me|gg|tv|news|tech|cloud)(?:/[^\s<>\"'()]*)?)\b",
    re.I,
)
QUERY_PREFIX_RE = re.compile(
    r"^(?:por favor[, ]+|hola[, ]+)?(?:busca(?:me)?|buscá(?:me)?|investig[aá](?:me)?|fijate|revis[aá]|mir[aá]|entr[aá]\s+a|abr[ií]|"
    r"decime|dime|explicame|explícame|contame|cuéntame|escrib[ií](?:me)?|escribir|hac[eé](?:me)?|hacer|cre[aá](?:me)?|crear|"
    r"arm[aá](?:me)?|armar|gener[aá](?:me)?|generar|program[aá](?:me)?|implement[aá](?:me)?|diseñ[aá](?:me)?|"
    r"search(?: for)?|find|look up|check|open|visit|write|create|build|make|implement|code|show|explain)\s+"
    r"(?:en\s+(?:internet|la\s+web|google)\s+|en\s+)?",
    re.I,
)
QUERY_TAIL_RE = re.compile(
    r"(?:[.?]\s*(?:respond[eé]|contest[aá]|explic[aá]|resum[ií]|cit[aá]|us[aá]|dame|hac[eé]|answer|reply|explain|cite|summarize|format|write)\b[\s\S]*$"
    r"|\s+seg[uú]n\s+los\s+resultados(?:\s+web)?[\s\S]*$)",
    re.I,
)

STOPWORDS = {
    "que", "cual", "cuales", "como", "quien", "donde", "cuando", "por", "para", "con", "sin", "sobre", "entre",
    "es", "son", "fue", "era", "ser", "esta", "estan", "hay", "tiene", "usa", "usan", "sirve", "sirven",
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "en", "y", "o", "a", "se", "su", "sus",
    "escribi", "escribime", "escribir", "hace", "haceme", "hacer", "crea", "creame", "crear", "arma", "armame", "armar",
    "genera", "generame", "generar", "programa", "implementa", "disena", "decime", "dime", "explicame", "contame",
    "busca", "buscame", "fijate", "revisa", "mira", "entra", "abri", "dame", "quiero", "necesito", "tecnico", "tecnica",
    "checklist", "guia", "ejemplo", "ejemplos", "pagina", "sitio", "web",
    "limpio", "prolijo", "completo", "simple", "bueno", "mejor", "rapido", "dependencias", "externas", "externa",
    "manejo", "usando", "desde", "hasta", "pero", "mas", "muy", "todo", "toda", "todos", "todas", "este", "esto", "esa",
    "what", "which", "who", "where", "when", "why", "how", "is", "are", "was", "were", "the", "a", "an", "of", "in",
    "on", "to", "for", "and", "or", "about", "me", "tell", "write", "create", "build", "make", "implement", "clean",
    "simple", "without", "external", "dependencies", "handling", "with", "using", "from", "into", "that", "this",
}

TECH_RE = re.compile(
    r"(?:(?<!\w)(?:c\+\+|c#)(?!\w)|\b(python|cpp|rust|golang|javascript|typescript|java|kotlin|swift|csharp|cuda|ptx|cublas|nsight|html|css|sql|"
    r"bash|powershell|linux|docker|kubernetes|git|github|http|https|sse|server-sent|websocket|grpc|rest|graphql|json|"
    r"yaml|toml|regex|parser|lexer|compiler|kernel|kernels|shader|webgl|vulkan|opengl|pytorch|tensorflow|gguf|llm|vram|cpu|gpu|"
    r"async|await|asyncio|thread|mutex|socket|tcp|udp|tls|ssl|oauth|jwt|xss|csrf|ssrf|cors|dom|react|vue|svelte|node|"
    r"fastapi|flask|django|nginx|postgres|redis|sqlite|backpressure|streaming|stream|sdk|cli|api|codigo|código|"
    r"algoritmo|libreria|librería|framework|funcion|función|clase|bug|error|exception|traceback)\b)",
    re.I,
)

LANG_TAGS = {
    "python": "python",
    "javascript": "javascript",
    "typescript": "typescript",
    "rust": "rust",
    "c++": "c++",
    "cpp": "c++",
    "cuda": "cuda",
    "java": "java",
    "html": "html",
    "css": "css",
    "sql": "sql",
    "bash": "bash",
    "docker": "docker",
    "react": "reactjs",
    "node": "node.js",
}


def _norm(s: str) -> str:
    d = unicodedata.normalize("NFKD", (s or "").lower())
    return "".join(ch for ch in d if not unicodedata.combining(ch))


def _clean_text(s: str, limit: int = 400) -> str:
    if not s:
        return ""
    s = html_lib.unescape(TAG_RE.sub(" ", str(s)))
    s = WS_RE.sub(" ", s).strip()
    if len(s) > limit:
        return s[: limit - 1].rstrip() + "…"
    return s


def _domain(url: str) -> str:
    try:
        host = urllib.parse.urlparse(url).hostname or ""
        return host[4:] if host.startswith("www.") else host
    except ValueError:
        return ""


def _mask_key(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "•" * len(k)
    return k[:4] + "…" + k[-4:]


def load_config(path: Path | None) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if path is not None and path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k in DEFAULT_CONFIG:
                    if k in raw:
                        cfg[k] = raw[k]
        except (OSError, ValueError):
            pass
    if cfg["provider"] not in PROVIDERS:
        cfg["provider"] = "auto"
    try:
        cfg["max_results"] = max(1, min(10, int(cfg.get("max_results", 5))))
    except (TypeError, ValueError):
        cfg["max_results"] = 5
    cfg["fetch_pages"] = bool(cfg.get("fetch_pages", True))
    for k in ("brave_api_key", "tavily_api_key", "searxng_url"):
        cfg[k] = str(cfg.get(k) or "").strip()
    return cfg


def save_config(path: Path | None, patch: dict) -> dict:
    cfg = load_config(path)
    if isinstance(patch, dict):
        if "provider" in patch and patch["provider"] in PROVIDERS:
            cfg["provider"] = patch["provider"]
        if "max_results" in patch:
            try:
                cfg["max_results"] = max(1, min(10, int(patch["max_results"])))
            except (TypeError, ValueError):
                pass
        if "fetch_pages" in patch:
            cfg["fetch_pages"] = bool(patch["fetch_pages"])
        for k in ("brave_api_key", "tavily_api_key"):
            if k in patch and patch[k] is not None:
                val = str(patch[k]).strip()
                if "•" not in val and "…" not in val:
                    cfg[k] = val
        if "searxng_url" in patch and patch["searxng_url"] is not None:
            u = str(patch["searxng_url"]).strip().rstrip("/")
            if not u:
                cfg["searxng_url"] = ""
            elif is_safe_searxng_url(u):
                cfg["searxng_url"] = u
            else:
                raise ValueError("URL de SearXNG bloqueada (host inválido o dirección de metadatos)")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def public_config(cfg: dict) -> dict:
    return {
        "provider": cfg.get("provider", "auto"),
        "max_results": int(cfg.get("max_results", 5)),
        "fetch_pages": bool(cfg.get("fetch_pages", True)),
        "has_brave_key": bool(cfg.get("brave_api_key")),
        "brave_key_masked": _mask_key(cfg.get("brave_api_key", "")),
        "has_tavily_key": bool(cfg.get("tavily_api_key")),
        "tavily_key_masked": _mask_key(cfg.get("tavily_api_key", "")),
        "searxng_url": cfg.get("searxng_url", ""),
        "providers": PROVIDER_META,
    }


def is_safe_public_url(url: str) -> bool:
    try:
        p = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    host = p.hostname.strip().lower()
    if host in ("localhost", "ip6-localhost") or host.endswith((".local", ".internal")):
        return False
    try:
        infos = socket.getaddrinfo(host, p.port or (443 if p.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError:
        return False
    if not infos:
        return False
    for _, _, _, _, sockaddr in infos:
        try:
            ip = ipaddress.ip_address(sockaddr[0])
        except ValueError:
            return False
        if getattr(ip, "ipv4_mapped", None) is not None:
            ip = ip.ipv4_mapped
        if (not ip.is_global or ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_multicast or ip.is_reserved or ip.is_unspecified):
            return False
        if isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("100.64.0.0/10"):
            return False
    return True


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not is_safe_public_url(newurl):
            raise urllib.error.URLError("blocked redirect to non-public host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.URLError("redirects disabled for local search endpoint")


def is_safe_searxng_url(url: str) -> bool:
    try:
        p = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    host = p.hostname.strip().lower()
    if host in ("metadata.google.internal", "metadata.goog", "instance-data", "metadata"):
        return False
    try:
        infos = socket.getaddrinfo(host, p.port or (443 if p.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError:
        return False
    if not infos:
        return False
    for _, _, _, _, sockaddr in infos:
        try:
            ip = ipaddress.ip_address(sockaddr[0])
        except ValueError:
            return False
        if getattr(ip, "ipv4_mapped", None) is not None:
            ip = ip.ipv4_mapped
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            return False
        if str(ip) in ("169.254.169.254", "100.100.100.200", "fd00:ec2::254"):
            return False
    return True


def safe_public_urlopen(req: urllib.request.Request, timeout: float = 15.0):
    url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
    if not is_safe_public_url(url):
        raise ValueError("URL blocked by public-host check")
    ctx = ssl.create_default_context()
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx), _SafeRedirectHandler())
    return opener.open(req, timeout=timeout)


def _default_headers(url: str) -> dict:
    dom = _domain(url).lower()
    if dom.endswith("wikipedia.org") or dom.endswith("wikimedia.org"):
        return {
            "User-Agent": WIKI_UA,
            "Accept": "application/json, text/html, */*",
            "Accept-Language": "es-AR,es;q=0.9,en;q=0.8",
        }
    return {
        "User-Agent": BROWSER_UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8,*/*;q=0.7",
        "Accept-Language": "es-AR,es;q=0.9,en-US;q=0.8,en;q=0.7",
        "DNT": "1",
    }


def _http_get(url: str, headers: dict | None = None, timeout: float = 8.0, max_bytes: int = 512 * 1024,
              public_only: bool = True) -> tuple[int, str, str]:
    if public_only and not is_safe_public_url(url):
        raise ValueError("URL blocked by public-host check")
    h = _default_headers(url)
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    ctx = ssl.create_default_context()
    handlers = [urllib.request.HTTPSHandler(context=ctx)]
    if public_only:
        handlers.append(_SafeRedirectHandler())
    opener = urllib.request.build_opener(*handlers)
    with opener.open(req, timeout=timeout) as r:
        raw = r.read(max_bytes)
        if r.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
        ct = r.headers.get("Content-Type") or ""
        return r.status, raw.decode("utf-8", "replace"), ct


def _http_post_json(url: str, payload: dict, headers: dict | None = None, timeout: float = 10.0,
                    max_bytes: int = 512 * 1024) -> tuple[int, dict]:
    if not is_safe_public_url(url):
        raise ValueError("URL blocked by public-host check")
    h = {"User-Agent": BROWSER_UA, "Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=h, method="POST")
    ctx = ssl.create_default_context()
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx), _SafeRedirectHandler())
    with opener.open(req, timeout=timeout) as r:
        raw = r.read(max_bytes)
        if r.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
        return r.status, json.loads(raw.decode("utf-8", "replace"))


def _extract_direct_urls(text: str) -> list[str]:
    s = (text or "").strip()
    if not s:
        return []
    found = []
    seen = set()
    for m in FULL_URL_RE.findall(s):
        u = m.rstrip(".,;:!?)]}")
        k = u.lower()
        if k not in seen:
            seen.add(k)
            found.append(u)
    stripped = FULL_URL_RE.sub(" ", s)
    for m in BARE_DOMAIN_RE.findall(stripped):
        dom = m.rstrip(".,;:!?)]}")
        if re.search(r"\.(py|js|ts|jsx|tsx|json|md|txt|html|css|cpp|hpp|cu|rs|go|sh|bat|exe|gguf)$", dom, re.I):
            continue
        u = "https://" + dom
        k = u.lower()
        if k not in seen:
            seen.add(k)
            found.append(u)
    return found[:2]


def clean_query(text: str) -> str:
    s = (text or "").strip()
    if "---" in s and "```" in s:
        s = s.split("\n\n---", 1)[0].strip()
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = WS_RE.sub(" ", s).strip()
    s = QUERY_TAIL_RE.sub("", s).strip()
    s = QUERY_PREFIX_RE.sub("", s).strip()
    s = s.strip("¿?¡!.,;: ")
    words = s.split()
    if len(words) > 16:
        s = " ".join(words[:16])
    return s[:180]


def _extract_terms(query: str) -> list[str]:
    raw_tokens = re.findall(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9+#._-]*", query)
    terms = []
    seen = set()
    for tok in raw_tokens:
        clean = tok.strip(".,;:()[]{}\"'")
        low = _norm(clean)
        if not low or low in STOPWORDS:
            continue
        if len(low) == 1 and low not in ("c", "r"):
            continue
        if low in seen:
            continue
        seen.add(low)
        terms.append(clean)
    return terms


def _focused_query(query: str, max_terms: int = 4) -> str:
    terms = _extract_terms(query)
    if not terms:
        return query.strip()[:80]
    scored = []
    for i, t in enumerate(terms):
        score = 0
        if "-" in t or "+" in t or "#" in t or any(c.isupper() for c in t[1:]):
            score += 4
        if t.isupper() and 2 <= len(t) <= 6:
            score += 4
        if i > 0 and t[0].isupper():
            score += 3
        if len(t) >= 5:
            score += 1
        if _norm(t) in LANG_TAGS:
            score += 2
        scored.append((-score, i, t))
    scored.sort()
    chosen_idx = sorted(idx for _, idx, _ in scored[:max_terms])
    return " ".join(terms[i] for i in chosen_idx)


def _topic_query(query: str, max_terms: int = 3) -> str:
    terms = [t for t in _extract_terms(query) if _norm(t) not in LANG_TAGS]
    if not terms:
        return _focused_query(query, max_terms)
    return _focused_query(" ".join(terms), max_terms)


def _detect_lang_tag(query: str) -> str:
    for t in _extract_terms(query):
        lt = LANG_TAGS.get(_norm(t))
        if lt:
            return lt
    return ""


def _is_tech_query(query: str) -> bool:
    return bool(TECH_RE.search(query))


def _unwrap_bing_url(u: str) -> str:
    u = html_lib.unescape(u).strip()
    if "bing.com/ck/a" in u:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(u).query)
        val = (qs.get("u") or [""])[0]
        if val.startswith("a1"):
            b64 = val[2:]
            b64 += "=" * (-len(b64) % 4)
            try:
                dec = base64.urlsafe_b64decode(b64.encode()).decode("utf-8", "replace")
                if dec.startswith(("http://", "https://")):
                    return dec
            except Exception:
                pass
    return u


def _search_bing_html(query: str, limit: int) -> tuple[list[dict], str]:
    fq = _focused_query(query, 5) if len(query.split()) > 7 else query.strip()
    url = f"https://www.bing.com/search?q={urllib.parse.quote_plus(fq)}&setlang=es&cc=AR"
    status, body, _ = _http_get(url, timeout=8.0, max_bytes=350 * 1024)
    if status != 200 or CAPTCHA_RE.search(body[:20000]):
        return [], "Bing limitó consultas automáticas desde esta IP"
    items = []
    for blk in re.findall(r'<li class="b_algo"[\s\S]*?</li>', body):
        m = re.search(r'<h2[^>]*>[\s\S]*?<a[^>]+href="([^"]+)"[^>]*>([\s\S]*?)</a>', blk)
        if not m:
            continue
        link = _unwrap_bing_url(m.group(1))
        if not link.startswith(("http://", "https://")):
            continue
        title = _clean_text(m.group(2), 180)
        sm = re.search(r'<div class="b_caption"[\s\S]*?<p[^>]*>([\s\S]*?)</p>', blk) or re.search(r'<p[^>]*>([\s\S]*?)</p>', blk)
        snip = _clean_text(sm.group(1), 360) if sm else ""
        if title:
            items.append({"title": title, "url": link, "snippet": snip, "domain": _domain(link), "provider": "bing"})
        if len(items) >= limit + 3:
            break
    return items, ""


def _rank_and_filter(items: list[dict], query: str, limit: int, strict: bool = True) -> list[dict]:
    terms = _extract_terms(query)
    norm_terms = []
    for t in terms:
        nt = _norm(t)
        norm_terms.append(nt)
        if "-" in nt:
            for part in nt.split("-"):
                if len(part) >= 3 and part not in STOPWORDS and part not in norm_terms:
                    norm_terms.append(part)
    unique_terms = list(dict.fromkeys(norm_terms))
    if not unique_terms:
        return _dedupe(items, limit)

    scored = []
    for pos, it in enumerate(items):
        if it.get("provider") == "direct":
            scored.append((-1000.0, -99, pos, it))
            continue
        title_n = _norm(it.get("title") or "")
        snip_n = _norm(it.get("snippet") or "")
        url_n = _norm((it.get("url") or "") + " " + (it.get("domain") or ""))
        joined_n = title_n + " " + url_n + " " + snip_n
        matched = 0
        distinct_non_lang = 0
        pts = 0.0
        for nt in unique_terms:
            hit_t = nt in title_n
            hit_u = nt in url_n
            hit_s = nt in snip_n
            if hit_t or hit_u or hit_s:
                matched += 1
                if nt not in LANG_TAGS:
                    distinct_non_lang += 1
                pts += (4.5 if hit_t else 0.0) + (3.0 if hit_u else 0.0) + (1.5 if hit_s else 0.0)
        dom_n = _norm(it.get("domain") or "")
        if len(unique_terms) >= 2:
            compact_q = "".join(unique_terms[:2])
            if len(compact_q) >= 6:
                if compact_q in dom_n:
                    pts += 16.0
                    matched = max(matched, 2)
                elif compact_q in url_n:
                    pts += 10.0
                    matched = max(matched, 2)
        if strict:
            if matched == 0:
                continue
            if it.get("provider") == "bing" and len(unique_terms) >= 2 and matched < 2 and "".join(unique_terms[:2]) not in joined_n:
                continue
            if len(unique_terms) >= 3 and matched == 1 and distinct_non_lang == 0:
                continue
        prov_boost = {"brave": 3.0, "tavily": 3.0, "searxng": 2.5, "bing": 1.8, "mdn": 1.6, "stackoverflow": 1.4,
                      "github": 1.2, "wikipedia": 1.0, "gnews": 1.0, "hn": 0.9, "duckduckgo": 0.8}.get(it.get("provider", ""), 0.0)
        if dom_n in ("x.com", "twitter.com", "facebook.com", "instagram.com", "tiktok.com"):
            prov_boost -= 3.5
        scored.append((-(pts + prov_boost), -matched, pos, it))
    scored.sort(key=lambda x: (x[0], x[1], x[2]))

    strong_count = sum(1 for _, neg_m, _, _ in scored if -neg_m >= 2)
    out = []
    seen_url = set()
    dom_counts: dict[str, int] = {}
    for _, neg_m, _, it in scored:
        if strict and strong_count >= 2 and len(unique_terms) >= 2 and -neg_m < 2 and it.get("provider") != "direct":
            continue
        u = (it.get("url") or "").strip()
        key = u.rstrip("/").lower()
        if not key or key in seen_url:
            continue
        dom = (it.get("domain") or "").lower()
        if dom and dom_counts.get(dom, 0) >= 2:
            continue
        seen_url.add(key)
        if dom:
            dom_counts[dom] = dom_counts.get(dom, 0) + 1
        out.append(it)
        if len(out) >= limit:
            break
    if not out and strict and items:
        return _rank_and_filter(items, query, limit, strict=False)
    return out


def _search_gnews(query: str, limit: int) -> tuple[list[dict], str]:
    kq = _focused_query(query, 5)
    is_es = bool(re.search(r"[áéíóúñ¿¡]|\b(hoy|argentina|precio|dólar|dolar|noticias|últimas|ultimas|cuándo|quién)\b", query, re.I))
    loc = "hl=es-419&gl=AR&ceid=AR:es-419" if is_es else "hl=en-US&gl=US&ceid=US:en"
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(kq)}&{loc}"
    _, body, _ = _http_get(url, timeout=8.0)
    root = ET.fromstring(body)
    items = []
    for it in root.findall(".//item"):
        title = _clean_text(it.findtext("title") or "", 180)
        link = (it.findtext("link") or "").strip()
        pub = _clean_text(it.findtext("pubDate") or "", 40)
        src_el = it.find("source")
        src_name = _clean_text(src_el.text if src_el is not None and src_el.text else "", 60)
        desc = _clean_text(it.findtext("description") or "", 320)
        if pub and desc:
            desc = f"({pub}) {desc}"
        elif pub:
            desc = pub
        if not link or not title:
            continue
        items.append({
            "title": title,
            "url": link,
            "snippet": desc,
            "domain": src_name or _domain(link),
            "provider": "gnews",
        })
        if len(items) >= limit:
            break
    return items, ""


def _search_mdn(query: str, limit: int) -> tuple[list[dict], str]:
    tq = _topic_query(query, 3)
    url = f"https://developer.mozilla.org/api/v1/search?q={urllib.parse.quote(tq)}&size={min(limit + 2, 6)}"
    _, body, _ = _http_get(url, timeout=7.0)
    data = json.loads(body)
    items = []
    for doc in data.get("documents") or []:
        rel = (doc.get("mdn_url") or "").strip()
        title = _clean_text(doc.get("title") or "", 180)
        snip = _clean_text(doc.get("summary") or "", 360)
        if not rel or not title:
            continue
        u = "https://developer.mozilla.org" + rel
        items.append({"title": f"{title} - MDN", "url": u, "snippet": snip, "domain": "developer.mozilla.org", "provider": "mdn"})
        if len(items) >= limit:
            break
    return items, ""


def _search_stackoverflow(query: str, limit: int) -> tuple[list[dict], str]:
    lang = _detect_lang_tag(query)
    tq = _topic_query(query, 3) if lang else _focused_query(query, 3)
    params = {"order": "desc", "sort": "relevance", "site": "stackoverflow", "pagesize": str(min(limit + 2, 6)), "q": tq}
    if lang:
        params["tagged"] = lang
    url = "https://api.stackexchange.com/2.3/search/advanced?" + urllib.parse.urlencode(params)
    _, body, _ = _http_get(url, timeout=7.0)
    data = json.loads(body)
    items = []
    for it in data.get("items") or []:
        u = (it.get("link") or "").strip()
        title = _clean_text(it.get("title") or "", 180)
        tags = ", ".join((it.get("tags") or [])[:4])
        ans = int(it.get("answer_count") or 0)
        sc = int(it.get("score") or 0)
        snip = f"StackOverflow · {ans} respuestas · score {sc}" + (f" · [{tags}]" if tags else "")
        if u and title:
            items.append({"title": title, "url": u, "snippet": snip, "domain": "stackoverflow.com", "provider": "stackoverflow"})
        if len(items) >= limit:
            break
    return items, ""


def _search_github(query: str, limit: int) -> tuple[list[dict], str]:
    fq = _focused_query(query, 4)
    url = f"https://api.github.com/search/repositories?per_page={min(limit + 2, 6)}&sort=stars&q={urllib.parse.quote(fq)}"
    _, body, _ = _http_get(url, headers={"Accept": "application/vnd.github+json"}, timeout=7.0)
    data = json.loads(body)
    items = []
    for r in data.get("items") or []:
        u = (r.get("html_url") or "").strip()
        name = _clean_text(r.get("full_name") or "", 120)
        desc = _clean_text(r.get("description") or "", 300)
        stars = int(r.get("stargazers_count") or 0)
        lang = r.get("language") or ""
        snip = (f"{desc} " if desc else "") + f"({lang + ' · ' if lang else ''}★ {stars})"
        if u and name:
            items.append({"title": f"{name} - GitHub", "url": u, "snippet": snip.strip(), "domain": "github.com", "provider": "github"})
        if len(items) >= limit:
            break
    return items, ""


def _search_hn(query: str, limit: int) -> tuple[list[dict], str]:
    fq = _focused_query(query, 3)
    url = f"https://hn.algolia.com/api/v1/search?query={urllib.parse.quote(fq)}&hitsPerPage={min(limit + 2, 6)}"
    _, body, _ = _http_get(url, timeout=7.0)
    data = json.loads(body)
    items = []
    for h in data.get("hits") or []:
        title = _clean_text(h.get("title") or "", 180)
        u = (h.get("url") or "").strip()
        if not u and h.get("objectID"):
            u = f"https://news.ycombinator.com/item?id={h['objectID']}"
        if not title or not u:
            continue
        pts = int(h.get("points") or 0)
        cmts = int(h.get("num_comments") or 0)
        snip = f"Hacker News · {pts} pts · {cmts} comentarios"
        items.append({"title": title, "url": u, "snippet": snip, "domain": _domain(u), "provider": "hn"})
        if len(items) >= limit:
            break
    return items, ""


def _search_ddg_ia(query: str, limit: int) -> tuple[list[dict], str]:
    fq = _topic_query(query, 3)
    url = f"https://api.duckduckgo.com/?q={urllib.parse.quote_plus(fq)}&format=json&no_html=1&skip_disambig=1"
    _, body, _ = _http_get(url, timeout=7.0)
    data = json.loads(body)
    items = []
    abs_txt = _clean_text(data.get("AbstractText") or "", 420)
    abs_url = (data.get("AbstractURL") or "").strip()
    heading = _clean_text(data.get("Heading") or fq, 160)
    if abs_txt and abs_url:
        items.append({"title": heading, "url": abs_url, "snippet": abs_txt, "domain": _domain(abs_url), "provider": "duckduckgo"})
    ans = _clean_text(data.get("Answer") or "", 320)
    if ans and not items:
        items.append({"title": heading, "url": f"https://duckduckgo.com/?q={urllib.parse.quote_plus(fq)}",
                      "snippet": ans, "domain": "duckduckgo.com", "provider": "duckduckgo"})

    def walk(topics):
        for t in topics or []:
            if len(items) >= limit:
                return
            if isinstance(t, dict) and "Topics" in t:
                walk(t["Topics"])
            elif isinstance(t, dict) and t.get("FirstURL") and t.get("Text"):
                u = str(t["FirstURL"]).strip()
                txt = _clean_text(t["Text"], 320)
                title = txt.split(" - ", 1)[0][:120] if " - " in txt else txt[:90]
                items.append({"title": title, "url": u, "snippet": txt, "domain": _domain(u), "provider": "duckduckgo"})

    walk(data.get("RelatedTopics"))
    return items[:limit], ""


def _search_ddg_html_clean(query: str, limit: int) -> tuple[list[dict], str]:
    fq = _focused_query(query, 5)
    url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote_plus(fq)}"
    status, body, _ = _http_get(url, timeout=7.0)
    if status != 200 or CAPTCHA_RE.search(body):
        return [], "DuckDuckGo limitó consultas HTML automáticas desde esta IP"
    links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>', body)
    snips = re.findall(r'class="result__snippet"[^>]*>([\s\S]*?)</(?:a|div|span)>', body)
    items = []
    for i, (raw_u, raw_t) in enumerate(links):
        u = html_lib.unescape(raw_u)
        if "uddg=" in u:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(u).query)
            if qs.get("uddg"):
                u = qs["uddg"][0]
        if not u.startswith(("http://", "https://")):
            continue
        title = _clean_text(raw_t, 180)
        snip = _clean_text(snips[i], 360) if i < len(snips) else ""
        if title:
            items.append({"title": title, "url": u, "snippet": snip, "domain": _domain(u), "provider": "duckduckgo"})
        if len(items) >= limit:
            break
    return items, ""


def _search_brave(query: str, limit: int, api_key: str) -> tuple[list[dict], str]:
    if not api_key:
        return [], "Falta la API key de Brave Search (gratis 2.000/mes en api.search.brave.com)"
    url = f"https://api.search.brave.com/res/v1/web/search?q={urllib.parse.quote_plus(query)}&count={min(limit, 10)}"
    _, body, _ = _http_get(url, headers={"Accept": "application/json", "X-Subscription-Token": api_key}, timeout=9.0)
    data = json.loads(body)
    items = []
    for r in (data.get("web") or {}).get("results") or []:
        u = (r.get("url") or "").strip()
        title = _clean_text(r.get("title") or "", 180)
        snip = _clean_text(r.get("description") or "", 360)
        if u and title:
            items.append({"title": title, "url": u, "snippet": snip, "domain": _domain(u), "provider": "brave"})
        if len(items) >= limit:
            break
    return items, ""


def _search_tavily(query: str, limit: int, api_key: str) -> tuple[list[dict], str]:
    if not api_key:
        return [], "Falta la API key de Tavily (tavily.com)"
    _, data = _http_post_json(
        "https://api.tavily.com/search",
        {"api_key": api_key, "query": query, "max_results": min(limit, 10), "search_depth": "basic"},
        timeout=10.0,
    )
    items = []
    for r in data.get("results") or []:
        u = (r.get("url") or "").strip()
        title = _clean_text(r.get("title") or "", 180)
        snip = _clean_text(r.get("content") or "", 420)
        if u and title:
            items.append({"title": title, "url": u, "snippet": snip, "domain": _domain(u), "provider": "tavily"})
        if len(items) >= limit:
            break
    return items, ""


def _search_searxng(query: str, limit: int, base_url: str) -> tuple[list[dict], str]:
    if not base_url:
        return [], "Configurá la URL de tu instancia SearXNG (ej. http://127.0.0.1:8888)"
    if not is_safe_searxng_url(base_url):
        return [], "URL de SearXNG bloqueada por seguridad"
    url = f"{base_url.rstrip('/')}/search?q={urllib.parse.quote_plus(query)}&format=json"
    req = urllib.request.Request(url, headers={**_default_headers(url), "Accept": "application/json"})
    ctx = ssl.create_default_context()
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx), _NoRedirectHandler())
    with opener.open(req, timeout=9.0) as r:
        body = r.read(512 * 1024).decode("utf-8", "replace")
    data = json.loads(body)
    items = []
    for r in data.get("results") or []:
        u = (r.get("url") or "").strip()
        title = _clean_text(r.get("title") or "", 180)
        snip = _clean_text(r.get("content") or "", 360)
        if u and title:
            items.append({"title": title, "url": u, "snippet": snip, "domain": _domain(u), "provider": "searxng"})
        if len(items) >= limit:
            break
    return items, ""


def _search_wiki_lang(query: str, lang: str, limit: int) -> list[dict]:
    url = (f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search"
           f"&srsearch={urllib.parse.quote_plus(query)}&srlimit={min(limit, 6)}&format=json&utf8=1")
    _, body, _ = _http_get(url, timeout=7.0)
    data = json.loads(body)
    out = []
    for hit in (data.get("query") or {}).get("search") or []:
        title = _clean_text(hit.get("title") or "", 160)
        snip = _clean_text(hit.get("snippet") or "", 360)
        if not title:
            continue
        u = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        out.append({"title": f"{title} - Wikipedia ({lang.upper()})", "url": u, "snippet": snip,
                    "domain": f"{lang}.wikipedia.org", "provider": "wikipedia"})
    return out


def _search_wikipedia(query: str, limit: int) -> tuple[list[dict], str]:
    tq = _topic_query(query, 3)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_es = pool.submit(_search_wiki_lang, tq, "es", max(2, limit // 2 + 1))
        f_en = pool.submit(_search_wiki_lang, tq, "en", max(2, limit // 2 + 1))
        items = []
        for fut in (f_es, f_en):
            try:
                items.extend(fut.result(timeout=8.0))
            except Exception:
                pass
    return items[: limit + 2], ""


def _search_dev(query: str, limit: int) -> tuple[list[dict], list[str]]:
    jobs = (
        ("mdn", _search_mdn),
        ("stackoverflow", _search_stackoverflow),
        ("github", _search_github),
        ("hn", _search_hn),
    )
    all_items = []
    used = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [(tag, pool.submit(fn, query, max(3, limit))) for tag, fn in jobs]
        for tag, fut in futs:
            try:
                r, _ = fut.result(timeout=8.5)
                if r:
                    all_items.extend(r)
                    used.append(tag)
            except Exception:
                pass
    return all_items, used


def _dedupe(items: list[dict], limit: int) -> list[dict]:
    seen = set()
    out = []
    for it in items:
        u = (it.get("url") or "").strip()
        key = u.rstrip("/").lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(it)
        if len(out) >= limit:
            break
    return out


def _slice_focus_terms(focus_terms: list[str] | None, url: str) -> list[str]:
    if not focus_terms:
        return []
    dom = _norm(_domain(url))
    dom_stem = dom.split(".")[0] if dom else ""
    out = []
    for t in focus_terms:
        nt = _norm(t)
        if len(nt) < 3 or "." in nt:
            continue
        if dom_stem and (nt == dom_stem or (len(nt) >= 4 and nt in dom_stem)):
            continue
        out.append(nt)
    return out


def _clean_reader_md(md: str, focus_terms: list[str] | None = None, max_chars: int = 2400, url: str = "") -> str:
    if not md:
        return ""
    body = md.split("Markdown Content:", 1)[1] if "Markdown Content:" in md else md
    body = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", body)
    body = re.sub(r"\[([^\]]*)\]\([^)]+\)", r"\1", body)
    body = re.sub(r"(?:\b0 1 2 3 4 5 6 7 8 9[., ]*)+", " ", body)
    seen = set()
    lines = []
    for raw_ln in body.splitlines():
        raw_strip = raw_ln.strip()
        is_heading = raw_strip.startswith("#")
        ln = WS_RE.sub(" ", raw_strip).strip(" *-")
        if not ln or len(ln) < 2:
            continue
        if not is_heading and len(ln) <= 28 and ln.isupper() and not any(ch.isdigit() for ch in ln):
            continue
        low = _norm(ln)
        if low in seen:
            continue
        seen.add(low)
        lines.append((is_heading, ln))
    if not lines:
        return ""
    ft = _slice_focus_terms(focus_terms, url)
    max_start = max(1, int(len(lines) * 0.8))
    if ft:
        for idx, (is_h, ln) in enumerate(lines[:max_start]):
            if is_h and any(t in _norm(ln) for t in ft):
                start = max(0, idx - 2)
                sliced = "\n".join(x for _, x in lines[start:])
                if len(sliced) >= 400:
                    return sliced[:max_chars].rstrip()
                break
        for idx, (_, ln) in enumerate(lines[:max_start]):
            ln_n = _norm(ln)
            if (len(ln) >= 24 or any(ch.isdigit() for ch in ln)) and any(t in ln_n for t in ft):
                start = max(0, idx - 2)
                sliced = "\n".join(x for _, x in lines[start:])
                if len(sliced) >= 400:
                    return sliced[:max_chars].rstrip()
                break
    for idx, (is_h, _) in enumerate(lines[:max_start]):
        if is_h:
            sliced = "\n".join(x for _, x in lines[idx:])
            if len(sliced) >= 400:
                return sliced[:max_chars].rstrip()
            break
    return "\n".join(x for _, x in lines)[:max_chars].rstrip()


def _fetch_jina_reader(url: str, focus_terms: list[str] | None = None, max_chars: int = 2400) -> tuple[str, str]:
    if not is_safe_public_url(url):
        return "", ""
    try:
        jurl = "https://r.jina.ai/" + url
        status, body, _ = _http_get(jurl, headers={"Accept": "text/plain"}, timeout=10.0, max_bytes=350 * 1024, public_only=True)
        if status != 200 or CAPTCHA_RE.search(body[:4000]):
            return "", ""
        tm = re.search(r"^Title:\s*(.+)$", body, re.M)
        title = _clean_text(tm.group(1), 180) if tm else ""
        cleaned = _clean_reader_md(body, focus_terms, max_chars=max_chars, url=url)
        return title, cleaned
    except Exception:
        return "", ""


def _fetch_page_excerpt(url: str, focus_terms: list[str] | None = None, max_chars: int = 2200,
                        allow_reader: bool = False) -> tuple[str, str]:
    def direct():
        try:
            status, body, ct = _http_get(url, timeout=5.0, max_bytes=280 * 1024, public_only=True)
            if status != 200 or CAPTCHA_RE.search(body[:4000]):
                return "", ""
            if ct and "html" not in ct.lower() and "text/plain" not in ct.lower():
                return "", ""
            tm = re.search(r"<title[^>]*>([\s\S]*?)</title>", body, re.I)
            t = _clean_text(tm.group(1), 180) if tm else ""
            stripped = STRIP_BLOCKS_RE.sub(" ", body)
            m_main = re.search(r"<(article|main)\b[^>]*>([\s\S]*?)</\1>", stripped, re.I)
            target = m_main.group(2) if m_main and len(m_main.group(2)) > 250 else stripped
            return t, _clean_text(target, max_chars)
        except Exception:
            return "", ""

    if not allow_reader:
        t, txt = direct()
        return t, txt if len(txt) >= 120 else ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_dir = pool.submit(direct)
        f_rdr = pool.submit(_fetch_jina_reader, url, focus_terms, max_chars)
        dt, dtxt = "", ""
        rt, rtxt = "", ""
        try:
            dt, dtxt = f_dir.result(timeout=6.0)
        except Exception:
            pass
        try:
            rt, rtxt = f_rdr.result(timeout=8.5)
        except Exception:
            pass
    if rtxt and len(rtxt) >= 240:
        return rt or dt, rtxt
    return dt or rt, dtxt if len(dtxt) >= 120 else rtxt


def _fetch_direct_url_item(url: str, focus_terms: list[str] | None = None) -> dict | None:
    if not is_safe_public_url(url):
        return None
    title, excerpt = _fetch_page_excerpt(url, focus_terms, max_chars=2600, allow_reader=True)
    if not title and not excerpt:
        return None
    dom = _domain(url)
    snip = _clean_text(excerpt, 340) if excerpt else f"Contenido leído directamente de {dom}"
    return {
        "title": title or dom or url,
        "url": url,
        "snippet": snip,
        "excerpt": excerpt,
        "domain": dom,
        "provider": "direct",
    }


def _enrich_pages(items: list[dict], focus_terms: list[str] | None = None, max_pages: int = 2) -> None:
    targets = [
        it for it in items
        if not it.get("excerpt")
        and it.get("url", "").startswith(("http://", "https://"))
        and it.get("provider") != "gnews"
    ][:max_pages]
    if not targets:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
        futs = {
            pool.submit(_fetch_page_excerpt, it["url"], focus_terms, 1800, it.get("provider") == "bing"): it
            for it in targets
        }
        for fut, it in futs.items():
            try:
                _, ex = fut.result(timeout=11.0)
                if ex:
                    it["excerpt"] = ex
            except Exception:
                pass


def search(query: str, config: dict | None = None, provider: str | None = None,
           max_results: int | None = None, fetch_pages: bool | None = None,
           context_hint: str = "") -> dict:
    t0 = time.monotonic()
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)
    raw_q = (query or "").strip()
    direct_urls = _extract_direct_urls(raw_q)
    q = clean_query(raw_q)
    prov = (provider or cfg.get("provider") or "auto").strip().lower()
    if prov not in PROVIDERS:
        prov = "auto"
    limit = max(1, min(10, int(max_results if max_results is not None else cfg.get("max_results", 5))))
    do_fetch = bool(cfg.get("fetch_pages", True) if fetch_pages is None else fetch_pages)
    if not q and not direct_urls:
        return {"query": "", "provider": prov, "used": [], "results": [], "note": "", "error": "Consulta vacía", "elapsed_ms": 0}

    focus_terms = _extract_terms((context_hint + " " + q).strip())
    used: list[str] = []
    notes: list[str] = []
    results: list[dict] = []
    err = ""
    display_q = (direct_urls[0].replace("https://", "").replace("http://", "").rstrip("/") if direct_urls and len(q.split()) <= 2 else (_focused_query(q, 6) or q))

    direct_items: list[dict] = []
    if direct_urls:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(direct_urls)) as pool:
            for fut in [pool.submit(_fetch_direct_url_item, u, focus_terms) for u in direct_urls]:
                try:
                    it = fut.result(timeout=12.0)
                    if it:
                        direct_items.append(it)
                except Exception:
                    pass

    def run_one(name: str):
        try:
            if name == "brave":
                return _search_brave(q, limit, cfg.get("brave_api_key", ""))
            if name == "tavily":
                return _search_tavily(q, limit, cfg.get("tavily_api_key", ""))
            if name == "searxng":
                return _search_searxng(q, limit, cfg.get("searxng_url", ""))
            if name == "bing":
                return _search_bing_html(q, limit)
            if name == "gnews":
                return _search_gnews(q, limit + 2)
            if name == "wikipedia":
                return _search_wikipedia(q, limit + 2)
            if name == "duckduckgo":
                ia, _ = _search_ddg_ia(q, limit)
                ht, note = _search_ddg_html_clean(q, limit)
                return _dedupe(ht + ia, limit), note
        except Exception as e:
            return [], str(e)
        return [], ""

    if direct_items and len(_extract_terms(FULL_URL_RE.sub(" ", BARE_DOMAIN_RE.sub(" ", q)))) == 0:
        results = direct_items[:limit]
        used = ["direct"]
    elif prov == "auto":
        if cfg.get("brave_api_key"):
            r, n = run_one("brave")
            if r:
                results = _dedupe(direct_items + r, limit)
                used = list(dict.fromkeys(x.get("provider", "") for x in results))
            elif n:
                notes.append(f"Brave: {n}")
        if not results and cfg.get("tavily_api_key"):
            r, n = run_one("tavily")
            if r:
                results = _dedupe(direct_items + r, limit)
                used = list(dict.fromkeys(x.get("provider", "") for x in results))
            elif n:
                notes.append(f"Tavily: {n}")
        if not results and cfg.get("searxng_url"):
            r, n = run_one("searxng")
            if r:
                results = _dedupe(direct_items + r, limit)
                used = list(dict.fromkeys(x.get("provider", "") for x in results))
            elif n:
                notes.append(f"SearXNG: {n}")
        if not results:
            tech = _is_tech_query(q)
            pool_items = list(direct_items)
            if tech:
                jobs = (
                    ("bing", lambda: _search_bing_html(q, 4)),
                    ("mdn", lambda: _search_mdn(q, 3)),
                    ("stackoverflow", lambda: _search_stackoverflow(q, 3)),
                    ("github", lambda: _search_github(q, 3)),
                    ("wikipedia", lambda: _search_wikipedia(q, 3)),
                    ("hn", lambda: _search_hn(q, 2)),
                    ("duckduckgo", lambda: _search_ddg_ia(q, 2)),
                )
            else:
                jobs = (
                    ("bing", lambda: _search_bing_html(q, limit + 2)),
                    ("gnews", lambda: _search_gnews(q, limit + 2)),
                    ("wikipedia", lambda: _search_wikipedia(q, 4)),
                    ("duckduckgo", lambda: _search_ddg_ia(q, 3)),
                    ("hn", lambda: _search_hn(q, 2)),
                )
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                futs = [(tag, pool.submit(fn)) for tag, fn in jobs]
                for tag, fut in futs:
                    try:
                        r, _ = fut.result(timeout=9.0)
                        if r:
                            pool_items.extend(r)
                    except Exception:
                        pass
            results = _rank_and_filter(pool_items, q, limit, strict=True)
            used = list(dict.fromkeys(r.get("provider", "") for r in results if r.get("provider")))
    elif prov == "dev":
        pool_items, _ = _search_dev(q, limit)
        results = _rank_and_filter(direct_items + pool_items, q, limit, strict=True)
        used = list(dict.fromkeys(r.get("provider", "") for r in results if r.get("provider")))
    elif prov == "duckduckgo":
        r, n = run_one("duckduckgo")
        results = _rank_and_filter(direct_items + r, q, limit, strict=True)
        if len(results) < min(3, limit):
            extra = []
            bg, _ = run_one("bing")
            extra.extend(bg)
            if _is_tech_query(q):
                dev_items, _ = _search_dev(q, limit)
                extra.extend(dev_items)
            else:
                gn, _ = run_one("gnews")
                extra.extend(gn)
            wk, _ = run_one("wikipedia")
            extra.extend(wk)
            results = _rank_and_filter(results + extra, q, limit, strict=True)
            if n and results:
                notes.append(f"{n}; completado con fuentes relevantes")
        elif n:
            notes.append(n)
        used = list(dict.fromkeys(r.get("provider", "") for r in results if r.get("provider")))
    else:
        r, n = run_one(prov)
        strict_mode = prov not in ("brave", "tavily", "searxng")
        results = _rank_and_filter(direct_items + r, q, limit, strict=strict_mode) if strict_mode else _dedupe(direct_items + r, limit)
        if results:
            used = list(dict.fromkeys(x.get("provider", "") for x in results if x.get("provider")))
        elif n:
            err = n

    if results and do_fetch:
        _enrich_pages(results, focus_terms=focus_terms, max_pages=2)

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    return {
        "query": display_q or q,
        "provider": prov,
        "used": used,
        "results": results,
        "note": "; ".join(notes),
        "error": err if not results else "",
        "elapsed_ms": elapsed_ms,
    }


def fetch_url(url: str, max_chars: int = 3200) -> dict:
    t0 = time.monotonic()
    u = (url or "").strip()
    if u and not u.startswith(("http://", "https://")) and "." in u and " " not in u:
        u = "https://" + u
    if not is_safe_public_url(u):
        return {
            "url": u,
            "title": "",
            "domain": _domain(u),
            "snippet": "",
            "excerpt": "",
            "error": "URL bloqueada o inválida (solo http/https públicos)",
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }
    if "news.google.com/rss/" in u.lower():
        return {
            "url": u,
            "title": "",
            "domain": "news.google.com",
            "snippet": "",
            "excerpt": "",
            "error": "Enlace de redirección de Google News; usá el resumen o buscá el artículo directo",
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }
    title, excerpt = _fetch_page_excerpt(u, None, max_chars=max_chars, allow_reader=True)
    dom = _domain(u)
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    if not title and not excerpt:
        return {
            "url": u,
            "title": dom or u,
            "domain": dom,
            "snippet": "",
            "excerpt": "",
            "error": "No se pudo leer el contenido de la página",
            "elapsed_ms": elapsed_ms,
        }
    return {
        "url": u,
        "title": title or dom or u,
        "domain": dom,
        "snippet": _clean_text(excerpt, 340) if excerpt else "",
        "excerpt": excerpt,
        "provider": "direct",
        "error": "",
        "elapsed_ms": elapsed_ms,
    }


WEB_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the live web for current events, live prices/weather/dates, recent releases, documentation, or external facts. Pass a concise keyword query (3-8 words).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Short, focused search query (3-8 keywords) in the best language for the topic.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch and read the clean text content of a specific public http/https URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Full public http or https URL to read.",
                    },
                },
                "required": ["url"],
            },
        },
    },
]

WEB_TOOL_NAMES = {"web_search", "web_fetch"}
WEB_TOOL_SPECS = [dict(t["function"]) for t in WEB_TOOLS]


def web_tools_instructions() -> str:
    today = datetime.date.today().isoformat()
    return (
        f"Current date: {today}.\n"
        "You have optional web tools (`web_search`, `web_fetch`). Decide on your own when to use them:\n"
        "- Call `web_search` when the user asks about recent/current events, live prices/rates/weather, "
        "latest software versions or docs, unfamiliar names/products, or facts that need live verification.\n"
        "- Keep search queries short (3-6 keywords). Usually ONE `web_search` is enough.\n"
        "- Only call `web_fetch` when the user provides a URL or search snippets clearly lack essential facts. "
        "Never call `web_fetch` on `news.google.com` links.\n"
        "- Do NOT call web tools for greetings, math, general coding, debugging user-provided code, "
        "creative writing, or well-established concepts you already know.\n"
        "- Once you have the facts, answer directly in plain text in the user's language and cite sources inline as [1], [2], etc."
    )


def format_tool_result(res: dict, start_index: int = 1) -> str:
    items = res.get("results") or []
    if not items:
        err = res.get("error") or res.get("note") or "Sin resultados."
        return f'No se encontraron resultados para "{res.get("query", "")}". ({err})'
    lines = [f'Resultados web para "{res.get("query", "")}":', ""]
    for offset, it in enumerate(items):
        idx = start_index + offset
        lines.append(f"[{idx}] {it.get('title', '')} ({it.get('domain', '')})")
        lines.append(f"URL: {it.get('url', '')}")
        if it.get("snippet"):
            lines.append(f"Resumen: {it['snippet']}")
        if it.get("excerpt"):
            lines.append(f"Extracto:\n{it['excerpt']}")
        lines.append("")
    return "\n".join(lines).strip()


def format_search_context(res: dict) -> str:
    items = res.get("results") or []
    if not items:
        return ""
    today = datetime.date.today().isoformat()
    lines = [
        f"Fecha actual: {today}.",
        f'Resultados de búsqueda web para "{res.get("query", "")}":',
        "",
    ]
    for i, it in enumerate(items, 1):
        lines.append(f"[{i}] {it.get('title', '')} ({it.get('domain', '')})")
        lines.append(f"URL: {it.get('url', '')}")
        if it.get("snippet"):
            lines.append(f"Resumen: {it['snippet']}")
        if it.get("excerpt"):
            lines.append(f"Contenido de la página:\n{it['excerpt']}")
        lines.append("")
    lines.append(
        "Usá estos resultados web para responder con precisión y citá las fuentes relevantes con [1], [2], etc. "
        "Si los resultados no alcanzan para confirmar un dato, aclaralo."
    )
    return "\n".join(lines)
