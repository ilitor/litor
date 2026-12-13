"use strict";

const $ = (id) => document.getElementById(id);
const IMAGE_SIDE = 2048;
const ARC_LEN = 263.9;

const store = (() => {
  const DB = "litor_studio_v2";
  const OS = "chats";
  let dbp = null;
  const open = () => dbp || (dbp = new Promise((ok, bad) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(OS, { keyPath: "id" });
    req.onsuccess = () => ok(req.result);
    req.onerror = () => bad(req.error);
  }));
  return {
    async all() {
      try {
        const db = await open();
        return await new Promise((ok) => {
          const r = db.transaction(OS, "readonly").objectStore(OS).getAll();
          r.onsuccess = () => ok((r.result || []).sort((a, b) => (b.time || 0) - (a.time || 0)));
          r.onerror = () => ok([]);
        });
      } catch {
        return [];
      }
    },
    async put(rec) {
      try {
        const db = await open();
        db.transaction(OS, "readwrite").objectStore(OS).put(rec);
      } catch {}
    },
    async del(id) {
      try {
        const db = await open();
        db.transaction(OS, "readwrite").objectStore(OS).delete(id);
      } catch {}
    },
  };
})();

const pref = {
  get(k, d) { try { const v = localStorage.getItem("litor." + k); return v == null ? d : v; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("litor." + k, String(v)); } catch {} },
};

const t = (key, vars = null) => (window.LitorI18n ? window.LitorI18n.t(key, vars) : key);
const localeTag = () => (window.LitorI18n ? window.LitorI18n.localeTag() : "en-US");

let panelData = null;
let runtime = null;
let updateInfo = null;
let updatePollTimer = 0;
let updateChecking = false;
let updateReconnecting = false;
let draft = { model: null, profile: null, ctx: null, parallel: 1, turbo: false, kv_mode: "q8" };
let activeView = "panel";
let chatLayout = pref.get("chatLayout", "comfortable");
if (!["centered", "comfortable", "wide"].includes(chatLayout)) chatLayout = "comfortable";
let showAllReqs = false;
let chats = [];
let chat = null;
const activeJobs = new Map();
let unloading = false;
window.addEventListener("beforeunload", () => { unloading = true; });
const chatJob = (c = chat) => (c ? activeJobs.get(c.id) || null : null);
const anyBusy = () => activeJobs.size > 0;
let attachments = [];
let effort = pref.get("effort", "medium");
if (!["none", "low", "medium", "high"].includes(effort)) effort = "medium";
let webSearchOn = pref.get("websearch", "0") === "1";
let searchCfg = {
  provider: "auto",
  max_results: 5,
  fetch_pages: true,
  has_brave_key: false,
  has_tavily_key: false,
  searxng_url: "",
  providers: [],
};
let ctxInfo = null;
let ctxTimer = 0;
let ctxReqSeq = 0;
const EFFORT_LABELS = { none: "Off", low: "Bajo", medium: "Medio", high: "Alto" };
const PROV_SHORT = { auto: "Auto", direct: "Web", bing: "Bing", duckduckgo: "DDG", brave: "Brave", dev: "Dev", gnews: "News", mdn: "MDN", stackoverflow: "SO", github: "GH", hn: "HN", wikipedia: "Wiki", tavily: "Tavily", searxng: "SearX" };
const RING_CIRC = 47.12;
const POPOVERS = ["model-pop", "effort-pop", "search-pop", "ctx-pop", "sampling-pop"];
let sampling = (() => {
  try { return JSON.parse(pref.get("sampling", "{}")); } catch { return {}; }
})();
let toastTimer = 0;

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

function safeHttpUrl(raw) {
  const s = String(raw || "").trim();
  if (!s || /[\u0000-\u001f\u007f\s]/.test(s)) return "";
  try {
    const u = new URL(s);
    if (u.protocol !== "http:" && u.protocol !== "https:") return "";
    return u.href;
  } catch {
    return "";
  }
}
const fmt = (n, d = 0) => Number(n || 0).toLocaleString(localeTag(), { maximumFractionDigits: d, minimumFractionDigits: d });
const fmtK = (n) => {
  const v = Number(n || 0);
  if (v >= 1024) return `${(v / 1024).toFixed(v >= 10240 ? 0 : 1)}K`;
  return fmt(v);
};
const fmtCtx = (n) => (n >= 1048576 ? `${Math.round(n / 1048576)}M` : (n >= 1024 ? `${Math.round(n / 1024)}K` : String(n || 0)));
const newId = () => "session-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);

function quantBadge(file) {
  const m = String(file || "").match(/(UD-[A-Z0-9_]+|AD-[A-Z0-9_]+|PTQ[0-9]_[A-Z0-9_]+|PQ[0-9]_[A-Z0-9_]+|IQ[0-9]_[A-Z0-9]+|Q[0-9]_[A-Z0-9_]+)/i);
  return m ? m[1].toUpperCase() : "GGUF";
}

function fmtRelTime(ts) {
  if (!ts) return "";
  const d = new Date(ts);
  const diff = (Date.now() - ts) / 1000;
  if (diff < 60) return t("rail.now");
  if (diff < 3600) return `${Math.floor(diff / 60)}m`;
  if (diff < 86400) return d.toLocaleTimeString(localeTag(), { hour: "2-digit", minute: "2-digit" });
  return d.toLocaleDateString(localeTag(), { day: "2-digit", month: "short" });
}

function fmtUptime(s) {
  if (s == null) return "-";
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? t("panel.uptime_hm", { h, m }) : t("panel.uptime_m", { m });
}

function setChatLayout(mode, persist = true) {
  const next = ["centered", "comfortable", "wide"].includes(mode) ? mode : "comfortable";
  chatLayout = next;
  document.documentElement.dataset.chatLayout = next;
  if (persist) pref.set("chatLayout", next);
  const seg = $("chat-layout-seg");
  if (seg) {
    seg.querySelectorAll("[data-chat-layout]").forEach((btn) => {
      const on = btn.dataset.chatLayout === next;
      btn.classList.toggle("is-active", on);
      btn.setAttribute("aria-pressed", String(on));
    });
  }
}

function toast(msg, ms = 4200) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, ms);
}

function highlightCode(raw, lang) {
  const l = (lang || "").toLowerCase();
  if (!l || l === "text" || l === "txt" || l === "plain") return esc(raw);
  const hashComment = /^(py|python|sh|bash|zsh|shell|yml|yaml|toml|rb|ruby|r|dockerfile|makefile|ini|conf)$/.test(l);
  const re = hashComment
    ? /(#[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\b(?:def|class|return|import|from|as|if|elif|else|for|while|try|except|finally|with|yield|async|await|in|not|and|or|is|lambda|pass|break|continue|raise|True|False|None)\b|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)/g
    : /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|<!--[\s\S]*?-->|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`|\b(?:def|class|return|import|from|as|if|elif|else|for|while|try|catch|finally|with|yield|async|await|const|let|var|function|export|default|switch|case|break|continue|struct|template|typename|namespace|using|auto|void|int|float|double|bool|true|false|null|undefined|fn|il|cx|__global__|__device__)\b|(?<!#)\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)/g;
  let out = "";
  let last = 0;
  for (const m of raw.matchAll(re)) {
    if (m.index > last) out += esc(raw.slice(last, m.index));
    const t = m[0];
    let cls = "tok-kw";
    if (t[0] === '"' || t[0] === "'" || t[0] === "`") cls = "tok-str";
    else if (t[0] === "#" || t.startsWith("//") || t.startsWith("/*") || t.startsWith("<!--")) cls = "tok-cm";
    else if (t[0] >= "0" && t[0] <= "9") cls = "tok-num";
    out += `<span class="${cls}">${esc(t)}</span>`;
    last = m.index + t.length;
  }
  if (last < raw.length) out += esc(raw.slice(last));
  return out;
}

function renderMath(html, stash = null) {
  if (typeof katex === "undefined") return html;
  const put = (rendered) => (stash ? stash(rendered) : rendered);
  return html
    .replace(/\$\$([^\u0000]+?)\$\$/g, (_, tex) => {
      try { return put(katex.renderToString(tex.trim(), { displayMode: true, throwOnError: false })); } catch { return _; }
    })
    .replace(/(^|[^\\])\$([^$\n\u0000]+?)\$/g, (_, pre, tex) => {
      try { return pre + put(katex.renderToString(tex.trim(), { displayMode: false, throwOnError: false })); } catch { return pre + "$" + tex + "$"; }
    });
}

function linkifyCitations(html, sources, stash) {
  if (!Array.isArray(sources) || !sources.length) return html;
  return html.replace(/\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]/g, (full, inner) => {
    const nums = inner.split(",").map((x) => Number(x.trim()));
    if (!nums.some((n) => n >= 1 && n <= sources.length && safeHttpUrl(sources[n - 1]?.url))) return full;
    return nums.map((n) => {
      const src = n >= 1 && n <= sources.length ? sources[n - 1] : null;
      const href = src ? safeHttpUrl(src.url) : "";
      if (!href) return `[${n}]`;
      const lbl = `Fuente ${n}: ${src.title || src.domain || href}`;
      return stash(`<a class="cite-ref" href="${esc(href)}" target="_blank" rel="noopener noreferrer" data-cite-idx="${n - 1}" aria-label="${esc(lbl)}">${n}</a>`);
    }).join("");
  });
}

function inlineMd(s, sources = null) {
  s = String(s || "").replace(/\u0000/g, "");
  const slots = [];
  const stash = (rawHtml) => { slots.push(rawHtml); return `\u0000${slots.length - 1}\u0000`; };
  s = s.replace(/`([^`\n]+)`/g, (_, c) => stash(`<code class="inline">${esc(c)}</code>`));
  s = esc(s)
    .replace(/\[!\[([^\]\n]*)\]\((https?:\/\/[^)\s]+)\)\]\((https?:\/\/[^)\s]+)\)/g, (full, alt, rawImg, rawHref) => {
      const imgUrl = safeHttpUrl(rawImg.replace(/&amp;/g, "&"));
      const href = safeHttpUrl(rawHref.replace(/&amp;/g, "&"));
      if (imgUrl && href) {
        return stash(`<a class="md-img-link" href="${esc(href)}" target="_blank" rel="noopener noreferrer"><img class="md-img md-img--badge" src="${esc(imgUrl)}" alt="${alt}" loading="lazy" referrerpolicy="no-referrer"></a>`);
      }
      return full;
    })
    .replace(/!\[([^\]\n]*)\]\((https?:\/\/[^)\s]+)\)/g, (full, alt, rawImg) => {
      const imgUrl = safeHttpUrl(rawImg.replace(/&amp;/g, "&"));
      return imgUrl ? stash(`<img class="md-img" src="${esc(imgUrl)}" alt="${alt}" loading="lazy" referrerpolicy="no-referrer">`) : full;
    })
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g, (full, label, rawUrl) => {
      const href = safeHttpUrl(rawUrl.replace(/&amp;/g, "&"));
      return href ? stash(`<a href="${esc(href)}" target="_blank" rel="noopener noreferrer">${label}</a>`) : full;
    })
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*([^*\n]+)\*(?![*\w])/g, "$1<em>$2</em>");
  s = renderMath(s, stash);
  s = linkifyCitations(s, sources, stash);
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => slots[+i] || "");
}

function blockMd(text, sources = null) {
  const out = [];
  const lines = text.split("\n");
  let para = [];
  let list = null;
  const inl = (x) => inlineMd(x, sources);
  const flushP = () => { if (para.length) out.push(`<p>${para.map(inl).join("<br>")}</p>`); para = []; };
  const flushL = () => { if (list) out.push(`<${list.t}>${list.i.map((x) => `<li>${inl(x)}</li>`).join("")}</${list.t}>`); list = null; };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    let m;
    if (!l.trim()) { flushP(); flushL(); continue; }
    if ((m = l.match(/^(#{1,6})\s+(.*)$/))) { flushP(); flushL(); out.push(`<h${m[1].length <= 2 ? 3 : 4}>${inl(m[2])}</h${m[1].length <= 2 ? 3 : 4}>`); continue; }
    if (/^\s*([-*_])\s*\1\s*\1[\s\1]*$/.test(l)) { flushP(); flushL(); out.push("<hr>"); continue; }
    if ((m = l.match(/^>\s?(.*)$/))) { flushP(); flushL(); out.push(`<blockquote>${inl(m[1])}</blockquote>`); continue; }
    if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      flushP(); flushL();
      const cells = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => inl(c.trim()));
      let h = `<table><thead><tr>${cells(l).map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>`;
      i += 2;
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) h += `<tr>${cells(lines[i++]).map((c) => `<td>${c}</td>`).join("")}</tr>`;
      i--;
      out.push(h + "</tbody></table>");
      continue;
    }
    if ((m = l.match(/^\s*(?:[-*+]|(\d+)[.)])\s+(.*)$/))) {
      flushP();
      const t = m[1] ? "ol" : "ul";
      if (!list || list.t !== t) { flushL(); list = { t, i: [] }; }
      list.i.push(m[2]);
      continue;
    }
    if (list && /^\s{2,}\S/.test(l)) { list.i[list.i.length - 1] += " " + l.trim(); continue; }
    flushL();
    para.push(l);
  }
  flushP(); flushL();
  return out.join("");
}

function isHtmlCode(code, lang) {
  const l = (lang || "").trim().toLowerCase();
  if (/^(html|htm|svg)$/.test(l) || /\.html?$/i.test(l) || /^html[:\s]/i.test(l)) return true;
  const s = (code || "").trimStart();
  return /^<!doctype\s+html\b/i.test(s) || /^<html[\s>]/i.test(s) || /^<svg[\s>]/i.test(s);
}

function renderCodeCard(code, lang) {
  const cleanCode = String(code || "").replace(/^\n+|\n+$/g, "");
  const canPreview = isHtmlCode(cleanCode, lang);
  const hlLang = lang || (canPreview ? "html" : "");
  const linesN = cleanCode ? cleanCode.split("\n").length : 0;
  const previewBtn = canPreview
    ? `<button type="button" class="code-card__preview" data-preview-html data-tip="${esc(t("code.preview_tip"))}"><svg viewBox="0 0 20 20" width="12" height="12" fill="currentColor" aria-hidden="true"><path d="M6.5 4.8a.9.9 0 0 1 1.36-.77l8.2 5.2a.9.9 0 0 1 0 1.54l-8.2 5.2a.9.9 0 0 1-1.36-.77V4.8Z"/></svg>${esc(t("code.preview"))}</button>`
    : "";
  const copyBtn = `<button type="button" data-copy-code aria-label="${esc(t("code.copy"))}" data-tip="${esc(t("code.copy"))}"><svg viewBox="0 0 20 20" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><rect x="7" y="7" width="9" height="10" rx="1.8"/><path d="M5 13H4.5A1.5 1.5 0 0 1 3 11.5v-7A1.5 1.5 0 0 1 4.5 3h7A1.5 1.5 0 0 1 13 4.5V5"/></svg></button>`;
  return `<div class="code-card"><div class="code-card__head"><span>${esc(hlLang || t("code.label"))} · ${linesN} ln</span><div class="code-card__actions">${previewBtn}${copyBtn}</div></div><pre><code>${highlightCode(cleanCode, hlLang)}</code></pre></div>`;
}

function markdown(text, sources = null) {
  let html = "";
  let rest = text || "";
  for (;;) {
    const m = rest.match(/(^|\n)```([^\n`]*)\n/);
    if (!m) {
      const t = rest.trim();
      if (!html && (/^<!doctype\s+html\b/i.test(t) || /^<html[\s>]/i.test(t))) return renderCodeCard(t, "html");
      html += blockMd(rest, sources);
      break;
    }
    html += blockMd(rest.slice(0, m.index), sources);
    rest = rest.slice(m.index + m[0].length);
    const end = rest.match(/(^|\n)```[ \t]*(\n|$)/);
    const code = end ? rest.slice(0, end.index) : rest;
    const lang = m[2].trim();
    html += renderCodeCard(code, lang);
    if (!end) break;
    rest = rest.slice(end.index + end[0].length);
  }
  return html;
}

function drawSpark(el, rawVals, color, maxHint = null) {
  if (!el) return;
  const vals = (rawVals || []).map((v) => (typeof v === "number" && Number.isFinite(v) ? v : 0));
  if (vals.length < 2) { el.innerHTML = ""; return; }
  const w = 180;
  const h = 40;
  const hi = Math.max(maxHint || 0, ...vals, 1e-6);
  const pts = vals.map((v, i) => [
    (i / (vals.length - 1)) * w,
    h - 3 - Math.max(0, Math.min(1, v / hi)) * (h - 7),
  ]);
  const line = pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const area = `${line} L${w},${h} L0,${h} Z`;
  const gid = "g_" + el.id;
  el.innerHTML = `<defs><linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${color}" stop-opacity="0.28"/><stop offset="100%" stop-color="${color}" stop-opacity="0.0"/></linearGradient></defs>`
    + `<path d="${area}" fill="url(#${gid})"/>`
    + `<path d="${line}" fill="none" stroke="${color}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>`;
}

function chatTitle(c) {
  const first = (c.messages || []).find((m) => m.role === "user" && m.text);
  return first ? first.text.trim().slice(0, 44) : t("rail.new_chat");
}

function newChatObj() {
  return { id: newId(), time: Date.now(), messages: [] };
}

function nearBottom() {
  const el = $("chat");
  return el.scrollHeight - el.scrollTop - el.clientHeight < 150;
}

function scrollDown() {
  const el = $("chat");
  el.scrollTop = el.scrollHeight;
}

function copyText(txt) {
  if (!txt) return Promise.resolve(false);
  if (navigator.clipboard && navigator.clipboard.writeText) {
    return navigator.clipboard.writeText(txt).then(() => true).catch(() => copyTextFallback(txt));
  }
  return Promise.resolve(copyTextFallback(txt));
}

function copyTextFallback(txt) {
  try {
    const ta = document.createElement("textarea");
    ta.value = txt;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    ta.style.pointerEvents = "none";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

function setView(v) {
  activeView = (v === "panel" || v === "embed" || v === "hub") ? v : "chat";
  $("view-chat").hidden = activeView !== "chat";
  $("view-hub").hidden = activeView !== "hub";
  $("view-embed").hidden = activeView !== "embed";
  $("view-panel").hidden = activeView !== "panel";
  $("tab-chat").classList.toggle("is-active", activeView === "chat");
  $("tab-chat").setAttribute("aria-selected", String(activeView === "chat"));
  $("tab-hub").classList.toggle("is-active", activeView === "hub");
  $("tab-hub").setAttribute("aria-selected", String(activeView === "hub"));
  $("tab-embed").classList.toggle("is-active", activeView === "embed");
  $("tab-embed").setAttribute("aria-selected", String(activeView === "embed"));
  $("tab-panel").classList.toggle("is-active", activeView === "panel");
  $("tab-panel").setAttribute("aria-selected", String(activeView === "panel"));
  if ($("drawer-btn")) $("drawer-btn").hidden = activeView !== "chat";
  if ($("top-runtime-pill")) {
    const isOpen = activeView === "chat" && $("view-chat").classList.contains("drawer-open");
    $("top-runtime-pill").setAttribute("aria-expanded", String(isOpen));
  }
  closeMobileRail();
  if (activeView === "panel") fetchPanel(false);
  if (activeView === "embed") fetchEmbedStatus();
  if (activeView === "hub") openHubView();
}

function setDrawer(open) {
  $("view-chat").classList.toggle("drawer-open", open);
  if ($("drawer-btn")) $("drawer-btn").setAttribute("aria-expanded", String(open));
  if ($("top-runtime-pill")) $("top-runtime-pill").setAttribute("aria-expanded", String(open));
  pref.set("drawer", open ? "1" : "0");
}

function ctxTone(pct) {
  if (pct >= 85) return "err";
  if (pct >= 60) return "warn";
  return "ok";
}

function activeMaxCtx() {
  return Number(panelData?.metrics?.engine?.max_context || runtime?.ctx || 65536) || 65536;
}

function estimateChatTokens(c) {
  const maxCtx = activeMaxCtx();
  if (!c) return { total: 0, max: maxCtx, pct: 0, exact: false };
  if (c.ctx && c.ctx.total != null) {
    const tot = Number(c.ctx.total || 0);
    const pct = maxCtx ? Math.min(100, Math.round((tot / maxCtx) * 1000) / 10) : 0;
    return { ...c.ctx, total: tot, max: maxCtx, pct };
  }
  const msgs = c.messages || [];
  for (let i = msgs.length - 1; i >= 0; i--) {
    const u = msgs[i] && msgs[i].usage;
    if (u && (u.total_tokens || u.prompt_tokens)) {
      const tot = Number(u.total_tokens || ((u.prompt_tokens || 0) + (u.completion_tokens || 0)));
      const pct = maxCtx ? Math.min(100, Math.round((tot / maxCtx) * 1000) / 10) : 0;
      return { total: tot, max: maxCtx, pct, exact: true };
    }
  }
  let sysChars = (sampling.system || "").trim().length;
  let userChars = 0;
  let asstChars = 0;
  let imgTok = 0;
  for (const m of msgs) {
    if (m.role === "user") {
      userChars += (m.text || "").length;
      for (const f of (m.files || [])) userChars += (f.content || "").length + (f.name || "").length + 24;
      imgTok += (m.images || []).length * 256;
    } else {
      asstChars += (m.text || "").length + (!m.text && m.reasoning ? m.reasoning.length : 0);
    }
  }
  const sysTok = sysChars ? Math.ceil(sysChars / 3.7) : 0;
  const userTok = Math.ceil(userChars / 3.7) + imgTok;
  const asstTok = Math.ceil(asstChars / 3.7);
  const overhead = msgs.length ? msgs.length * 8 + 20 : 0;
  const tot = sysTok + userTok + asstTok + overhead;
  const pct = maxCtx ? Math.min(100, Math.round((tot / maxCtx) * 1000) / 10) : 0;
  return {
    total: tot,
    system: sysTok + overhead,
    user: userTok,
    assistant: asstTok,
    cached: 0,
    max: maxCtx,
    pct,
    exact: false,
  };
}

let chatCatAuto = pref.get("chat_catalog", "0") === "1";
let chatCatFilter = "all";
let chatSemMode = false;
let chatSemScores = null;

function renderCatPills() {
  const bar = $("chat-cat-pills");
  if (!bar) return;
  const counts = new Map();
  for (const c of chats) {
    if (c.category && c.category.id) {
      const prev = counts.get(c.category.id) || { id: c.category.id, label: c.category.label || c.category.id, count: 0 };
      prev.count += 1;
      counts.set(c.category.id, prev);
    }
  }
  if (!counts.size) {
    bar.hidden = true;
    chatCatFilter = "all";
    return;
  }
  bar.hidden = false;
  bar.textContent = "";
  const makePill = (id, text) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "cat-pill" + (chatCatFilter === id ? " is-active" : "");
    b.textContent = text;
    b.onclick = () => { chatCatFilter = id; renderCatPills(); renderList(); };
    bar.appendChild(b);
  };
  makePill("all", `${t("common.all")} (${chats.length})`);
  for (const item of counts.values()) makePill(item.id, `${item.label} (${item.count})`);
}

function renderList() {
  renderCatPills();
  const q = ($("chat-filter").value || "").trim().toLowerCase();
  const nav = $("chat-list");
  nav.innerHTML = "";
  let ordered = chats.slice();
  if (chatSemMode && chatSemScores && q) {
    ordered = ordered
      .filter((c) => chatSemScores.has(c.id))
      .sort((a, b) => (chatSemScores.get(b.id) || 0) - (chatSemScores.get(a.id) || 0));
  }
  for (const c of ordered) {
    const title = chatTitle(c);
    if (chatCatFilter !== "all" && (!c.category || c.category.id !== chatCatFilter)) continue;
    if (q && !(chatSemMode && chatSemScores) && !title.toLowerCase().includes(q)) continue;
    const live = activeJobs.has(c.id);
    const est = estimateChatTokens(c);
    const pctInt = Math.min(100, Math.round(est.pct || 0));
    const tone = ctxTone(est.pct || 0);
    const row = document.createElement("div");
    row.className = "chat-item" + (c === chat ? " is-active" : "") + (live ? " is-streaming" : "");
    const open = document.createElement("button");
    open.type = "button";
    open.className = "chat-item__open";
    const catPill = c.category && c.category.label
      ? `<span class="chat-item__cat" data-tone="${esc(c.category.tone || "muted")}">${esc(c.category.label)}</span>`
      : "";
    const semPill = (chatSemMode && chatSemScores && chatSemScores.has(c.id))
      ? `<span class="chat-item__cat" data-tone="ok">${Math.round((chatSemScores.get(c.id) || 0) * 100)}%</span>`
      : "";
    const badgesHtml = (catPill || semPill) ? `<span class="chat-item__badges">${catPill}${semPill}</span>` : "";
    const leftMeta = live
      ? `<span class="chat-item__live"><span class="status-dot" data-state="busy"></span>${esc(t("rail.generating"))}</span>`
      : `<span class="chat-item__time">${fmtRelTime(c.time)} · ${(c.messages || []).length} msg</span>`;
    const ctxPill = est.total > 0
      ? `<span class="chat-item__ctx" data-tone="${tone}" title="${fmt(est.total)} / ${fmt(est.max)} tokens (${fmt(est.pct || 0, 1)}%)">${fmtK(est.total)} · ${pctInt}%</span>`
      : "";
    const barHtml = est.total > 0
      ? `<span class="chat-item__bar"><span class="chat-item__bar-fill" data-tone="${tone}" style="width:${Math.max(2, pctInt)}%"></span></span>`
      : "";
    open.innerHTML = `<span class="chat-item__title">${esc(title)}</span>${badgesHtml}<span class="chat-item__meta">${leftMeta}${ctxPill}</span>${barHtml}`;
    open.onclick = () => selectChat(c);
    const del = document.createElement("button");
    del.type = "button";
    del.className = "chat-item__del";
    del.setAttribute("aria-label", t("rail.delete_chat"));
    del.innerHTML = '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M5 6h10M8 6V4h4v2M7 6v10h6V6"/></svg>';
    del.onclick = () => removeChat(c);
    row.append(open, del);
    nav.appendChild(row);
  }
}

function ensureAssistantDom(el) {
  if (el._parts) return el._parts;
  el.innerHTML = "";

  const search = document.createElement("details");
  search.className = "search-card";
  search.hidden = true;
  const searchSum = document.createElement("summary");
  searchSum.className = "search-card__head";
  searchSum.innerHTML = '<span class="status-dot" data-state="ok"></span>'
    + '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="10" cy="10" r="7.2"/><path d="M2.8 10h14.4M10 2.8a10.5 10.5 0 0 1 0 14.4M10 2.8a10.5 10.5 0 0 0 0 14.4"/></svg>'
    + '<span class="search-card__title"></span>'
    + '<span class="search-card__q"></span>'
    + '<span class="search-card__stat mono"></span>'
    + '<svg class="search-card__chev" viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M7 5l5 5-5 5"/></svg>';
  const searchPills = document.createElement("div");
  searchPills.className = "search-card__pills";
  searchPills.hidden = true;
  const searchBody = document.createElement("div");
  searchBody.className = "search-card__body";
  search.append(searchSum, searchBody);

  const searchWrap = document.createElement("div");
  searchWrap.className = "search-wrap";
  searchWrap.hidden = true;
  searchWrap.append(search, searchPills);

  const think = document.createElement("details");
  think.className = "think-box";
  think.hidden = true;
  const sum = document.createElement("summary");
  sum.className = "think-box__head";
  sum.innerHTML = '<span class="status-dot" data-state="ok"></span>'
    + '<span class="think-box__title"></span>'
    + '<span class="think-box__peek"></span>'
    + '<span class="think-box__stat mono"></span>'
    + '<svg class="think-box__chev" viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M7 5l5 5-5 5"/></svg>';
  const thinkBody = document.createElement("div");
  thinkBody.className = "think-box__body";
  think.append(sum, thinkBody);
  sum.addEventListener("click", () => { el._thinkToggled = true; });

  const wait = document.createElement("div");
  wait.className = "answer is-live wait-line";
  wait.hidden = true;
  const waitP = document.createElement("p");
  waitP.className = "mono muted";
  wait.appendChild(waitP);

  const answer = document.createElement("div");
  answer.className = "answer";
  answer.hidden = true;

  const err = document.createElement("div");
  err.className = "msg-err";
  err.hidden = true;

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.hidden = true;

  el.append(searchWrap, think, wait, answer, err, meta);
  el._parts = {
    searchWrap,
    search,
    searchDot: searchSum.querySelector(".status-dot"),
    searchTitle: searchSum.querySelector(".search-card__title"),
    searchQ: searchSum.querySelector(".search-card__q"),
    searchStat: searchSum.querySelector(".search-card__stat"),
    searchPills,
    searchBody,
    think,
    dot: sum.querySelector(".status-dot"),
    title: sum.querySelector(".think-box__title"),
    peek: sum.querySelector(".think-box__peek"),
    stat: sum.querySelector(".think-box__stat"),
    thinkBody,
    wait,
    waitP,
    answer,
    err,
    meta,
  };
  return el._parts;
}

function paintAssistant(el, m, live) {
  const p = ensureAssistantDom(el);
  const ws = m.search || null;
  const hasSearch = Boolean(ws);
  const searchingNow = Boolean(ws && ws.status === "searching");
  p.searchWrap.hidden = !hasSearch;
  p.search.hidden = !hasSearch;
  if (hasSearch) {
    const srcs = ws.sources || [];
    const skey = `${ws.status}|${ws.query || ""}|${srcs.length}|${ws.elapsed_ms || 0}|${ws.error || ""}|${ws.note || ""}`;
    if (el._lastSearchKey !== skey) {
      p.search.classList.toggle("is-searching", searchingNow);
      p.searchDot.dataset.state = searchingNow ? "busy" : (srcs.length ? "ok" : "wait");
      const usedLbl = (ws.used && ws.used.length ? ws.used : [ws.provider || "auto"]).map((k) => PROV_SHORT[k] || k).join(" · ");
      if (searchingNow) {
        p.searchTitle.textContent = t("msg.searching");
        p.searchStat.textContent = usedLbl;
      } else if (srcs.length) {
        p.searchTitle.textContent = srcs.length === 1 ? t("msg.source_one", { n: 1 }) : t("msg.source_many", { n: srcs.length });
        p.searchStat.textContent = `${usedLbl}${ws.elapsed_ms ? ` · ${fmt(ws.elapsed_ms / 1000, 1)} s` : ""}`;
      } else {
        p.searchTitle.textContent = t("msg.no_web");
        p.searchStat.textContent = usedLbl;
      }
      p.searchQ.textContent = ws.query ? `“${ws.query}”` : "";
      p.searchPills.hidden = !srcs.length;
      p.searchPills.innerHTML = srcs.map((s, i) => {
        const href = safeHttpUrl(s.url);
        const tag = href ? "a" : "span";
        const attrs = href ? ` href="${esc(href)}" target="_blank" rel="noopener noreferrer"` : "";
        return `<${tag} class="source-pill"${attrs} data-cite-idx="${i}">`
          + `<span class="source-pill__n">[${i + 1}]</span>`
          + `<span class="source-pill__d">${esc(s.domain || s.title)}</span></${tag}>`;
      }).join("");
      const noteHtml = (ws.error || ws.note)
        ? `<div class="search-card__note">${esc(ws.error || ws.note)}</div>`
        : "";
      const rowsHtml = srcs.map((s, i) => {
        const href = safeHttpUrl(s.url);
        const tag = href ? "a" : "div";
        const attrs = href ? ` href="${esc(href)}" target="_blank" rel="noopener noreferrer"` : "";
        return `<${tag} class="source-row"${attrs}>`
          + `<div class="source-row__top"><span class="source-row__title">[${i + 1}] ${esc(s.title)}</span>`
          + `<span class="source-row__dom mono">${esc(s.domain || "")}</span></div>`
          + (s.snippet ? `<div class="source-row__snip">${esc(s.snippet)}</div>` : "")
          + `</${tag}>`;
      }).join("");
      p.searchBody.innerHTML = noteHtml + (rowsHtml || (searchingNow ? `<div class="muted mono">${esc(t("msg.querying"))}</div>` : ""));
      el._lastSearchKey = skey;
    }
  }

  const hasThink = Boolean(m.reasoning);
  const thinkingNow = Boolean(live && hasThink && !m.text);

  p.think.hidden = !hasThink;
  if (hasThink) {
    p.think.classList.toggle("is-thinking", thinkingNow);
    p.dot.dataset.state = thinkingNow ? "busy" : "ok";
    const words = m.reasoning.trim().split(/\s+/).filter(Boolean).length;
    if (thinkingNow) {
      const secs = m._thinkStart ? (performance.now() - m._thinkStart) / 1000 : 0;
      p.title.textContent = t("msg.thinking");
      p.stat.textContent = `${fmt(secs, 1)} s · ${fmt(words)} ${t("msg.words")}`;
    } else {
      p.title.textContent = m.thinkSecs != null
        ? t("msg.thought_s", { s: fmt(Math.max(1, Math.round(m.thinkSecs))) })
        : t("msg.thought");
      p.stat.textContent = `${fmt(words)} ${t("msg.words")}`;
    }
    const lastLine = m.reasoning.trim().split("\n").pop() || "";
    p.peek.textContent = lastLine.slice(-110);

    if (!el._thinkToggled) {
      if (thinkingNow) p.think.open = true;
      else if (m.text) p.think.open = false;
      else if (!live) p.think.open = true;
    }

    if (el._lastThinkLen !== m.reasoning.length) {
      const stickThink = p.thinkBody.scrollHeight - p.thinkBody.scrollTop - p.thinkBody.clientHeight < 48;
      p.thinkBody.textContent = m.reasoning;
      el._lastThinkLen = m.reasoning.length;
      if (stickThink && p.think.open) p.thinkBody.scrollTop = p.thinkBody.scrollHeight;
    }
  }

  const showWait = Boolean(live && !m.text && !hasThink && !searchingNow);
  p.wait.hidden = !showWait;
  if (showWait) {
    const pp = m._promptProg;
    if (pp && pp.total > 0) {
      const pct = Math.min(100, Math.round(((pp.processed || 0) / pp.total) * 100));
      p.waitP.textContent = t("panel.act.reading", { read: fmt(pp.processed || 0), total: fmt(pp.total), pct });
    } else {
      p.waitP.textContent = t("msg.gpu_wait");
    }
  }

  const showAns = Boolean(m.text);
  p.answer.hidden = !showAns;
  p.answer.classList.toggle("is-live", Boolean(live && showAns));
  const srcsForAns = (ws && ws.sources) || null;
  const ansKey = `${m.text || ""}\u0000${srcsForAns ? srcsForAns.length : 0}`;
  if (showAns && el._lastText !== ansKey) {
    p.answer.innerHTML = markdown(m.text, srcsForAns);
    el._lastText = ansKey;
  }

  p.err.hidden = !m.error;
  if (m.error) p.err.textContent = m.error;

  const showMeta = Boolean(!live && (m.meta || m.text || hasThink));
  p.meta.hidden = !showMeta;
  if (showMeta) {
    const isLast = chat.messages[chat.messages.length - 1] === m;
    const langKey = window.LitorI18n ? window.LitorI18n.lang() : "es";
    const key = `${langKey}|${m.meta || ""}|${m.reqId || ""}|${m.autoWrap ? 1 : 0}|${m.text ? 1 : 0}|${hasThink ? 1 : 0}|${isLast ? 1 : 0}`;
    if (el._lastMetaKey !== key) {
      const reqShort = m.reqId ? String(m.reqId).slice(0, 12) : "";
      const icoCopy = '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><rect x="7" y="7" width="9" height="10" rx="1.8"/><path d="M5 13H4.5A1.5 1.5 0 0 1 3 11.5v-7A1.5 1.5 0 0 1 4.5 3h7A1.5 1.5 0 0 1 13 4.5V5"/></svg>';
      const icoThink = '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M10.8 2.8 5.2 10.6h4.6l-.6 6.6 5.6-7.8h-4.6l.6-6.6Z" stroke-linejoin="round"/></svg>';
      const icoDiag = '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M5.5 4h9A1.5 1.5 0 0 1 16 5.5v10a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 4 15.5v-10A1.5 1.5 0 0 1 5.5 4Z"/><path d="M7.5 8h5M7.5 11h5M7.5 14h3"/></svg>';
      const icoSid = '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M7.5 4.5 6 15.5M14 4.5l-1.5 11M4 8h12.5M3.5 12.5H16"/></svg>';
      const icoRegen = '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M16 10a6 6 0 1 1-1.5-4"/><path d="M16 4v3.2h-3.2"/></svg>';
      p.meta.innerHTML = `<span class="mono">${esc(m.meta || "")}</span>`
        + (m.autoWrap ? `<span class="wrap-badge" data-tip="${esc(t("msg.auto_wrap"))}">Auto-wrap</span>` : "")
        + (reqShort ? `<button type="button" class="req-id-btn" data-copy-req data-tip="${esc(t("msg.copy_req"))}" data-tip-sub="${esc(m.reqId)}">req:${esc(reqShort)}</button>` : "")
        + '<span class="msg-meta__acts">'
        + (m.text || hasThink ? `<button type="button" class="msg-act-btn" data-copy-msg aria-label="${esc(t("msg.copy_reply"))}" data-tip="${esc(t("msg.copy_reply"))}">${icoCopy}</button>` : "")
        + (hasThink ? `<button type="button" class="msg-act-btn" data-copy-think aria-label="${esc(t("msg.copy_think"))}" data-tip="${esc(t("msg.copy_think"))}">${icoThink}</button>` : "")
        + `<button type="button" class="msg-act-btn" data-copy-diag aria-label="${esc(t("msg.copy_all"))}" data-tip="${esc(t("msg.copy_all"))}" data-tip-sub="${esc(t("msg.copy_all_sub"))}">${icoDiag}</button>`
        + `<button type="button" class="msg-act-btn" data-copy-sid aria-label="${esc(t("session.copy_id"))}" data-tip="${esc(t("session.copy_id"))}">${icoSid}</button>`
        + (isLast ? `<button type="button" class="msg-act-btn" data-regen aria-label="${esc(t("msg.regen"))}" data-tip="${esc(t("msg.regen"))}">${icoRegen}</button>` : "")
        + "</span>";
      el._lastMetaKey = key;
    }
  }
}

function paintSessionBar() {
  if (!chat) return;
  const val = $("session-id-val");
  if (val) val.textContent = chat.id || "-";
  const allBtn = $("copy-session-diag");
  if (allBtn) allBtn.hidden = !(chat.messages && chat.messages.length);
}

function buildTurnDiagnostic(m, idx) {
  const prevUser = idx > 0 && chat.messages[idx - 1]?.role === "user" ? chat.messages[idx - 1] : null;
  const rtLine = runtime ? `${runtime.model} (${runtime.profile} · ${fmtCtx(runtime.ctx)})` : t("common.unknown");
  const lines = [
    `session_id: ${chat.id}`,
    `request_id: ${m.reqId || "n/a"}`,
    `runtime: ${rtLine}`,
    `effort: ${effort}`,
    `meta: ${m.meta || "n/a"}`,
  ];
  if (prevUser) lines.push("", "### Prompt", prevUser.text || "");
  if (m.reasoning) lines.push("", "### Thinking", m.reasoning);
  if (m.text) lines.push("", `### ${t("panel.ctx.answer")}`, m.text);
  if (m.error) lines.push("", "### Error", m.error);
  return lines.join("\n");
}

function buildSessionDiagnostic() {
  const rtLine = runtime ? `${runtime.model} (${runtime.profile} · ${fmtCtx(runtime.ctx)})` : t("common.unknown");
  const parts = [`# LITOR Session`, `session_id: ${chat.id}`, `runtime: ${rtLine}`, `effort: ${effort}`, ""];
  for (const m of (chat.messages || [])) {
    if (m.role === "user") {
      parts.push(`## ${t("common.user")}`, m.text || "", "");
    } else {
      parts.push(`## ${t("common.assistant")} (${m.reqId || "n/a"} · ${m.meta || ""})`);
      if (m.reasoning) parts.push("<think>", m.reasoning, "</think>");
      if (m.text) parts.push(m.text);
      if (m.error) parts.push(`ERROR: ${m.error}`);
      parts.push("");
    }
  }
  return parts.join("\n");
}

function renderChat() {
  const box = $("chat");
  box.innerHTML = "";
  chat.messages.forEach((m, idx) => {
    const el = document.createElement("article");
    el.dataset.idx = String(idx);
    if (m.role === "user") {
      el.className = "msg msg--user";
      if ((m.images || []).length) {
        const tr = document.createElement("div");
        tr.className = "thumbs";
        for (const img of m.images) {
          const im = document.createElement("img");
          im.src = img.url;
          im.alt = img.name || "imagen";
          im.onclick = () => { $("lightbox-img").src = img.url; $("lightbox").showModal(); };
          tr.appendChild(im);
        }
        el.appendChild(tr);
      }
      if ((m.files || []).length) {
        const fr = document.createElement("div");
        fr.className = "msg-files";
        for (const f of m.files) {
          const sp = document.createElement("span");
          sp.className = "file-pill";
          sp.textContent = f.name;
          fr.appendChild(sp);
        }
        el.appendChild(fr);
      }
      if (m.text) {
        const b = document.createElement("div");
        b.className = "bubble";
        b.textContent = m.text;
        el.appendChild(b);
      }
      const acts = document.createElement("div");
      acts.className = "msg-user-acts";
      acts.innerHTML = `<button type="button" class="msg-act-btn" data-copy-user aria-label="${esc(t("msg.copy_user"))}" data-tip="${esc(t("msg.copy_user"))}">`
        + '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><rect x="6.5" y="5.5" width="9" height="11" rx="2"/><path d="M4.5 13.5v-8a2 2 0 0 1 2-2h6"/></svg></button>'
        + `<button type="button" class="msg-act-btn" data-rewind aria-label="${esc(t("msg.rewind"))}" data-tip="${esc(t("msg.rewind"))}" data-tip-sub="${esc(t("msg.rewind_sub"))}">`
        + '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M4.5 13.5 3.5 16.5l3-1 8.8-8.8a1.5 1.5 0 0 0-2.1-2.1L4.5 13.5Z"/><path d="m11.8 6.2 2.1 2.1"/></svg></button>';
      el.appendChild(acts);
    } else {
      el.className = "msg msg--assistant";
      const j = chatJob(chat);
      paintAssistant(el, m, Boolean(j && j.msg === m));
    }
    box.appendChild(el);
  });
  $("welcome").hidden = chat.messages.length > 0;
  paintSessionBar();
  scrollDown();
  renderList();
}

function saveChat(target = chat) {
  if (!target || !target.messages.length) return;
  target.time = Date.now();
  if (!chats.includes(target)) chats.unshift(target);
  chats.sort((a, b) => (b.time || 0) - (a.time || 0));
  store.put(target);
  if (target === chat) pref.set("open", target.id);
  renderList();
  if (chatCatAuto && target.messages.length >= 2 && !target.category && !target._catPending) {
    target._catPending = true;
    catalogChats([target], true);
  }
}

function selectChat(c) {
  chat = c;
  pref.set("open", c.id);
  if (activeView !== "chat") setView("chat");
  else closeMobileRail();
  renderChat();
  syncComposerBusy();
  refreshContextExact(true);
  $("input").focus();
}

function removeChat(c) {
  if (chatJob(c)) { toast(t("toast.busy_delete")); return; }
  chats = chats.filter((x) => x !== c);
  store.del(c.id);
  if (c === chat) selectChat(chats[0] || newChatObj());
  else renderList();
}

function exportChatMd() {
  if (!chat || !chat.messages.length) { toast(t("toast.no_export")); return; }
  const md = chat.messages.map((m) => `## ${m.role === "user" ? t("common.user") : "LITOR"}\n\n${m.text || ""}\n`).join("\n");
  const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${chatTitle(chat).replace(/[^\w-]+/g, "_").slice(0, 32) || "chat"}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

async function importChatMd(file) {
  if (!file) return;
  const txt = await file.text();
  const c = newChatObj();
  c.messages.push({ role: "user", text: txt.slice(0, 64000), time: Date.now() });
  chat = c;
  if (activeView !== "chat") setView("chat");
  saveChat();
  renderChat();
  toast(t("toast.imported"));
}

function runtimeDirty() {
  if (!runtime) return false;
  return draft.model !== runtime.model
    || draft.profile !== runtime.profile
    || Number(draft.ctx) !== Number(runtime.ctx)
    || Number(draft.parallel || 1) !== Number(runtime.parallel || 1)
    || Boolean(draft.turbo) !== Boolean(runtime.turbo)
    || String(draft.kv_mode || "q8") !== String(runtime.kv_mode || "q8");
}

function renderRuntimeWidgets(modelBox, tierBox, ctxBox, parBox, applyBtn, countEl, profEl, ctxEl, parEl) {
  if (!runtime || !modelBox) return;
  const list = runtime.models || [];
  const validN = list.filter((m) => !m.why).length;
  if (countEl) countEl.textContent = countEl.id === "p-models-n" ? t("runtime.compatible", { n: validN }) : String(validN);
  modelBox.innerHTML = "";
  for (const m of list) {
    const isEmbed = m.kind === "embed" || m.arch === "mistral_contrastive";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "model-opt"
      + ((!isEmbed && draft.model === m.id) || (isEmbed && m.embed_loaded) ? " is-selected" : "")
      + (isEmbed ? " model-opt--embed" : "")
      + (m.why ? " is-disabled" : "");
    btn.disabled = Boolean(m.why);
    const szTxt = m.size < (1 << 30) ? `${Math.round(m.size / 1048576)} MB` : `${fmt(m.size / (1 << 30), 1)} GB`;
    const tagTxt = isEmbed ? `EMBED · ${quantBadge(m.file)}` : quantBadge(m.file);
    const subTxt = m.why ? esc(m.why) : (isEmbed
      ? `${szTxt} · Multimodal 1024d · ${m.embed_loaded ? t("runtime.embed_active") : t("runtime.embed_open")}`
      : szTxt);
    btn.innerHTML = `<div class="model-opt__top"><span class="model-opt__name" title="${esc(m.file)}">${esc(m.id)}</span>`
      + `<span class="model-opt__tag${isEmbed ? " model-opt__tag--embed" : ""}">${esc(tagTxt)}</span></div>`
      + `<div class="model-opt__sub">${subTxt}</div>`;
    if (!m.why) {
      btn.onclick = () => {
        if (isEmbed) {
          openEmbedModel(m.id, !m.embed_loaded);
          return;
        }
        draft.model = m.id;
        if ((m.arch || "") !== (runtime.arch || "")) draft.ctx = null;
        renderAllRuntime();
      };
    }
    modelBox.appendChild(btn);
  }
  tierBox.innerHTML = "";
  for (const p of (runtime.profiles || [])) {
    const pLabel = t(`profile.${p.id}.label`);
    const pTag = t(`profile.${p.id}.tag`);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tier-opt" + (draft.profile === p.id ? " is-selected" : "");
    btn.innerHTML = `<div class="tier-opt__top"><span class="tier-opt__title">${esc(pLabel !== `profile.${p.id}.label` ? pLabel : p.label)}</span><span class="tier-opt__pct">${p.pct}%</span></div>`
      + `<div class="tier-opt__desc">${esc(pTag !== `profile.${p.id}.tag` ? pTag : p.tag)} · ${esc(t("runtime.reserve", { mib: p.vram_reserve_mib }))}</div>`;
    btn.onclick = () => {
      draft.profile = p.id;
      draft.ctx = p.default_ctx;
      renderAllRuntime();
    };
    tierBox.appendChild(btn);
  }
  const activeP = (runtime.profiles || []).find((p) => p.id === draft.profile);
  if (profEl) {
    const k = profEl.id === "qd-prof-pct" ? "runtime.gpu_short" : "runtime.gpu_reserve";
    profEl.textContent = activeP ? t(k, { pct: activeP.pct, mib: activeP.vram_reserve_mib }) : "-";
  }
  const archCtx = draftModelArch();
  const ctxList = archCtx === "qwen4exp"
    ? (runtime.qwen4_contexts || [32768, 65536, 131072, 262144, 524288, 1048576])
    : (runtime.contexts || [32768, 65536, 131072, 262144]);
  ctxBox.innerHTML = "";
  for (const c of ctxList) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ctx-opt" + (Number(draft.ctx) === c ? " is-selected" : "");
    btn.textContent = fmtCtx(c);
    btn.onclick = () => { draft.ctx = c; renderAllRuntime(); };
    ctxBox.appendChild(btn);
  }
  if (ctxEl) ctxEl.textContent = fmtCtx(draft.ctx || runtime.ctx || 0);
  if (parBox) {
    parBox.innerHTML = "";
    const curPar = Number(draft.parallel || runtime.parallel || 1);
    for (const n of (runtime.parallels || [1, 2, 4, 8])) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ctx-opt" + (curPar === n ? " is-selected" : "");
      btn.textContent = `${n}×`;
      btn.onclick = () => { draft.parallel = n; renderAllRuntime(); };
      parBox.appendChild(btn);
    }
    if (parEl) parEl.textContent = curPar > 1 ? t("runtime.slots", { n: curPar }) : t("runtime.solo");
  }
  if (applyBtn) applyBtn.disabled = !runtimeDirty() || anyBusy();
}

function renderModelDirs() {
  const md = (runtime && runtime.model_dirs) || { custom: [], auto: [] };
  const custom = md.custom || [];
  const auto = md.auto || [];
  const cBox = $("p-dirs-custom");
  if (cBox) {
    cBox.textContent = "";
    if (!custom.length) {
      const p = document.createElement("div");
      p.className = "muted";
      p.style.fontSize = "12px";
      p.textContent = t("dirs.custom_empty");
      cBox.appendChild(p);
    } else {
      for (const item of custom) {
        const row = document.createElement("div");
        row.className = "dir-chip";
        const sp = document.createElement("span");
        sp.className = "dir-chip__path mono";
        sp.title = item.path;
        sp.textContent = item.path;
        row.appendChild(sp);
        if (!item.exists) {
          const miss = document.createElement("span");
          miss.className = "dir-chip__miss";
          miss.textContent = t("dirs.missing");
          row.appendChild(miss);
        }
        const rm = document.createElement("button");
        rm.type = "button";
        rm.className = "btn-icon btn-icon--sm";
        rm.setAttribute("aria-label", t("common.remove"));
        rm.textContent = "×";
        rm.onclick = () => mutateModelDirs("remove", item.path);
        row.appendChild(rm);
        cBox.appendChild(row);
      }
    }
  }
  const sum = $("p-dirs-auto-sum");
  if (sum) sum.textContent = t("dirs.auto_summary", { n: auto.length });
  const aBox = $("p-dirs-auto");
  if (aBox) {
    aBox.textContent = "";
    for (const item of auto) {
      const row = document.createElement("div");
      row.className = "dir-auto-row";
      const src = document.createElement("span");
      src.className = "dir-auto-row__src";
      src.textContent = item.source || "";
      const p = document.createElement("span");
      p.className = "dir-auto-row__path";
      p.title = item.path;
      p.textContent = item.path;
      row.append(src, p);
      aBox.appendChild(row);
    }
  }
}

async function mutateModelDirs(action, path = "") {
  try {
    const body = action === "rescan" ? { action: "rescan" } : { action, path };
    const r = await fetch("api/model-dirs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    if (runtime) {
      runtime.model_dirs = { custom: j.custom || [], auto: j.auto || [] };
      if (Array.isArray(j.models)) runtime.models = j.models;
    }
    const validN = (j.models || []).filter((m) => !m.why).length;
    if (action === "add") {
      if ($("p-dir-in")) $("p-dir-in").value = "";
      toast(t("dirs.added", { n: validN }));
    } else if (action === "remove") {
      toast(t("dirs.removed"));
    } else {
      toast(t("dirs.rescanned", { n: validN }));
    }
    paintTopBar();
    renderAllRuntime();
    if (hubMode === "local") renderHubLocalList();
  } catch (e) {
    toast(t("dirs.err", { msg: e.message }), 5000);
  }
}

function draftModelArch() {
  if (!runtime) return "";
  const m = (runtime.models || []).find((x) => x.id === draft.model);
  return (m && m.arch) || runtime.arch || "";
}

function renderKvBoxes(box, lbl, wrap) {
  if (!box || !runtime) return;
  const arch = draftModelArch();
  const hide = arch === "lfm2" || arch === "lfm2moe";
  if (wrap) wrap.hidden = hide;
  if (hide) return;
  const cur = String(draft.kv_mode || runtime.kv_mode || "q8");
  if (lbl) lbl.textContent = cur === "q4" ? (arch === "qwen4exp" ? "Q4 (1M)" : (arch === "qwen35" ? "Q4 (256K)" : "Q4 (Full)")) : "Q8 (Lossless)";
  box.innerHTML = "";
  const opts = [
    { id: "q8", title: t("kv.q8"), sub: t("kv.q8_sub") },
    { id: "q4", title: t("kv.q4"), sub: t("kv.q4_sub") },
  ];
  for (const o of opts) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "kv-opt" + (cur === o.id ? " is-selected" : "");
    btn.innerHTML = `<span class="kv-opt__title">${esc(o.title)}</span><span class="kv-opt__sub">${esc(o.sub)}</span>`;
    btn.onclick = () => { draft.kv_mode = o.id; renderAllRuntime(); };
    box.appendChild(btn);
  }
}

function renderAllRuntime() {
  const turboOn = Boolean(draft.turbo);
  if ($("qd-turbo")) $("qd-turbo").checked = turboOn;
  if ($("p-turbo")) $("p-turbo").checked = turboOn;
  if ($("qd-turbo-warn")) $("qd-turbo-warn").hidden = !turboOn;
  if ($("p-turbo-warn")) $("p-turbo-warn").hidden = !turboOn;
  renderKvBoxes($("qd-kv"), $("qd-kv-lbl"), $("qd-kv-wrap"));
  renderKvBoxes($("p-kv"), $("p-kv-lbl"), $("p-kv-wrap"));
  renderRuntimeWidgets($("qd-models"), $("qd-tiers"), $("qd-ctx"), $("qd-par"), $("qd-apply"), $("qd-models-n"), $("qd-prof-pct"), $("qd-ctx-lbl"), $("qd-par-lbl"));
  renderRuntimeWidgets($("p-models"), $("p-tiers"), $("p-ctx"), $("p-par"), $("p-apply"), $("p-models-n"), $("p-prof-note"), $("p-ctx-lbl"), $("p-par-lbl"));
  renderModelDirs();
  const loaded = Boolean(runtime && runtime.loaded);
  const busy = anyBusy();
  if ($("qd-unload")) $("qd-unload").disabled = !loaded || busy;
  if ($("qd-load")) $("qd-load").disabled = loaded || busy;
  if ($("p-unload-btn")) $("p-unload-btn").disabled = !loaded || busy;
  if ($("p-load-btn")) $("p-load-btn").disabled = loaded || busy;
  $("p-runtime-status").textContent = runtimeDirty() ? t("runtime.pending") : t("runtime.synced");
  syncSamplingInputs();
}

function paintTopBar() {
  const dot = $("status-dot");
  if (anyBusy()) {
    dot.dataset.state = "busy";
  } else if (!runtime) {
    dot.dataset.state = "down";
    $("top-model-name").textContent = t("top.offline");
    $("top-model-quant").hidden = true;
    $("top-tier-ctx").textContent = t("top.open_bat");
    return;
  } else if (!runtime.loaded) {
    dot.dataset.state = "wait";
  } else {
    dot.dataset.state = "ok";
  }
  const curModel = (runtime.models || []).find((m) => m.id === runtime.model);
  const pObj = (runtime.profiles || []).find((p) => p.id === runtime.profile);
  const pKey = pObj ? `profile.${pObj.id}.label` : "";
  const pLbl = pKey && t(pKey) !== pKey ? t(pKey) : (pObj ? pObj.label : runtime.profile);
  const topName = shortModelName(runtime.model, curModel ? curModel.file : "");
  $("top-model-name").textContent = topName || "LITOR";
  $("top-model-name").title = runtime.model || "";
  const q = quantBadge(curModel ? curModel.file : runtime.model);
  $("top-model-quant").textContent = q;
  $("top-model-quant").hidden = q === "GGUF";
  const parTag = Number(runtime.parallel || 1) > 1 ? ` · ${runtime.parallel}×` : "";
  const kvTag = runtime.kv_mode === "q4" ? " · KV4" : "";
  const turboTag = runtime.turbo ? ` · ${t("turbo.top_tag")}` : "";
  $("top-tier-ctx").textContent = runtime.loaded
    ? `${pLbl} · ${fmtCtx(runtime.ctx || 0)}${parTag}${kvTag}${turboTag}`
    : t("top.unloaded");
  paintComposerModel();
}

function shortModelName(id, file) {
  const raw = String(id || "LITOR");
  const q = quantBadge(file || raw);
  let name = raw;
  if (q !== "GGUF") {
    name = name.replace(new RegExp(`[-_]?${q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`, "i"), "");
  }
  return name || raw;
}

function closePopovers(exceptId = null) {
  for (const id of POPOVERS) {
    if (id !== exceptId && $(id)) $(id).hidden = true;
  }
  if ($("model-pick-btn")) $("model-pick-btn").setAttribute("aria-expanded", String(exceptId === "model-pop"));
  if ($("effort-pick-btn")) $("effort-pick-btn").setAttribute("aria-expanded", String(exceptId === "effort-pop"));
  if ($("web-cfg-btn")) $("web-cfg-btn").setAttribute("aria-expanded", String(exceptId === "search-pop"));
  if ($("ctx-meter-btn")) $("ctx-meter-btn").setAttribute("aria-expanded", String(exceptId === "ctx-pop"));
}

function togglePopover(id) {
  const el = $(id);
  if (!el) return;
  const opening = el.hidden;
  closePopovers(opening ? id : null);
  el.hidden = !opening;
  if (opening) {
    if (id === "model-pop") paintComposerModel();
    else if (id === "search-pop") renderSearchPop();
    else if (id === "ctx-pop") refreshContextExact(true);
  }
}

function syncEffortUI() {
  const k = `effort.${effort}`;
  const lbl = t(k) !== k ? t(k) : (EFFORT_LABELS[effort] || "Medium");
  if ($("composer-effort-lbl")) $("composer-effort-lbl").textContent = lbl;
  if ($("pop-effort-cur")) $("pop-effort-cur").textContent = lbl;
  if ($("dock-effort-bars")) $("dock-effort-bars").dataset.level = effort;
  if ($("effort-list")) {
    $("effort-list").querySelectorAll(".effort-opt").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.effort === effort);
    });
  }
}

function paintComposerModel() {
  const icon = $("dock-model-icon");
  const nameEl = $("composer-model-name");
  const qEl = $("composer-model-quant");
  if (!nameEl) return;
  if (!runtime) {
    if (icon) icon.dataset.state = "down";
    nameEl.textContent = t("top.offline");
    if (qEl) qEl.hidden = true;
    return;
  }
  if (icon) icon.dataset.state = anyBusy() ? "busy" : (runtime.loaded ? "ok" : "wait");
  const list = runtime.models || [];
  const curModel = list.find((m) => m.id === runtime.model);
  const q = quantBadge(curModel ? curModel.file : runtime.model);
  nameEl.textContent = shortModelName(runtime.model, curModel ? curModel.file : "");
  nameEl.title = runtime.model || "";
  if (qEl) {
    qEl.textContent = q;
    qEl.hidden = q === "GGUF";
  }
  const box = $("pop-model-list");
  if (!box) return;
  const validN = list.filter((m) => !m.why).length;
  if ($("pop-models-n")) $("pop-models-n").textContent = t("pop.models_n", { n: validN });
  box.innerHTML = "";
  for (const m of list) {
    const isEmbed = m.kind === "embed" || m.arch === "mistral_contrastive";
    const btn = document.createElement("button");
    btn.type = "button";
    const active = isEmbed ? Boolean(m.embed_loaded) : m.id === runtime.model;
    btn.className = "model-pop__item" + (active ? " is-active" : "");
    btn.disabled = Boolean(m.why);
    const mq = quantBadge(m.file);
    const szTxt = m.size < (1 << 30) ? `${Math.round(m.size / 1048576)} MB` : `${fmt(m.size / (1 << 30), 1)} GB`;
    const tagTxt = isEmbed ? `EMBED · ${mq}` : mq;
    const subTxt = m.why ? esc(m.why) : (isEmbed
      ? `${szTxt} · Embeddings 1024d · ${m.embed_loaded ? t("common.active") : t("common.open")}`
      : `${szTxt}${active ? (runtime.loaded ? ` · ${t("common.active")}` : ` · ${t("common.unloaded")}`) : ""}`);
    btn.innerHTML = `<div class="model-pop__top"><span class="model-pop__name" title="${esc(m.file)}">${esc(shortModelName(m.id, m.file))}</span>`
      + `<span class="model-opt__tag${isEmbed ? " model-opt__tag--embed" : ""}">${esc(tagTxt)}</span></div>`
      + `<div class="model-pop__sub">${subTxt}</div>`;
    if (!m.why) {
      btn.onclick = () => {
        closePopovers();
        if (isEmbed) {
          openEmbedModel(m.id, !m.embed_loaded);
          return;
        }
        if (m.id === runtime.model && runtime.loaded) return;
        if (anyBusy()) { toast(t("toast.busy_switch")); return; }
        draft.model = m.id;
        if ((m.arch || "") !== (runtime.arch || "")) draft.ctx = null;
        renderAllRuntime();
        applyRuntime();
      };
    }
    box.appendChild(btn);
  }
}

function syncWebSearchUI() {
  if ($("web-pill")) $("web-pill").classList.toggle("is-on", webSearchOn);
  if ($("web-btn")) $("web-btn").setAttribute("aria-pressed", String(webSearchOn));
  if ($("web-prov-tag")) $("web-prov-tag").textContent = PROV_SHORT[searchCfg.provider] || "Auto";
}

async function fetchSearchConfig() {
  try {
    const r = await fetch("api/search/config", { cache: "no-store" });
    if (!r.ok) return;
    searchCfg = await r.json();
    syncWebSearchUI();
    renderSearchPop();
  } catch {}
}

function renderSearchPop() {
  const box = $("search-provs");
  if (!box) return;
  const provs = searchCfg.providers || [];
  box.innerHTML = "";
  for (const p of provs) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sprov-opt" + (searchCfg.provider === p.id ? " is-active" : "");
    const ready = !p.needs_key && !p.needs_url
      || (p.id === "brave" && searchCfg.has_brave_key)
      || (p.id === "tavily" && searchCfg.has_tavily_key)
      || (p.id === "searxng" && Boolean(searchCfg.searxng_url));
    const badge = ready ? t("web.ready") : (p.needs_url ? "URL" : "API key");
    btn.innerHTML = `<div class="sprov-opt__top"><span>${esc(p.label)}</span><span class="sprov-opt__badge${ready ? " is-ready" : ""}">${esc(badge)}</span></div>`
      + `<div class="sprov-opt__desc">${esc(p.desc)}</div>`;
    btn.onclick = async () => {
      searchCfg.provider = p.id;
      syncWebSearchUI();
      renderSearchPop();
      await saveSearchConfig(false);
    };
    box.appendChild(btn);
  }
  if ($("ws-fetch")) $("ws-fetch").checked = Boolean(searchCfg.fetch_pages);
  if ($("ws-max")) $("ws-max").value = String(searchCfg.max_results || 5);
  if ($("ws-brave-st")) $("ws-brave-st").textContent = searchCfg.has_brave_key ? t("web.key_saved", { masked: searchCfg.brave_key_masked }) : t("web.key_optional");
  if ($("ws-tavily-st")) $("ws-tavily-st").textContent = searchCfg.has_tavily_key ? t("web.key_saved", { masked: searchCfg.tavily_key_masked }) : t("web.key_optional");
  if ($("ws-searx-url") && document.activeElement !== $("ws-searx-url")) $("ws-searx-url").value = searchCfg.searxng_url || "";
}

async function saveSearchConfig(showToast = true) {
  const payload = {
    provider: searchCfg.provider,
    fetch_pages: $("ws-fetch") ? $("ws-fetch").checked : searchCfg.fetch_pages,
    max_results: $("ws-max") ? Number($("ws-max").value) : searchCfg.max_results,
    searxng_url: $("ws-searx-url") ? $("ws-searx-url").value.trim() : searchCfg.searxng_url,
  };
  const bk = $("ws-brave-key") ? $("ws-brave-key").value.trim() : "";
  const tk = $("ws-tavily-key") ? $("ws-tavily-key").value.trim() : "";
  if (bk) payload.brave_api_key = bk;
  if (tk) payload.tavily_api_key = tk;
  try {
    const r = await fetch("api/search/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    searchCfg = await r.json();
    if ($("ws-brave-key")) $("ws-brave-key").value = "";
    if ($("ws-tavily-key")) $("ws-tavily-key").value = "";
    syncWebSearchUI();
    renderSearchPop();
    if (showToast) toast(t("web.saved_toast", { prov: PROV_SHORT[searchCfg.provider] || searchCfg.provider }));
  } catch (e) {
    if (showToast) toast(t("web.save_err", { msg: e.message }));
  }
}

async function testWebSearch() {
  const out = $("search-test-out");
  if (out) out.textContent = t("web.testing");
  try {
    const r = await fetch("api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: "Python 3.13 release", provider: searchCfg.provider, max_results: 3, fetch_pages: false }),
    });
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    const n = (j.results || []).length;
    const used = (j.used || [j.provider]).join(", ");
    if (out) {
      out.textContent = n
        ? t("web.test_ok", { n, used, ms: j.elapsed_ms })
        : (j.error || j.note || t("web.test_zero"));
    }
  } catch (e) {
    if (out) out.textContent = "Error: " + e.message;
  }
}

function draftPayload() {
  let txt = ($("input") ? $("input").value : "").trim();
  const files = attachments.filter((a) => a.kind === "text");
  if (files.length) {
    txt = (txt + files.map((f) => `\n\n--- ${f.name} ---\n\`\`\`\n${f.content}\n\`\`\``).join("")).trim();
  }
  const imgs = attachments.filter((a) => a.kind === "image").length;
  return { txt, imgs };
}

function paintContextMeter(info) {
  if (!info) return;
  ctxInfo = info;
  const maxCtx = Math.max(1, Number(info.max_context || activeMaxCtx()));
  const tot = Math.max(0, Number(info.total_tokens || 0));
  const pct = Math.min(100, Number(info.pct != null ? info.pct : Math.round((tot / maxCtx) * 1000) / 10));
  const tone = ctxTone(pct);
  const pctTxt = pct >= 10 || pct === 0 ? `${Math.round(pct)}%` : `${fmt(pct, 1)}%`;
  const shortPair = `${fmtK(tot)} / ${fmtCtx(maxCtx)}`;

  if ($("ctx-meter-btn")) $("ctx-meter-btn").dataset.tone = tone;
  if ($("ctx-pill-val")) $("ctx-pill-val").textContent = shortPair;
  if ($("ctx-pill-pct")) $("ctx-pill-pct").textContent = pctTxt;
  if ($("ctx-ring-arc")) {
    const arc = (Math.min(100, pct) / 100) * RING_CIRC;
    $("ctx-ring-arc").setAttribute("stroke-dasharray", `${arc.toFixed(2)} ${RING_CIRC.toFixed(2)}`);
  }
  if ($("session-ctx-btn")) $("session-ctx-btn").dataset.tone = tone;
  if ($("session-ctx-val")) $("session-ctx-val").textContent = shortPair;
  if ($("session-ctx-pct")) $("session-ctx-pct").textContent = pctTxt;

  const sysT = Number(info.system_tokens || 0);
  const usrT = Number(info.user_tokens || 0);
  const asstT = Number(info.assistant_tokens || 0);
  const drfT = Number(info.draft_tokens || 0);
  const cchT = Number(info.cached_tokens || 0);
  const freeT = Math.max(0, Number(info.free_tokens != null ? info.free_tokens : (maxCtx - tot)));

  if ($("ctx-pop-mode")) $("ctx-pop-mode").textContent = info.exact ? t("pop.ctx.exact") : t("pop.ctx.estimated");
  if ($("ctx-pop-pct")) $("ctx-pop-pct").textContent = `${fmt(pct, 1)}%`;
  if ($("ctx-pop-sub")) $("ctx-pop-sub").textContent = t("pop.ctx.sub", { tot: fmt(tot), max: fmt(maxCtx), free: fmt(freeT) });
  const wPct = (v) => `${Math.min(100, (v / maxCtx) * 100).toFixed(2)}%`;
  if ($("ctx-bar-sys")) $("ctx-bar-sys").style.width = wPct(sysT);
  if ($("ctx-bar-user")) $("ctx-bar-user").style.width = wPct(usrT);
  if ($("ctx-bar-asst")) $("ctx-bar-asst").style.width = wPct(asstT);
  if ($("ctx-bar-draft")) $("ctx-bar-draft").style.width = wPct(drfT);
  if ($("ctx-r-sys")) $("ctx-r-sys").textContent = `${fmt(sysT)} tok`;
  if ($("ctx-r-user")) $("ctx-r-user").textContent = `${fmt(usrT)} tok`;
  if ($("ctx-r-asst")) $("ctx-r-asst").textContent = `${fmt(asstT)} tok`;
  if ($("ctx-row-draft")) $("ctx-row-draft").hidden = drfT <= 0;
  if ($("ctx-r-draft")) $("ctx-r-draft").textContent = `+${fmt(drfT)} tok`;
  if ($("ctx-row-cache")) $("ctx-row-cache").hidden = cchT <= 0;
  if ($("ctx-r-cache")) {
    const hTok = Math.max(1, Number(info.history_tokens || tot));
    const hit = Math.min(100, Math.round((cchT / hTok) * 100));
    $("ctx-r-cache").textContent = `${fmt(cchT)} tok (${hit}%)`;
  }
  if ($("ctx-r-free")) $("ctx-r-free").textContent = `${fmt(freeT)} tok (${Math.max(0, Math.round(100 - pct))}%)`;
  const turns = chat ? (chat.messages || []).filter((x) => x.role === "user").length : 0;
  if ($("ctx-pop-meta")) {
    const mLbl = runtime ? shortModelName(runtime.model, "") : "LITOR";
    $("ctx-pop-meta").textContent = `${turns} ${turns === 1 ? t("pop.ctx.turn") : t("pop.ctx.turns")} · ${mLbl}`;
  }
}

function refreshContextExact(immediate = false) {
  if (!chat) return;
  const est = estimateChatTokens(chat);
  const dp = draftPayload();
  const estDraft = (dp.txt ? Math.ceil(dp.txt.length / 3.7) : 0) + dp.imgs * 256;
  const maxCtx = activeMaxCtx();
  const estTot = est.total + estDraft;
  paintContextMeter({
    max_context: maxCtx,
    total_tokens: estTot,
    history_tokens: est.total,
    system_tokens: est.system || 0,
    user_tokens: est.user || 0,
    assistant_tokens: est.assistant || 0,
    draft_tokens: estDraft,
    cached_tokens: est.cached || 0,
    free_tokens: Math.max(0, maxCtx - estTot),
    pct: maxCtx ? Math.round((estTot / maxCtx) * 1000) / 10 : 0,
    exact: false,
  });
  clearTimeout(ctxTimer);
  const run = async () => {
    const target = chat;
    if (!target || !runtime) return;
    const seq = ++ctxReqSeq;
    const dNow = draftPayload();
    try {
      const r = await fetch("api/context", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          chat_id: target.id,
          messages: apiMessages(target),
          draft: dNow.txt,
          draft_images: dNow.imgs,
          effort,
        }),
      });
      if (!r.ok || seq !== ctxReqSeq || chat !== target) return;
      const info = await r.json();
      target.ctx = {
        total: info.history_tokens,
        system: info.system_tokens,
        user: info.user_tokens,
        assistant: info.assistant_tokens,
        cached: info.cached_tokens,
        max: info.max_context,
        exact: true,
        updatedAt: Date.now(),
      };
      if (target.messages && target.messages.length) store.put(target);
      paintContextMeter(info);
      renderList();
    } catch {}
  };
  if (immediate) run();
  else ctxTimer = setTimeout(run, 260);
}

function renderPanel() {
  if (!panelData) return;
  const m = panelData.metrics || {};
  const eng = m.engine || {};
  const live = m.live || {};
  const hw = m.hardware || {};
  const hs = m.hardware_static || {};
  const hist = m.history || {};
  const reqs = m.requests || [];
  const cc = m.conversation_cache || {};
  const st = panelData.status || {};

  const stateMap = {
    idle: [t("panel.state.idle"), "ok"],
    reading: [t("panel.state.reading"), "busy"],
    generating: [t("panel.state.generating"), "busy"],
    unloaded: [t("panel.state.unloaded"), "wait"],
  };
  const [stLabel, stDot] = stateMap[live.state] || [t("panel.state.ready"), "ok"];
  $("p-state-text").textContent = stLabel;
  $("p-state-dot").dataset.state = stDot;
  $("p-uptime").textContent = fmtUptime(st.uptime_s);
  const curM = (runtime?.models || []).find((x) => x.id === (runtime?.model || eng.model));
  $("p-model-title").textContent = eng.model || runtime?.model || "LITOR";
  $("p-quant-pill").textContent = quantBadge(curM ? curM.file : eng.model);

  if (live.state === "reading" && live.prompt_total) {
    const pct = Math.min(100, Math.round(((live.prompt_read || 0) / live.prompt_total) * 100));
    $("p-activity").textContent = t("panel.act.reading", { read: fmt(live.prompt_read || 0), total: fmt(live.prompt_total), pct });
    $("p-progress-bar").style.width = pct + "%";
  } else if (live.state === "generating") {
    $("p-activity").textContent = t("panel.act.generating", { gen: fmt(live.generated || 0), tps: fmt(live.tok_s || 0, 1), secs: fmt(live.elapsed_s || 0, 1) });
    $("p-progress-bar").style.width = "100%";
  } else {
    $("p-activity").textContent = runtime?.loaded
      ? t("panel.act.resident", { ctx: fmtCtx(eng.max_context || runtime?.ctx || 0) })
      : t("panel.act.unloaded");
    $("p-progress-bar").style.width = "0%";
  }

  const decSt = m.decode_stats || {};
  const ppSt = m.prefill_stats || {};
  const lastTps = reqs.length && reqs[0].decode_tok_s ? reqs[0].decode_tok_s : 0;
  const curTps = live.tok_s || decSt.current || lastTps || 0;
  const fmtTps = (v) => (v != null && Number(v) > 0 ? `${fmt(v, 1)} t/s` : "-");
  $("kpi-tps").textContent = fmtTps(curTps);
  $("kpi-tps-sub").textContent = live.tok_s
    ? t("panel.kpi.live")
    : (decSt.count ? t("panel.kpi.turns", { n: decSt.count }) : t("panel.kpi.last_turn"));
  if ($("kpi-dec-avg")) $("kpi-dec-avg").textContent = fmtTps(decSt.avg);
  if ($("kpi-dec-min")) $("kpi-dec-min").textContent = fmtTps(decSt.min);
  if ($("kpi-dec-max")) $("kpi-dec-max").textContent = fmtTps(decSt.max);
  const decSeries = (hist.tok_s && hist.tok_s.some((x) => x > 0)) ? hist.tok_s : (decSt.series || []);
  drawSpark($("spark-tps"), decSeries, "#ea7c3c");

  const livePp = live.state === "reading" ? live.prefill_tok_s_mean : null;
  const curPp = livePp || ppSt.current || 0;
  if ($("kpi-pp")) $("kpi-pp").textContent = fmtTps(curPp);
  if ($("kpi-pp-sub")) {
    $("kpi-pp-sub").textContent = live.state === "reading"
      ? t("panel.kpi.live")
      : (ppSt.count ? t("panel.kpi.turns", { n: ppSt.count }) : t("panel.kpi.last_turn"));
  }
  if ($("kpi-pp-avg")) $("kpi-pp-avg").textContent = fmtTps(ppSt.avg);
  if ($("kpi-pp-min")) $("kpi-pp-min").textContent = fmtTps(ppSt.min);
  if ($("kpi-pp-max")) $("kpi-pp-max").textContent = fmtTps(ppSt.max);
  const ppHist = (hist.prefill_tok_s_mean && hist.prefill_tok_s_mean.some((x) => x > 0)) ? hist.prefill_tok_s_mean : (ppSt.series || []);
  if ($("spark-pp")) drawSpark($("spark-pp"), ppHist, "#4ca6e8");

  const gpuName = hs.gpu_name || "NVIDIA GPU";
  $("kpi-gpu-name").textContent = gpuName;
  $("kpi-gpu-util").textContent = hw.gpu_util != null ? `${Math.round(hw.gpu_util)}%` : "-";
  drawSpark($("spark-gpu"), hist.gpu_util, "#34c381", 100);

  const vUsed = hw.gpu_mem_used || 0;
  const vTot = hw.gpu_mem_total || ((hs.gpu_vram_total_mib || 0) * 1048576);
  const vPct = vTot ? Math.round((vUsed / vTot) * 100) : 0;
  $("kpi-vram").textContent = vTot ? `${fmt(vUsed / (1 << 30), 1)} / ${fmt(vTot / (1 << 30), 0)} GB` : "-";
  $("kpi-vram-pct").textContent = vTot ? `${vPct}%` : "-";
  drawSpark($("spark-vram"), (hist.gpu_mem_used || []).map((x) => (x ? x / (1 << 30) : 0)), "#4ca6e8", vTot ? vTot / (1 << 30) : 12);

  $("gpu-mini-name").textContent = gpuName;
  $("gpu-mini-temp").textContent = hw.gpu_temp != null ? `${Math.round(hw.gpu_temp)}°C` : "-";
  $("gpu-mini-bar").style.width = vPct + "%";
  $("gpu-mini-vram").textContent = vTot ? `VRAM ${fmt(vUsed / (1 << 30), 1)}/${fmt(vTot / (1 << 30), 0)}G` : "VRAM -";
  $("gpu-mini-tps").textContent = curTps ? `${fmt(curTps, 1)} t/s` : t("rail.ready");
  $("welcome-hw").textContent = t("welcome.hw_fmt", { gpu: gpuName, vram: vTot ? `${fmt(vTot / (1 << 30), 0)} GB VRAM · ` : "" });

  $("kpi-temp").textContent = hw.gpu_temp != null ? `${Math.round(hw.gpu_temp)} °C` : "-";
  $("kpi-power").textContent = hw.gpu_power != null ? `${Math.round(hw.gpu_power)} W` : "-";
  drawSpark($("spark-temp"), hist.gpu_temp, "#e5a93c", 90);

  const rUsed = hw.ram_used || 0;
  const rTot = hw.ram_total || 0;
  hubHwInfo = { vramBytes: vTot, ramBytes: rTot };
  updateHubHw();
  $("kpi-ram").textContent = rTot ? `${fmt(rUsed / (1 << 30), 1)} / ${fmt(rTot / (1 << 30), 0)} GB` : "-";
  $("kpi-cpu").textContent = hw.cpu != null ? `CPU ${Math.round(hw.cpu)}%` : "-";
  drawSpark($("spark-ram"), hist.cpu, "#b5becc", 100);

  $("kpi-pcie").textContent = hw.gpu_pcie_rx_mb != null ? `${fmt(hw.gpu_pcie_rx_mb, 0)} MB/s` : "-";
  $("kpi-pcie-link").textContent = hw.gpu_pcie_gen ? `Gen${hw.gpu_pcie_gen} ×${hw.gpu_pcie_width || "?"}` : "-";
  drawSpark($("spark-pcie"), hist.gpu_pcie_rx_mb, "#ea7c3c");

  const maxCtx = eng.max_context || runtime?.ctx || 1;
  const latest = reqs[0] || {};
  const lastPrompt = latest.prompt_tokens ?? latest.prompt ?? 0;
  const lastOut = latest.output_tokens ?? latest.generated ?? 0;
  const cached = live.state === "reading" || live.state === "generating"
    ? (live.reused || 0)
    : lastPrompt;
  const reading = live.state === "reading" ? Math.max(0, (live.prompt_read || 0) - cached) : 0;
  const answer = live.state === "generating" ? (live.generated || 0) : lastOut;
  const usedTot = Math.min(maxCtx, cached + reading + answer);
  const free = Math.max(0, maxCtx - usedTot);
  const pctCtx = Math.round((usedTot / maxCtx) * 100);

  $("p-ctx-cap").textContent = t("panel.ctx.max", { v: fmtCtx(maxCtx) });
  $("p-ctx-pct").textContent = `${pctCtx}%`;
  $("p-ctx-used").textContent = `${fmtK(usedTot)} / ${fmtCtx(maxCtx)}`;
  $("leg-cached").textContent = fmtK(cached);
  $("leg-read").textContent = fmtK(reading);
  $("leg-answer").textContent = fmtK(answer);
  $("leg-free").textContent = fmtK(free);

  const segC = (cached / maxCtx) * ARC_LEN;
  const segR = (reading / maxCtx) * ARC_LEN;
  const segA = (answer / maxCtx) * ARC_LEN;
  $("seg-cached").setAttribute("stroke-dasharray", `${segC.toFixed(1)} 351.9`);
  $("seg-cached").setAttribute("stroke-dashoffset", "0");
  $("seg-read").setAttribute("stroke-dasharray", `${segR.toFixed(1)} 351.9`);
  $("seg-read").setAttribute("stroke-dashoffset", `-${segC.toFixed(1)}`);
  $("seg-answer").setAttribute("stroke-dasharray", `${segA.toFixed(1)} 351.9`);
  $("seg-answer").setAttribute("stroke-dashoffset", `-${(segC + segR).toFixed(1)}`);

  const slots = eng.expert_slots || eng.resident_slots || eng.slots || 0;
  const slotsTot = eng.expert_total || eng.total_experts || 3072;
  const expGb = (eng.expert_mib || eng.cache_mib || 0) / 1024;
  const hitTxt = latest.hit_rate != null ? ` · ${Math.round(latest.hit_rate * 100)}% hit` : "";
  $("h-experts").textContent = slots
    ? `${fmt(slots)} / ${fmt(slotsTot)}${expGb ? ` · ${fmt(expGb, 1)} GB` : ""}${hitTxt}`
    : (runtime?.loaded ? t("panel.health.in_vram") : t("top.unloaded"));
  $("h-experts-bar").style.width = `${slots ? Math.min(100, Math.round((slots / slotsTot) * 100)) : (runtime?.loaded ? 100 : 0)}%`;

  const ramPct = rTot ? Math.round((rUsed / rTot) * 100) : 0;
  $("h-ram").textContent = rTot ? `${fmt(rUsed / (1 << 30), 1)} / ${fmt(rTot / (1 << 30), 0)} GB` : "-";
  $("h-ram-bar").style.width = ramPct + "%";

  const tempVal = hw.gpu_temp || 0;
  $("h-temp").textContent = tempVal ? `${Math.round(tempVal)} °C` : "-";
  $("h-temp-bar").style.width = `${Math.min(100, Math.round((tempVal / 90) * 100))}%`;

  const parked = cc.parked || 0;
  const parkCap = cc.slots || eng.conversation_cache_slots || 8;
  $("h-park").textContent = `${parked} / ${parkCap} (${t("panel.health.restored", { n: cc.restores || 0 })})`;
  $("h-park-bar").style.width = `${parkCap ? Math.min(100, Math.round((parked / parkCap) * 100)) : 0}%`;

  const baseOrigin = location.origin;
  $("api-openai").textContent = `${baseOrigin}/v1`;
  $("api-anthropic").textContent = baseOrigin;

  const kept = m.requests_kept || reqs.length;
  $("p-req-all").hidden = kept <= 12;
  $("p-req-all").textContent = showAllReqs ? t("panel.reqs.show_12") : t("panel.reqs.show_all_n", { n: kept });
  const tot = m.totals || {};
  const avgDec = tot.decode_ms > 0 ? (tot.output_tokens / (tot.decode_ms / 1000)) : 0;
  $("p-req-totals").textContent = tot.requests
    ? t("panel.reqs.totals", { reqs: fmt(tot.requests), toks: fmt(tot.output_tokens || 0), tps: fmt(avgDec, 1) })
    : t("panel.reqs.none");

  const tb = $("p-req-body");
  if (!reqs.length) {
    tb.innerHTML = `<tr><td colspan="9" class="muted">${esc(t("panel.reqs.empty"))}</td></tr>`;
  } else {
    tb.innerHTML = reqs.map((r) => {
      const ts = r.time ? new Date(r.time * 1000).toLocaleTimeString(localeTag()) : "-";
      const fin = r.finish || r.status || "stop";
      const stKey = fin === "stop" || fin === "length" || fin === "ok" || fin === "done"
        ? "done"
        : (fin === "cancel" || fin === "disconnect" || fin === "aborted" || fin === "closed" ? "closed" : "error");
      const stTxt = stKey === "done" ? t("panel.reqs.st_done") : stKey === "closed" ? t("panel.reqs.st_closed") : t("panel.reqs.st_err");
      const wrapPill = r.reasoning_recoveries ? '<span class="wrap-badge">Auto-wrap</span>' : "";
      const copyId = r.session_id || r.id || "";
      const idLbl = r.session_id ? r.session_id : (r.id ? `req:${r.id}` : "-");
      const pTok = r.prompt_tokens ?? r.prompt ?? 0;
      const rTok = r.reused ?? 0;
      const oTok = r.output_tokens ?? r.generated ?? 0;
      const readTok = r.prompt_read != null ? r.prompt_read : Math.max(0, pTok - rTok);
      const prefTps = r.prefill_tok_s || (r.prompt_ms > 0 && readTok > 0 ? readTok / (r.prompt_ms / 1000) : 0);
      const reusePct = pTok > 0 && rTok ? ` (${Math.round((rTok / pTok) * 100)}%)` : "";
      return `<tr>`
        + `<td class="mono muted">${esc(ts)}</td>`
        + `<td>${copyId ? `<button type="button" class="req-id-btn" data-copy-text="${esc(copyId)}" title="${esc(t("msg.copy_id", { id: copyId }))}">${esc(idLbl)}</button>` : "-"}</td>`
        + `<td><span class="req-badge" data-st="${stKey}">${stTxt}</span>${wrapPill}</td>`
        + `<td class="num">${fmt(pTok)}</td>`
        + `<td class="num">${fmt(rTok)}<span class="muted">${reusePct}</span></td>`
        + `<td class="num">${fmt(oTok)}</td>`
        + `<td class="num">${prefTps ? fmt(prefTps, 0) : "-"}</td>`
        + `<td class="num"><strong>${r.decode_tok_s ? fmt(r.decode_tok_s, 1) : "-"}</strong></td>`
        + `<td class="num muted">${r.duration_s != null ? `${fmt(r.duration_s, 1)} s` : "-"}</td>`
        + `</tr>`;
    }).join("");
  }
}

async function fetchPanel(syncDraft = false) {
  try {
    const r = await fetch(`api/panel${showAllReqs ? "?all=1" : ""}`, { cache: "no-store" });
    if (!r.ok) throw new Error("http");
    panelData = await r.json();
    runtime = panelData.runtime;
    if (panelData.update) {
      updateInfo = panelData.update;
      renderUpdateUI();
    }
    if (syncDraft || !draft.model) {
      draft = { model: runtime.model, profile: runtime.profile, ctx: runtime.ctx, parallel: runtime.parallel || 1, turbo: Boolean(runtime.turbo), kv_mode: runtime.kv_mode || "q8" };
    }
    paintTopBar();
    renderAllRuntime();
    renderPanel();
    if (ctxInfo && ctxInfo.max_context !== activeMaxCtx()) refreshContextExact(true);
  } catch {
    runtime = null;
    paintTopBar();
  }
}

async function applyRuntime() {
  if (anyBusy()) { toast(t("toast.busy_reload")); return; }
  for (const id of ["qd-apply", "p-apply"]) {
    const b = $(id);
    if (b) { b.disabled = true; b.textContent = t("drawer.applying"); }
  }
  $("status-dot").dataset.state = "wait";
  try {
    const payload = { model: draft.model, profile: draft.profile, parallel: Number(draft.parallel || 1), turbo: Boolean(draft.turbo), kv_mode: draft.kv_mode || "q8" };
    if (draft.ctx != null && Number(draft.ctx) >= 4096) payload.ctx = Number(draft.ctx);
    const r = await fetch("api/runtime", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    runtime = j;
    draft = { model: runtime.model, profile: runtime.profile, ctx: runtime.ctx, parallel: runtime.parallel || 1, turbo: Boolean(runtime.turbo), kv_mode: runtime.kv_mode || "q8" };
    toast(t("toast.engine_ready", {
      model: runtime.model,
      profile: runtime.profile,
      ctx: fmtCtx(runtime.ctx),
      par: runtime.parallel || 1,
      turbo: (runtime.kv_mode === "q4" ? " · KV4" : "") + (runtime.turbo ? ` · ${t("turbo.top_tag")}` : ""),
    }));
    await fetchPanel(true);
    refreshContextExact(true);
  } catch (e) {
    toast(t("toast.apply_fail", { msg: e.message }), 6500);
    await fetchPanel(true);
  } finally {
    for (const id of ["qd-apply", "p-apply"]) {
      const b = $(id);
      if (b) { b.textContent = t("drawer.apply"); b.disabled = !runtimeDirty(); }
    }
  }
}

async function unloadEngine() {
  const r = await fetch("unload", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  toast(r.ok ? t("toast.vram_freed") : t("toast.vram_fail"));
  fetchPanel(false);
}

async function loadEngine() {
  toast(t("toast.loading_gpu"));
  const r = await fetch("load", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  toast(r.ok ? t("toast.loaded") : t("toast.load_err"));
  fetchPanel(true);
}

function apiMessages(targetChat = chat, excludeMsg = null) {
  const out = [];
  if (sampling.system && sampling.system.trim()) {
    out.push({ role: "system", content: sampling.system.trim() });
  }
  for (const m of (targetChat ? targetChat.messages : [])) {
    if (excludeMsg && m === excludeMsg) continue;
    if (m.role === "user") {
      let txt = m.text || "";
      if ((m.files || []).length) {
        const blocks = m.files.map((f) => `\n\n--- ${f.name} ---\n\`\`\`\n${f.content}\n\`\`\``).join("");
        txt = (txt + blocks).trim();
      }
      const imgs = (m.images || []).filter((i) => i.url);
      out.push({
        role: "user",
        content: imgs.length
          ? [{ type: "text", text: txt }, ...imgs.map((i) => ({ type: "image_url", image_url: { url: i.url } }))]
          : txt,
      });
    } else {
      const o = { role: "assistant", content: m.text || "" };
      if (!m.text && m.reasoning) o.reasoning_content = m.reasoning;
      out.push(o);
    }
  }
  return out;
}

function syncComposerBusy() {
  const cur = chatJob(chat);
  const on = Boolean(cur);
  $("send-btn").hidden = on;
  $("stop-btn").hidden = !on;
  const any = anyBusy();
  $("live-speed").hidden = !any;
  if (cur && cur.rate) $("live-speed-val").textContent = fmt(cur.rate, 1);
  paintTopBar();
  renderAllRuntime();
}

function formatJobMeta(m, info) {
  const n = (info.usage && info.usage.completion_tokens) || info.pieces || 0;
  const rate = (info.timings && info.timings.predicted_per_second) || info.tok_s || 0;
  if (n) {
    m.meta = `${fmt(n)} tokens` + (rate ? ` · ${fmt(rate, 1)} tok/s` : "") + (m.stopped ? ` · ${t("msg.stopped")}` : "");
  } else if (m.stopped) {
    m.meta = t("msg.stopped_cap");
  }
}

function applyJobDone(c, m, info) {
  if (info.req_id) m.reqId = info.req_id;
  if (info.auto_wrap) m.autoWrap = true;
  if (info.search) m.search = info.search;
  if (info.usage) {
    const cached = (info.usage.prompt_tokens_details && info.usage.prompt_tokens_details.cached_tokens) || 0;
    m.usage = {
      prompt_tokens: Number(info.usage.prompt_tokens || 0),
      completion_tokens: Number(info.usage.completion_tokens || 0),
      total_tokens: Number(info.usage.total_tokens || ((info.usage.prompt_tokens || 0) + (info.usage.completion_tokens || 0))),
      cached_tokens: Number(cached),
    };
    c.ctx = {
      total: m.usage.total_tokens,
      cached: m.usage.cached_tokens,
      max: activeMaxCtx(),
      exact: true,
      updatedAt: Date.now(),
    };
  }
  if (info.think_secs != null && m.thinkSecs == null) m.thinkSecs = info.think_secs;
  if (info.status === "stopped") m.stopped = true;
  else if (info.status === "error" && info.error) m.error = info.error;
  delete m._thinkStart;
  delete m._promptProg;
  delete m.jobId;
  formatJobMeta(m, info);
  saveChat(c);
  if (chat === c) refreshContextExact(true);
}

async function stopChat(targetChat = chat) {
  const j = chatJob(targetChat);
  if (!j) return;
  j.stopRequested = true;
  try {
    await fetch(`api/jobs/${encodeURIComponent(j.jobId)}/stop`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
  } catch {}
}

async function attachJob(targetChat, m, jobId, initialSnap = null) {
  const c = targetChat;
  if (!c || !m || !jobId || activeJobs.has(c.id)) return;
  const ctrl = new AbortController();
  const job = { jobId, chatId: c.id, targetChat: c, msg: m, ctrl, rate: 0, stopRequested: false };
  activeJobs.set(c.id, job);
  m.jobId = jobId;
  syncComposerBusy();
  renderList();

  let raf = 0;
  let lastSave = performance.now();
  let lastInfo = initialSnap || {};
  if (initialSnap) {
    if (initialSnap.reasoning != null) m.reasoning = initialSnap.reasoning;
    if (initialSnap.content != null) m.text = initialSnap.content;
    if (initialSnap.search) m.search = initialSnap.search;
    if (initialSnap.req_id) m.reqId = initialSnap.req_id;
    if (initialSnap.auto_wrap) m.autoWrap = true;
    if (initialSnap.prompt_progress) m._promptProg = initialSnap.prompt_progress;
    if (initialSnap.think_secs != null) {
      if (m.text) m.thinkSecs = initialSnap.think_secs;
      else m._thinkStart = performance.now() - initialSnap.think_secs * 1000;
    }
    if (initialSnap.tok_s) job.rate = initialSnap.tok_s;
  }

  const findEl = () => {
    if (chat !== c) return null;
    const idx = c.messages.indexOf(m);
    if (idx < 0) return null;
    return $("chat").querySelector(`.msg[data-idx="${idx}"]`);
  };

  const paint = () => {
    raf = 0;
    if (chat !== c) return;
    const el = findEl();
    if (!el) return;
    const stick = nearBottom();
    paintAssistant(el, m, true);
    if (job.rate) $("live-speed-val").textContent = fmt(job.rate, 1);
    if (stick) scrollDown();
  };

  const tick = setInterval(() => {
    if (chat === c && m._thinkStart && !m.text && !raf) raf = requestAnimationFrame(paint);
  }, 250);

  let doneEv = null;
  let seq = 0;
  try {
    for (let attempt = 0; attempt < 3; attempt++) {
      if (unloading) break;
      const r = await fetch(`api/jobs/${encodeURIComponent(jobId)}/events?after=${seq}`, {
        cache: "no-store",
        signal: ctrl.signal,
      });
      if (!r.ok) {
        if (r.status === 404) break;
        throw new Error(`HTTP ${r.status}`);
      }
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") {
            if (!doneEv) doneEv = { ...lastInfo, status: job.stopRequested ? "stopped" : "done" };
            continue;
          }
          let ev;
          try { ev = JSON.parse(data); } catch { continue; }
          if (ev.seq) seq = ev.seq;
          if (ev.type === "snapshot") {
            lastInfo = ev;
            m.reasoning = ev.reasoning || "";
            m.text = ev.content || "";
            if (ev.search) m.search = ev.search;
            if (ev.req_id) m.reqId = ev.req_id;
            if (ev.auto_wrap) m.autoWrap = true;
            m._promptProg = ev.prompt_progress || null;
            if (ev.think_secs != null) {
              if (m.text) m.thinkSecs = ev.think_secs;
              else m._thinkStart = performance.now() - ev.think_secs * 1000;
            }
            if (ev.tok_s) job.rate = ev.tok_s;
            if (ev.status && ev.status !== "running") doneEv = ev;
          } else if (ev.type === "search") {
            if (ev.search) m.search = ev.search;
          } else if (ev.type === "delta") {
            lastInfo = ev;
            if (ev.req_id) m.reqId = ev.req_id;
            if (ev.auto_wrap) m.autoWrap = true;
            if (ev.pp) m._promptProg = ev.pp;
            if (ev.r) {
              if (!m._thinkStart && !m.text) m._thinkStart = performance.now();
              m.reasoning += ev.r;
            }
            if (ev.c) {
              if (m._thinkStart && m.thinkSecs == null) {
                m.thinkSecs = ev.think_secs != null ? ev.think_secs : (performance.now() - m._thinkStart) / 1000;
              }
              m.text += ev.c;
            }
            if (ev.tok_s) job.rate = ev.tok_s;
          } else if (ev.type === "done") {
            doneEv = ev;
          }
          const now = performance.now();
          if (now - lastSave > 1500) {
            lastSave = now;
            store.put(c);
          }
          if (chat === c && !raf) raf = requestAnimationFrame(paint);
        }
      }
      if (doneEv || unloading) break;
      await new Promise((res) => setTimeout(res, 400));
    }
  } catch (e) {
    if (unloading) {
      clearInterval(tick);
      if (raf) cancelAnimationFrame(raf);
      return;
    }
    if (!doneEv) {
      doneEv = {
        ...lastInfo,
        status: job.stopRequested ? "stopped" : "error",
        error: job.stopRequested ? null : (/fetch|network/i.test(e.message) ? t("error.conn_lost") : e.message),
      };
    }
  }
  clearInterval(tick);
  if (raf) cancelAnimationFrame(raf);
  if (unloading) return;
  activeJobs.delete(c.id);
  applyJobDone(c, m, doneEv || { ...lastInfo, status: job.stopRequested ? "stopped" : "done" });
  const el = findEl();
  if (el) paintAssistant(el, m, false);
  syncComposerBusy();
  renderList();
  fetchPanel(false);
}

async function generate(targetChat = chat) {
  const c = targetChat;
  if (!c || chatJob(c)) return;
  const m = { role: "assistant", text: "", reasoning: "", time: Date.now() };
  c.messages.push(m);
  saveChat(c);
  if (chat === c) renderChat();
  const body = {
    model: runtime ? runtime.model : "",
    messages: apiMessages(c, m),
    stream: true,
    return_progress: true,
    reasoning_effort: effort,
  };
  if (effort === "none") body.chat_template_kwargs = { enable_thinking: false };
  if (webSearchOn) {
    body.web_search = {
      enabled: true,
      provider: searchCfg.provider || "auto",
      max_results: Number(searchCfg.max_results || 5),
      fetch_pages: Boolean(searchCfg.fetch_pages),
    };
  }
  if (sampling.temperature != null) body.temperature = Number(sampling.temperature);
  if (sampling.top_p != null) body.top_p = Number(sampling.top_p);
  if (sampling.top_k != null) body.top_k = Number(sampling.top_k);
  if (sampling.max_tokens) body.max_tokens = Number(sampling.max_tokens);

  try {
    const r = await fetch("api/jobs/start", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Litor-Session": c.id },
      body: JSON.stringify({ chat_id: c.id, request: body }),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok || !j.job_id) {
      throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    }
    m.jobId = j.job_id;
    saveChat(c);
    attachJob(c, m, j.job_id);
  } catch (e) {
    m.error = /fetch|network/i.test(e.message) ? t("error.conn_lost") : e.message;
    saveChat(c);
    if (chat === c) renderChat();
    syncComposerBusy();
  }
}

async function reconcileJobs() {
  try {
    const r = await fetch("api/jobs", { cache: "no-store" });
    if (!r.ok) return;
    const data = await r.json();
    const list = data.jobs || [];
    for (const j of list) {
      let c = chats.find((x) => x.id === j.chat_id);
      if (!c) {
        if (j.status !== "running") continue;
        c = { id: j.chat_id, time: Date.now(), messages: [] };
        chats.unshift(c);
      }
      let m = null;
      for (let i = c.messages.length - 1; i >= 0; i--) {
        const cand = c.messages[i];
        if (cand.role === "assistant" && (cand.jobId === j.job_id || (!cand.meta && !cand.error && j.status === "running"))) {
          m = cand;
          break;
        }
      }
      if (!m) {
        if (j.status !== "running") continue;
        m = { role: "assistant", text: "", reasoning: "", time: Date.now(), jobId: j.job_id };
        c.messages.push(m);
      }
      if (j.status === "running") {
        attachJob(c, m, j.job_id, j);
      } else if (m.jobId === j.job_id) {
        m.reasoning = j.reasoning || m.reasoning || "";
        m.text = j.content || m.text || "";
        applyJobDone(c, m, j);
      }
    }
  } catch {}
}

function send() {
  const text = $("input").value.trim();
  if (chatJob(chat) || (!text && !attachments.length)) return;
  if (!runtime) { toast(t("toast.offline")); return; }
  const target = chat;
  const imgs = attachments.filter((a) => a.kind === "image");
  const files = attachments.filter((a) => a.kind === "text");
  target.messages.push({ role: "user", text, images: imgs, files, time: Date.now() });
  attachments = [];
  renderAttachments();
  $("input").value = "";
  autosize();
  saveChat(target);
  refreshContextExact(true);
  generate(target);
}

function autosize() {
  const t = $("input");
  t.style.height = "auto";
  t.style.height = Math.min(t.scrollHeight, 220) + "px";
}

function renderAttachments() {
  const row = $("attach-row");
  row.hidden = !attachments.length;
  row.innerHTML = "";
  attachments.forEach((a, i) => {
    const d = document.createElement("div");
    d.className = "att-chip" + (a.kind === "image" ? " att-chip--img" : "");
    d.innerHTML = a.kind === "image"
      ? `<img src="${esc(a.url)}" alt="${esc(a.name)}"><button type="button" aria-label="${esc(t("common.remove"))}">×</button>`
      : `<span>${esc(a.name)}</span><button type="button" aria-label="${esc(t("common.remove"))}">×</button>`;
    d.querySelector("button").onclick = () => { attachments.splice(i, 1); renderAttachments(); };
    row.appendChild(d);
  });
  refreshContextExact(false);
}

const readFileUrl = (f) => new Promise((ok, bad) => {
  const r = new FileReader();
  r.onload = () => ok(r.result);
  r.onerror = () => bad(r.error);
  r.readAsDataURL(f);
});
const loadImg = (u) => new Promise((ok, bad) => { const im = new Image(); im.onload = () => ok(im); im.onerror = bad; im.src = u; });

async function addFiles(files) {
  for (const f of files) {
    if (f.type.startsWith("image/")) {
      if (!(runtime && runtime.images)) { toast(t("toast.no_vision")); continue; }
      try {
        let url = await readFileUrl(f);
        const im = await loadImg(url);
        const side = Math.max(im.naturalWidth, im.naturalHeight);
        if (side > IMAGE_SIDE) {
          const c = document.createElement("canvas");
          const s = IMAGE_SIDE / side;
          c.width = Math.round(im.naturalWidth * s);
          c.height = Math.round(im.naturalHeight * s);
          c.getContext("2d").drawImage(im, 0, 0, c.width, c.height);
          url = c.toDataURL("image/jpeg", 0.9);
        }
        attachments.push({ kind: "image", name: f.name || "imagen", url });
      } catch {}
    } else if (f.size <= 512 * 1024) {
      try {
        const content = await f.text();
        attachments.push({ kind: "text", name: f.name, content: content.slice(0, 64000) });
      } catch {}
    } else {
      toast(t("toast.file_too_big", { name: f.name }));
    }
  }
  renderAttachments();
}

function closeMobileRail() {
  $("rail").classList.remove("is-open");
  $("scrim").hidden = true;
}

const fmtTopK = (v) => (Number(v) <= 0 ? "0 (off)" : String(v));

function syncSamplingInputs() {
  const def = (runtime && runtime.sampling_defaults) || {};
  $("s-temp").value = sampling.temperature ?? def.temperature ?? 1.0;
  $("o-temp").textContent = Number($("s-temp").value).toFixed(2);
  $("s-topp").value = sampling.top_p ?? def.top_p ?? 1.0;
  $("o-topp").textContent = Number($("s-topp").value).toFixed(2);
  $("s-topk").value = sampling.top_k ?? def.top_k ?? 0;
  $("o-topk").textContent = fmtTopK($("s-topk").value);
  $("s-max").value = sampling.max_tokens || "";
  $("s-sys").value = sampling.system || "";
}

function saveSampling() {
  pref.set("sampling", JSON.stringify(sampling));
}

function addPairRow(a = "", b = "") {
  const row = document.createElement("div");
  row.className = "pair-row";
  row.innerHTML = `<input placeholder="${esc(t("words.word_ph"))}"><span class="mono">→</span><input placeholder="${esc(t("words.repl_ph"))}">`
    + `<button class="btn-icon btn-icon--sm" type="button" aria-label="${esc(t("common.remove"))}">×</button>`;
  const [i1, i2] = row.querySelectorAll("input");
  i1.value = a;
  i2.value = b;
  row.querySelector("button").onclick = () => row.remove();
  $("pairs").appendChild(row);
}

async function openWords() {
  try {
    const r = await fetch("litor/swaps", { cache: "no-store" });
    if (!r.ok) return;
    const d = await r.json();
    $("pairs").innerHTML = "";
    (d.pairs || []).forEach(([a, b]) => addPairRow(a, b));
    if (!(d.pairs || []).length) addPairRow();
    $("words-rows").textContent = d.rows ? t("toast.swaps_rows", { n: d.rows }) : "";
    $("words-modal").showModal();
  } catch {}
}

const previewState = { raw: "", doc: "", name: "preview.html", url: "", seq: 0 };

function buildPreviewDoc(raw) {
  const s = (raw || "").trimStart();
  if (/^<svg[\s>]/i.test(s) && !/<html[\s>]/i.test(s)) {
    return `<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;height:100%;display:grid;place-items:center;background:#fff}</style></head><body>${raw}</body></html>`;
  }
  return raw || "";
}

function previewFileName(raw, card) {
  const isSvg = /^<svg[\s>]/i.test((raw || "").trimStart());
  let prev = card && card.previousElementSibling;
  for (let i = 0; prev && i < 3; i++, prev = prev.previousElementSibling) {
    for (const c of prev.querySelectorAll("code.inline")) {
      const f = (c.textContent || "").trim();
      if (/^[a-zA-Z0-9._-]+\.(html?|svg)$/i.test(f)) return f;
    }
  }
  const tm = (raw || "").match(/<title[^>]*>([^<\n]{1,60})<\/title>/i);
  if (tm) {
    const slug = tm[1].trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    if (slug) return `${slug}.html`;
  }
  return isSvg ? "preview.svg" : "preview.html";
}

function setPreviewViewport(vp) {
  const mobile = vp === "mobile";
  $("preview-stage").classList.toggle("is-mobile", mobile);
  $("preview-vp").querySelectorAll("button").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.vp === (mobile ? "mobile" : "desktop"));
  });
}

async function openHtmlPreview(raw, card) {
  previewState.raw = raw || "";
  previewState.doc = buildPreviewDoc(previewState.raw);
  previewState.name = previewFileName(previewState.raw, card);
  previewState.url = "";
  const seq = ++previewState.seq;
  $("preview-title").textContent = previewState.name;
  setPreviewViewport("desktop");
  const frame = $("preview-frame");
  frame.removeAttribute("srcdoc");
  frame.src = "about:blank";
  if (!$("preview-modal").open) $("preview-modal").showModal();
  try {
    const r = await fetch("api/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ html: previewState.doc }),
    });
    const d = await r.json().catch(() => ({}));
    if (seq !== previewState.seq) return;
    if (!r.ok || !d.url) throw new Error(d.error?.message || t("preview.err"));
    previewState.url = d.url;
    frame.src = d.url;
  } catch (e) {
    if (seq !== previewState.seq) return;
    toast(e.message || t("preview.err"));
  }
}

function initHoverTips() {
  const tip = $("hover-tip");
  if (!tip) return;
  let active = null;

  const hide = () => {
    active = null;
    tip.hidden = true;
    tip.classList.remove("hover-tip--cite");
    tip.textContent = "";
  };

  const place = (target) => {
    const r = target.getBoundingClientRect();
    tip.hidden = false;
    const tw = tip.offsetWidth;
    const th = tip.offsetHeight;
    let left = r.left + r.width / 2 - tw / 2;
    left = Math.max(10, Math.min(window.innerWidth - tw - 10, left));
    let top = r.top - th - 8;
    if (top < 10) top = r.bottom + 8;
    if (top + th > window.innerHeight - 10) top = Math.max(10, window.innerHeight - th - 10);
    tip.style.left = `${Math.round(left)}px`;
    tip.style.top = `${Math.round(top)}px`;
  };

  const showCite = (el) => {
    const msgEl = el.closest(".msg");
    if (!msgEl || !chat) return false;
    const m = chat.messages[Number(msgEl.dataset.idx)];
    const srcs = m && m.search && m.search.sources;
    const idx = Number(el.dataset.citeIdx);
    const src = Array.isArray(srcs) && idx >= 0 && idx < srcs.length ? srcs[idx] : null;
    if (!src) return false;
    tip.textContent = "";
    tip.classList.add("hover-tip--cite");
    const head = document.createElement("div");
    head.className = "hover-tip__head";
    const badge = document.createElement("span");
    badge.className = "hover-tip__badge";
    badge.textContent = `[${idx + 1}]`;
    const dom = document.createElement("span");
    dom.className = "hover-tip__dom";
    dom.textContent = src.domain || safeHttpUrl(src.url) || "";
    head.append(badge, dom);
    tip.appendChild(head);
    if (src.title) {
      const t = document.createElement("div");
      t.className = "hover-tip__title";
      t.textContent = src.title;
      tip.appendChild(t);
    }
    if (src.snippet) {
      const sn = document.createElement("div");
      sn.className = "hover-tip__snip";
      sn.textContent = src.snippet;
      tip.appendChild(sn);
    }
    if (safeHttpUrl(src.url)) {
      const hint = document.createElement("div");
      hint.className = "hover-tip__hint";
      hint.textContent = t("cite.open_ext");
      tip.appendChild(hint);
    }
    place(el);
    return true;
  };

  const showFor = (el) => {
    if (!el || el === active) return;
    active = el;
    if (el.hasAttribute("data-cite-idx")) {
      if (!showCite(el)) hide();
      return;
    }
    const label = el.getAttribute("data-tip");
    if (!label) { hide(); return; }
    tip.textContent = "";
    tip.classList.remove("hover-tip--cite");
    const t = document.createElement("div");
    t.className = "hover-tip__title";
    t.textContent = label;
    tip.appendChild(t);
    const sub = el.getAttribute("data-tip-sub");
    if (sub) {
      const s = document.createElement("div");
      s.className = "hover-tip__sub";
      s.textContent = sub;
      tip.appendChild(s);
    }
    place(el);
  };

  document.addEventListener("pointerover", (e) => {
    if (e.pointerType === "touch") return;
    const el = e.target.closest("[data-cite-idx], [data-tip]");
    if (el) showFor(el);
    else if (active) hide();
  });
  document.addEventListener("pointerout", (e) => {
    if (!active) return;
    const to = e.relatedTarget && e.relatedTarget.closest && e.relatedTarget.closest("[data-cite-idx], [data-tip]");
    if (to !== active) hide();
  });
  document.addEventListener("focusin", (e) => {
    const el = e.target.closest("[data-cite-idx], [data-tip]");
    if (el) showFor(el);
  });
  document.addEventListener("focusout", hide);
  document.addEventListener("pointerdown", hide);
  window.addEventListener("scroll", hide, true);
  window.addEventListener("resize", hide);
}

let embedState = null;
let embedQueries = [];
let embedCands = [];
let embedLastResult = null;
let embedDlTimer = null;

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = () => resolve(String(fr.result || ""));
    fr.onerror = () => reject(new Error(t("toast.read_err")));
    fr.readAsDataURL(file);
  });
}

function renderEmbedList(list, el, cntEl, onRemove) {
  cntEl.textContent = String(list.length);
  el.textContent = "";
  if (!list.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.style.margin = "8px 2px";
    p.style.fontSize = "13px";
    p.textContent = t("embed.empty_list");
    el.appendChild(p);
    return;
  }
  list.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "embed-item";
    if (item.thumb) {
      const img = document.createElement("img");
      img.className = "embed-item__thumb";
      img.src = item.thumb;
      img.alt = item.label;
      row.appendChild(img);
    }
    const tag = document.createElement("span");
    tag.className = "embed-item__tag" + (item.type === "image_url" ? " embed-item__tag--img" : item.type === "video_frames" ? " embed-item__tag--vid" : "");
    tag.textContent = item.type === "image_url" ? "IMG" : item.type === "video_frames" ? `VID · ${item.frames.length}f` : "TXT";
    const lbl = document.createElement("span");
    lbl.className = "embed-item__label";
    lbl.textContent = item.label;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "embed-item__rm";
    rm.setAttribute("aria-label", t("common.remove"));
    rm.textContent = "×";
    rm.onclick = () => onRemove(idx);
    row.append(tag, lbl, rm);
    el.appendChild(row);
  });
}

function renderEmbedLists() {
  renderEmbedList(embedQueries, $("emb-q-list"), $("emb-q-cnt"), (i) => { embedQueries.splice(i, 1); renderEmbedLists(); });
  renderEmbedList(embedCands, $("emb-c-list"), $("emb-c-cnt"), (i) => { embedCands.splice(i, 1); renderEmbedLists(); });
}

function embedApiItem(it) {
  if (it.type === "text") return { type: "text", text: it.text };
  if (it.type === "image_url") return { type: "image_url", image_url: it.dataUrl };
  return { type: "video_frames", frames: it.frames };
}

function renderEmbedStatus(st) {
  embedState = st;
  const dot = $("emb-dot");
  dot.dataset.state = st.loaded ? "ok" : (st.loading ? "wait" : (st.models && st.models.length ? "wait" : "err"));
  const parts = [];
  if (st.loaded) {
    parts.push(t("embed.loaded_meta", { model: st.model }));
    if (st.weights_mib) parts.push(`${st.weights_mib} MiB VRAM`);
    parts.push(`${st.dim || 1024}-dim`);
    if (st.temperature) parts.push(`temp ${st.temperature}×`);
  } else if (st.models && st.models.length) {
    parts.push(t("embed.ready_meta", { n: st.models.length }));
  } else {
    parts.push(t("embed.missing_meta"));
  }
  $("emb-meta").textContent = parts.join(" · ");

  const sel = $("emb-model-sel");
  const prev = sel.value;
  sel.textContent = "";
  const models = st.models || [];
  if (!models.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = t("embed.no_models");
    sel.appendChild(opt);
    sel.disabled = true;
  } else {
    sel.disabled = false;
    models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      const mb = Math.round((m.size || 0) / 1048576);
      opt.textContent = `${m.id} (${mb} MB)`;
      if ((st.model && m.id === st.model) || (!st.model && m.id === prev)) opt.selected = true;
      sel.appendChild(opt);
    });
  }

  $("emb-load-btn").disabled = !models.length || st.loading;
  $("emb-load-btn").textContent = st.loading ? t("common.loading") : (st.loaded ? t("common.reload") : t("embed.load"));
  $("emb-unload-btn").disabled = !st.loaded;

  const dl = st.download || {};
  if (!models.length || dl.active) $("emb-dl-card").hidden = false;
  $("emb-dl-prog").hidden = !dl.active;
  if (dl.active) {
    $("emb-dl-file").textContent = dl.id || t("embed.downloading");
    $("emb-dl-pct").textContent = `${dl.pct || 0}% · ${dl.speed_mbs || 0} MB/s`;
    $("emb-dl-bar").style.width = `${Math.min(100, Math.max(0, dl.pct || 0))}%`;
    $("emb-dl-status").textContent = t("embed.downloading");
    if (!embedDlTimer) embedDlTimer = setInterval(fetchEmbedStatus, 1000);
  } else {
    if (embedDlTimer) { clearInterval(embedDlTimer); embedDlTimer = null; }
    $("emb-dl-status").textContent = dl.error ? `Error: ${dl.error}` : (models.length ? t("embed.installed_n", { n: models.length }) : t("embed.ready_dl"));
  }

  const cat = $("emb-catalog");
  cat.textContent = "";
  (st.catalog || []).forEach((c) => {
    const card = document.createElement("div");
    card.className = "embed-cat-item";
    const head = document.createElement("div");
    head.className = "embed-cat-item__head";
    const q = document.createElement("strong");
    q.textContent = c.quant;
    const sz = document.createElement("span");
    sz.className = "mono muted";
    sz.textContent = `${c.size_mb} MB`;
    head.append(q, sz);
    const note = document.createElement("div");
    note.className = "embed-cat-item__note";
    note.textContent = c.note;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = c.installed ? "btn-ghost btn-sm" : "btn-primary btn-sm";
    btn.textContent = c.installed ? t("common.installed") : t("common.download");
    btn.disabled = c.installed || !!dl.active;
    btn.onclick = () => startEmbedDownload(c.id);
    card.append(head, note, btn);
    cat.appendChild(card);
  });
}

async function openEmbedModel(modelId, autoLoad) {
  setView("embed");
  await fetchEmbedStatus();
  const sel = $("emb-model-sel");
  if (sel && modelId) sel.value = modelId;
  if (autoLoad) await loadEmbedModel();
}

async function fetchEmbedStatus() {
  try {
    const r = await fetch("api/embed/status", { cache: "no-store" });
    if (r.ok) renderEmbedStatus(await r.json());
  } catch {}
}

async function startEmbedDownload(presetId) {
  try {
    const r = await fetch("api/embed/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: presetId }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || t("embed.dl_start_err"));
    toast(t("embed.dl_toast", { id: presetId }));
    fetchEmbedStatus();
  } catch (e) {
    toast(e.message || t("toast.dl_err"));
  }
}

async function loadEmbedModel() {
  const model = $("emb-model-sel").value || null;
  $("emb-load-btn").disabled = true;
  $("emb-load-btn").textContent = t("common.loading");
  try {
    const r = await fetch("api/embed/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || t("embed.load_err"));
    renderEmbedStatus(d);
    toast(t("embed.loaded_toast", { mib: d.weights_mib || 0 }));
  } catch (e) {
    toast(e.message || t("embed.load_err"));
    fetchEmbedStatus();
  }
}

async function unloadEmbedModel() {
  try {
    const r = await fetch("api/embed/unload", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    if (r.ok) {
      renderEmbedStatus(await r.json());
      toast(t("embed.unloaded_toast"));
    }
  } catch {}
}

function renderEmbedResults(res) {
  embedLastResult = res;
  $("emb-copy-json").disabled = false;
  $("emb-timing").textContent = `${res.elapsed_ms} ms · ${res.dim}-dim · ${res.model}`;
  $("emb-temp-lbl").textContent = `logit_scale=${res.logit_scale} (${res.temperature}×)`;
  const body = $("emb-results-body");
  body.textContent = "";
  embedQueries.forEach((q, qi) => {
    const grp = document.createElement("div");
    grp.className = "embed-qgroup";
    const head = document.createElement("div");
    head.className = "embed-qgroup__head";
    if (q.thumb) {
      const img = document.createElement("img");
      img.className = "embed-item__thumb";
      img.src = q.thumb;
      img.alt = q.label;
      head.appendChild(img);
    }
    const qt = document.createElement("span");
    qt.textContent = t("embed.query_n", { n: qi + 1, label: q.label });
    head.appendChild(qt);
    grp.appendChild(head);

    const cosRow = res.cosine[qi] || [];
    const probRow = res.probabilities[qi] || [];
    const order = embedCands.map((_, ci) => ci).sort((a, b) => (cosRow[b] || 0) - (cosRow[a] || 0));
    order.forEach((ci, rank) => {
      const cand = embedCands[ci];
      const cosVal = Number(cosRow[ci] || 0);
      const probVal = Number(probRow[ci] || 0);
      const row = document.createElement("div");
      row.className = "embed-score-row";
      const rk = document.createElement("span");
      rk.className = "mono muted";
      rk.textContent = `#${rank + 1}`;
      const cbox = document.createElement("div");
      cbox.className = "embed-score-cand";
      if (cand.thumb) {
        const img = document.createElement("img");
        img.className = "embed-item__thumb";
        img.style.width = "30px";
        img.style.height = "30px";
        img.src = cand.thumb;
        img.alt = cand.label;
        cbox.appendChild(img);
      }
      const clbl = document.createElement("span");
      clbl.textContent = cand.label;
      cbox.appendChild(clbl);
      const barWrap = document.createElement("div");
      barWrap.className = "embed-score-bar";
      const barFill = document.createElement("i");
      barFill.style.width = `${Math.max(2, Math.min(100, Math.round(probVal * 100)))}%`;
      barWrap.appendChild(barFill);
      const cnum = document.createElement("span");
      cnum.className = "mono embed-score-num";
      cnum.textContent = `cos ${cosVal.toFixed(4)}`;
      const pnum = document.createElement("span");
      pnum.className = "mono embed-score-num";
      pnum.style.color = rank === 0 ? "var(--ok)" : "var(--muted)";
      pnum.textContent = `${(probVal * 100).toFixed(1)}%`;
      row.append(rk, cbox, barWrap, cnum, pnum);
      grp.appendChild(row);
    });
    body.appendChild(grp);
  });
}

async function runEmbedScore() {
  if (!embedQueries.length || !embedCands.length) {
    toast(t("embed.need_both"));
    return;
  }
  const btn = $("emb-run-btn");
  btn.disabled = true;
  btn.textContent = t("embed.computing");
  try {
    const r = await fetch("api/embed/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: $("emb-model-sel").value || null,
        image_size: Number($("emb-img-size").value || 448),
        queries: embedQueries.map(embedApiItem),
        candidates: embedCands.map(embedApiItem),
        include_vectors: true,
      }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || t("embed.compute_err"));
    renderEmbedResults(d);
    fetchEmbedStatus();
  } catch (e) {
    toast(e.message || t("toast.clip_err"));
  } finally {
    btn.disabled = false;
    btn.textContent = t("embed.run");
  }
}

function loadEmbedDemo() {
  const q1 = t("embed.demo_q1");
  const q2 = t("embed.demo_q2");
  const c3 = t("embed.demo_c3");
  embedQueries = [
    { type: "text", text: q1, label: q1 },
    { type: "text", text: q2, label: q2 },
  ];
  embedCands = [
    { type: "text", text: "A golden retriever running on a sunny beach at sunset", label: "A golden retriever running on a sunny beach at sunset" },
    { type: "text", text: "GPU matrix multiplication and Tensor Core memory bandwidth", label: "GPU matrix multiplication and Tensor Core memory bandwidth" },
    { type: "text", text: c3, label: c3 },
  ];
  renderEmbedLists();
}

function bindEmbedEvents() {
  $("tab-embed").onclick = () => setView("embed");
  $("emb-load-btn").onclick = loadEmbedModel;
  $("emb-unload-btn").onclick = unloadEmbedModel;
  $("emb-dl-toggle").onclick = () => { $("emb-dl-card").hidden = !$("emb-dl-card").hidden; };

  const addTextTo = (inputEl, arr) => {
    const t = inputEl.value.trim();
    if (!t) return;
    arr.push({ type: "text", text: t, label: t });
    inputEl.value = "";
    renderEmbedLists();
  };
  $("emb-q-add").onclick = () => addTextTo($("emb-q-text"), embedQueries);
  $("emb-q-text").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); addTextTo($("emb-q-text"), embedQueries); } };
  $("emb-c-add").onclick = () => addTextTo($("emb-c-text"), embedCands);
  $("emb-c-text").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); addTextTo($("emb-c-text"), embedCands); } };

  const addImagesTo = async (files, arr) => {
    for (const f of [...files]) {
      const url = await readFileAsDataUrl(f);
      arr.push({ type: "image_url", dataUrl: url, thumb: url, label: f.name || "imagen" });
    }
    renderEmbedLists();
  };
  const addVideoTo = async (files, arr) => {
    const list = [...files].sort((a, b) => a.name.localeCompare(b.name));
    if (!list.length) return;
    const frames = [];
    for (const f of list) frames.push(await readFileAsDataUrl(f));
    arr.push({ type: "video_frames", frames, thumb: frames[0], label: `Video (${frames.length} frames)` });
    renderEmbedLists();
  };

  $("emb-q-img-btn").onclick = () => $("emb-q-img-in").click();
  $("emb-q-img-in").onchange = (e) => { addImagesTo(e.target.files, embedQueries); e.target.value = ""; };
  $("emb-q-vid-btn").onclick = () => $("emb-q-vid-in").click();
  $("emb-q-vid-in").onchange = (e) => { addVideoTo(e.target.files, embedQueries); e.target.value = ""; };

  $("emb-c-img-btn").onclick = () => $("emb-c-img-in").click();
  $("emb-c-img-in").onchange = (e) => { addImagesTo(e.target.files, embedCands); e.target.value = ""; };
  $("emb-c-vid-btn").onclick = () => $("emb-c-vid-in").click();
  $("emb-c-vid-in").onchange = (e) => { addVideoTo(e.target.files, embedCands); e.target.value = ""; };

  $("emb-run-btn").onclick = runEmbedScore;
  $("emb-demo-btn").onclick = loadEmbedDemo;
  $("emb-clear-btn").onclick = () => {
    embedQueries = [];
    embedCands = [];
    embedLastResult = null;
    $("emb-copy-json").disabled = true;
    $("emb-timing").textContent = "-";
    $("emb-results-body").textContent = t("embed.res_hint");
    renderEmbedLists();
  };
  $("emb-copy-json").onclick = () => {
    if (!embedLastResult) return;
    navigator.clipboard.writeText(JSON.stringify(embedLastResult, null, 2)).then(() => toast(t("toast.embed_json_copied")));
  };
  $("emb-copy-curl").onclick = () => {
    const base = location.origin;
    const cmd = `curl -s ${base}/v1/embeddings -H "Content-Type: application/json" -d '{"model":"mistral-multimodal-embed-1b","input":["hello world",{"type":"image_url","image_url":"data:image/png;base64,..."}]}'`;
    navigator.clipboard.writeText(cmd).then(() => toast(t("toast.embed_curl_copied")));
  };
  renderEmbedLists();
}

const HUB_COLORS = ["#e87a3e", "#3b82f6", "#22c55e", "#a855f7", "#ec4899", "#14b8a6", "#f59e0b", "#6366f1"];
let hubMode = "discover";
let hubResults = [];
let hubSelectedId = null;
let hubDetail = null;
let hubDownloads = { disk_free_bytes: 0, jobs: [] };
let hubDlTimer = null;
let hubSearchTimer = null;
let hubInited = false;
let hubHwInfo = { vramBytes: 0, ramBytes: 0 };

function hubAvatarMeta(author) {
  const s = String(author || "?").trim();
  let h = 0;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
  const bg = HUB_COLORS[h % HUB_COLORS.length];
  const letters = s.replace(/[^A-Za-z0-9]/g, "").slice(0, 2).toUpperCase() || "HF";
  return { bg, letters };
}

function fmtCompact(n) {
  const v = Number(n || 0);
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return String(v);
}

function fmtParams(n) {
  const v = Number(n || 0);
  if (!v) return "";
  if (v >= 1e9) return `${(v / 1e9).toFixed(1)}B`;
  if (v >= 1e6) return `${Math.round(v / 1e6)}M`;
  return String(v);
}

function fmtSizeBytes(b) {
  const v = Number(b || 0);
  if (!v) return "-";
  if (v >= (1 << 30)) return `${(v / (1 << 30)).toFixed(2)} GB`;
  return `${Math.round(v / (1 << 20))} MB`;
}

function fmtIsoAge(iso) {
  if (!iso) return "";
  const ms = Date.now() - Date.parse(iso);
  if (!Number.isFinite(ms) || ms < 0) return "";
  const m = Math.floor(ms / 60000);
  if (m < 60) return `${Math.max(1, m)}m`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}h`;
  const d = Math.floor(h / 24);
  if (d < 60) return `${d}d`;
  return `${Math.floor(d / 30)}mo`;
}

function fmtMonthYear(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString(localeTag(), { month: "short", year: "numeric" });
}

function updateHubHw() {
  const localN = (runtime && runtime.models ? runtime.models.filter((m) => !m.why).length : 0);
  if ($("hub-hw-local")) $("hub-hw-local").textContent = t("hub.local_n", { n: localN });
  if (hubHwInfo.vramBytes && $("hub-hw-vram")) $("hub-hw-vram").textContent = `${Math.round(hubHwInfo.vramBytes / (1 << 30))} GiB VRAM`;
  if (hubHwInfo.ramBytes && $("hub-hw-ram")) $("hub-hw-ram").textContent = `${Math.round(hubHwInfo.ramBytes / (1 << 30))} GiB RAM`;
  if (hubDownloads.disk_free_bytes && $("hub-hw-disk")) {
    $("hub-hw-disk").textContent = t("hub.disk_free", { gb: (hubDownloads.disk_free_bytes / (1 << 30)).toFixed(1) });
  }
}

function renderHubDownloads() {
  const box = $("hub-dls");
  if (!box) return;
  const jobs = (hubDownloads.jobs || []).filter((j) => j.status === "downloading" || j.status === "error" || (j.status === "done" && (Date.now() / 1000 - (j.started_at || 0)) < 120));
  box.hidden = !jobs.length;
  box.textContent = "";
  let anyActive = false;
  for (const j of jobs) {
    if (j.status === "downloading") anyActive = true;
    const row = document.createElement("div");
    row.className = "hub-dl-row";
    const top = document.createElement("div");
    top.className = "hub-dl-row__top";
    const left = document.createElement("strong");
    left.textContent = `${j.filename} (${j.repo})`;
    const acts = document.createElement("div");
    acts.className = "hub-dl-row__acts mono";
    const st = document.createElement("span");
    if (j.status === "downloading") st.textContent = `${j.pct || 0}% · ${j.speed_mbs || 0} MB/s · ${fmtSizeBytes(j.done)} / ${fmtSizeBytes(j.total)}`;
    else if (j.status === "done") { st.style.color = "var(--ok)"; st.textContent = t("hub.dl_done"); }
    else if (j.status === "error") { st.style.color = "var(--err)"; st.textContent = j.error || "Error"; }
    else st.textContent = j.status;
    acts.appendChild(st);
    if (j.status === "downloading") {
      const cbtn = document.createElement("button");
      cbtn.type = "button";
      cbtn.className = "btn-ghost btn-xs";
      cbtn.textContent = t("common.cancel");
      cbtn.onclick = () => cancelHubDownload(j.id);
      acts.appendChild(cbtn);
    }
    top.append(left, acts);
    row.appendChild(top);
    if (j.status === "downloading") {
      const m = document.createElement("div");
      m.className = "meter";
      const f = document.createElement("div");
      f.className = "meter__fill";
      f.style.width = `${Math.min(100, Math.max(1, j.pct || 0))}%`;
      m.appendChild(f);
      row.appendChild(m);
    }
    box.appendChild(row);
  }
  if (anyActive && !hubDlTimer) {
    hubDlTimer = setInterval(() => pollHubDownloads(true), 1000);
  } else if (!anyActive && hubDlTimer) {
    clearInterval(hubDlTimer);
    hubDlTimer = null;
  }
}

async function pollHubDownloads(fromTimer = false) {
  try {
    const prevActive = (hubDownloads.jobs || []).some((j) => j.status === "downloading");
    const r = await fetch("api/hf/downloads", { cache: "no-store" });
    if (!r.ok) return;
    hubDownloads = await r.json();
    updateHubHw();
    renderHubDownloads();
    const nowActive = (hubDownloads.jobs || []).some((j) => j.status === "downloading");
    if (prevActive && !nowActive && fromTimer) {
      await fetchPanel(true);
      fetchEmbedStatus();
      if (hubMode === "discover" && hubSelectedId) loadHubDetail(hubSelectedId);
      else if (hubMode === "local") renderHubLocalList();
      toast(t("hub.dl_done_toast"));
    } else if (hubDetail) {
      syncHubActionBar();
    }
  } catch {}
}

async function startHubDownload(repo, fileObj) {
  try {
    const r = await fetch("api/hf/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo, path: fileObj.path, url: fileObj.url, kind: fileObj.kind || "chat" }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || t("embed.dl_start_err"));
    toast(t("embed.dl_toast", { id: fileObj.filename }));
    await pollHubDownloads(false);
  } catch (e) {
    toast(e.message || t("toast.dl_err"));
  }
}

async function cancelHubDownload(jobId) {
  try {
    await fetch("api/hf/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: jobId }),
    });
    await pollHubDownloads(false);
    toast(t("hub.dl_cancelled"));
  } catch {}
}

function loadLocalModelFromHub(modelId, isEmbed) {
  if (isEmbed) {
    openEmbedModel(modelId, true);
    return;
  }
  if (anyBusy()) { toast(t("toast.busy_switch")); return; }
  draft.model = modelId;
  renderAllRuntime();
  applyRuntime();
  setView("chat");
}

let hubPendingDelete = null;

function isLocalModelActive(modelId) {
  if (!runtime || !modelId) return false;
  if (runtime.loaded && runtime.model === modelId) return true;
  const m = (runtime.models || []).find((x) => x.id === modelId);
  return Boolean(m && m.embed_loaded);
}

function openHubDeleteModal(modelId, meta = null) {
  if (!modelId) return;
  if (isLocalModelActive(modelId)) {
    toast(t("hub.del_active_err"));
    return;
  }
  const m = meta || (runtime?.models || []).find((x) => x.id === modelId) || { id: modelId, file: modelId, size: 0 };
  hubPendingDelete = { id: modelId, repoId: hubDetail ? hubDetail.id : null };
  $("hub-del-desc").textContent = t("hub.del_desc", { id: m.id || modelId });
  const sizePart = m.size ? ` · ${fmtSizeBytes(m.size)}` : "";
  $("hub-del-meta").textContent = `${m.file || modelId}${sizePart}`;
  $("hub-del-confirm").disabled = false;
  $("hub-del-modal").showModal();
}

async function confirmHubDelete() {
  if (!hubPendingDelete) return;
  const { id, repoId } = hubPendingDelete;
  const btn = $("hub-del-confirm");
  btn.disabled = true;
  try {
    const r = await fetch("api/hf/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || t("hub.del_err"));
    $("hub-del-modal").close();
    hubPendingDelete = null;
    if (d.runtime) {
      runtime = d.runtime;
      renderAllRuntime();
    } else {
      await fetchPanel(true);
    }
    toast(t("hub.del_done", { id, sz: fmtSizeBytes(d.freed_bytes || 0) }));
    pollHubDownloads(false);
    if (hubMode === "local") {
      if (hubSelectedId === id) hubSelectedId = null;
      renderHubLocalList();
      if (!(runtime?.models || []).length) {
        $("hub-detail").innerHTML = `<div class="hub-empty muted">${esc(t("hub.no_local"))}</div>`;
      }
    } else if (repoId && hubDetail && hubDetail.id === repoId) {
      loadHubDetail(repoId);
    }
  } catch (e) {
    btn.disabled = false;
    toast(e.message || t("hub.del_err"));
  }
}

function renderHubLocalList() {
  const q = ($("hub-search-in").value || "").trim().toLowerCase();
  const list = (runtime && runtime.models ? runtime.models : []).filter((m) => !q || m.id.toLowerCase().includes(q) || m.file.toLowerCase().includes(q));
  $("hub-list-title").textContent = q ? t("hub.on_disk_q", { q }) : t("hub.on_disk");
  $("hub-list-count").textContent = String(list.length);
  const box = $("hub-list");
  box.textContent = "";
  if (!list.length) {
    const p = document.createElement("div");
    p.className = "hub-empty muted";
    p.textContent = t("hub.no_local");
    box.appendChild(p);
    return;
  }
  for (const m of list) {
    const isEmbed = m.kind === "embed" || m.arch === "mistral_contrastive";
    const row = document.createElement("button");
    row.type = "button";
    row.className = "hub-row" + (hubSelectedId === m.id ? " is-active" : "");
    const av = hubAvatarMeta(m.arch || m.id);
    const avEl = document.createElement("span");
    avEl.className = "hub-avatar";
    avEl.style.background = av.bg;
    avEl.textContent = isEmbed ? "EM" : av.letters;
    const main = document.createElement("div");
    main.className = "hub-row__main";
    const nm = document.createElement("div");
    nm.className = "hub-row__name";
    const sp = document.createElement("span");
    sp.textContent = m.id;
    const dot = document.createElement("span");
    dot.className = "hub-dot " + (m.why ? "hub-dot--warn" : "hub-dot--ok");
    nm.append(sp, dot);
    const sub = document.createElement("div");
    sub.className = "hub-row__author";
    sub.textContent = `${m.arch || "gguf"} · ${quantBadge(m.file)}`;
    main.append(nm, sub);
    const st = document.createElement("div");
    st.className = "hub-row__stats mono";
    const sz = document.createElement("span");
    sz.textContent = fmtSizeBytes(m.size);
    const act = document.createElement("span");
    const isAct = isEmbed ? Boolean(m.embed_loaded) : m.id === runtime.model;
    act.textContent = isAct ? t("common.active") : (m.why ? t("common.incomp") : t("common.ready"));
    if (isAct) act.style.color = "var(--ok)";
    st.append(sz, act);
    row.append(avEl, main, st);
    row.onclick = () => { hubSelectedId = m.id; renderHubLocalList(); renderHubLocalDetail(m); };
    box.appendChild(row);
  }
  const hit = list.find((m) => m.id === hubSelectedId) || list[0];
  if (hit) { hubSelectedId = hit.id; renderHubLocalDetail(hit); }
}

function renderHubLocalDetail(m) {
  hubDetail = null;
  const box = $("hub-detail");
  box.textContent = "";
  const isEmbed = m.kind === "embed" || m.arch === "mistral_contrastive";
  const av = hubAvatarMeta(m.arch || m.id);
  const head = document.createElement("div");
  head.className = "hub-d-head";
  const avEl = document.createElement("span");
  avEl.className = "hub-avatar hub-avatar--lg";
  avEl.style.background = av.bg;
  avEl.textContent = isEmbed ? "EM" : av.letters;
  const info = document.createElement("div");
  info.className = "hub-d-head__info";
  const tr = document.createElement("div");
  tr.className = "hub-d-title-row";
  const h2 = document.createElement("h2");
  h2.textContent = m.id;
  tr.appendChild(h2);
  const au = document.createElement("div");
  au.className = "hub-d-author mono";
  au.textContent = m.file;
  info.append(tr, au);
  head.append(avEl, info);
  box.appendChild(head);

  const badges = document.createElement("div");
  badges.className = "hub-d-badges";
  const addB = (txt, cls = "") => {
    const s = document.createElement("span");
    s.className = "hub-badge" + (cls ? " " + cls : "");
    s.textContent = txt;
    badges.appendChild(s);
  };
  addB(isEmbed ? "Multimodal Embeddings · 1024d" : "LLM Chat", isEmbed ? "hub-badge--sky" : "hub-badge--purple");
  if (m.arch) addB(`Arch: ${m.arch}`);
  addB(quantBadge(m.file));
  addB(m.why ? t("hub.incompat") : t("hub.compat"), m.why ? "hub-badge--warn" : "hub-badge--ok");
  box.appendChild(badges);

  const act = document.createElement("div");
  act.className = "hub-action-bar";
  const pathSpan = document.createElement("span");
  pathSpan.className = "mono muted";
  pathSpan.style.flex = "1";
  pathSpan.style.fontSize = "12px";
  pathSpan.style.overflow = "hidden";
  pathSpan.style.textOverflow = "ellipsis";
  pathSpan.textContent = m.folder || "";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "btn-hub-run";
  btn.disabled = Boolean(m.why);
  btn.textContent = isEmbed ? (m.embed_loaded ? t("hub.open_embed") : t("hub.load_clipstral")) : (m.id === runtime.model && runtime.loaded ? t("hub.active_chat") : t("hub.load_model"));
  btn.onclick = () => loadLocalModelFromHub(m.id, isEmbed);
  const delBtn = document.createElement("button");
  delBtn.type = "button";
  delBtn.className = "btn-hub-del";
  const actNow = isLocalModelActive(m.id);
  delBtn.disabled = actNow;
  delBtn.textContent = t("hub.del_btn");
  if (actNow) delBtn.setAttribute("data-tip", t("hub.del_active_err"));
  delBtn.onclick = () => openHubDeleteModal(m.id, m);
  act.append(pathSpan, btn, delBtn);
  box.appendChild(act);

  const meta = document.createElement("div");
  meta.className = "hub-meta-strip mono";
  const addM = (txt) => { const s = document.createElement("span"); s.className = "hub-meta-pill"; s.textContent = txt; meta.appendChild(s); };
  addM(t("hub.size_lbl", { sz: fmtSizeBytes(m.size) }));
  if (m.why) addM(t("hub.reason_lbl", { why: m.why }));
  box.appendChild(meta);
}

function renderHubDiscoverList() {
  const q = ($("hub-search-in").value || "").trim();
  const presetLbl = $("hub-preset").options[$("hub-preset").selectedIndex]?.textContent || t("common.models");
  $("hub-list-title").textContent = q ? t("hub.results_for", { q }) : presetLbl;
  $("hub-list-count").textContent = String(hubResults.length);
  const box = $("hub-list");
  box.textContent = "";
  if (!hubResults.length) {
    const p = document.createElement("div");
    p.className = "hub-empty muted";
    p.textContent = t("hub.no_hf");
    box.appendChild(p);
    return;
  }
  for (const m of hubResults) {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "hub-row" + (m.pinned ? " hub-row--pinned" : "") + (hubSelectedId === m.id ? " is-active" : "");
    const av = hubAvatarMeta(m.author || m.name);
    const avEl = document.createElement("span");
    avEl.className = "hub-avatar";
    avEl.style.background = av.bg;
    avEl.textContent = av.letters;
    const main = document.createElement("div");
    main.className = "hub-row__main";
    const nm = document.createElement("div");
    nm.className = "hub-row__name";
    const sp = document.createElement("span");
    sp.textContent = m.name;
    nm.appendChild(sp);
    if (m.pinned && m.e2e_tested) {
      const p = document.createElement("span");
      p.className = "hub-pin-pill";
      p.textContent = t("hub.pinned_e2e");
      nm.appendChild(p);
    }
    if (m.compatible) {
      const d = document.createElement("span");
      d.className = "hub-dot hub-dot--ok";
      d.setAttribute("data-tip", t("hub.tip_compat"));
      nm.appendChild(d);
    }
    if (m.installed) {
      const d = document.createElement("span");
      d.className = "hub-dot hub-dot--sky";
      d.setAttribute("data-tip", t("hub.tip_installed"));
      nm.appendChild(d);
    }
    const au = document.createElement("div");
    au.className = "hub-row__author";
    au.textContent = m.author || "";
    if (m.verified) {
      const v = document.createElement("span");
      v.className = "hub-ver";
      v.textContent = "✓";
      au.appendChild(v);
    }
    main.append(nm, au);
    if (m.pinned && m.recommended_quant) {
      const rec = document.createElement("div");
      rec.className = "hub-row__rec mono";
      rec.textContent = m.hw_tier ? `${m.recommended_quant} · ${m.hw_tier}` : m.recommended_quant;
      main.appendChild(rec);
    }
    const st = document.createElement("div");
    st.className = "hub-row__stats mono";
    const r1 = document.createElement("span");
    r1.textContent = `♥ ${fmtCompact(m.likes)}  ↓ ${fmtCompact(m.downloads)}`;
    const r2 = document.createElement("span");
    r2.textContent = fmtIsoAge(m.last_modified) || (m.arch || "");
    st.append(r1, r2);
    row.append(avEl, main, st);
    row.onclick = () => loadHubDetail(m.id);
    box.appendChild(row);
  }
}

function syncHubActionBar() {
  if (!hubDetail) return;
  const sel = $("hub-quant-sel");
  const cta = $("hub-cta-btn");
  const del = $("hub-del-btn");
  const warn = $("hub-quant-warn");
  if (!sel || !cta) return;
  const f = (hubDetail.files || [])[Number(sel.value || 0)];
  if (!f) {
    cta.disabled = true;
    cta.textContent = t("hub.no_gguf");
    if (del) del.hidden = true;
    return;
  }
  const job = (hubDownloads.jobs || []).find((j) => j.filename === f.filename && j.status === "downloading");
  if (warn) {
    warn.hidden = !f.why;
    warn.textContent = f.why ? `⚠ ${f.why}` : "";
  }
  if (del) {
    const canDel = Boolean(!job && f.installed && f.local_id);
    del.hidden = !canDel;
    if (canDel) {
      const actNow = isLocalModelActive(f.local_id);
      del.disabled = actNow;
      del.textContent = t("hub.del_btn");
      if (actNow) del.setAttribute("data-tip", t("hub.del_active_err"));
      else del.removeAttribute("data-tip");
      del.onclick = () => openHubDeleteModal(f.local_id, { id: f.local_id, file: f.filename, size: f.size });
    }
  }
  if (job) {
    cta.className = "btn-hub-dl";
    cta.disabled = true;
    cta.textContent = t("hub.dl_pct", { pct: job.pct || 0, mb: job.speed_mbs || 0 });
    cta.onclick = null;
  } else if (f.installed && f.local_id && f.role === "model") {
    cta.className = "btn-hub-run";
    cta.disabled = !f.compatible;
    cta.textContent = f.kind === "embed" ? t("hub.load_embed") : t("hub.load_btn");
    cta.onclick = () => loadLocalModelFromHub(f.local_id, f.kind === "embed");
  } else {
    cta.className = "btn-hub-dl";
    cta.disabled = Boolean(hubDetail.gated);
    cta.textContent = hubDetail.gated ? t("hub.gated") : t("hub.dl_size", { sz: fmtSizeBytes(f.size) });
    cta.onclick = () => startHubDownload(hubDetail.id, f);
  }
}

function renderHubDetail(d) {
  hubDetail = d;
  const box = $("hub-detail");
  box.scrollTop = 0;
  box.textContent = "";
  const av = hubAvatarMeta(d.author || d.name);

  const head = document.createElement("div");
  head.className = "hub-d-head";
  const avEl = document.createElement("span");
  avEl.className = "hub-avatar hub-avatar--lg";
  avEl.style.background = av.bg;
  avEl.textContent = av.letters;
  const info = document.createElement("div");
  info.className = "hub-d-head__info";
  const tr = document.createElement("div");
  tr.className = "hub-d-title-row";
  const h2 = document.createElement("h2");
  h2.textContent = d.name;
  const cp = document.createElement("button");
  cp.type = "button";
  cp.className = "btn-icon btn-icon--sm";
  cp.setAttribute("data-tip", t("hub.copy_repo_tip"));
  cp.innerHTML = '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7"><rect x="7" y="7" width="9" height="10" rx="1.8"/><path d="M5 13H4.5A1.5 1.5 0 0 1 3 11.5v-7A1.5 1.5 0 0 1 4.5 3h7A1.5 1.5 0 0 1 13 4.5V5"/></svg>';
  cp.onclick = () => navigator.clipboard.writeText(d.id).then(() => toast(t("toast.copied_val", { val: d.id })));
  const ext = document.createElement("a");
  ext.className = "btn-icon btn-icon--sm";
  ext.href = safeHttpUrl(d.url) || "https://huggingface.co";
  ext.target = "_blank";
  ext.rel = "noopener noreferrer";
  ext.setAttribute("data-tip", t("hub.open_hf_tip"));
  ext.innerHTML = '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M11 4h5v5M16 4l-7 7M14 11v4a1.5 1.5 0 0 1-1.5 1.5h-7A1.5 1.5 0 0 1 4 15V8.5A1.5 1.5 0 0 1 5.5 7H9"/></svg>';
  tr.append(h2, cp, ext);
  const au = document.createElement("div");
  au.className = "hub-d-author";
  au.textContent = d.author + (d.verified ? " ✓" : "");
  info.append(tr, au);
  head.append(avEl, info);
  box.appendChild(head);

  const badges = document.createElement("div");
  badges.className = "hub-d-badges";
  const addB = (txt, cls = "") => {
    const s = document.createElement("span");
    s.className = "hub-badge" + (cls ? " " + cls : "");
    s.textContent = txt;
    badges.appendChild(s);
  };
  if (d.pinned && d.e2e_tested) addB(t("hub.badge_e2e"), "hub-badge--pin");
  if (d.compatible) addB(d.kind === "embed" ? t("hub.compat_embed") : t("hub.compat"), "hub-badge--ok");
  else addB(t("hub.ext_arch"), "hub-badge--warn");
  if (d.pipeline) addB(d.pipeline.replace(/-/g, " "), "hub-badge--purple");
  if (d.pipeline === "image-text-to-text" || (d.tags || []).includes("vision")) addB("Vision", "hub-badge--sky");
  if (d.arch) addB(`Arch: ${d.arch}`);
  if (d.base_model) addB(`Base: ${d.base_model}`);
  box.appendChild(badges);

  if (d.pinned && d.e2e_key) {
    const e2e = document.createElement("div");
    e2e.className = "hub-e2e-card";
    const p1 = document.createElement("div");
    p1.className = "hub-e2e-card__note";
    p1.textContent = t(d.e2e_key);
    e2e.appendChild(p1);
    if (d.recommended_quant) {
      const p2 = document.createElement("div");
      p2.className = "hub-e2e-card__rec mono";
      p2.textContent = t("hub.rec_line", { quant: d.recommended_quant, hw: d.hw_tier || "-" });
      e2e.appendChild(p2);
    }
    box.appendChild(e2e);
  }

  const files = d.files || [];
  if (files.length) {
    const bar = document.createElement("div");
    bar.className = "hub-action-bar";
    const sel = document.createElement("select");
    sel.id = "hub-quant-sel";
    sel.className = "field-in mono hub-quant-sel";
    let recIdx = -1;
    let instIdx = -1;
    files.forEach((f, idx) => {
      if (instIdx < 0 && f.installed && f.role === "model" && f.compatible) instIdx = idx;
      if (recIdx < 0 && f.recommended) recIdx = idx;
      const opt = document.createElement("option");
      opt.value = String(idx);
      const flags = [];
      if (f.recommended) flags.push(t("hub.rec_short"));
      if (f.installed) flags.push(t("common.installed"));
      if (f.role === "mmproj") flags.push("mmproj");
      else if (f.role === "split") flags.push("Split");
      else if (!f.compatible) flags.push(t("common.incomp"));
      opt.textContent = `${f.quant} · ${f.filename} (${fmtSizeBytes(f.size)})${flags.length ? " · " + flags.join(", ") : ""}`;
      sel.appendChild(opt);
    });
    if (instIdx >= 0) sel.value = String(instIdx);
    else if (recIdx >= 0) sel.value = String(recIdx);
    const cta = document.createElement("button");
    cta.id = "hub-cta-btn";
    cta.type = "button";
    cta.className = "btn-hub-dl";
    const del = document.createElement("button");
    del.id = "hub-del-btn";
    del.type = "button";
    del.className = "btn-hub-del";
    del.hidden = true;
    sel.onchange = syncHubActionBar;
    bar.append(sel, cta, del);
    box.appendChild(bar);
    const warn = document.createElement("div");
    warn.id = "hub-quant-warn";
    warn.className = "hub-warn-note";
    warn.hidden = true;
    box.appendChild(warn);
  }

  const meta = document.createElement("div");
  meta.className = "hub-meta-strip mono";
  const addM = (txt) => {
    if (!txt) return;
    const s = document.createElement("span");
    s.className = "hub-meta-pill";
    s.textContent = txt;
    meta.appendChild(s);
  };
  if (d.last_modified) addM(`⏱ ${fmtIsoAge(d.last_modified)}`);
  if (d.created_at) addM(`📅 ${fmtMonthYear(d.created_at)}`);
  addM(`↓ ${fmtCompact(d.downloads)}`);
  addM(`♥ ${fmtCompact(d.likes)}`);
  if (d.params) addM(`⚙ ${fmtParams(d.params)}`);
  if (d.context_length) addM(`Ctx ${fmtK(d.context_length)}`);
  if (d.library) addM(d.library);
  if (d.license) addM(`⚖ ${d.license}`);
  box.appendChild(meta);

  if (files.length > 1) {
    const det = document.createElement("details");
    det.className = "hub-files-det";
    const sum = document.createElement("summary");
    sum.textContent = t("hub.view_files", { n: files.length });
    det.appendChild(sum);
    const tbl = document.createElement("div");
    tbl.className = "hub-files-tbl";
    files.forEach((f, idx) => {
      const r = document.createElement("div");
      r.className = "hub-file-row mono";
      const fn = document.createElement("span");
      fn.className = "hub-file-name";
      fn.title = f.path;
      fn.textContent = f.filename;
      const qt = document.createElement("span");
      qt.className = "quant-pill";
      qt.textContent = f.quant;
      const sz = document.createElement("span");
      sz.className = "muted";
      sz.textContent = fmtSizeBytes(f.size);
      const b = document.createElement("button");
      b.type = "button";
      b.className = f.installed ? "btn-ghost btn-xs" : "btn-xs-hf";
      b.textContent = f.installed ? t("common.load") : t("common.download");
      b.disabled = Boolean(d.gated) || (f.installed && !f.compatible);
      b.onclick = () => {
        if ($("hub-quant-sel")) { $("hub-quant-sel").value = String(idx); syncHubActionBar(); }
        if (f.installed && f.local_id) loadLocalModelFromHub(f.local_id, f.kind === "embed");
        else startHubDownload(d.id, f);
      };
      const acts = document.createElement("span");
      acts.className = "hub-file-acts";
      acts.appendChild(b);
      if (f.installed && f.local_id) {
        const db = document.createElement("button");
        db.type = "button";
        db.className = "btn-xs-del";
        const actNow = isLocalModelActive(f.local_id);
        db.disabled = actNow;
        db.textContent = t("hub.del_short");
        if (actNow) db.setAttribute("data-tip", t("hub.del_active_err"));
        db.onclick = () => openHubDeleteModal(f.local_id, { id: f.local_id, file: f.filename, size: f.size });
        acts.appendChild(db);
      }
      r.append(fn, qt, sz, acts);
      tbl.appendChild(r);
    });
    det.appendChild(tbl);
    box.appendChild(det);
  }

  const rd = document.createElement("div");
  rd.className = "hub-readme md";
  if (d.readme) {
    rd.innerHTML = markdown(d.readme);
  } else {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = t("hub.no_readme");
    rd.appendChild(p);
  }
  box.appendChild(rd);
  syncHubActionBar();
}

async function loadHubDetail(repoId) {
  hubSelectedId = repoId;
  renderHubDiscoverList();
  const box = $("hub-detail");
  box.textContent = "";
  const loading = document.createElement("div");
  loading.className = "hub-empty muted";
  loading.textContent = t("hub.loading_card", { repo: repoId });
  box.appendChild(loading);
  try {
    const r = await fetch(`api/hf/model?repo=${encodeURIComponent(repoId)}`, { cache: "no-store" });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || t("hub.hf_err"));
    if (hubSelectedId !== repoId) return;
    renderHubDetail(d);
  } catch (e) {
    box.textContent = "";
    const err = document.createElement("div");
    err.className = "hub-empty";
    err.style.color = "var(--err)";
    err.textContent = e.message || t("hub.hf_conn_err");
    box.appendChild(err);
  }
}

async function fetchHubSearch() {
  if (hubMode === "local") {
    renderHubLocalList();
    return;
  }
  const q = ($("hub-search-in").value || "").trim();
  const preset = $("hub-preset").value || "recommended";
  const sort = $("hub-sort").value || "trending";
  $("hub-list-title").textContent = t("hub.searching");
  try {
    const url = `api/hf/search?q=${encodeURIComponent(q)}&preset=${encodeURIComponent(preset)}&sort=${encodeURIComponent(sort)}&limit=24`;
    const r = await fetch(url, { cache: "no-store" });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || t("hub.search_err"));
    hubResults = d.models || [];
    renderHubDiscoverList();
    if (hubResults.length && (!hubSelectedId || !hubResults.some((m) => m.id === hubSelectedId))) {
      loadHubDetail(hubResults[0].id);
    }
  } catch (e) {
    $("hub-list-title").textContent = t("hub.search_err");
    toast(e.message || t("hub.hf_err"));
  }
}

function openHubView(preset = null) {
  updateHubHw();
  pollHubDownloads(false);
  if (preset && $("hub-preset")) {
    $("hub-preset").value = preset;
    $("hub-search-in").value = "";
    $("hub-search-clear").hidden = true;
    hubMode = "discover";
    syncHubModeUI();
    fetchHubSearch();
    return;
  }
  if (!hubInited) {
    hubInited = true;
    fetchHubSearch();
  } else if (hubMode === "local") {
    renderHubLocalList();
  }
}

function syncHubModeUI() {
  $("hub-mode-discover").classList.toggle("is-active", hubMode === "discover");
  $("hub-mode-local").classList.toggle("is-active", hubMode === "local");
  $("hub-preset").hidden = hubMode !== "discover";
  $("hub-sort").hidden = hubMode !== "discover";
}

function chatCatalogText(c) {
  const parts = [chatTitle(c)];
  for (const m of (c.messages || []).slice(0, 4)) {
    if (m.text) parts.push(m.text.slice(0, 240));
  }
  return parts.join(" · ").slice(0, 800);
}

async function catalogChats(targets, silent = false) {
  const valid = (targets || []).filter((c) => c && (c.messages || []).length > 0);
  if (!valid.length) {
    if (!silent) toast(t("sem.no_chats"));
    return;
  }
  const btn = $("chat-cat-run");
  if (!silent && btn) { btn.disabled = true; btn.textContent = t("sem.indexing"); }
  try {
    const r = await fetch("api/embed/catalog_chats", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chats: valid.map((c) => ({ id: c.id, text: chatCatalogText(c) })) }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || t("sem.unavail"));
    const res = d.results || {};
    let tagged = 0;
    for (const c of valid) {
      delete c._catPending;
      if (res[c.id]) {
        c.category = res[c.id];
        store.put(c);
        tagged += 1;
      }
    }
    renderList();
    if (!silent) toast(t("sem.done_toast", { n: tagged, ms: d.elapsed_ms }));
  } catch (e) {
    for (const c of valid) delete c._catPending;
    if (!silent) toast(e.message || t("toast.cat_err"));
  } finally {
    if (!silent && btn) { btn.disabled = false; btn.textContent = t("sem.index_all"); }
  }
}

async function runSemanticChatSearch() {
  const q = ($("chat-filter").value || "").trim();
  if (!q) {
    chatSemScores = null;
    renderList();
    return;
  }
  const valid = chats.filter((c) => (c.messages || []).length > 0);
  if (!valid.length) return;
  try {
    const r = await fetch("api/embed/search_chats", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, chats: valid.map((c) => ({ id: c.id, text: chatCatalogText(c) })) }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || t("sem.err"));
    chatSemScores = new Map((d.ranked || []).map((x) => [x.id, x.score]));
    renderList();
  } catch (e) {
    toast(e.message || t("sem.unavail"));
  }
}

function bindHubAndCatalogEvents() {
  $("tab-hub").onclick = () => setView("hub");
  const goHub = () => { closePopovers(); setView("hub"); };
  if ($("pop-open-hub")) $("pop-open-hub").onclick = goHub;
  if ($("qd-open-hub")) $("qd-open-hub").onclick = goHub;
  if ($("p-open-hub")) $("p-open-hub").onclick = goHub;

  $("hub-mode-discover").onclick = () => { hubMode = "discover"; syncHubModeUI(); fetchHubSearch(); };
  $("hub-mode-local").onclick = () => { hubMode = "local"; syncHubModeUI(); renderHubLocalList(); };
  $("hub-preset").onchange = () => fetchHubSearch();
  $("hub-sort").onchange = () => fetchHubSearch();
  $("hub-search-in").oninput = () => {
    const has = Boolean($("hub-search-in").value.trim());
    $("hub-search-clear").hidden = !has;
    clearTimeout(hubSearchTimer);
    hubSearchTimer = setTimeout(() => fetchHubSearch(), hubMode === "local" ? 120 : 380);
  };
  $("hub-search-in").onkeydown = (e) => {
    if (e.key === "Enter") { e.preventDefault(); clearTimeout(hubSearchTimer); fetchHubSearch(); }
  };
  $("hub-search-clear").onclick = () => {
    $("hub-search-in").value = "";
    $("hub-search-clear").hidden = true;
    fetchHubSearch();
  };
  $("hub-detail").onclick = (e) => {
    const copyCode = e.target.closest("[data-copy-code]");
    if (copyCode) {
      const txt = copyCode.closest(".code-card")?.querySelector("code")?.textContent || "";
      if (txt) navigator.clipboard.writeText(txt).then(() => toast(t("toast.code_copied")));
    }
  };

  $("chat-cat-auto").checked = chatCatAuto;
  $("chat-cat-btn").onclick = () => {
    const bar = $("rail-cat-bar");
    bar.hidden = !bar.hidden;
    $("chat-cat-btn").setAttribute("aria-expanded", String(!bar.hidden));
  };
  $("chat-cat-auto").onchange = () => {
    chatCatAuto = $("chat-cat-auto").checked;
    pref.set("chat_catalog", chatCatAuto ? "1" : "0");
    toast(chatCatAuto ? t("toast.cat_auto_on") : t("toast.cat_auto_off"));
    if (chatCatAuto) {
      const missing = chats.filter((c) => !c.category && (c.messages || []).length > 0);
      if (missing.length) catalogChats(missing, false);
    }
  };
  $("chat-cat-run").onclick = () => catalogChats(chats, false);
  $("chat-sem-btn").onclick = () => {
    chatSemMode = !chatSemMode;
    $("chat-sem-btn").classList.toggle("is-active", chatSemMode);
    $("chat-filter").placeholder = chatSemMode ? t("rail.search_sem_ph") : t("rail.search_ph");
    if (!chatSemMode) { chatSemScores = null; renderList(); }
    else if ($("chat-filter").value.trim()) runSemanticChatSearch();
    else toast(t("toast.sem_hint"));
  };
  $("chat-filter").onkeydown = (e) => {
    if (e.key === "Enter" && chatSemMode) { e.preventDefault(); runSemanticChatSearch(); }
  };
}

const UPD_BUSY_STATES = new Set(["downloading", "verifying", "extracting", "applying"]);

function updateStatusText(u) {
  if (!u) return t("update.status_up_to_date");
  if (u.state === "downloading") {
    const mb = fmt((u.speed_bps || 0) / 1048576, 1);
    if (u.bytes_total > 0) return t("update.status_downloading", { pct: fmt(u.pct || 0, 1), mb });
    return t("update.status_downloading_mb", { done: fmt((u.bytes_done || 0) / 1048576, 1), mb });
  }
  if (u.state === "verifying") return t("update.status_verifying");
  if (u.state === "extracting") return t("update.status_extracting");
  if (u.state === "ready") return t("update.status_ready");
  if (u.state === "applying") return t("update.status_applying");
  if (u.state === "updated") return t("update.status_updated");
  if (u.state === "error") return t("update.status_error");
  if (u.available) return t("update.status_available", { ver: u.latest });
  return t("update.status_up_to_date");
}

function stopUpdatePoll() {
  if (updatePollTimer) {
    clearInterval(updatePollTimer);
    updatePollTimer = 0;
  }
}

function startUpdatePoll() {
  if (updatePollTimer) return;
  updatePollTimer = setInterval(async () => {
    try {
      const r = await fetch("api/update", { cache: "no-store" });
      if (!r.ok) return;
      updateInfo = await r.json();
      renderUpdateUI();
      if (!["downloading", "verifying", "extracting"].includes(updateInfo.state)) stopUpdatePoll();
    } catch {}
  }, 700);
}

function waitUpdateReconnect() {
  if (updateReconnecting) return;
  updateReconnecting = true;
  stopUpdatePoll();
  const started = Date.now();
  const probe = async () => {
    if (Date.now() - started > 60000) {
      updateReconnecting = false;
      return;
    }
    try {
      const r = await fetch("health", { cache: "no-store" });
      if (r.ok) {
        location.reload();
        return;
      }
    } catch {}
    setTimeout(probe, 1200);
  };
  setTimeout(probe, 2600);
}

function renderUpdateUI() {
  const u = updateInfo;
  if (!u) return;
  const active = UPD_BUSY_STATES.has(u.state) || u.state === "ready";
  const pill = $("update-pill");
  if (pill) {
    pill.hidden = !(u.available && (!u.skipped || active));
    $("update-pill-ver").textContent = u.latest_tag || `v${u.latest}`;
  }

  if ($("p-upd-ver")) $("p-upd-ver").textContent = `v${u.current}`;
  const stEl = $("p-upd-status");
  if (stEl) {
    stEl.textContent = updateChecking ? t("update.panel_checking") : updateStatusText(u);
    stEl.dataset.st = u.state === "error" ? "err" : (UPD_BUSY_STATES.has(u.state) ? "busy" : ((u.available || u.state === "ready") ? "avail" : "ok"));
  }
  if ($("p-upd-auto")) $("p-upd-auto").checked = Boolean(u.auto_check);
  if ($("p-upd-check")) {
    $("p-upd-check").disabled = updateChecking || UPD_BUSY_STATES.has(u.state);
    $("p-upd-check").textContent = updateChecking ? t("update.panel_checking") : t("update.panel_check");
  }
  if ($("p-upd-open")) $("p-upd-open").hidden = !(u.available || active);

  if (["downloading", "verifying", "extracting"].includes(u.state)) startUpdatePoll();
  else stopUpdatePoll();

  const dlg = $("update-modal");
  if (!dlg) return;
  $("upd-cur-ver").textContent = `v${u.current}`;
  $("upd-new-ver").textContent = u.latest_tag || `v${u.latest}`;
  const modeKey = u.install_mode === "portable" ? "update.mode_portable" : (u.install_mode === "git" ? "update.mode_git" : "update.mode_source");
  const metaParts = [t(modeKey)];
  if (u.asset_size) metaParts.push(fmtSizeBytes(u.asset_size));
  if (u.published_at) {
    const dt = fmtMonthYear(u.published_at);
    if (dt) metaParts.push(dt);
  }
  $("upd-meta").textContent = metaParts.join(" · ");
  $("upd-notes").textContent = (u.notes || "").trim() || t("update.notes_empty");
  const ghHref = safeHttpUrl(u.release_url) || "https://github.com/ilitor/litor/releases";
  $("upd-gh").href = ghHref;

  const progWrap = $("upd-prog-wrap");
  const showProg = UPD_BUSY_STATES.has(u.state);
  progWrap.hidden = !showProg;
  if (showProg) {
    $("upd-prog-lbl").textContent = updateStatusText(u);
    const pct = u.state === "downloading" ? Math.max(0, Math.min(100, Number(u.pct || 0))) : 100;
    $("upd-prog-fill").style.width = `${pct}%`;
    $("upd-cancel").hidden = u.state === "applying";
  }

  const msgEl = $("upd-msg");
  if (u.error) {
    msgEl.hidden = false;
    msgEl.dataset.kind = "err";
    msgEl.textContent = u.error;
  } else if (u.state === "updated") {
    msgEl.hidden = false;
    msgEl.dataset.kind = "ok";
    msgEl.textContent = u.message === "rebuild engine" ? t("update.toast_git_rebuild") : t("update.toast_git_ok");
  } else if (u.state === "ready") {
    msgEl.hidden = false;
    msgEl.dataset.kind = "ok";
    msgEl.textContent = t("update.status_ready");
  } else {
    msgEl.hidden = true;
    msgEl.textContent = "";
  }

  $("upd-skip").hidden = !(u.available && !UPD_BUSY_STATES.has(u.state) && u.state !== "ready");
  const actBtn = $("upd-action");
  if (u.state === "ready") {
    actBtn.hidden = false;
    actBtn.disabled = false;
    actBtn.textContent = t("update.btn_apply");
  } else if (UPD_BUSY_STATES.has(u.state)) {
    actBtn.hidden = false;
    actBtn.disabled = true;
    actBtn.textContent = updateStatusText(u);
  } else if (u.can_auto_update) {
    actBtn.hidden = false;
    actBtn.disabled = false;
    actBtn.textContent = t("update.btn_now");
  } else if (u.can_git_pull) {
    actBtn.hidden = false;
    actBtn.disabled = false;
    actBtn.textContent = t("update.btn_git");
  } else {
    actBtn.hidden = true;
  }
}

function openUpdateModal() {
  if (!$("update-modal")) return;
  renderUpdateUI();
  if (!$("update-modal").open) $("update-modal").showModal();
}

async function sendUpdateAction(payload) {
  const r = await fetch("api/update", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const j = await r.json();
  if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
  updateInfo = j;
  renderUpdateUI();
  return j;
}

async function checkUpdatesNow() {
  if (updateChecking) return;
  updateChecking = true;
  renderUpdateUI();
  try {
    const j = await sendUpdateAction({ action: "check" });
    if (j.error) toast(j.error);
    else if (j.available) {
      toast(t("update.toast_avail", { ver: j.latest }));
      openUpdateModal();
    } else {
      toast(t("update.toast_up_to_date", { ver: j.current }));
    }
  } catch (e) {
    toast(e.message || t("update.status_error"));
  } finally {
    updateChecking = false;
    renderUpdateUI();
  }
}

function bindUpdateEvents() {
  if ($("update-pill")) $("update-pill").onclick = openUpdateModal;
  if ($("p-upd-open")) $("p-upd-open").onclick = openUpdateModal;
  if ($("p-upd-check")) $("p-upd-check").onclick = checkUpdatesNow;
  if ($("p-upd-auto")) {
    $("p-upd-auto").onchange = async () => {
      try {
        await sendUpdateAction({ action: "prefs", auto_check: Boolean($("p-upd-auto").checked) });
      } catch (e) {
        toast(e.message || t("update.status_error"));
      }
    };
  }
  const dlg = $("update-modal");
  if (!dlg) return;
  $("upd-close").onclick = () => dlg.close();
  $("upd-later").onclick = () => dlg.close();
  dlg.onclick = (e) => { if (e.target === dlg) dlg.close(); };
  $("upd-skip").onclick = async () => {
    if (!updateInfo || !updateInfo.latest) return;
    try {
      const ver = updateInfo.latest;
      await sendUpdateAction({ action: "prefs", skip_version: ver });
      dlg.close();
      toast(t("update.toast_skipped", { ver }));
    } catch (e) {
      toast(e.message || t("update.status_error"));
    }
  };
  $("upd-cancel").onclick = async () => {
    try {
      await sendUpdateAction({ action: "cancel" });
    } catch (e) {
      toast(e.message || t("update.status_error"));
    }
  };
  $("upd-action").onclick = async () => {
    if (!updateInfo) return;
    try {
      if (updateInfo.state === "ready") {
        if (anyBusy()) { toast(t("update.busy_apply")); return; }
        await sendUpdateAction({ action: "apply" });
        toast(t("update.toast_restarting"));
        waitUpdateReconnect();
        return;
      }
      const res = await sendUpdateAction({ action: "download" });
      if (res.state === "updated") {
        toast(res.engine_changed ? t("update.toast_git_rebuild") : t("update.toast_git_ok"));
      } else if (["downloading", "verifying", "extracting"].includes(res.state)) {
        startUpdatePoll();
      }
    } catch (e) {
      toast(e.message || t("update.status_error"));
    }
  };
}

function bindEvents() {
  initHoverTips();
  bindEmbedEvents();
  bindHubAndCatalogEvents();
  $("tab-chat").onclick = () => setView("chat");
  $("tab-panel").onclick = () => setView("panel");
  $("rail-gpu-btn").onclick = () => setView("panel");
  $("top-runtime-pill").onclick = () => {
    if (activeView === "chat") setDrawer(!$("view-chat").classList.contains("drawer-open"));
    else setView("panel");
  };
  if ($("drawer-btn")) $("drawer-btn").onclick = () => setDrawer(!$("view-chat").classList.contains("drawer-open"));
  $("drawer-close").onclick = () => setDrawer(false);

  $("new-chat").onclick = () => selectChat(newChatObj());
  $("session-id-btn").onclick = () => {
    if (chat && chat.id) navigator.clipboard.writeText(chat.id).then(() => toast(t("toast.sid_copied", { id: chat.id })));
  };
  $("copy-session-diag").onclick = () => {
    if (chat) navigator.clipboard.writeText(buildSessionDiagnostic()).then(() => toast(t("toast.diag_copied")));
  };
  $("p-req-body").onclick = (e) => {
    const b = e.target.closest("[data-copy-text]");
    if (b) navigator.clipboard.writeText(b.dataset.copyText).then(() => toast(t("toast.copied_val", { val: b.dataset.copyText })));
  };
  $("chat-filter").oninput = renderList;
  $("export-chat-btn").onclick = exportChatMd;
  $("import-chat-btn").onclick = () => $("import-chat-file").click();
  $("import-chat-file").onchange = (e) => { importChatMd(e.target.files[0]); e.target.value = ""; };
  $("menu-btn").onclick = () => { $("rail").classList.add("is-open"); $("scrim").hidden = false; };
  $("scrim").onclick = closeMobileRail;

  $("qd-apply").onclick = applyRuntime;
  $("p-apply").onclick = applyRuntime;
  if ($("p-dir-add")) $("p-dir-add").onclick = () => {
    const p = ($("p-dir-in") ? $("p-dir-in").value : "").trim();
    if (p) mutateModelDirs("add", p);
  };
  if ($("p-dir-in")) $("p-dir-in").onkeydown = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      const p = $("p-dir-in").value.trim();
      if (p) mutateModelDirs("add", p);
    }
  };
  if ($("p-dirs-rescan")) $("p-dirs-rescan").onclick = () => mutateModelDirs("rescan");
  if ($("qd-turbo")) $("qd-turbo").onchange = (e) => { draft.turbo = Boolean(e.target.checked); renderAllRuntime(); };
  if ($("p-turbo")) $("p-turbo").onchange = (e) => { draft.turbo = Boolean(e.target.checked); renderAllRuntime(); };
  $("qd-unload").onclick = unloadEngine;
  $("p-unload-btn").onclick = unloadEngine;
  $("qd-load").onclick = loadEngine;
  $("p-load-btn").onclick = loadEngine;
  $("p-req-all").onclick = () => { showAllReqs = !showAllReqs; fetchPanel(false); };

  $("theme-btn").onclick = () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    pref.set("theme", next);
  };

  $("model-pick-btn").onclick = () => togglePopover("model-pop");
  $("pop-open-motor").onclick = () => { closePopovers(); setDrawer(true); };
  $("effort-pick-btn").onclick = () => togglePopover("effort-pop");
  $("effort-list").querySelectorAll(".effort-opt").forEach((b) => {
    b.onclick = () => {
      effort = b.dataset.effort;
      pref.set("effort", effort);
      syncEffortUI();
      closePopovers();
      refreshContextExact(false);
    };
  });

  $("web-btn").onclick = () => {
    webSearchOn = !webSearchOn;
    pref.set("websearch", webSearchOn ? "1" : "0");
    syncWebSearchUI();
    toast(webSearchOn ? t("web.toggled_on", { prov: PROV_SHORT[searchCfg.provider] || "Auto" }) : t("web.toggled_off"), 2400);
  };
  $("web-cfg-btn").onclick = () => togglePopover("search-pop");
  $("ws-save-btn").onclick = () => saveSearchConfig(true);
  $("search-test-btn").onclick = testWebSearch;
  $("ctx-meter-btn").onclick = () => togglePopover("ctx-pop");
  if ($("session-ctx-btn")) $("session-ctx-btn").onclick = () => togglePopover("ctx-pop");
  $("ctx-new-chat").onclick = () => { closePopovers(); selectChat(newChatObj()); };

  $("sampling-btn").onclick = () => togglePopover("sampling-pop");
  $("s-temp").oninput = () => { sampling.temperature = Number($("s-temp").value); $("o-temp").textContent = sampling.temperature.toFixed(2); saveSampling(); };
  $("s-topp").oninput = () => { sampling.top_p = Number($("s-topp").value); $("o-topp").textContent = sampling.top_p.toFixed(2); saveSampling(); };
  $("s-topk").oninput = () => { sampling.top_k = Number($("s-topk").value); $("o-topk").textContent = fmtTopK(sampling.top_k); saveSampling(); };
  $("s-max").oninput = () => { sampling.max_tokens = $("s-max").value ? Number($("s-max").value) : null; saveSampling(); };
  $("s-sys").oninput = () => { sampling.system = $("s-sys").value; saveSampling(); refreshContextExact(false); };
  $("samp-reset").onclick = () => { sampling = {}; saveSampling(); syncSamplingInputs(); refreshContextExact(false); toast(t("toast.samp_reset")); };

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".composer-wrap") && !e.target.closest("#session-ctx-btn")) {
      closePopovers();
    }
  });

  $("starters").querySelectorAll("button").forEach((b) => {
    b.onclick = () => { $("input").value = b.dataset.prompt; autosize(); send(); };
  });

  $("composer").onsubmit = (e) => { e.preventDefault(); send(); };
  $("stop-btn").onclick = () => stopChat(chat);
  $("input").oninput = () => { autosize(); refreshContextExact(false); };
  $("input").onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
  };
  $("input").onpaste = (e) => {
    const files = [...(e.clipboardData?.files || [])];
    if (files.length) { e.preventDefault(); addFiles(files); }
  };
  $("attach-btn").onclick = () => $("file-input").click();
  $("file-input").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };

  const dz = $("drop-zone");
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("is-drag"); };
  dz.ondragleave = (e) => { if (!dz.contains(e.relatedTarget)) dz.classList.remove("is-drag"); };
  dz.ondrop = (e) => {
    e.preventDefault();
    dz.classList.remove("is-drag");
    if (e.dataTransfer?.files?.length) addFiles(e.dataTransfer.files);
  };

  $("chat").onclick = (e) => {
    const previewHtml = e.target.closest("[data-preview-html]");
    if (previewHtml) {
      const card = previewHtml.closest(".code-card");
      const codeEl = card && card.querySelector("code");
      if (codeEl) openHtmlPreview(codeEl.textContent, card);
      return;
    }
    const copyCode = e.target.closest("[data-copy-code]");
    if (copyCode) {
      const txt = copyCode.closest(".code-card").querySelector("code").textContent;
      navigator.clipboard.writeText(txt).then(() => toast(t("toast.code_copied")));
      return;
    }
    const copyReq = e.target.closest("[data-copy-req]");
    if (copyReq) {
      const idx = Number(copyReq.closest(".msg").dataset.idx);
      const m = chat.messages[idx];
      if (m && m.reqId) navigator.clipboard.writeText(m.reqId).then(() => toast(t("toast.req_copied", { id: m.reqId })));
      return;
    }
    const copySid = e.target.closest("[data-copy-sid]");
    if (copySid) {
      if (chat && chat.id) navigator.clipboard.writeText(chat.id).then(() => toast(t("toast.sid_copied", { id: chat.id })));
      return;
    }
    const copyThink = e.target.closest("[data-copy-think]");
    if (copyThink) {
      const idx = Number(copyThink.closest(".msg").dataset.idx);
      const m = chat.messages[idx];
      if (m && m.reasoning) navigator.clipboard.writeText(m.reasoning).then(() => toast(t("toast.think_copied")));
      return;
    }
    const copyDiag = e.target.closest("[data-copy-diag]");
    if (copyDiag) {
      const idx = Number(copyDiag.closest(".msg").dataset.idx);
      const m = chat.messages[idx];
      if (m) navigator.clipboard.writeText(buildTurnDiagnostic(m, idx)).then(() => toast(t("toast.turn_diag_copied")));
      return;
    }
    const copyMsg = e.target.closest("[data-copy-msg]");
    if (copyMsg) {
      const idx = Number(copyMsg.closest(".msg").dataset.idx);
      const m = chat.messages[idx];
      const txt = (m && (m.text || m.reasoning)) || "";
      if (txt) navigator.clipboard.writeText(txt).then(() => toast(t("toast.reply_copied")));
      return;
    }
    const regen = e.target.closest("[data-regen]");
    if (regen && !chatJob(chat)) {
      const last = chat.messages[chat.messages.length - 1];
      if (last && last.role === "assistant") chat.messages.pop();
      generate(chat);
      return;
    }
    const copyUser = e.target.closest("[data-copy-user]");
    if (copyUser) {
      const idx = Number(copyUser.closest(".msg").dataset.idx);
      const m = chat.messages[idx];
      const txt = (m && m.text) || "";
      if (txt) copyText(txt).then((ok) => { if (ok) toast(t("toast.copied")); });
      return;
    }
    const rewind = e.target.closest("[data-rewind]");
    if (rewind && !chatJob(chat)) {
      const idx = Number(rewind.closest(".msg").dataset.idx);
      const m = chat.messages[idx];
      if (m) {
        $("input").value = m.text || "";
        chat.messages = chat.messages.slice(0, idx);
        renderChat();
        saveChat();
        autosize();
        refreshContextExact(true);
        $("input").focus();
      }
    }
  };

  document.querySelectorAll("[data-copy-el]").forEach((btn) => {
    btn.onclick = () => {
      const txt = $(btn.dataset.copyEl).textContent;
      navigator.clipboard.writeText(txt).then(() => toast(t("toast.copied")));
    };
  });

  if ($("chat-layout-seg")) {
    $("chat-layout-seg").querySelectorAll("[data-chat-layout]").forEach((btn) => {
      btn.onclick = () => setChatLayout(btn.dataset.chatLayout);
    });
  }
  if ($("hub-del-modal")) {
    $("hub-del-close").onclick = () => $("hub-del-modal").close();
    $("hub-del-cancel").onclick = () => $("hub-del-modal").close();
    $("hub-del-confirm").onclick = confirmHubDelete;
    $("hub-del-modal").onclick = (e) => { if (e.target === $("hub-del-modal")) $("hub-del-modal").close(); };
  }
  if ($("lang-btn") && $("lang-modal")) {
    $("lang-btn").onclick = () => $("lang-modal").showModal();
    $("lang-close").onclick = () => $("lang-modal").close();
    $("lang-modal").onclick = (e) => { if (e.target === $("lang-modal")) $("lang-modal").close(); };
    $("lang-list").querySelectorAll("[data-lang-pick]").forEach((btn) => {
      btn.onclick = () => {
        if (window.LitorI18n) window.LitorI18n.setLang(btn.dataset.langPick, true);
        $("lang-modal").close();
      };
    });
  }
  bindUpdateEvents();

  $("lightbox").onclick = () => $("lightbox").close();
  $("preview-close").onclick = () => $("preview-modal").close();
  $("preview-modal").onclick = (e) => { if (e.target === $("preview-modal")) $("preview-modal").close(); };
  $("preview-modal").addEventListener("close", () => {
    previewState.seq += 1;
    const f = $("preview-frame");
    f.removeAttribute("srcdoc");
    f.src = "about:blank";
  });
  $("preview-vp").querySelectorAll("button").forEach((b) => {
    b.onclick = () => setPreviewViewport(b.dataset.vp);
  });
  $("preview-reload").onclick = () => {
    if (previewState.url) {
      $("preview-frame").src = `${previewState.url}?r=${Date.now()}`;
    } else if (previewState.raw) {
      openHtmlPreview(previewState.raw, null);
    }
  };
  $("preview-download").onclick = () => {
    const mime = /\.svg$/i.test(previewState.name) ? "image/svg+xml;charset=utf-8" : "text/html;charset=utf-8";
    const url = URL.createObjectURL(new Blob([previewState.raw], { type: mime }));
    const a = document.createElement("a");
    a.href = url;
    a.download = previewState.name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  $("preview-tab").onclick = () => {
    if (previewState.url) {
      window.open(previewState.url, "_blank", "noopener,noreferrer");
    }
  };
  $("words-btn").onclick = openWords;
  $("pair-add").onclick = () => addPairRow();
  $("words-clear").onclick = () => { $("pairs").innerHTML = ""; addPairRow(); };
  $("words-apply").onclick = async () => {
    const pairs = [...$("pairs").querySelectorAll(".pair-row")]
      .map((r) => [...r.querySelectorAll("input")].map((i) => i.value.trim()))
      .filter(([a, b]) => a && b);
    const r = await fetch("litor/swaps", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pairs }),
    });
    if (r.ok) {
      const d = await r.json();
      $("words-rows").textContent = t("toast.swaps_rows", { n: d.rows || 0 });
      toast(t("toast.swaps_ok"));
    } else {
      toast(t("toast.swaps_err"));
    }
  };

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); closePopovers(); setView("chat"); selectChat(newChatObj()); }
    if ((e.ctrlKey || e.metaKey) && e.key === ",") { e.preventDefault(); closePopovers(); if (activeView === "chat") setDrawer(!$("view-chat").classList.contains("drawer-open")); }
    if (e.key === "Escape") {
      if ($("preview-modal").open || $("words-modal").open || $("lightbox").open || ($("lang-modal") && $("lang-modal").open) || ($("update-modal") && $("update-modal").open) || ($("hub-del-modal") && $("hub-del-modal").open)) return;
      if (POPOVERS.some((id) => $(id) && !$(id).hidden)) { closePopovers(); return; }
      if (chatJob(chat)) stopChat(chat);
    }
  });
}

async function boot() {
  if (window.LitorI18n) {
    await window.LitorI18n.init();
    window.LitorI18n.onChange(() => {
      syncEffortUI();
      paintTopBar();
      paintComposerModel();
      renderAllRuntime();
      renderPanel();
      renderUpdateUI();
      renderList();
      renderChat();
      renderSearchPop();
      renderEmbedLists();
      if (embedState) renderEmbedStatus(embedState);
      if (embedLastResult) renderEmbedResults(embedLastResult);
      updateHubHw();
      renderHubDownloads();
      if (hubMode === "local") renderHubLocalList();
      else if (hubResults.length) renderHubDiscoverList();
      if (hubDetail) renderHubDetail(hubDetail);
      if ($("chat-filter")) $("chat-filter").placeholder = chatSemMode ? t("rail.search_sem_ph") : t("rail.search_ph");
      if (ctxInfo) paintContextMeter(ctxInfo);
    });
  }
  bindEvents();
  setChatLayout(chatLayout, false);
  syncSamplingInputs();
  syncEffortUI();
  syncWebSearchUI();
  setView(activeView);
  setDrawer(pref.get("drawer", "0") === "1");
  chats = await store.all();
  const openId = pref.get("open", "");
  chat = chats.find((c) => c.id === openId) || chats[0] || newChatObj();
  renderChat();
  await fetchPanel(true);
  fetchSearchConfig();
  await reconcileJobs();
  chat = chats.find((c) => c.id === pref.get("open", "")) || chat;
  renderChat();
  syncComposerBusy();
  refreshContextExact(true);
  try {
    const r = await fetch("litor/swaps", { cache: "no-store" });
    $("words-btn").hidden = !r.ok;
  } catch {}
  setInterval(() => fetchPanel(false), 2500);
}

boot();
