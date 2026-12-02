"use strict";

(function () {
  const SUPPORTED = ["en", "es", "pt"];
  const LOCALE_TAGS = { en: "en-US", es: "es-AR", pt: "pt-BR" };
  const cache = {};
  const listeners = new Set();
  let curLang = "en";
  let dict = {};
  let fallback = {};

  function normLang(raw) {
    const s = String(raw || "").toLowerCase().slice(0, 2);
    return SUPPORTED.includes(s) ? s : "en";
  }

  function detectLang() {
    try {
      const saved = localStorage.getItem("litor.lang");
      if (saved && SUPPORTED.includes(saved)) return saved;
    } catch {}
    const nav = (navigator.languages && navigator.languages[0]) || navigator.language || "en";
    return normLang(nav);
  }

  async function fetchLocale(lang) {
    if (cache[lang]) return cache[lang];
    try {
      const r = await fetch(`web/locales/${lang}.json`, { cache: "no-cache" });
      if (r.ok) {
        cache[lang] = await r.json();
        return cache[lang];
      }
    } catch {}
    return {};
  }

  function t(key, vars = null) {
    let s = dict[key];
    if (s == null) s = fallback[key];
    if (s == null) return key;
    if (vars) {
      for (const [k, v] of Object.entries(vars)) {
        s = s.replaceAll(`{${k}}`, String(v));
      }
    }
    return s;
  }

  function applyDom(root = document) {
    document.documentElement.lang = curLang;
    root.querySelectorAll("[data-i18n]").forEach((el) => {
      const v = t(el.dataset.i18n);
      if (v !== el.dataset.i18n) el.textContent = v;
    });
    root.querySelectorAll("[data-i18n-html]").forEach((el) => {
      const v = t(el.dataset.i18nHtml);
      if (v !== el.dataset.i18nHtml) el.innerHTML = v;
    });
    root.querySelectorAll("[data-i18n-ph]").forEach((el) => {
      const v = t(el.dataset.i18nPh);
      if (v !== el.dataset.i18nPh) el.placeholder = v;
    });
    root.querySelectorAll("[data-i18n-aria]").forEach((el) => {
      const v = t(el.dataset.i18nAria);
      if (v !== el.dataset.i18nAria) el.setAttribute("aria-label", v);
    });
    root.querySelectorAll("[data-i18n-tip]").forEach((el) => {
      const v = t(el.dataset.i18nTip);
      if (v !== el.dataset.i18nTip) el.setAttribute("data-tip", v);
    });
    root.querySelectorAll("[data-i18n-tip-sub]").forEach((el) => {
      const v = t(el.dataset.i18nTipSub);
      if (v !== el.dataset.i18nTipSub) el.setAttribute("data-tip-sub", v);
    });
    root.querySelectorAll("[data-i18n-title]").forEach((el) => {
      const v = t(el.dataset.i18nTitle);
      if (v !== el.dataset.i18nTitle) el.title = v;
    });
    root.querySelectorAll("[data-i18n-prompt]").forEach((el) => {
      const v = t(el.dataset.i18nPrompt);
      if (v !== el.dataset.i18nPrompt) el.dataset.prompt = v;
    });
    const dz = document.getElementById("drop-zone");
    if (dz) dz.dataset.dropHint = t("composer.drop_hint");
    document.querySelectorAll("[data-lang-pick]").forEach((btn) => {
      const active = btn.dataset.langPick === curLang;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
      if (active) {
        const flagSlot = document.getElementById("lang-btn-flag");
        const srcSvg = btn.querySelector(".lang-flag svg");
        if (flagSlot && srcSvg) {
          flagSlot.replaceChildren(srcSvg.cloneNode(true));
        }
      }
    });
    const codeEl = document.getElementById("lang-btn-code");
    if (codeEl) codeEl.textContent = curLang.toUpperCase();
  }

  async function setLang(lang, persist = true) {
    const next = normLang(lang);
    curLang = next;
    if (persist) {
      try { localStorage.setItem("litor.lang", next); } catch {}
    }
    const [enDict, nextDict] = await Promise.all([
      fetchLocale("en"),
      next === "en" ? Promise.resolve(null) : fetchLocale(next),
    ]);
    fallback = enDict || {};
    dict = next === "en" ? fallback : (nextDict || fallback);
    applyDom(document);
    for (const fn of listeners) {
      try { fn(curLang); } catch {}
    }
    return curLang;
  }

  window.LitorI18n = {
    SUPPORTED,
    t,
    lang: () => curLang,
    localeTag: () => LOCALE_TAGS[curLang] || "en-US",
    detectLang,
    setLang,
    applyDom,
    onChange(fn) { listeners.add(fn); },
    init() { return setLang(detectLang(), false); },
  };
})();
