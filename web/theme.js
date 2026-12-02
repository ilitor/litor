(function(){
  let t = null;
  let lay = null;
  let lang = null;
  try {
    t = localStorage.getItem("litor.theme");
    lay = localStorage.getItem("litor.chatLayout");
    lang = localStorage.getItem("litor.lang");
  } catch (e) {}
  if (!t) t = matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  if (lay !== "centered" && lay !== "comfortable" && lay !== "wide") lay = "comfortable";
  if (lang !== "en" && lang !== "es" && lang !== "pt") {
    const nav = ((navigator.languages && navigator.languages[0]) || navigator.language || "en").toLowerCase().slice(0, 2);
    lang = nav === "es" || nav === "pt" ? nav : "en";
  }
  const root = document.documentElement;
  root.dataset.theme = t;
  root.dataset.chatLayout = lay;
  root.lang = lang;
})();
