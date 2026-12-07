// Sherlock AI web UI. Dependency-free SPA (Cytoscape for the graph view).
// SECURITY: all evidence-derived text is inserted with textContent (via h()), never innerHTML.

const $app = document.getElementById("app");
const state = { user: null, es: null, esCase: null, lastJob: null, jobListeners: new Set(), clockOffset: 0, tick: null, openDetails: new Set() };
const ROLE_RANK = { viewer: 0, reviewer: 1, investigator: 2, owner: 3 };
const REDUCED_MOTION = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

// ------------------------------------------------------------------ icons (stroke paths, Lucide-style)
const ICONS = {
  logo: [["circle", { cx: 11, cy: 11, r: 7 }], "m20 20-3.6-3.6", "M8.5 11a2.5 2.5 0 0 1 2.5-2.5"],
  search: [["circle", { cx: 11, cy: 11, r: 8 }], "m21 21-4.3-4.3"],
  check: ["M20 6 9 17l-5-5"],
  x: ["M18 6 6 18", "m6 6 12 12"],
  alert: ["m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z", "M12 9v4", "M12 17h.01"],
  clock: [["circle", { cx: 12, cy: 12, r: 10 }], "M12 6v6l4 2"],
  loader: ["M21 12a9 9 0 1 1-6.219-8.56"],
  minus: [["circle", { cx: 12, cy: 12, r: 10 }], "M8 12h8"],
  folder: ["M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"],
  file: ["M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z", "M14 2v4a2 2 0 0 0 2 2h4"],
  filetext: ["M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z", "M14 2v4a2 2 0 0 0 2 2h4", "M16 13H8", "M16 17H8", "M10 9H8"],
  image: [["rect", { x: 3, y: 3, width: 18, height: 18, rx: 2 }], ["circle", { cx: 9, cy: 9, r: 2 }], "m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"],
  video: ["m16 13 5.223 3.482a.5.5 0 0 0 .777-.416V7.87a.5.5 0 0 0-.752-.432L16 10.5", ["rect", { x: 2, y: 6, width: 14, height: 12, rx: 2 }]],
  audio: ["M9 18V5l12-2v13", ["circle", { cx: 6, cy: 18, r: 3 }], ["circle", { cx: 18, cy: 16, r: 3 }]],
  mail: [["rect", { x: 2, y: 4, width: 20, height: 16, rx: 2 }], "m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"],
  upload: ["M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4", "M17 8l-5-5-5 5", "M12 3v12"],
  download: ["M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4", "m7 10 5 5 5-5", "M12 15V3"],
  play: ["M6 3l14 9-14 9V3z"],
  users: ["M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2", ["circle", { cx: 9, cy: 7, r: 4 }], "M22 21v-2a4 4 0 0 0-3-3.87", "M16 3.13a4 4 0 0 1 0 7.75"],
  sun: [["circle", { cx: 12, cy: 12, r: 4 }], "M12 2v2", "M12 20v2", "m4.93 4.93 1.41 1.41", "m17.66 17.66 1.41 1.41", "M2 12h2", "M20 12h2", "m6.34 17.66-1.41 1.41", "m19.07 4.93-1.41 1.41"],
  moon: ["M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"],
  logout: ["M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4", "m16 17 5-5-5-5", "M21 12H9"],
  graph: [["circle", { cx: 18, cy: 5, r: 3 }], ["circle", { cx: 6, cy: 12, r: 3 }], ["circle", { cx: 18, cy: 19, r: 3 }], "m8.59 13.51 6.83 3.98", "m15.41 6.51-6.82 3.98"],
  list: ["M8 6h13", "M8 12h13", "M8 18h13", "M3 6h.01", "M3 12h.01", "M3 18h.01"],
  calendar: [["rect", { x: 3, y: 4, width: 18, height: 18, rx: 2 }], "M16 2v4", "M8 2v4", "M3 10h18"],
  shield: ["M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z", "m9 12 2 2 4-4"],
  activity: ["M22 12h-4l-3 9L9 3l-3 9H2"],
  zoomin: [["circle", { cx: 11, cy: 11, r: 8 }], "m21 21-4.3-4.3", "M11 8v6", "M8 11h6"],
  zoomout: [["circle", { cx: 11, cy: 11, r: 8 }], "m21 21-4.3-4.3", "M8 11h6"],
  fit: ["M8 3H5a2 2 0 0 0-2 2v3", "M21 8V5a2 2 0 0 0-2-2h-3", "M3 16v3a2 2 0 0 0 2 2h3", "M16 21h3a2 2 0 0 0 2-2v-3"],
  plus: ["M5 12h14", "M12 5v14"],
  refresh: ["M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8", "M21 3v5h-5", "M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16", "M8 16H3v5"],
  hash: ["M4 9h16", "M4 15h16", "M10 3 8 21", "M16 3l-2 18"],
  flag: ["M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z", "M4 22v-7"],
  fingerprint: ["M12 10a2 2 0 0 0-2 2c0 1.02-.1 2.51-.26 4", "M14 13.12c0 2.38 0 6.38-1 8.88", "M17.29 21.02c.12-.6.43-2.3.5-3.02", "M2 12a10 10 0 0 1 18-6", "M2 16h.01", "M21.8 16c.2-2 .131-5.354 0-6", "M5 19.5C5.5 18 6 15 6 12a6 6 0 0 1 .34-2", "M8.65 22c.21-.66.45-1.32.57-2", "M9 6.8a6 6 0 0 1 9 5.2v2"],
  scale: ["m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z", "m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z", "M7 21h10", "M12 3v18", "M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"],
  route: [["circle", { cx: 6, cy: 19, r: 3 }], "M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15", ["circle", { cx: 18, cy: 5, r: 3 }]],
  archive: [["rect", { x: 2, y: 3, width: 20, height: 5, rx: 1 }], "M4 8v11a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8", "M10 12h4"],
  paperclip: ["m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l8.57-8.57A4 4 0 1 1 18 8.84l-8.59 8.57a2 2 0 0 1-2.83-2.83l8.49-8.48"],
  arrow: ["M5 12h14", "m12 5 7 7-7 7"],
  sparkle: ["M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2z"],
  layers: ["m12.83 2.18 8.58 3.9a1 1 0 0 1 0 1.83l-8.58 3.9a2 2 0 0 1-1.66 0L2.6 7.91a1 1 0 0 1 0-1.83l8.58-3.9a2 2 0 0 1 1.66 0Z", "m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65", "m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"],
};
function icon(name, cls = "") {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("fill", "none"); svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2"); svg.setAttribute("stroke-linecap", "round"); svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("class", `icon ${cls}`); svg.setAttribute("aria-hidden", "true");
  for (const p of ICONS[name] || []) {
    const [tag, attrs] = typeof p === "string" ? ["path", { d: p }] : p;
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    svg.append(el);
  }
  return svg;
}

// ------------------------------------------------------------------ helpers
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

// replaceChildren() does not flatten arrays; fill() does (and skips null/false).
function fill(el, ...kids) {
  el.replaceChildren(...kids.flat(Infinity).filter(c => c != null && c !== false)
    .map(c => (c instanceof Node ? c : document.createTextNode(String(c)))));
}

async function api(method, url, body) {
  const opts = { method, headers: { "X-Sherlock-CSRF": "1" }, credentials: "same-origin" };
  if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  const r = await fetch(url, opts);
  if (r.status === 401 && !url.startsWith("/api/auth")) { state.user = null; location.hash = "#/login"; throw new Error("Please sign in"); }
  const data = r.headers.get("content-type")?.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((data && data.detail) ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : `HTTP ${r.status}`);
  return data;
}

function toast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg; t.classList.add("show");
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove("show"), 3500);
}

const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode etc. */ } },
};
function applyTheme() { const t = store.get("sherlock-theme"); if (t === "light" || t === "dark") document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme; }
function isDark() { const t = document.documentElement.dataset.theme; return t ? t === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches; }
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
applyTheme();

function fmtBytes(n) { const u = ["B", "KB", "MB", "GB"]; let i = 0; while (n >= 1024 && i < 3) { n /= 1024; i++; } return `${n.toFixed(i ? 1 : 0)} ${u[i]}`; }
function fmtDur(sec) {
  if (sec == null || !isFinite(sec)) return "";
  sec = Math.max(0, Math.round(sec));
  if (sec < 60) return `${sec}s`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ${String(sec % 60).padStart(2, "0")}s`;
  return `${Math.floor(sec / 3600)}h ${String(Math.floor(sec % 3600 / 60)).padStart(2, "0")}m`;
}
// The server stores UTC; some timestamps arrive without a zone suffix. Read those as UTC, not local time.
function utc(iso) { return typeof iso === "string" && /T\d\d:\d\d(:\d\d(\.\d+)?)?$/.test(iso) ? iso + "Z" : iso; }
function dt(iso) { return new Date(utc(iso)); }
function fmtAgo(iso) {
  const s = (Date.now() - Date.parse(utc(iso))) / 1000;
  if (s < 60) return "just now"; if (s < 3600) return `${Math.floor(s / 60)} min ago`; if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return dt(iso).toLocaleDateString();
}
const serverNow = () => Date.now() + state.clockOffset;
const ageS = (iso) => iso ? (serverNow() - Date.parse(utc(iso))) / 1000 : null;

function confEl(c) {
  const lvl = c >= 0.7 ? "hi" : c >= 0.45 ? "mid" : "lo";
  return h("span", { class: "conf", title: `confidence ${c.toFixed(2)}` }, h("span", { class: `bar ${lvl}` }, h("i", { style: `width:${Math.round(c * 100)}%` })), c.toFixed(2));
}
const STATUS_CLS = { supported: "ok", approved: "ok", edited: "ok", done: "ok", ok: "ok", clean: "ok", complete: "ok", unverified: "warn", running: "accent", queued: "info", rejected: "bad", failed: "bad", FAILED: "bad", infected: "bad", pending: "", skipped: "" };
function statusChip(s) { return h("span", { class: `chip ${STATUS_CLS[s] ?? ""}` }, s === "running" ? h("span", { class: "dot pulse" }) : null, s); }
function localLink(link) { const i = link.indexOf("#"); return i >= 0 ? link.slice(i) : link; }
function citeLinks(cits, max = 6) {
  if (!cits?.length) return null;
  return h("div", { class: "sources" }, "Sources: ", cits.slice(0, max).map((c, i) => [i ? " · " : "", h("a", { href: localLink(c.link), title: c.filename }, `${c.evidence_label} ${c.location_text}`)]),
    cits.length > max ? ` (+${cits.length - max} more)` : "");
}
function quotes(cits, max = 3) { return (cits || []).filter(c => c.quote).slice(0, max).map(c => h("div", { class: "quote" }, c.quote)); }
function factorList(factors) {
  if (!factors?.length) return null;
  return h("details", {}, h("summary", {}, "Why this confidence?"),
    h("ul", { class: "small" }, factors.map(f => h("li", {}, `${f.name} ×${Number(f.multiplier).toFixed(2)}: ${f.reason}`))));
}
function parseHash() {
  const raw = location.hash.replace(/^#\/?/, "");
  const [path, qs] = raw.split("?");
  return { parts: path.split("/").filter(Boolean), q: Object.fromEntries(new URLSearchParams(qs || "")) };
}
function setPage(...kids) { fill($app, ...kids); }
function kindIcon(kind, mime = "") {
  const n = { image: "image", video: "video", audio: "audio", email: "mail", archive: "archive" }[kind] || (mime.includes("pdf") || kind === "document" ? "filetext" : "file");
  return h("span", { class: `kind-ico k-${kind || "other"}` }, icon(n));
}
function empty(ic, title, text, action) { return h("div", { class: "empty" }, h("div", { class: "empty-ic" }, icon(ic)), h("h3", {}, title), text ? h("p", { class: "small" }, text) : null, action || null); }
const TYPE_LABELS = { "application/pdf": "PDF", "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "Word (DOCX)",
  "text/plain": "Text", "text/html": "HTML", "message/rfc822": "Email", "application/zip": "ZIP archive" };
function typeLabel(mime) { return TYPE_LABELS[mime] || (mime.split("/")[1] || mime).toUpperCase().replace(/^X-/, ""); }
// Stat tile: label with a tinted icon, big number. tone = ok | warn | bad | info | "" (accent).
function statTile(k, v, tone = "", ic = "activity") {
  return h("div", { class: `stat ${tone}` }, h("div", { class: "k" }, h("span", { class: "ic" }, icon(ic)), k), h("div", { class: "v" }, v));
}
function loading() { return h("div", {}, h("div", { class: "skeleton", style: "width:40%" }), h("div", { class: "skeleton", style: "width:85%" }), h("div", { class: "skeleton", style: "width:70%" })); }

// ------------------------------------------------------------------ auth
async function renderAuth() {
  document.getElementById("topnav").replaceChildren(themeButton());
  const st = await api("GET", "/api/auth/status");
  const setup = st.needs_setup;
  const email = h("input", { type: "email", autocomplete: "username", required: true, placeholder: "you@example.org" });
  const pw = h("input", { type: "password", autocomplete: setup ? "new-password" : "current-password", required: true, minlength: setup ? 10 : null });
  const name = h("input", { type: "text", placeholder: "Your name" });
  const err = h("div", { class: "alert bad", style: "display:none;margin-top:14px" });
  const submit = async (ev) => {
    ev.preventDefault();
    try {
      state.user = await api("POST", setup ? "/api/auth/register" : "/api/auth/login",
        setup ? { email: email.value, password: pw.value, name: name.value } : { email: email.value, password: pw.value });
      location.hash = "#/cases"; route();
    } catch (e) { err.textContent = e.message; err.style.display = "flex"; }
  };
  const feat = (ic, text) => h("li", {}, h("span", { class: "ic" }, icon(ic)), h("span", {}, text));
  setPage(h("div", { class: "auth-wrap" }, h("div", { class: "auth-split" },
    h("div", { class: "auth-art" },
      h("div", { class: "logo-lg" }, icon("logo")),
      h("h2", {}, "Every finding, traced back to its source."),
      h("p", {}, "A team of analysis agents reads documents, images, video and audio, then shows you what the evidence says, where it says it, and how sure it is."),
      h("ul", {}, feat("hash", "Originals hashed and stored read-only"), feat("flag", "Each finding cites the page, timestamp or region"),
        feat("calendar", "Timelines that flag sources which disagree"), feat("shield", "Hash-chained audit log of every action")),
      h("div", { class: "foot" }, "Presents evidence and uncertainty. Never verdicts.")),
    h("form", { class: "panel auth", onsubmit: submit },
    h("h1", {}, setup ? "Create the administrator account" : "Welcome back"),
    h("p", { class: "muted small", style: "margin:6px 0 4px" }, setup ? "No accounts exist yet. The first account becomes the administrator." : "Sign in to continue to your cases."),
    setup ? [h("label", {}, "Name"), name] : null,
    h("label", {}, "Email"), email, h("label", {}, "Password" + (setup ? " (at least 10 characters)" : "")), pw,
    h("button", { class: "primary", type: "submit" }, setup ? "Create account" : "Sign in", icon("arrow")), err))));
}

function themeButton() {
  return h("button", { class: "ghost icon-btn", title: "Toggle light / dark", "aria-label": "Toggle theme", onclick: () => {
    store.set("sherlock-theme", isDark() ? "light" : "dark"); applyTheme(); route();
  } }, icon(isDark() ? "sun" : "moon"));
}

function renderNav() {
  const { parts } = parseHash();
  const u = state.user;
  const initials = (u.name || u.email).split(/[\s@.]+/).filter(Boolean).slice(0, 2).map(s => s[0].toUpperCase()).join("");
  document.getElementById("topnav").replaceChildren(
    h("a", { href: "#/cases", class: parts[0] !== "admin" ? "active" : "" }, "Cases"),
    u.role === "admin" ? h("a", { href: "#/admin", class: parts[0] === "admin" ? "active" : "" }, "Users") : null,
    themeButton(),
    h("div", { class: "user-pill" }, h("span", { class: "avatar" }, initials),
      h("span", { class: "who" }, h("b", {}, u.name || u.email), h("span", {}, u.role)),
      h("button", { class: "ghost icon-btn", title: "Sign out", "aria-label": "Sign out", onclick: async () => { await api("POST", "/api/auth/logout"); state.user = null; location.hash = "#/login"; route(); } }, icon("logout"))));
}

// ------------------------------------------------------------------ cases list
async function renderCases() {
  setPage(h("div", { class: "page-head" }, h("div", { class: "grow" }, h("h1", {}, "Cases"))), loading());
  const cases = await api("GET", "/api/cases");
  const title = h("input", { placeholder: "Case title", required: true });
  const question = h("input", { placeholder: "Investigative question (optional)" });
  const create = async (ev) => {
    ev.preventDefault();
    try { const c = await api("POST", "/api/cases", { title: title.value, question: question.value }); location.hash = `#/case/${c.id}/evidence`; }
    catch (e) { toast(e.message); }
  };
  const running = cases.filter(c => ["running", "queued"].includes(c.last_job?.status)).length;
  const files = cases.reduce((n, c) => n + (c.evidence_count || 0), 0);
  const analysed = cases.filter(c => c.last_job?.status === "done").length;
  const hstat = (ic, v, k) => h("div", { class: "hero-stat" }, h("span", { class: "ic" }, icon(ic)), h("div", {}, h("b", {}, v), h("span", {}, k)));
  const first = (state.user.name || "").split(/\s+/)[0];
  setPage(
    h("div", { class: "hero" },
      h("div", { class: "page-head" }, h("div", { class: "grow" }, h("span", { class: "eyebrow" }, "Investigations"),
        h("h1", {}, first ? `Welcome back, ${first}` : "Your cases"),
        h("div", { class: "sub" }, "Create a case, add evidence, and let the agents build cited findings, a timeline and a relationship map."))),
      h("div", { class: "hero-stats" }, hstat("folder", cases.length, cases.length === 1 ? "case" : "cases"), hstat("file", files, "evidence files"),
        hstat("check", analysed, "analysed"), hstat("activity", running, "analysing now"))),
    state.user.role !== "reviewer" ? h("form", { class: "panel", onsubmit: create },
      h("div", { class: "panel-head" }, h("span", { class: "kind-ico k-document" }, icon("plus")), h("h2", {}, "Start a new case")),
      h("div", { class: "new-case" }, title, question, h("button", { class: "primary" }, icon("plus"), "Create case"))) : null,
    cases.length ? h("div", { class: "case-grid" }, cases.map(caseCard))
      : h("div", { class: "panel" }, empty("folder", "No cases yet", "Create a case above, then upload evidence files to analyse.")));
}

function caseCard(c) {
  const j = c.last_job;
  const live = j && ["running", "queued"].includes(j.status);
  return h("a", { class: `case-card st-${j ? j.status : "none"}`, href: `#/case/${c.id}/${live ? "analysis" : "evidence"}` },
    h("div", { class: "row", style: "flex-wrap:nowrap;align-items:flex-start" }, h("span", { class: "case-ic" }, icon("folder")),
      h("div", { class: "grow" }, h("h3", {}, c.title), h("div", { class: "tiny muted" }, `opened ${fmtAgo(c.created_at)}`)),
      j ? statusChip(j.status) : h("span", { class: "chip" }, "not analysed")),
    c.question ? h("div", { class: "q" }, c.question) : null,
    live ? h("div", { class: "stack" }, h("div", { class: "progress sm striped" }, h("i", { style: `width:${Math.max(3, Math.round(j.progress * 100))}%` })),
      h("span", { class: "tiny muted" }, `${Math.round(j.progress * 100)}% · ${j.stage || "starting"}`)) : null,
    h("div", { class: "meta" }, h("span", {}, icon("file"), `${c.evidence_count} file${c.evidence_count === 1 ? "" : "s"}`),
      h("span", {}, icon("users"), c.my_role), h("span", { class: "grow" })), h("span", { class: "go" }, icon("arrow")));
}

// ------------------------------------------------------------------ job stream (shared by all tabs of a case)
function openStream(caseId) {
  if (state.es && state.esCase === caseId) return;
  closeStream();
  state.esCase = caseId; state.lastJob = null;
  let prev = null;
  state.es = new EventSource(`/api/cases/${caseId}/stream`);
  state.es.addEventListener("job", (e) => {
    const j = JSON.parse(e.data);
    if (j?.server_time) state.clockOffset = Date.parse(j.server_time) - Date.now();
    state.lastJob = j;
    if (prev && j && prev !== j.status && ["done", "failed"].includes(j.status)) toast(j.status === "done" ? "Analysis complete" : "Analysis failed");
    prev = j?.status;
    for (const fn of state.jobListeners) fn(j);
  });
}
function closeStream() {
  if (state.es) state.es.close();
  state.es = null; state.esCase = null; state.lastJob = null; state.jobListeners.clear();
  if (state.tick) { clearInterval(state.tick); state.tick = null; }
}

// ------------------------------------------------------------------ case page
const TABS = [["evidence", "Evidence", "folder"], ["analysis", "Analysis", "activity"], ["findings", "Findings", "flag"], ["timeline", "Timeline", "calendar"],
  ["graph", "Graph", "graph"], ["search", "Search", "search"], ["reports", "Report", "filetext"], ["audit", "Audit log", "shield"]];

async function renderCase(caseId, tab) {
  const c = await api("GET", `/api/cases/${caseId}`);
  openStream(caseId);
  state.jobListeners.clear();
  if (state.tick) { clearInterval(state.tick); state.tick = null; }
  const body = h("div", {}, loading());
  const pill = h("span", {});
  const drawPill = (j) => fill(pill, j && ["running", "queued"].includes(j.status) && tab !== "analysis"
    ? h("a", { class: "job-pill", href: `#/case/${caseId}/analysis` }, h("span", { class: "dot pulse" }), j.status === "queued" ? "Queued" : `Analysing ${Math.round(j.progress * 100)}%`,
      h("span", { class: "progress" }, h("i", { style: `width:${Math.round(j.progress * 100)}%` }))) : null);
  state.jobListeners.add(drawPill);
  if (state.lastJob) drawPill(state.lastJob);
  setPage(
    h("div", { class: "crumbs" }, h("a", { href: "#/cases" }, "Cases"), "/", h("span", {}, c.title)),
    h("div", { class: "hero" }, h("div", { class: "page-head" }, h("div", { class: "grow" }, h("span", { class: "eyebrow" }, "Case"), h("h1", {}, c.title),
      c.question ? h("div", { class: "sub" }, icon("search"), " ", c.question) : null),
      pill, h("span", { class: "chip" }, icon("file"), `${c.evidence_count} file${c.evidence_count === 1 ? "" : "s"}`), h("span", { class: "chip accent" }, icon("users"), c.my_role))),
    h("nav", { class: "tabs" }, TABS.map(([k, label, ic]) => h("a", { href: `#/case/${caseId}/${k}`, class: k === tab ? "active" : "" }, icon(ic), label))),
    body);
  const fn = { evidence: tabEvidence, analysis: tabAnalysis, findings: tabFindings, timeline: tabTimeline, graph: tabGraph,
    search: tabSearch, reports: tabReports, audit: tabAudit }[tab] || tabEvidence;
  try { fill(body, await fn(c)); } catch (e) { fill(body, h("div", { class: "alert bad" }, icon("alert"), e.message)); }
}
const can = (c, role) => ROLE_RANK[c.my_role] >= ROLE_RANK[role];

// --- evidence
async function tabEvidence(c) {
  const list = h("div", {});
  const cta = h("div", {});
  const refresh = async () => {
    const raw = await api("GET", `/api/cases/${c.id}/evidence`);
    // Attachments and archive members are listed right under the file they came from.
    const kids = {}; for (const e of raw) if (e.parent_id) (kids[e.parent_id] ||= []).push(e);
    const items = []; const walk = (e) => { items.push(e); for (const k of kids[e.id] || []) walk(k); };
    for (const e of raw) if (!e.parent_id || !raw.some(x => x.id === e.parent_id)) walk(e);
    fill(list, items.length ? h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["", "File", "Type", "Size", "SHA-256", "Scan", "Integrity", "Flags"].map(x => h("th", {}, x)))),
      h("tbody", {}, items.map(e => h("tr", { class: e.parent_id ? "child" : "" },
        h("td", { style: "width:48px" }, kindIcon(e.kind, e.mime)),
        h("td", {}, h("a", { href: `#/case/${c.id}/evidence/${e.id}` }, h("b", {}, e.filename)),
          h("div", { class: "tiny muted row", style: "gap:6px" }, h("span", { class: "mono" }, e.label),
            e.parent_id ? h("span", { class: "chip accent" }, icon(e.derived_from === "email_attachment" ? "paperclip" : "archive"),
              e.derived_from === "email_attachment" ? `attachment of ${e.parent_label}` : `from ${e.parent_label}${e.member_path && e.member_path !== e.filename ? ` · ${e.member_path}` : ""}`) : null,
            e.children?.length ? h("span", { class: "chip" }, `${e.children.length} extracted`) : null,
            e.skipped_children?.length ? h("span", { class: "chip warn", title: e.skipped_children.map(x => `${x.name}: ${x.reason}`).join("\n") }, `${e.skipped_children.length} skipped`) : null)),
        h("td", { class: "small", title: e.mime }, typeLabel(e.mime)), h("td", { class: "small", style: "white-space:nowrap" }, fmtBytes(e.size)),
        h("td", { class: "mono tiny nowrap", title: e.sha256 }, e.sha256.slice(0, 12) + "…"),
        h("td", {}, statusChip(e.scan_status)),
        h("td", {}, e.integrity_ok == null ? h("span", { class: "muted tiny" }, "not checked") : statusChip(e.integrity_ok ? "ok" : "FAILED")),
        h("td", {}, e.flags.map(f => h("span", { class: "chip warn" }, f))))))))
      : empty("upload", "No evidence yet", "Upload files above to start this case."));
    const j = state.lastJob;
    fill(cta, items.length && can(c, "investigator") && !(j && ["running", "queued"].includes(j.status))
      ? h("div", { class: "panel row" }, h("div", { class: "grow" }, h("b", {}, `${items.length} file${items.length === 1 ? "" : "s"} ready`),
        h("div", { class: "small muted" }, j ? "Re-run the analysis to include newly added files." : "Run the analysis to extract findings, a timeline and a relationship graph.")),
        h("button", { class: "primary", onclick: async () => { try { await api("POST", `/api/cases/${c.id}/analyze`); location.hash = `#/case/${c.id}/analysis`; } catch (e) { toast(e.message); } } }, icon("play"), j ? "Re-run analysis" : "Run analysis"))
      : null);
  };
  const uploads = h("div", {});
  const input = h("input", { type: "file", multiple: true, style: "display:none", onchange: () => send(input.files) });
  const dz = h("div", { class: "dropzone" }, h("div", { class: "dz-ic" }, icon("upload")), h("div", { class: "big" }, "Drop evidence files here"),
    h("div", {}, "or ", h("a", { href: "#", onclick: (e) => { e.preventDefault(); input.click(); } }, "browse your computer")),
    h("div", { class: "tiny", style: "margin-top:8px" }, "PDF, DOCX, TXT/MD/CSV/JSON/LOG, HTML, EML · JPEG/PNG/GIF/WebP/TIFF · MP4/MOV/WebM/AVI · MP3/WAV/OGG/M4A · ZIP. Email attachments and ZIP contents are extracted as separate evidence. Originals are stored read-only and hashed (SHA-256)."));
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("over"));
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("over"); send(e.dataTransfer.files); });

  async function send(files) {
    for (const f of Array.from(files)) {
      const bar = h("i", { style: "width:0%" });
      const status = h("span", { class: "tiny muted" }, "waiting…");
      uploads.append(h("div", { class: "upload-row" }, h("div", { class: "row", style: "flex-wrap:nowrap" }, kindIcon(f.type.split("/")[0]), h("span", { class: "grow" }, f.name, " ", h("span", { class: "muted tiny" }, fmtBytes(f.size)))),
        h("div", { class: "progress sm" }, bar), status));
    }
    const rows = Array.from(uploads.children).slice(-files.length);
    let i = 0;
    for (const f of Array.from(files)) {
      const row = rows[i++]; const bar = row.querySelector(".progress > i"); const status = row.lastChild;
      fill(status, "uploading…");
      await new Promise((resolve) => {
        const xhr = new XMLHttpRequest();
        xhr.open("POST", `/api/cases/${c.id}/evidence`);
        xhr.setRequestHeader("X-Sherlock-CSRF", "1");
        xhr.upload.onprogress = (e) => { if (e.lengthComputable) bar.style.width = `${(100 * e.loaded / e.total).toFixed(0)}%`; };
        xhr.onload = () => {
          try {
            const res = JSON.parse(xhr.responseText);
            if (xhr.status >= 400) fill(status, h("span", { class: "chip bad" }, res.detail || `HTTP ${xhr.status}`));
            else { const r = res.results[0]; bar.parentElement.classList.add(r.ok ? "ok" : "bad"); fill(status, r.ok ? h("span", { class: "row", style: "gap:4px" }, h("span", { class: "chip ok" }, icon("check"), r.evidence.label), r.extracted?.length ? h("span", { class: "chip accent" }, `+${r.extracted.length} extracted`) : null) : h("span", { class: "chip bad" }, r.error)); }
          } catch { fill(status, h("span", { class: "chip bad" }, `HTTP ${xhr.status}`)); }
          resolve();
        };
        xhr.onerror = () => { fill(status, h("span", { class: "chip bad" }, "network error")); resolve(); };
        const fd = new FormData(); fd.append("files", f, f.name); xhr.send(fd);
      });
    }
    refresh();
  }
  await refresh();
  return h("div", {}, can(c, "investigator") ? h("div", { class: "panel" }, dz, input, uploads) : null, cta, h("div", { class: "panel flush" }, list));
}

// --- analysis
const AGENTS = [
  ["plan", "Planning", "Checks which models and tools are available", "layers", ""],
  ["evidence", "Evidence intake", "Re-checks hashes, real file types and metadata", "hash", "files"],
  ["document", "Documents", "Reads PDFs, Word files, emails and text; extracts people, events and claims", "filetext", "documents"],
  ["media", "Images, video & audio", "Describes images and video frames, transcribes audio", "image", "files"],
  ["forensic", "Forensics", "Duplicates, editing software, suspicious or impossible dates", "fingerprint", ""],
  ["timeline", "Timeline", "Orders events and flags sources that disagree", "calendar", ""],
  ["relationship", "Relationships", "Links people, places and objects mentioned together", "graph", ""],
  ["critic", "Critic", "Checks every finding against its cited sources", "scale", ""],
  ["report", "Report", "Builds the cited, versioned report", "filetext", ""],
];

function summaryText(a) {
  const s = a.summary || {};
  if (s.counts) {
    const parts = Object.entries(s.counts).filter(([, v]) => v).map(([k, v]) => `${v} ${k}`);
    return parts.length ? parts.join(" · ") : "nothing new found";
  }
  if (s.reason) return s.reason;
  if (s.result && typeof s.result === "object") return Object.entries(s.result).filter(([k]) => !k.endsWith("_id")).map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`).join(" · ");
  if (s.capabilities) return `${Object.values(s.capabilities).filter(Boolean).length} capabilities available`;
  return "";
}

function ring(pct, cls) {
  const NS = "http://www.w3.org/2000/svg"; const r = 32, C = 2 * Math.PI * r;
  const svg = document.createElementNS(NS, "svg"); svg.setAttribute("viewBox", "0 0 76 76");
  const defs = document.createElementNS(NS, "defs"); const lg = document.createElementNS(NS, "linearGradient");
  lg.setAttribute("id", "ringGrad"); lg.setAttribute("x1", "0"); lg.setAttribute("y1", "0"); lg.setAttribute("x2", "1"); lg.setAttribute("y2", "1");
  for (const [off, col] of [["0", cssVar("--accent")], ["1", cssVar("--accent-3")]]) { const st = document.createElementNS(NS, "stop"); st.setAttribute("offset", off); st.setAttribute("stop-color", col); lg.append(st); }
  defs.append(lg); svg.append(defs);
  for (const [k, extra] of [["track", {}], ["val", { "stroke-dasharray": C, "stroke-dashoffset": C * (1 - pct) }]]) {
    const ci = document.createElementNS(NS, "circle");
    for (const [a, v] of Object.entries({ cx: 38, cy: 38, r, class: k, ...extra })) ci.setAttribute(a, v);
    svg.append(ci);
  }
  return h("div", { class: `ring ${cls}` }, svg, h("b", {}, `${Math.round(pct * 100)}%`));
}

function liveness(j) {
  if (!j) return null;
  if (j.status === "queued") {
    const wait = ageS(j.created_at);
    return wait > 30 ? h("span", { class: "liveness warn" }, icon("clock"), `Waiting ${fmtDur(wait)} for a free worker (another analysis may be running)`)
      : h("span", { class: "liveness idle" }, h("span", { class: "dot pulse" }), "Queued, starting shortly");
  }
  if (j.status !== "running") return null;
  const hb = ageS(j.heartbeat_at || j.started_at);
  const running = j.agents.filter(a => a.status === "running");
  const act = Math.min(...running.map(a => ageS(a.updated_at)).filter(x => x != null), hb ?? Infinity);
  const waiting = running.find(a => /waiting|retrying|slow down|unreachable/i.test(a.detail));
  if (hb != null && hb > 60) return h("span", { class: "liveness bad" }, icon("alert"), `No heartbeat from the worker for ${fmtDur(hb)}. It may have stopped; the job is retried automatically after 2 minutes without a heartbeat.`);
  if (waiting) return h("span", { class: "liveness warn" }, h("span", { class: "dot pulse" }), "Working, but paused by the model provider's rate limit. It resumes on its own.");
  if (act > 90) return h("span", { class: "liveness warn" }, h("span", { class: "dot pulse" }), `Working (worker alive), no new step for ${fmtDur(act)}. Usually a long model call or transcription.`);
  return h("span", { class: "liveness ok" }, h("span", { class: "dot pulse" }), `Live · last activity ${fmtDur(Math.max(0, act))} ago`);
}

function stepRow(def, a, j) {
  const [key, name, desc, ic, unitWord] = def;
  const finished = j && ["done", "failed"].includes(j.status);
  const st = a ? a.status : (finished ? "not-run" : "waiting");
  const icoEl = { done: icon("check"), failed: icon("x"), running: icon("loader", "spin"), skipped: icon("minus"), waiting: icon(ic), "not-run": icon("minus") }[st];
  let bar;
  if (st === "running") {
    const det = a.total > 0;
    bar = h("div", { class: `progress sm ${det ? "striped" : "indeterminate"}` }, h("i", { style: `width:${det ? Math.max(4, Math.round(100 * a.done / a.total)) : 35}%` }));
  } else if (st === "done") bar = h("div", { class: "progress sm ok" }, h("i", { style: "width:100%" }));
  else if (st === "failed") bar = h("div", { class: "progress sm bad" }, h("i", { style: "width:100%" }));
  else bar = h("div", { class: "progress sm" }, h("i", { style: "width:0%" }));
  const dur = a ? (a.finished_at ? (Date.parse(utc(a.finished_at)) - Date.parse(utc(a.started_at))) / 1000 : (st === "running" ? ageS(a.started_at) : null)) : null;
  let detail = "";
  let detailCls = "detail";
  if (st === "running") { detail = a.detail || "working…"; if (/waiting|retrying|slow down|unreachable/i.test(a.detail)) detailCls += " warn"; }
  else if (st === "done") detail = summaryText(a);
  else if (st === "failed") { detail = a.error || "failed"; detailCls += " warn"; }
  else if (st === "skipped") detail = summaryText(a) || "skipped";
  else if (st === "not-run") detail = "did not run";
  const warnings = a?.summary?.warnings || [];
  const k = `${j?.id}:${key}`;
  const det = warnings.length ? h("details", { ontoggle: (e) => e.target.open ? state.openDetails.add(k) : state.openDetails.delete(k) },
    h("summary", {}, `${warnings.length} note${warnings.length === 1 ? "" : "s"}`), h("ul", { class: "tiny muted", style: "margin:0;padding-left:18px" }, warnings.slice(0, 30).map(w => h("li", {}, w)))) : null;
  if (det && state.openDetails.has(k)) det.open = true;
  return h("div", { class: `step ${st}` },
    h("span", { class: "ico" }, icoEl),
    h("div", { style: "min-width:0" }, h("div", { class: "name" }, name, st === "skipped" ? h("span", { class: "chip", style: "margin-left:8px" }, "skipped") : null,
      a?.attempts > 1 ? h("span", { class: "chip warn", style: "margin-left:8px" }, `attempt ${a.attempts}`) : null),
      h("div", { class: "desc" }, desc), detail ? h("div", { class: detailCls, title: detail }, detail) : null),
    h("div", { class: "bar-col" }, bar, a && a.total > 0 ? h("div", { class: "units" }, `${a.done} of ${a.total} ${unitWord || "items"}`) : null),
    h("div", { class: "dur" }, dur != null ? fmtDur(dur) : ""),
    det);
}

async function tabAnalysis(c) {
  const hero = h("div", { class: "panel" });
  const steps = h("div", { class: "panel flush pipeline" });
  const health = await api("GET", "/api/health");
  const caps = health.capabilities;
  const capRow = h("div", { class: "cap-grid" }, Object.entries(caps).map(([k, v]) => h("span", { class: `chip ${v ? "ok" : ""}` }, v ? icon("check") : icon("minus"), `${k.replace(/_/g, " ")}: ${v === true ? "yes" : v || "off"}`)));
  const start = async () => { try { await api("POST", `/api/cases/${c.id}/analyze`); toast("Analysis queued"); } catch (e) { toast(e.message); } };

  const draw = (j) => {
    const active = j && ["running", "queued"].includes(j.status);
    const runBtn = h("button", { class: "primary", disabled: !can(c, "investigator") || active || !c.evidence_count, onclick: start }, icon(j ? "refresh" : "play"), j ? "Re-run analysis" : "Run analysis");
    if (!j) {
      fill(hero, h("div", { class: "row" }, h("div", { class: "grow" }, h("h2", {}, "No analysis yet"),
        h("div", { class: "small muted" }, c.evidence_count ? "Runs every agent in the background. Progress for each step shows below as it happens." : "Upload evidence first.")), runBtn));
      fill(steps, AGENTS.map(d => stepRow(d, null, null)));
      return;
    }
    const pct = j.status === "done" ? 1 : j.progress || 0;
    const title = { running: "Analysis running", queued: "Queued", done: "Analysis complete", failed: "Analysis failed" }[j.status] || j.status;
    const end = j.finished_at ? Date.parse(utc(j.finished_at)) : serverNow();
    const elapsed = j.started_at ? (end - Date.parse(utc(j.started_at))) / 1000 : null;
    let eta = null;
    if (j.status === "running" && pct > 0.08 && elapsed > 20) eta = elapsed * (1 - pct) / pct;
    fill(hero,
      h("div", { class: "job-hero" }, ring(pct, j.status === "done" ? "ok" : j.status === "failed" ? "bad" : ""),
        h("div", { class: "stack", style: "min-width:0" },
          h("div", { class: "row" }, h("h2", { style: "margin:0" }, title), statusChip(j.status), h("span", { class: "grow" }), runBtn),
          h("div", { class: "small muted" }, [elapsed != null ? `${j.finished_at ? "Took" : "Elapsed"} ${fmtDur(elapsed)}` : null, eta ? `about ${fmtDur(eta)} left (rough estimate)` : null,
            j.finished_at ? `finished ${dt(j.finished_at).toLocaleString()}` : null].filter(Boolean).join(" · ")),
          h("div", { class: `progress lg ${j.status === "done" ? "ok" : j.status === "failed" ? "bad" : "striped"}` }, h("i", { style: `width:${Math.max(2, Math.round(pct * 100))}%` })),
          liveness(j),
          j.error ? h("div", { class: "alert bad" }, icon("alert"), j.error) : null)));
    const byAgent = Object.fromEntries(j.agents.map(a => [a.agent, a]));
    fill(steps, AGENTS.map(d => stepRow(d, byAgent[d[0]], j)));
  };
  draw(state.lastJob);
  state.jobListeners.add(draw);
  state.tick = setInterval(() => { if (state.lastJob && ["running", "queued"].includes(state.lastJob.status)) draw(state.lastJob); }, 1000);
  return h("div", {}, hero,
    h("div", { class: "panel-head", style: "margin-top:4px" }, h("h2", {}, "Pipeline"), h("span", { class: "small muted" }, "Each step updates live. Steps on the same row of the pipeline run in parallel.")),
    steps,
    h("details", { class: "panel" }, h("summary", {}, "Capabilities on this server"), h("div", { style: "margin-top:10px" }, capRow)));
}

// --- findings
const CATEGORIES = ["statement", "visual", "metadata", "timeline_conflict", "contradiction", "authenticity", "duplicate", "security", "integrity"];
async function tabFindings(c) {
  const all = await api("GET", `/api/cases/${c.id}/findings`);
  if (!all.length) return h("div", { class: "panel" }, empty("flag", "No findings yet", "Run an analysis to produce findings."));
  const wrap = h("div", {});
  let status = "";
  const counts = { "": all.length };
  for (const f of all) counts[f.status] = (counts[f.status] || 0) + 1;
  const segBtns = ["", "supported", "unverified", "rejected"].map(s => h("button", { type: "button", onclick: (e) => { status = s; segBtns.forEach(b => b.classList.toggle("on", b === e.currentTarget)); draw(); } },
    `${s || "All"} (${counts[s] || 0})`));
  segBtns[0].classList.add("on");
  const cats = [...new Set(all.map(f => f.category))];
  const fCat = h("select", { onchange: () => draw() }, h("option", { value: "" }, "All categories"), [...CATEGORIES.filter(x => cats.includes(x)), ...cats.filter(x => !CATEGORIES.includes(x))].map(v => h("option", { value: v }, v.replace(/_/g, " "))));
  const q = h("input", { type: "search", placeholder: "Filter text…", oninput: () => draw() });
  const reload = () => renderCase(c.id, "findings");
  const draw = () => {
    const needle = q.value.trim().toLowerCase();
    const items = all.filter(f => (!status || f.status === status) && (!fCat.value || f.category === fCat.value) && (!needle || (f.claim + " " + (f.edited_claim || "")).toLowerCase().includes(needle)));
    fill(wrap, h("p", { class: "small muted" }, `${items.length} finding${items.length === 1 ? "" : "s"}`), items.map(f => findingCard(c, f, reload)));
  };
  draw();
  return h("div", {},
    h("div", { class: "stats" }, statTile("Findings", all.length, "", "flag"), statTile("Supported", counts.supported || 0, "ok", "check"), statTile("Unverified", counts.unverified || 0, "warn", "alert"),
      statTile("Rejected", counts.rejected || 0, "bad", "x"), statTile("Reviewed", all.filter(f => f.review_status !== "pending").length, "info", "users")),
    h("div", { class: "panel row" }, h("div", { class: "seg" }, segBtns), fCat, q,
      h("span", { class: "tiny muted grow", style: "min-width:220px" }, "“Supported” means backed by cited, verified evidence, not that it is true. “Unverified” means not enough support.")), wrap);
}

function findingCard(c, f, reload) {
  const claim = f.review_status === "edited" ? [h("del", {}, f.claim), h("br"), f.edited_claim] : f.claim;
  const act = async (action) => {
    let note = "", edited = "";
    if (action === "edit") { edited = prompt("Edited finding text:", f.edited_claim || f.claim); if (edited == null) return; }
    if (action !== "approve" && action !== "reset") { note = prompt("Reason / note (required):", ""); if (note == null) return; }
    try { await api("POST", `/api/cases/${c.id}/findings/${f.id}/review`, { action, note, edited_claim: edited }); toast("Review saved"); reload(); }
    catch (e) { toast(e.message); }
  };
  return h("div", { class: `finding ${f.status}` },
    h("div", { class: "head" }, h("span", { class: "label" }, f.label), statusChip(f.status), h("span", { class: "chip" }, f.category.replace(/_/g, " ")), h("span", { class: "chip" }, f.agent),
      f.review_status !== "pending" ? h("span", { class: "chip info" }, `reviewer: ${f.review_status}`) : null, h("span", { class: "grow" }), confEl(f.confidence)),
    h("div", { class: "claim" }, claim),
    f.rationale ? h("div", { class: "small muted" }, f.rationale) : null,
    f.critic_note ? h("div", { class: "small muted" }, "Critic: ", f.critic_note) : null,
    f.review_note ? h("div", { class: "small" }, "Reviewer note: ", f.review_note) : null,
    quotes(f.citations), citeLinks(f.citations), factorList(f.factors),
    can(c, "reviewer") ? h("div", { class: "actions" },
      h("button", { class: "sm ok", onclick: () => act("approve") }, icon("check"), "Approve"), h("button", { class: "sm", onclick: () => act("edit") }, "Edit"),
      h("button", { class: "sm danger", onclick: () => act("reject") }, icon("x"), "Reject"),
      f.review_status !== "pending" ? h("button", { class: "sm ghost", onclick: () => act("reset") }, "Reset") : null) : null);
}

// --- timeline
async function tabTimeline(c) {
  const evs = await api("GET", `/api/cases/${c.id}/timeline`);
  if (!evs.length) return h("div", { class: "panel" }, empty("calendar", "No timeline yet", "Run an analysis to build one."));
  const out = []; let day = null; const seenGroups = new Set();
  const conflicts = evs.filter(e => e.flags.some(f => f.startsWith("conflict:"))).length;
  for (const e of evs) {
    const d = e.ts ? e.ts.slice(0, 10) : "Undated";
    if (d !== day) { out.push(h("div", { class: "tl-day" }, h("span", {}, d === "Undated" ? d : new Date(d + "T00:00:00").toLocaleDateString(undefined, { weekday: "short", year: "numeric", month: "short", day: "numeric" })))); day = d; }
    const conflict = e.flags.some(f => f.startsWith("conflict:"));
    const dupe = e.group_id && seenGroups.has(e.group_id); seenGroups.add(e.group_id);
    out.push(h("div", { class: `tl-item ${conflict ? "conflict" : ""} ${e.origin === "metadata" ? "meta" : ""}` }, h("div", { class: "tl-card" },
      h("div", { class: "row small" }, h("span", { class: "time" }, e.ts && e.ts.length > 10 ? e.ts.slice(11, 16) : e.when_text),
        h("span", { class: `chip ${e.origin === "metadata" ? "" : "info"}` }, e.origin), conflict ? h("span", { class: "chip bad" }, icon("alert"), "conflict") : null,
        e.independent_sources > 1 ? h("span", { class: "chip ok" }, `${e.independent_sources} sources agree`) : null,
        dupe ? h("span", { class: "chip" }, "same event as above") : null, h("span", { class: "grow" }), confEl(e.confidence)),
      h("div", { style: "margin-top:4px" }, e.description), citeLinks(e.citations, 3))));
  }
  return h("div", {},
    h("div", { class: "stats" }, statTile("Events", evs.length, "", "calendar"), statTile("Conflicts", conflicts, conflicts ? "bad" : "ok", "alert"),
      statTile("From content", evs.filter(e => e.origin !== "metadata").length, "info", "filetext"), statTile("From file metadata", evs.filter(e => e.origin === "metadata").length, "", "hash")),
    h("div", { class: "panel" },
      h("p", { class: "small muted", style: "margin-top:0" }, "Content events come from what the evidence says. Metadata events come from file properties, which can be edited. Red marks events where sources disagree."), out));
}

// --- graph
const TYPE_COLORS = { person: "#4f7cff", organization: "#9b6bdf", org: "#9b6bdf", place: "#1fa67a", location: "#1fa67a", object: "#e08a1e", vehicle: "#e5534b", device: "#5b8fa8", document: "#c9a227", event: "#d65db1", other: "#8a94a3" };
const typeColor = (t) => TYPE_COLORS[t] || TYPE_COLORS.other;

async function tabGraph(c) {
  const g = await api("GET", `/api/cases/${c.id}/graph`);
  if (!g.nodes.length) return h("div", { class: "panel" }, empty("graph", "No entities yet", "Run an analysis to map people, places and objects."));
  if (!window.cytoscape) {
    return h("div", { class: "panel" }, h("div", { class: "alert warn" }, icon("alert"), "The graph library failed to load, so relationships are shown as a table."),
      h("table", {}, g.edges.map(e => h("tr", {}, h("td", {}, g.nodes.find(n => n.id === e.source)?.name), h("td", {}, e.label), h("td", {}, g.nodes.find(n => n.id === e.target)?.name), h("td", {}, confEl(e.confidence))))));
  }
  const nodeById = Object.fromEntries(g.nodes.map(n => [n.id, n]));
  const degree = {}; for (const e of g.edges) { degree[e.source] = (degree[e.source] || 0) + 1; degree[e.target] = (degree[e.target] || 0) + 1; }
  const explicitN = g.edges.filter(e => e.kind === "explicit").length;
  const coN = g.edges.length - explicitN;
  const typeCounts = {}; for (const n of g.nodes) typeCounts[n.type] = (typeCounts[n.type] || 0) + 1;
  const hiddenTypes = new Set();
  let showCo = explicitN < 3 || coN < 40;

  const box = h("div", { id: "graph", role: "img", "aria-label": `Relationship graph with ${g.nodes.length} entities and ${g.edges.length} links` });
  const side = h("div", { class: "panel side-card" });
  const search = h("input", { type: "search", placeholder: "Find an entity…", "aria-label": "Find an entity" });
  const layoutSel = h("select", { "aria-label": "Layout" }, [["cose", "Force-directed"], ["concentric", "By connections"], ["circle", "Circle"], ["grid", "Grid"]].map(([v, l]) => h("option", { value: v }, l)));
  const coToggle = h("input", { type: "checkbox", id: "co-toggle" }); coToggle.checked = showCo;
  const legend = h("div", { class: "graph-legend" });
  let cy;

  const summary = () => {
    const top = [...g.nodes].sort((a, b) => (degree[b.id] || 0) - (degree[a.id] || 0) || b.mentions - a.mentions).slice(0, 6);
    fill(side, h("h3", {}, icon("graph"), "Overview"),
      h("dl", { class: "kv" }, h("dt", {}, "Entities"), h("dd", {}, g.nodes.length), h("dt", {}, "Stated links"), h("dd", {}, explicitN), h("dt", {}, "Appear together"), h("dd", {}, coN)),
      h("h3", {}, "Most connected"),
      h("ul", { class: "conn-list" }, top.map(n => h("li", {}, h("span", { class: "dot", style: `color:${typeColor(n.type)}` }), h("button", { onclick: () => focusNode(n.id) }, n.name), h("span", { class: "grow" }), h("span", { class: "tiny muted" }, `${degree[n.id] || 0} links`)))),
      h("p", { class: "tiny muted", style: "margin-bottom:0" }, "Click an entity to see its connections and the evidence behind it. Solid arrows are relationships stated in the evidence. Dashed lines only mean two things appear in the same passage, image or frame, which on its own does not show a connection."));
  };

  const showNode = (id) => {
    const n = nodeById[id];
    const conns = g.edges.filter(e => (e.source === id || e.target === id) && (showCo || e.kind === "explicit"))
      .sort((a, b) => (a.kind === "explicit" ? 0 : 1) - (b.kind === "explicit" ? 0 : 1) || b.confidence - a.confidence);
    fill(side, h("h3", {}, h("span", { class: "dot", style: `color:${typeColor(n.type)};width:12px;height:12px` }), n.name),
      h("div", { class: "row", style: "gap:6px;margin-bottom:8px" }, h("span", { class: "chip" }, n.type), h("span", { class: "chip" }, `${n.mentions} mention${n.mentions === 1 ? "" : "s"}`), confEl(n.confidence)),
      n.aliases?.length ? h("p", { class: "small muted" }, "Also called: ", n.aliases.join(", ")) : null,
      h("h3", {}, `Connections (${conns.length})`),
      conns.length ? h("ul", { class: "conn-list" }, conns.slice(0, 30).map(e => {
        const other = nodeById[e.source === id ? e.target : e.source];
        return h("li", {}, h("span", { class: "dot", style: `color:${typeColor(other?.type)}` }),
          h("div", { class: "grow", style: "min-width:0" }, h("button", { onclick: () => focusNode(other.id) }, other?.name), h("div", { class: "tiny muted" }, e.kind === "explicit" ? (e.source === id ? `${e.label} →` : `← ${e.label}`) : "appears together")),
          confEl(e.confidence));
      })) : h("p", { class: "small muted" }, "No visible connections."),
      h("h3", {}, "Evidence"), citeLinks(n.citations, 12), quotes(n.citations, 4),
      h("p", {}, h("button", { class: "sm ghost", onclick: () => { cy.elements().removeClass("faded hl"); cy.$(":selected").unselect(); summary(); } }, "← Back to overview")));
  };
  const showEdge = (id) => {
    const e = g.edges.find(x => x.id === id);
    fill(side, h("h3", {}, e.kind === "explicit" ? icon("route") : icon("graph"), e.kind === "explicit" ? "Stated relationship" : "Appear together"),
      h("p", { style: "font-size:15px" }, h("b", {}, nodeById[e.source]?.name), " ", h("span", { class: "chip accent" }, e.label), " ", h("b", {}, nodeById[e.target]?.name)),
      h("div", { class: "row" }, h("span", { class: "chip" }, e.kind), confEl(e.confidence)),
      e.rationale ? h("p", { class: "small" }, e.rationale) : null, factorList(e.factors),
      h("h3", {}, "Evidence"), citeLinks(e.citations, 12), quotes(e.citations, 4),
      h("p", {}, h("button", { class: "sm ghost", onclick: () => { cy.elements().removeClass("faded hl"); cy.$(":selected").unselect(); summary(); } }, "← Back to overview")));
  };
  const highlight = (ele) => {
    cy.elements().removeClass("hl").addClass("faded");
    const hood = ele.isNode() ? ele.closedNeighborhood() : ele.union(ele.connectedNodes());
    hood.removeClass("faded").addClass("hl");
  };
  const focusNode = (id) => {
    const n = cy.getElementById(id);
    if (!n.length) return;
    cy.$(":selected").unselect(); n.select(); highlight(n); showNode(id);
    cy.animate({ center: { eles: n }, zoom: Math.max(cy.zoom(), 1.1) }, { duration: REDUCED_MOTION ? 0 : 350 });
  };
  const applyVisibility = () => {
    cy.batch(() => {
      cy.nodes().forEach(n => n.toggleClass("hidden", hiddenTypes.has(n.data("type"))));
      cy.edges().forEach(e => e.toggleClass("hidden", (!showCo && e.data("kind") !== "explicit") || e.source().hasClass("hidden") || e.target().hasClass("hidden")));
    });
  };
  const drawLegend = () => fill(legend, Object.entries(typeCounts).sort((a, b) => b[1] - a[1]).map(([t, n]) =>
    h("button", { type: "button", class: `type-toggle ${hiddenTypes.has(t) ? "off" : ""}`, title: hiddenTypes.has(t) ? `Show ${t}` : `Hide ${t}`, onclick: () => { hiddenTypes.has(t) ? hiddenTypes.delete(t) : hiddenTypes.add(t); drawLegend(); applyVisibility(); } },
      h("span", { class: "dot", style: `color:${typeColor(t)}` }), t, h("span", { class: "n" }, n))),
    h("span", { class: "grow" }), h("span", { class: "edge-key" }, h("i", {}), "stated"), h("span", { class: "edge-key" }, h("i", { class: "dashed" }), "appear together"));
  const runLayout = () => {
    const name = layoutSel.value;
    const anim = !REDUCED_MOTION && g.nodes.length < 150;
    const opts = {
      cose: { name: "cose", animate: anim, animationDuration: 600, randomize: true, padding: 50, nodeRepulsion: () => 14000, nodeOverlap: 16,
        idealEdgeLength: (e) => e.data("kind") === "explicit" ? 95 : 150, edgeElasticity: (e) => e.data("kind") === "explicit" ? 140 : 40,
        gravity: 0.3, numIter: 2500, componentSpacing: 90, nestingFactor: 1.2 },
      concentric: { name: "concentric", animate: anim, padding: 50, minNodeSpacing: 26, concentric: (n) => n.degree(), levelWidth: () => 2 },
      circle: { name: "circle", animate: anim, padding: 50, avoidOverlap: true, sort: (a, b) => a.data("type").localeCompare(b.data("type")) },
      grid: { name: "grid", animate: anim, padding: 50, avoidOverlap: true, sort: (a, b) => a.data("type").localeCompare(b.data("type")) || b.degree() - a.degree() },
    }[name];
    cy.elements(":visible").layout(opts).run();
  };

  search.addEventListener("input", () => {
    const q = search.value.trim().toLowerCase();
    cy.nodes().removeClass("match");
    if (!q) return;
    const hits = cy.nodes().filter(n => n.data("label").toLowerCase().includes(q) || (nodeById[n.id()].aliases || []).some(a => a.toLowerCase().includes(q)));
    hits.addClass("match");
    if (hits.length === 1) focusNode(hits[0].id());
  });
  search.addEventListener("keydown", (e) => { if (e.key === "Enter") { const m = cy.nodes(".match"); if (m.length) focusNode(m[0].id()); } });
  layoutSel.addEventListener("change", runLayout);
  coToggle.addEventListener("change", () => { showCo = coToggle.checked; applyVisibility(); });

  const exportPng = () => {
    const a = h("a", { href: cy.png({ full: true, scale: 2, bg: cssVar("--panel") }), download: `${c.title.replace(/[^\w-]+/g, "_")}_graph.png` });
    document.body.append(a); a.click(); a.remove();
  };
  const zoomBy = (f) => cy.animate({ zoom: { level: cy.zoom() * f, renderedPosition: { x: box.clientWidth / 2, y: box.clientHeight / 2 } } }, { duration: REDUCED_MOTION ? 0 : 150 });

  setTimeout(() => {
    const ink = cssVar("--ink"), ink2 = cssVar("--ink-2"), muted = cssVar("--muted"), panel = cssVar("--panel"), accent = cssVar("--accent"), warn = cssVar("--warn");
    const maxM = Math.max(1, ...g.nodes.map(n => n.mentions));
    cy = window.cytoscape({
      container: box, minZoom: 0.15, maxZoom: 3.5, boxSelectionEnabled: false,
      elements: [
        ...g.nodes.map(n => ({ data: { id: n.id, label: n.name, type: n.type, color: typeColor(n.type), size: 20 + 34 * Math.sqrt(n.mentions / maxM) } })),
        ...g.edges.map(e => ({ data: { id: e.id, source: e.source, target: e.target, label: e.label, kind: e.kind, w: e.kind === "explicit" ? 1.5 + 3 * e.confidence : 0.8 + 1.6 * e.confidence } })),
      ],
      style: [
        { selector: "node", style: { "background-color": "data(color)", width: "data(size)", height: "data(size)", "border-width": 3, "border-color": panel,
          label: "data(label)", "font-size": 11, "font-weight": 500, color: ink, "text-valign": "bottom", "text-margin-y": 5, "text-wrap": "ellipsis", "text-max-width": 130,
          "text-background-color": panel, "text-background-opacity": 0.85, "text-background-padding": 2, "text-background-shape": "roundrectangle",
          "transition-property": "opacity", "transition-duration": "0.2s", "overlay-opacity": 0 } },
        { selector: "edge", style: { width: "data(w)", "curve-style": "bezier", "line-color": ink2, opacity: 0.55, "overlay-opacity": 0,
          "transition-property": "opacity, line-color", "transition-duration": "0.2s" } },
        { selector: "edge[kind = 'explicit']", style: { "target-arrow-shape": "triangle", "target-arrow-color": ink2, "arrow-scale": 0.9,
          label: explicitN <= 40 ? "data(label)" : "", "font-size": 9.5, color: muted, "text-rotation": "autorotate",
          "text-background-color": panel, "text-background-opacity": 0.9, "text-background-padding": 1.5 } },
        { selector: "edge[kind != 'explicit']", style: { "line-style": "dashed", "line-dash-pattern": [5, 4], "line-color": muted, opacity: 0.3 } },
        { selector: ".hidden", style: { display: "none" } },
        { selector: ".faded", style: { opacity: 0.1 } },
        { selector: "edge.hl", style: { opacity: 1, "line-color": accent, "target-arrow-color": accent, label: "data(label)", "font-size": 10, color: ink,
          "text-background-color": panel, "text-background-opacity": 0.95, "text-rotation": "autorotate", "z-index": 10 } },
        { selector: "node.hl", style: { opacity: 1, "z-index": 10 } },
        { selector: "node:selected", style: { "border-color": accent, "border-width": 4, "font-weight": 700 } },
        { selector: "node.match", style: { "border-color": warn, "border-width": 5 } },
        { selector: "node:active", style: { "overlay-opacity": 0.08, "overlay-color": accent } },
      ],
    });
    applyVisibility();
    runLayout();
    cy.on("tap", "node", (ev) => { highlight(ev.target); showNode(ev.target.id()); });
    cy.on("tap", "edge", (ev) => { highlight(ev.target); showEdge(ev.target.id()); });
    cy.on("tap", (ev) => { if (ev.target === cy) { cy.elements().removeClass("faded hl"); summary(); } });
    cy.on("mouseover", "node", (ev) => { box.style.cursor = "pointer"; if (!cy.$(":selected").length) highlight(ev.target); });
    cy.on("mouseout", "node", () => { box.style.cursor = ""; if (!cy.$(":selected").length) cy.elements().removeClass("faded hl"); });
  }, 0);

  drawLegend(); summary();
  const tb = (ic, title, fn) => h("button", { type: "button", title, "aria-label": title, onclick: fn }, icon(ic));
  return h("div", { class: "grid-graph" },
    h("div", { class: "graph-shell" },
      h("div", { class: "graph-toolbar" }, search, layoutSel,
        h("label", { for: "co-toggle", class: "row small", style: "margin:0;gap:6px;font-weight:500" }, coToggle, `Show “appear together” (${coN})`),
        h("span", { class: "grow" }),
        h("button", { type: "button", class: "sm", onclick: runLayout }, icon("refresh"), "Re-arrange"),
        h("button", { type: "button", class: "sm", onclick: exportPng }, icon("download"), "PNG")),
      h("div", { style: "position:relative" }, box,
        h("div", { class: "graph-zoom" }, tb("zoomin", "Zoom in", () => zoomBy(1.3)), tb("zoomout", "Zoom out", () => zoomBy(1 / 1.3)), tb("fit", "Fit to screen", () => cy.animate({ fit: { eles: cy.elements(":visible"), padding: 40 } }, { duration: REDUCED_MOTION ? 0 : 300 }))),
        h("div", { class: "graph-hint" }, "Scroll to zoom · drag to move · click for details")),
      legend),
    side);
}

// --- search
async function tabSearch(c) {
  const q = h("input", { class: "grow", type: "search", placeholder: "Search all evidence text, e.g. a name, plate number or phrase" });
  const mode = h("select", {}, ["hybrid", "keyword", "semantic"].map(m => h("option", { value: m }, m)));
  const out = h("div", {});
  const go = async (e) => {
    e.preventDefault(); if (!q.value.trim()) return;
    fill(out, loading());
    const r = await api("GET", `/api/cases/${c.id}/search?${new URLSearchParams({ q: q.value, mode: mode.value })}`);
    fill(out, h("p", { class: "small muted" }, `${r.results.length} result${r.results.length === 1 ? "" : "s"} · vector index: ${r.embedder}${r.embedder === "hashing" ? " (lexical similarity, not true semantics)" : ""}`),
      r.results.length ? r.results.map(x => h("div", { class: "finding" }, h("div", { class: "head" }, h("a", { href: localLink(x.link), class: "mono" }, `${x.evidence_label} ${x.location_text}`), h("span", { class: "muted" }, x.filename), h("span", { class: "grow" }), x.matched_by.map(m => h("span", { class: "chip" }, m))), h("div", { class: "quote" }, x.text)))
        : h("div", { class: "panel" }, empty("search", "No matches", "Try different words, or switch the search mode.")));
  };
  return h("div", {}, h("form", { class: "panel row", onsubmit: go }, q, mode, h("button", { class: "primary" }, icon("search"), "Search")), out);
}

// --- reports
async function tabReports(c) {
  const reps = await api("GET", `/api/cases/${c.id}/reports`);
  const view = h("div", {});
  const gen = h("button", { disabled: !can(c, "reviewer"), onclick: async () => { try { await api("POST", `/api/cases/${c.id}/reports`); toast("New report version generated"); renderCase(c.id, "reports"); } catch (e) { toast(e.message); } } }, icon("refresh"), "New version (applies latest reviews)");
  const show = async (id) => { fill(view, loading()); const r = await api("GET", `/api/cases/${c.id}/reports/${id}`); fill(view, renderReport(c, r)); };
  if (reps.length) await show(reps[0].id);
  else return h("div", { class: "panel" }, empty("filetext", "No reports yet", "A report is produced at the end of every analysis."));
  return h("div", {}, h("div", { class: "panel row" }, h("span", { class: "small muted" }, "Version"),
    h("select", { onchange: (e) => show(e.target.value) }, reps.map(r => h("option", { value: r.id }, `v${r.version} · ${dt(r.created_at).toLocaleString()}`))), h("span", { class: "grow" }), gen), view);
}

function renderReport(c, r) {
  const R = r.content;
  const exp = (fmt) => h("a", { class: "btn sm", href: `/api/cases/${c.id}/reports/${r.id}/export?format=${fmt}`, download: "" }, icon("download"), fmt.toUpperCase());
  const sec = (title, items, note) => h("div", { class: "panel" }, h("div", { class: "panel-head" }, h("h2", {}, title), h("span", { class: "chip" }, items.length)), note ? h("p", { class: "small muted", style: "margin-top:-4px" }, note) : null,
    items.length ? items.map(f => h("div", { class: `finding ${f.status}` },
      h("div", { class: "head" }, h("span", { class: "label" }, f.label), statusChip(f.status), h("span", { class: "chip" }, f.category.replace(/_/g, " ")), f.review_status !== "pending" ? h("span", { class: "chip info" }, `reviewer: ${f.review_status}`) : null, h("span", { class: "grow" }), confEl(f.confidence)),
      h("div", { class: "claim" }, f.claim), f.original_claim ? h("div", { class: "small muted" }, "Original machine text: ", f.original_claim) : null,
      h("div", { class: "small muted" }, f.confidence_explanation), quotes(f.citations, 2), citeLinks(f.citations))) : h("p", { class: "muted small" }, "None."));
  return h("div", {},
    h("div", { class: "panel" }, h("div", { class: "row" }, h("div", { class: "grow" }, h("h2", { style: "margin:0" }, `${R.title}`), h("div", { class: "tiny muted" }, `Version ${R.version} · generated ${dt(R.generated_at).toLocaleString()} · SHA-256 `, h("span", { class: "mono" }, r.sha256.slice(0, 16) + "…"))),
      exp("pdf"), exp("docx"), exp("html"), exp("md"), exp("json")),
      h("p", { class: "disclaimer", style: "margin-top:14px" }, R.disclaimer),
      h("h3", {}, `Summary`, h("span", { class: "chip", style: "margin-left:8px" }, R.summary.method)), h("ul", {}, R.summary.sentences.map(s => h("li", { style: "margin-bottom:4px" }, s.text, " ", s.cites.map(l => h("span", { class: "chip" }, l)))))),
    h("div", { class: "stats" }, statTile("Supported", R.stats.supported, "ok", "check"), statTile("Unverified", R.stats.unverified, "warn", "alert"), statTile("Rejected by critic", R.stats.rejected_by_critic, "", "scale"),
      statTile("Rejected by reviewer", R.stats.rejected_by_reviewer, "info", "users"), statTile("Timeline conflicts", R.stats.timeline_conflicts, R.stats.timeline_conflicts ? "bad" : "ok", "calendar")),
    sec("Key findings", R.key_findings), sec("Conflicts and contradictions", R.timeline_conflicts), sec("Forensic and authenticity indicators", R.forensic, "Indicators for an examiner, not proof of tampering."),
    h("div", { class: "panel flush" }, h("div", { class: "panel-head", style: "padding:16px 20px 0" }, h("h2", {}, "Timeline")), h("div", { class: "table-wrap" }, h("table", {}, h("tbody", {}, R.timeline.map(e => h("tr", {}, h("td", { class: "mono", style: "white-space:nowrap" }, e.ts || "undated"), h("td", {}, e.description, " ", e.flags.some(f => f.startsWith("conflict:")) ? h("span", { class: "chip bad" }, "conflict") : null, e.independent_sources > 1 ? h("span", { class: "chip ok" }, `${e.independent_sources} sources`) : null), h("td", {}, confEl(e.confidence)), h("td", {}, citeLinks(e.citations, 3)))))))),
    h("div", { class: "panel flush" }, h("div", { class: "panel-head", style: "padding:16px 20px 0" }, h("h2", {}, "Relationships")), h("div", { class: "table-wrap" }, h("table", {}, h("tbody", {}, R.relationships.slice(0, 80).map(x => h("tr", {}, h("td", {}, h("b", {}, x.src)), h("td", {}, h("span", { class: `chip ${x.kind === "explicit" ? "accent" : ""}` }, x.label), " ", h("span", { class: "tiny muted" }, x.kind)), h("td", {}, h("b", {}, x.dst)), h("td", {}, confEl(x.confidence)), h("td", {}, citeLinks(x.citations, 2)))))))),
    sec("Unverified findings", R.unverified, "Shown for completeness. These are not supported by sufficient evidence."),
    h("div", { class: "panel flush" }, h("div", { class: "panel-head", style: "padding:16px 20px 0" }, h("h2", {}, "Evidence inventory")), h("div", { class: "table-wrap" }, h("table", {}, h("tbody", {}, R.evidence.map(e => h("tr", {}, h("td", {}, h("a", { href: localLink(e.link) }, e.label)), h("td", {}, e.filename), h("td", { class: "mono tiny" }, e.sha256), h("td", {}, e.flags.map(f => h("span", { class: "chip warn" }, f))))))))),
    h("div", { class: "panel" }, h("h2", {}, "Limitations"), h("ul", { class: "small" }, R.limitations.map(x => h("li", {}, x))), h("h2", { style: "margin-top:16px" }, "Methodology"), h("p", { class: "small" }, R.methodology)));
}

// --- audit
async function tabAudit(c) {
  const rows = await api("GET", `/api/cases/${c.id}/audit`);
  return h("div", { class: "panel flush" }, h("p", { class: "small muted", style: "padding:14px 20px 0;margin:0 0 10px" }, "Append-only, hash-chained log of every action on this case, newest first."),
    h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ["Time", "Actor", "Action", "Target", "Details", "Hash"].map(x => h("th", {}, x)))),
      h("tbody", {}, rows.map(a => h("tr", {}, h("td", { class: "small", style: "white-space:nowrap" }, dt(a.ts).toLocaleString()), h("td", { class: "small" }, a.actor), h("td", {}, h("span", { class: "chip" }, a.action)),
        h("td", { class: "tiny mono" }, `${a.target_type}:${a.target_id.slice(0, 8)}`), h("td", { class: "tiny mono" }, JSON.stringify(a.details).slice(0, 200)), h("td", { class: "mono tiny", title: a.hash }, a.hash.slice(0, 10))))))));
}

// ------------------------------------------------------------------ evidence viewer
async function renderEvidenceViewer(caseId, evId, q) {
  const ev = await api("GET", `/api/cases/${caseId}/evidence/${evId}`);
  const segs = await api("GET", `/api/cases/${caseId}/evidence/${evId}/segments`);
  const src = `/api/cases/${caseId}/evidence/${evId}/content`;
  const bbox = q.bbox ? q.bbox.split(",").map(Number) : null;
  const box = (b) => h("div", { class: "bbox", style: `left:${b[0] * 100}%;top:${b[1] * 100}%;width:${b[2] * 100}%;height:${b[3] * 100}%` });
  let viewer;
  if (ev.mime === "application/pdf") viewer = h("iframe", { class: "pdf", src: `${src}#page=${q.page || 1}`, title: ev.filename });
  else if (ev.kind === "image") viewer = h("div", { class: "viewer" }, h("img", { src, alt: ev.filename }), bbox ? box(bbox) : null);
  else if (ev.kind === "video" || ev.kind === "audio") {
    const v = h(ev.kind === "video" ? "video" : "audio", { src, controls: true, preload: "metadata", style: ev.kind === "audio" ? "width:100%" : null });
    if (q.t) v.addEventListener("loadedmetadata", () => { v.currentTime = Number(q.t); });
    viewer = h("div", { class: "viewer", style: ev.kind === "audio" ? "display:block" : null }, v, bbox && ev.kind === "video" ? box(bbox) : null);
  } else viewer = h("p", { class: "muted" }, "Text view below. The original file is available via Download.");

  const focusSeg = q.seg != null ? Number(q.seg) : null;
  const segEls = segs.map(g => {
    let content = [g.text];
    if (g.seq === focusSeg && q.cs != null && g.location.char_start != null) {
      const a = Math.max(0, Number(q.cs) - g.location.char_start), b = Math.min(g.text.length, Number(q.ce) - g.location.char_start);
      if (b > a) content = [g.text.slice(0, a), h("mark", {}, g.text.slice(a, b)), g.text.slice(b)];
    }
    const loc = [g.location.page != null ? `p.${g.location.page}` : null, g.location.timestamp_s != null ? `@${g.location.timestamp_s}s` : null, g.location.record || null, g.location.field || null,
      g.source_kind === "revision" ? "recovered earlier revision" : g.source_kind !== "text" ? g.source_kind : null].filter(Boolean).join(" · ");
    return h("div", { class: `segtext ${g.seq === focusSeg ? "focus" : ""} ${g.source_kind === "revision" ? "revision" : ""}`, id: `seg-${g.seq}` }, loc ? h("div", { class: "tiny muted" }, loc) : null, content);
  });
  const meta = ev.metadata || {};
  const flat = []; (function walk(o, p) { for (const [k, v] of Object.entries(o || {})) { const key = p ? `${p}.${k}` : k; if (v && typeof v === "object" && !Array.isArray(v)) walk(v, key); else flat.push([key, Array.isArray(v) ? JSON.stringify(v) : String(v)]); } })(meta, "");
  const metaRows = flat.map(([k, v]) => h("tr", { class: q.field && k === q.field ? "focus" : "" }, h("td", { class: "mono tiny" }, k), h("td", { class: "small" }, v.slice(0, 300))));
  setPage(
    h("div", { class: "crumbs" }, h("a", { href: "#/cases" }, "Cases"), "/", h("a", { href: `#/case/${caseId}/evidence` }, "Evidence"), "/", h("span", {}, ev.label)),
    h("div", { class: "page-head" }, h("div", { class: "row grow", style: "flex-wrap:nowrap" }, kindIcon(ev.kind, ev.mime), h("div", { style: "min-width:0" }, h("h1", {}, ev.filename), h("div", { class: "sub small" }, `${ev.label} · ${ev.mime} · ${fmtBytes(ev.size)} · scan: ${ev.scan_status}`))),
      h("a", { class: "btn", href: `${src}?download=true` }, icon("download"), "Download original"),
      h("button", { onclick: async () => { const r = await api("POST", `/api/cases/${caseId}/evidence/${evId}/verify`); toast(r.ok ? "Integrity verified: SHA-256 matches" : "INTEGRITY FAILURE"); } }, icon("shield"), "Verify hash")),
    h("p", { class: "tiny row", style: "gap:6px" }, h("span", { class: "mono muted" }, `SHA-256 ${ev.sha256}`), ev.flags.map(f => h("span", { class: "chip warn" }, f)),
      ev.parent_id ? h("a", { class: "chip accent", href: `#/case/${caseId}/evidence/${ev.parent_id}` }, icon(ev.derived_from === "email_attachment" ? "paperclip" : "archive"), `extracted from ${ev.parent_label}`) : null,
      (ev.children || []).map(k => h("a", { class: "chip", href: `#/case/${caseId}/evidence/${k.id}` }, icon("file"), `${k.label} ${k.name}`))),
    (q.t || q.page || q.bbox || q.field || q.seg || q.rec) ? h("div", { class: "alert info", style: "margin-bottom:14px" }, icon("flag"), "Cited location: ", [q.page && `page ${q.page}`, q.t && `time ${q.t}s`, q.bbox && "highlighted region", q.field && `metadata field ${q.field}`, q.rec && q.rec, q.seg && "highlighted text"].filter(Boolean).join(", ")) : null,
    h("div", { class: "grid2" },
      h("div", {}, h("div", { class: "panel" }, viewer), segs.length ? h("div", { class: "panel" }, h("h2", {}, "Extracted text"), segEls) : null),
      h("div", { class: "panel flush" }, h("h2", { style: "padding:16px 20px 6px;margin:0" }, "Metadata"), flat.length ? h("div", { class: "table-wrap" }, h("table", {}, h("tbody", {}, metaRows))) : h("p", { class: "muted small", style: "padding:0 20px 10px" }, "Run an analysis to extract metadata."))));
  if (focusSeg != null) document.getElementById(`seg-${focusSeg}`)?.scrollIntoView({ block: "center" });
}

// ------------------------------------------------------------------ admin
async function renderAdmin() {
  const users = await api("GET", "/api/users");
  const email = h("input", { type: "email", placeholder: "email", required: true }), name = h("input", { placeholder: "name" });
  const pw = h("input", { type: "password", placeholder: "initial password (10+ chars)", required: true });
  const role = h("select", {}, ["investigator", "reviewer", "admin"].map(r => h("option", { value: r }, r)));
  const add = async (e) => { e.preventDefault(); try { await api("POST", "/api/users", { email: email.value, name: name.value, password: pw.value, role: role.value }); toast("User created"); renderAdmin(); } catch (x) { toast(x.message); } };
  setPage(h("div", { class: "page-head" }, h("div", { class: "grow" }, h("h1", {}, "Users"), h("div", { class: "sub" }, `${users.length} account${users.length === 1 ? "" : "s"}`))),
    h("form", { class: "panel", onsubmit: add }, h("h2", {}, "Add a user"), h("div", { class: "row" }, email, name, pw, role, h("button", { class: "primary" }, icon("plus"), "Create user"))),
    h("div", { class: "panel flush" }, h("table", {}, h("thead", {}, h("tr", {}, ["", "Email", "Name", "Role"].map(x => h("th", {}, x)))),
      h("tbody", {}, users.map(u => h("tr", {}, h("td", { style: "width:44px" }, h("span", { class: "avatar" }, (u.name || u.email)[0].toUpperCase())), h("td", {}, u.email), h("td", {}, u.name), h("td", {}, h("span", { class: `chip ${u.role === "admin" ? "accent" : ""}` }, u.role))))))),
    h("p", { class: "small muted" }, "Add users to a case via the API: POST /api/cases/{id}/members {email, role}."));
}

// ------------------------------------------------------------------ router
async function route() {
  const { parts, q } = parseHash();
  if (!(parts[0] === "case" && parts[1] && !(parts[2] === "evidence" && parts[3]))) closeStream();
  try {
    if (!state.user) { try { state.user = await api("GET", "/api/auth/me"); } catch { return renderAuth(); } }
    if (parts[0] === "login") { location.hash = "#/cases"; return; }
    renderNav();
    if (parts[0] === "case" && parts[1]) {
      if (parts[2] === "evidence" && parts[3]) return await renderEvidenceViewer(parts[1], parts[3], q);
      return await renderCase(parts[1], parts[2] || "evidence");
    }
    if (parts[0] === "admin") return await renderAdmin();
    return await renderCases();
  } catch (e) { setPage(h("div", { class: "alert bad" }, icon("alert"), e.message)); }
}
window.addEventListener("hashchange", () => { window.scrollTo(0, 0); route(); });
route();
