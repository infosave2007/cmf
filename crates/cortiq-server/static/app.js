"use strict";
// The page of `cortiq serve`: overview, chat, API monitor, connection; the
// model test, the settings and the auto-tune are in test.js, settings.js and
// tuning.js, what the chat makes beside text in studio.js, viewers.js and
// cutout.js. No framework and no other host: the server may be offline.

const $ = (id) => document.getElementById(id);
const store = (area, key, value) => {
  // A browser may forbid storage; the page works without it.
  try {
    if (value === undefined) return area().getItem("cortiq." + key);
    if (value === null) area().removeItem("cortiq." + key);
    else area().setItem("cortiq." + key, value);
  } catch { /* nothing to keep it in */ }
  return null;
};
const keep = (key, value) => store(() => window.localStorage, key, value);
const keepTab = (key, value) => store(() => window.sessionStorage, key, value);

/** An element: el("p", {class: "x"}, "text", child). Text is never markup. */
function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return e;
}

// ── Language ─────────────────────────────────────────────

const LANGS = ["en", "ru", "zh"];
let texts = {};
let lang = "en";

function t(key, vars = {}) {
  const s = (texts[lang] || {})[key] ?? (texts.en || {})[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (m, name) => (name in vars ? vars[name] : m));
}

function pickLang() {
  const saved = keep("lang");
  if (LANGS.includes(saved)) return saved;
  for (const l of navigator.languages || [navigator.language || "en"]) {
    const short = l.slice(0, 2).toLowerCase();
    if (LANGS.includes(short)) return short;
  }
  return "en";
}

const LOCALE = { en: "en-US", ru: "ru-RU", zh: "zh-CN" };
const num = (n, digits = 0) =>
  Number(n).toLocaleString(LOCALE[lang], { maximumFractionDigits: digits, minimumFractionDigits: digits });
const speed = (n) => num(n, n < 100 ? 1 : 0);
const secs = (ms) => t("unit.s", { n: num(ms / 1000, ms < 9950 ? 2 : 1) });
const clock = (ms) => new Date(ms).toLocaleTimeString(LOCALE[lang], { hour12: false });

function span(seconds) {
  const h = Math.floor(seconds / 3600), m = Math.floor((seconds % 3600) / 60);
  if (h) return t("unit.hm", { h, m });
  return m ? t("unit.m", { m }) : t("unit.s", { n: Math.floor(seconds) });
}

function applyLang() {
  document.documentElement.lang = lang === "zh" ? "zh-CN" : lang;
  $("lang").value = lang;
  for (const e of document.querySelectorAll("[data-t]")) e.textContent = t(e.dataset.t);
  for (const e of document.querySelectorAll("[data-t-title]")) e.title = t(e.dataset.tTitle);
  for (const e of document.querySelectorAll("[data-t-label]")) e.setAttribute("aria-label", t(e.dataset.tLabel));
  for (const e of document.querySelectorAll("[data-t-placeholder]")) e.placeholder = t(e.dataset.tPlaceholder);
  drawn = {};
  render();
  drawChat();
}

// ── Views ────────────────────────────────────────────────

const VIEWS = { overview: "/", chat: "/chat", test: "/test", tune: "/settings", monitor: "/api-monitor", connect: "/connect" };
const TITLES = { overview: "nav.overview", chat: "nav.chat", test: "test.title", tune: "nav.tune", monitor: "nav.monitor", connect: "nav.connect" };
let view = "overview";

function viewOf(path) {
  const p = path.replace(/\/+$/, "") || "/";
  return Object.keys(VIEWS).find((v) => VIEWS[v] === p) || "overview";
}

/** A generator alone has nothing to test, tune or connect: its page is the chat and the settings. */
const viewsNow = () => (studio.alone() ? ["chat", "tune"] : Object.keys(VIEWS));

function show(next, push) {
  if (!viewsNow().includes(next)) next = "chat";
  view = next;
  if (push) history.pushState(null, "", VIEWS[next]);
  for (const v of Object.keys(VIEWS)) $(v).hidden = v !== next;
  for (const a of document.querySelectorAll("nav a")) {
    if (a.dataset.view === next) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  if (push) window.scrollTo(0, 0);
  drawn = {};
  render();
  if (next === "tune") { serverSettings.load(); if (!studio.alone()) autoTune.load(); }
  if (next === "chat") { drawChat(); toEnd(); if (!$("input").hidden) $("input").focus({ preventScroll: true }); studio.load(); }
  poll();
}

// ── Data ─────────────────────────────────────────────────

let info = null;       // /v1/cortiq/overview
let log = null;        // /v1/cortiq/requests
let masks = [];
let online = null;     // null until the first answer
let timer = 0;
let polling = false;

async function getJson(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

async function poll() {
  if (polling) return;
  polling = true;
  clearTimeout(timer);
  try {
    [info, log] = await Promise.all([getJson("/v1/cortiq/overview"), getJson("/v1/cortiq/requests")]);
    online = true;
  } catch {
    online = false;
  }
  polling = false;
  // Another model may have been loaded: a view it has no use for closes.
  if (info && !viewsNow().includes(view)) { show("chat", false); return; }
  render();
  const busy = log && log.running > 0;
  if (!document.hidden) timer = setTimeout(poll, online ? (busy ? 700 : 2000) : 3000);
}

async function loadMasks() {
  if (studio.alone()) masks = [];
  else try { masks = (await getJson("/v1/cortiq/masks")).masks || []; } catch { masks = []; }
  render();
}

// ── Pieces ───────────────────────────────────────────────

/** Redraw `box` only when what it shows has changed: a poll must not take
 *  away a selection or the focus. */
let drawn = {};
function draw(box, key, make) {
  const k = JSON.stringify(key);
  if (drawn[box] === k) return;
  drawn[box] = k;
  $(box).replaceChildren(...[].concat(make()));
}

async function copy(text, button) {
  let ok = true;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    // Outside https and localhost the clipboard API is closed.
    const a = el("textarea", { class: "sr" });
    a.value = text;
    document.body.append(a);
    a.select();
    ok = document.execCommand("copy");
    a.remove();
  }
  if (button.dataset.was === undefined) button.dataset.was = button.textContent;
  button.textContent = ok ? t("copy.done") : t("copy.failed");
  button.classList.toggle("done", ok);
  setTimeout(() => {
    button.textContent = button.dataset.was;
    delete button.dataset.was;
    button.classList.remove("done");
  }, 1400);
}

const copyButton = (text, what) =>
  el("button", { class: "copy", type: "button", "aria-label": `${t("copy.copy")}: ${what}`, onclick: (e) => copy(text, e.currentTarget) }, t("copy.copy"));

/** One row of a list: a name, a value, a note under it, a copy button. */
function row(name, value, { mono = false, note = null, copied = null, link = null } = {}) {
  const shown = link ? el("a", { href: link, target: "_blank", rel: "noopener" }, value) : value;
  return el("div", {},
    el("dt", {}, name),
    el("dd", { class: mono ? "mono" : null }, shown, note && el("small", {}, note)),
    copied === null ? null : copyButton(copied, name));
}

const origin = () => window.location.origin;
const baseUrl = () => origin() + info.connection.base_path;

function settings() {
  const c = info.connection;
  return [
    { name: t("conn.baseUrl"), key: "Base URL", value: baseUrl() },
    { name: t("conn.responses"), key: "Responses API", value: baseUrl() + "/responses" },
    { name: t("conn.format"), key: "API format", value: "Chat completions / Responses API", note: "POST /chat/completions · POST /responses" },
    { name: t("conn.key"), key: "API key", value: c.api_key, note: t("conn.keyNote") },
    { name: t("conn.model"), key: "Model ID", value: c.model_id },
    { name: t("conn.context"), key: "Context window", value: String(c.context_window) },
    { name: t("conn.output"), key: "Max output tokens", value: String(c.max_output_tokens), note: t("conn.outputNote") },
  ];
}

const device = () => ({ gpu: info.device.kind === "gpu", ...info.device });

// ── Overview ─────────────────────────────────────────────

const PHASES = { waiting: "phase.waiting", writing: "phase.writing", done: "phase.done", failed: "phase.failed", cancelled: "phase.cancelled" };
const FINISH = { stop: "finish.stop", length: "finish.length", loop: "finish.loop", tool_calls: "finish.tools" };

const answered = () => (log ? log.requests.filter((r) => r.decode_per_second && !isOpen(r)) : []);
/** The speed of reading the prompt. A few new tokens take the time of one
 *  step whatever the speed, so a short prompt measures nothing. */
const readSpeed = (r) => (r.prompt_tokens - (r.cached_tokens || 0) >= 64 ? r.prompt_per_second : null);
const isOpen = (r) => r.phase === "waiting" || r.phase === "writing";

function renderTop() {
  const s = $("state");
  const running = (log ? log.running : 0) + studio.running(), restarting = serverSettings.waiting(), tuning = info && info.tuning;
  s.className = "state " + (restarting || tuning ? "busy" : online === false ? "off" : running ? "busy" : online ? "ok" : "");
  $("state-text").textContent = restarting ? t("state.restarting") :
    tuning ? t("state.tuning", { a: num(tuning.at), b: num(tuning.of) }) :
    online === null ? t("state.connecting") : !online ? t("state.off") : running ? t("state.busy", { n: num(running) }) : t("state.ready");
  $("nav-running").hidden = !(log && log.running);
  $("nav-running").textContent = log ? log.running : "";
  const now = viewsNow();
  for (const a of document.querySelectorAll("nav a")) a.hidden = !now.includes(a.dataset.view);
  $("nav-chat").textContent = t(studio.alone() ? studio.title() : "nav.chat");
  // the running server's version on every page: it changes when Settings restarts another binary
  const ver = $("brand-version"), v = info && info.version;
  ver.hidden = !v;
  if (v && ver.textContent !== `v${v}`) {
    ver.textContent = `v${v}`;
    ver.title = `cortiq ${v}`;
  }
  document.title = `${studio.mark()}${autoTune.mark()}${view === "chat" ? $("nav-chat").textContent : t(TITLES[view])} · Cortiq`;
}

function renderOverview() {
  const m = info.model, d = device(), done = answered();
  const cards = Array.isArray(d.cards) ? d.cards : [];
  const activeCards = cards.filter((c) => c.active);
  const activeCount = d.active_count || activeCards.length;
  const multiGpu = d.gpu && activeCount > 1;
  $("ov-model").textContent = m.id;
  $("ov-facts").textContent = [
    d.gpu ? (multiGpu ? `${activeCount} × ${d.name} · ${d.api}` : `${d.name} · ${d.api}`) : t("device.cpu"),
    t("fact.context", { n: num(info.connection.context_window) }),
    info.slots.total > 1 ? t("fact.slots", { n: num(info.slots.total) }) : null,
  ].filter(Boolean).join(" · ");

  const last = done[0];
  const read = log.requests.find((r) => readSpeed(r) && !isOpen(r));
  const live = log.requests.find((r) => r.phase === "writing" && r.decode_per_second);
  const decode = live || last;
  $("t-decode").textContent = decode ? speed(decode.decode_per_second) : "—";
  $("t-decode-sub").textContent = live ? t("tile.now")
    : last ? t("tile.best", { n: speed(Math.max(log.totals.best_decode_per_second, last.decode_per_second)) })
    : t("tile.none");
  $("t-prompt").textContent = read ? speed(readSpeed(read)) : "—";
  $("t-prompt-sub").textContent = read
    ? t("tile.lastPrompt", { n: num(read.prompt_tokens - (read.cached_tokens || 0)) }) : t("tile.none");
  $("t-requests").textContent = num(log.totals.requests);
  $("t-requests-sub").textContent = log.totals.failed
    ? t("tile.running", { n: num(log.running) }) + " · " + t("tile.failed", { n: num(log.totals.failed) })
    : t("tile.running", { n: num(log.running) });

  // A Metal weight budget is a share of system memory, not dedicated VRAM.
  const counted = d.gpu && d.memory_used_mb !== undefined, limit = d.memory_limit_mb;
  const memoryTitle = cards[0]?.unified_memory ? t("tile.unified") : t("tile.vram");
  $("t-device-title").textContent = counted ? memoryTitle : t("tile.device");
  $("t-device").textContent = counted ? num(d.memory_used_mb / 1024, 1) : d.gpu ? (multiGpu ? `${activeCount} × ${d.name}` : d.name) : t("device.cpu");
  $("t-device").parentElement.classList.toggle("text", !counted);
  $("t-device-unit").textContent = counted ? t("unit.gb") : "";
  $("t-device-bar").hidden = !(counted && limit > 0);
  if (counted && limit > 0) $("t-device-bar").firstElementChild.style.width = `${Math.min(100, (d.memory_used_mb / limit) * 100)}%`;
  $("t-device-sub").textContent = counted
    ? (limit > 0
      ? (multiGpu ? t("tile.vramCards", { n: num(limit / 1024, 1), c: num(activeCount) }) : t("tile.vramOf", { n: num(limit / 1024, 1) }))
      : d.name)
    : d.gpu ? t("tile.shared", { api: d.api }) : t("tile.threads", { n: num(d.threads) });

  const showGpus = cards.length > 1;
  $("gpus-card").hidden = !showGpus;
  renderGpuLinks("gpu-link", showGpus ? [] : cards);
  if (showGpus) {
    const modeKey = d.mode === "replica" ? "gpus.modeReplica" : d.mode === "pipeline" ? "gpus.modePipeline" : "gpus.modeSingle";
    const linkKey = d.peer_p2p ? "gpus.linkP2p" : "gpus.linkHost";
    $("gpus-sub").textContent = t("gpus.summary", {
      active: num(activeCount),
      total: num(cards.length),
      mode: t(modeKey),
      link: d.mode === "pipeline" ? t(linkKey) : "CUDA",
    });
    $("gpus-traffic").hidden = !cards.some(hasTraffic);
    draw("gpus", [lang, online, cards, m.layers], () => cards.map((c) => renderGpuCard(c, m.layers)));
  }

  drawChart(done.slice(0, 30).reverse());
  draw("quick", [lang, info.connection, origin()], () =>
    settings().filter((s) => ["Base URL", "Responses API", "API key", "Model ID"].includes(s.key))
      .map((s) => row(s.name, s.value, { mono: true, copied: s.value })));
  const newest = log.requests.slice(0, 5);
  draw("recent", [lang, newest], () => (newest.length ? requestTable(newest, true) : emptyRequests()));

  const linkLabel = d.mode === "pipeline" ? t(d.peer_p2p ? "gpus.linkP2p" : "gpus.linkHost") : null;
  const facts = [
    [t("fact.file"), m.file],
    [t("fact.arch"), `${m.architecture} · ${t("fact.layers", { n: num(m.layers) })}`],
    [t("fact.params"), m.params >= 1e9 ? t("fact.billion", { n: num(m.params / 1e9, 1) }) : t("fact.million", { n: num(m.params / 1e6) })],
    [t("fact.quant"), m.weights.map((w) => `${w.format} ${num(w.share * 100)} %`).join(", ")],
    multiGpu ? [t("gpus.title"), [`${num(activeCount)} × ${d.name}`, linkLabel].filter(Boolean).join(" · ")] : null,
    [t("fact.tools"), info.capabilities.tools ? t("yes") : t("no")],
    studio.kinds().length ? [t("fact.makes"), studio.names(studio.kinds())] : null,
    m.skills.length ? [t("fact.skills"), m.skills.join(", ")] : null,
    [t("fact.uptime"), span(info.performance.uptime_seconds)],
    [t("fact.version"), `cortiq ${info.version}`],
  ].filter(Boolean);
  draw("facts", [lang, facts], () => facts.map(([k, v]) => row(k, v)));

  $("masks-card").hidden = masks.length === 0;
  draw("masks", [lang, masks, info.active_task], () => masks.map((k) =>
    el("button", { type: "button", class: "mask", "aria-pressed": String(k.name === info.active_task), onclick: () => switchMask(k.name) },
      el("b", {}, k.name), el("small", {}, t("masks.off", { n: num(k.sparsity * 100) })))));
}

// The driver samples PCIe from the GPU's point of view, across all processes.
// These are not per-request rates. Missing telemetry is different from zero.
const hasRate = (kb) => Number.isFinite(kb) && kb >= 0;
const hasTraffic = (c) => online !== false && !c.unified_memory && (hasRate(c.pcie?.rx_kb_s) || hasRate(c.pcie?.tx_kb_s));

function transferRate(kb) {
  if (kb < 1000) return t("gpus.kbs", { n: num(kb) });
  const gb = kb >= 1e6, rate = kb / (gb ? 1e6 : 1000);
  return t(gb ? "gpus.gbs" : "add.rate", { n: num(rate, rate < 10 ? 2 : rate < 100 ? 1 : 0) });
}

function gpuLink(c) {
  if (c.unified_memory) return el("div", { class: "gpu-bus" }, t("gpus.unified"));
  if (!c.pcie || online === false) return null;
  const { gen, width, max_gen, max_width, rx_kb_s, tx_kb_s } = c.pcie;
  const max = [max_gen > 0 ? `Gen${num(max_gen)}` : "", max_width > 0 ? `×${num(max_width)}` : ""].filter(Boolean).join(" ");
  const gt = [0, 2.5, 5, 8, 16, 32, 64, 128][gen];
  const narrow = width > 0 && width < max_width;
  const lanes = width > 0 ? `×${num(width)}` : "";
  if (!(gen > 0 || lanes || max || hasTraffic(c))) return null;
  const link = el("div", { class: "gpu-bus-link" },
    el("b", { title: gen > 0 && gen < max_gen ? t("gpus.downshift") : null },
      "PCIe", gen > 0 ? ` Gen${num(gen)}` : null, lanes ? " " : null,
      narrow ? el("mark", { title: t("gpus.lanes", { n: num(width), max: num(max_width) }) }, lanes) : lanes),
    max ? el("span", {}, t("gpus.max", { link: max })) : null,
    gt ? el("span", {}, t("gpus.signal", { n: num(gt, gt === 2.5 ? 1 : 0) })) : null);
  const rate = (label, kb) => hasRate(kb) ? el("span", {}, label, " ", el("b", {}, transferRate(kb))) : null;
  return el("div", { class: "gpu-bus" }, link,
    hasTraffic(c) ? el("div", { class: "gpu-rates" }, rate("RX", rx_kb_s), rate("TX", tx_kb_s)) : null);
}

// One compact row per GPU on the API monitor and on a single-card overview.
// Multi-card overviews put the same readings inside the existing GPU cards.
function renderGpuLinks(id, cards) {
  draw(id, [lang, online, cards], () => {
    const rows = [];
    for (const card of cards) {
      const link = gpuLink(card);
      if (link) rows.push(el("div", { class: "gpu-link-row" },
        el("div", { class: "gpu-link-name" },
          el("b", {}, t("gpus.card", { n: num(card.index) })), el("span", { class: "gpu-name", title: card.name }, card.name)),
        link));
    }
    $(id).hidden = !rows.length;
    if (cards.some(hasTraffic)) rows.push(el("p", { class: "gpu-traffic" }, t("gpus.traffic")));
    return rows;
  });
}

function renderGpuCard(c, totalLayers) {
  const cap = c.memory_limit_mb || c.memory_total_mb || 0;
  const used = c.memory_used_mb !== undefined ? c.memory_used_mb : c.resident_mb;
  const pct = cap > 0 && used !== undefined ? Math.min(100, (used / cap) * 100) : 0;
  const barCls = pct >= 92 ? "bar bad" : pct >= 78 ? "bar warn" : "bar";
  const tagName = (tag) => tag === "head" ? t("gpus.head") : tag === "dflash" ? "DFlash" : tag === "mtp" ? "MTP" : tag;
  const tags = [
    el("span", { class: `tag ${c.active ? "done" : ""}` }, t(c.active ? "gpus.active" : "gpus.idle")),
    ...(c.tags || []).map((tg) => el("span", { class: `tag ${tg === "dflash" || tg === "mtp" ? "draft" : "role"}` }, tagName(tg))),
  ];
  const head = el("div", { class: "gpu-head" },
    el("span", { class: "gpu-id" }, el("i"), t("gpus.card", { n: num(c.index) })),
    el("div", { class: "gpu-tags" }, ...tags));
  const subName = [c.name, c.arch].filter(Boolean).join(" · ");

  let layersBox = null;
  if (c.layers && totalLayers > 0) {
    const [a, b] = c.layers;
    const spanEl = el("span", { class: "layer-span" });
    spanEl.style.left = `${(a / totalLayers) * 100}%`;
    spanEl.style.width = `${Math.max(4, ((b - a) / totalLayers) * 100)}%`;
    layersBox = el("div", { class: "gpu-layers" },
      el("div", { class: "gpu-layers-row" },
        el("span", {}, t("gpus.layers", { a: num(a), b: num(b - 1) })),
        c.resident_mb > 0 ? el("span", {}, t("gpus.resident", { n: num(c.resident_mb / 1024, 1) })) : null),
      el("div", { class: "layer-track" }, spanEl));
  }

  let vramBox = null;
  if (used !== undefined && cap > 0) {
    const fill = el("i");
    fill.style.width = `${pct}%`;
    vramBox = el("div", { class: "gpu-vram" },
      el("div", { class: "gpu-vram-row" },
        el("b", {}, t("gpus.vramOf", { u: num(used / 1024, 1), t: num(cap / 1024, 1) })),
        el("span", { class: "muted" }, `${num(pct)} %`)),
      el("div", { class: barCls }, fill));
  }

  const metaItems = [
    c.utilization_pct !== undefined ? t("gpus.load", { n: num(c.utilization_pct) }) : null,
    c.temperature_c !== undefined ? `${num(c.temperature_c)} °C` : null,
    c.power_w !== undefined ? `${num(c.power_w)} W` : null,
    c.memory_limit_mb && c.memory_total_mb && c.memory_limit_mb < c.memory_total_mb
      ? t("gpus.vramLimit", { n: num(c.memory_limit_mb / 1024, 1) }) : null,
  ].filter(Boolean);

  return el("article", { class: `gpu-card${c.active ? "" : " idle"}` },
    head,
    el("div", { class: "gpu-name", title: subName }, subName),
    layersBox,
    vramBox,
    metaItems.length ? el("div", { class: "gpu-meta" }, ...metaItems.map((txt) => el("span", {}, txt))) : null,
    gpuLink(c));
}

async function switchMask(task) {
  await fetch("/v1/cortiq/switch", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ task }) }).catch(() => {});
  poll();
}

/** Round steps for the axis: 1, 2 or 5 times a power of ten. */
function ticks(max) {
  const raw = max / 3, p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((k) => k * p).find((s) => s >= raw);
  const out = [];
  for (let v = 0; v < max + step * 0.999; v += step) out.push(v);
  return out;
}

const svg = (tag, attrs, ...kids) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids);
  return e;
};

function drawChart(rows) {
  const width = $("chart").clientWidth;
  if (!width) return;
  draw("chart", [lang, width, rows.map((r) => r.id)], () => {
    if (!rows.length) {
      return el("div", { class: "empty" }, el("p", {}, t("chart.empty")),
        el("a", { href: "/chat", class: "btn", onclick: (e) => { e.preventDefault(); show("chat", true); } }, t("overview.openChat")));
    }
    const H = 188, top = 8, bottom = 22, left = 44;
    const marks = ticks(Math.max(...rows.map((r) => r.decode_per_second)));
    const max = marks[marks.length - 1];
    const y = (v) => top + (H - top - bottom) * (1 - v / max);
    const s = svg("svg", { viewBox: `0 0 ${width} ${H}`, role: "img", "aria-label": t("chart.title") });
    for (const v of marks) {
      s.append(svg("line", { class: "grid", x1: left, x2: width, y1: y(v), y2: y(v) }),
        svg("text", { x: left - 8, y: y(v) + 4, "text-anchor": "end" }, num(v)));
    }
    const slot = (width - left) / Math.max(rows.length, 12);
    const w = Math.max(3, Math.min(24, slot - 2));
    const x0 = width - slot * rows.length;
    rows.forEach((r, i) => {
      const x = x0 + slot * i + (slot - w) / 2, yt = y(r.decode_per_second), yb = y(0);
      const c = Math.min(4, w / 2, yb - yt);
      const tip = `${clock(r.started_ms)}\n${t("tip.decode", { n: speed(r.decode_per_second) })}\n${t("tip.tokens", { p: num(r.prompt_tokens || 0), n: num(r.output_tokens) })}`;
      const g = svg("g", { tabindex: "0", role: "img", "aria-label": tip.replace(/\n/g, ", ") },
        svg("path", { class: "col", d: `M${x} ${yb}V${yt + c}Q${x} ${yt} ${x + c} ${yt}H${x + w - c}Q${x + w} ${yt} ${x + w} ${yt + c}V${yb}Z` }),
        svg("rect", { class: "hit", x: x0 + slot * i, y: top, width: slot, height: H - top - bottom }));
      for (const on of ["pointerenter", "focus"]) g.addEventListener(on, () => showTip(g, tip));
      for (const off of ["pointerleave", "blur"]) g.addEventListener(off, () => { $("tip").hidden = true; });
      s.append(g);
    });
    s.append(svg("text", { x: x0, y: H - 4 }, clock(rows[0].started_ms)));
    if (rows.length > 4) s.append(svg("text", { x: width, y: H - 4, "text-anchor": "end" }, clock(rows[rows.length - 1].started_ms)));
    return s;
  });
}

function showTip(target, text) {
  const tip = $("tip"), r = target.getBoundingClientRect();
  tip.textContent = text;
  tip.hidden = false;
  const w = tip.offsetWidth;
  tip.style.left = `${Math.max(8, Math.min(window.innerWidth - w - 8, r.left + r.width / 2 - w / 2))}px`;
  tip.style.top = `${Math.max(8, r.top - tip.offsetHeight + 4)}px`;
}

// ── API monitor ──────────────────────────────────────────

let filter = "all";

function emptyRequests() {
  return el("div", { class: "empty" }, el("p", {}, t("monitor.empty")),
    el("a", { href: "/connect", class: "btn", onclick: (e) => { e.preventDefault(); show("connect", true); } }, t("overview.connectApp")));
}

/** "ZCode/1.4 (Windows NT…)" → "ZCode/1.4". */
function clientName(ua) {
  if (!ua) return t("monitor.unknown");
  return /^Mozilla\//.test(ua) ? t("monitor.browser") : ua.split(" (")[0].slice(0, 48);
}

function requestTable(list, short) {
  const n = (v, f = num) => (v === null || v === undefined ? "—" : f(v));
  const cols = [
    ["", t("col.time")], ["", t("col.request")], ["", t("col.result")], short ? null : ["n", t("col.prompt")], ["n", t("col.answer")],
    short ? null : ["n", t("col.read")], ["n", t("col.speed")], short ? null : ["n", t("col.first")], short ? null : ["n", t("col.total")],
  ].filter(Boolean);
  return el("table", { class: "req" },
    el("thead", {}, el("tr", {}, ...cols.map(([c, name]) => el("th", { class: c || null, scope: "col" }, name)))),
    el("tbody", {}, ...list.map((r) => {
      const asked = [
        r.messages ? t("req.messages", { n: num(r.messages) }) : null,
        r.tools ? t("req.tools", { n: num(r.tools) }) : null,
        r.max_tokens ? t("req.limit", { n: num(r.max_tokens) }) : null,
      ].filter(Boolean).join(" · ");
      const end = r.finish && r.phase === "done" ? (FINISH[r.finish] ? t(FINISH[r.finish]) : r.finish) : null;
      return el("tr", {},
        el("td", { class: "time" }, clock(r.started_ms)),
        el("td", { class: "what" }, el("span", { class: "path" }, `${r.method} ${r.path}`),
          el("small", {}, [clientName(r.client), short ? null : asked].filter(Boolean).join(" · ")),
          r.error && el("small", { class: "err" }, r.error)),
        el("td", { class: "phase" }, el("span", { class: `tag ${r.phase}` }, r.phase === "failed" && r.status ? `${t(PHASES.failed)} ${r.status}` : t(PHASES[r.phase])),
          !short && end && el("small", {}, end)),
        short ? null : el("td", { class: "n", "data-k": t("col.prompt") }, n(r.prompt_tokens), r.cached_tokens ? el("small", {}, t("req.cached", { n: num(r.cached_tokens) })) : null),
        el("td", { class: "n", "data-k": t("col.answer") }, r.prompt_tokens === null && !r.output_tokens ? "—" : num(r.output_tokens)),
        short ? null : el("td", { class: "n", "data-k": t("col.read") }, n(readSpeed(r), speed)),
        el("td", { class: "n", "data-k": t("col.speed") }, n(r.decode_per_second, speed)),
        short ? null : el("td", { class: "n", "data-k": t("col.first") }, n(r.first_token_ms, secs)),
        short ? null : el("td", { class: "n", "data-k": t("col.total") }, secs(r.duration_ms)));
    })));
}

function renderMonitor() {
  renderGpuLinks("monitor-gpus", info.device.cards || []);
  for (const b of document.querySelectorAll("[data-filter]")) b.setAttribute("aria-pressed", String(b.dataset.filter === filter));
  const k = log.totals;
  $("monitor-totals").textContent = k.requests
    ? t("monitor.totals", { n: num(k.requests), p: num(k.prompt_tokens), a: num(k.output_tokens), f: num(k.failed) }) : "";
  const list = log.requests.filter((r) => filter === "all" || (filter === "running" ? isOpen(r) : r.phase === "failed"));
  draw("requests", [lang, filter, list], () => {
    if (list.length) return el("div", { class: "card" }, requestTable(list, false));
    return el("div", { class: "card" }, log.requests.length ? el("div", { class: "empty" }, t("monitor.nothing")) : emptyRequests());
  });
}

// ── Connection ───────────────────────────────────────────

let sample = "curl";

function sampleText() {
  const url = baseUrl(), c = info.connection, hi = t("sample.hello");
  const body = { model: c.model_id, messages: [{ role: "user", content: hi }], max_tokens: 512 };
  const one = JSON.stringify(body);
  const respOne = JSON.stringify({ model: c.model_id, input: hi, max_output_tokens: 512 });
  return {
    curl: `curl ${url}/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -H "Authorization: Bearer ${c.api_key}" \\\n  -d '${one.replace(/'/g, "'\\''")}'`,
    responses: `# curl\ncurl ${url}/responses \\\n  -H "Content-Type: application/json" \\\n  -H "Authorization: Bearer ${c.api_key}" \\\n  -d '${respOne.replace(/'/g, "'\\''")}'\n\n# Python (OpenAI SDK)\nfrom openai import OpenAI\n\nclient = OpenAI(base_url="${url}", api_key="${c.api_key}")\nresp = client.responses.create(\n    model="${c.model_id}",\n    input=${JSON.stringify(hi)},\n    max_output_tokens=512,\n)\nprint(resp.output_text)`,
    powershell: `$body = '${one.replace(/'/g, "''")}'\n$bytes = [Text.Encoding]::UTF8.GetBytes($body)\n$r = Invoke-RestMethod -Uri "${url}/chat/completions" -Method Post -ContentType "application/json" -Body $bytes\n$r.choices[0].message.content`,
    python: `from openai import OpenAI\n\nclient = OpenAI(base_url="${url}", api_key="${c.api_key}")\nreply = client.chat.completions.create(\n    model="${c.model_id}",\n    messages=[{"role": "user", "content": ${JSON.stringify(hi)}}],\n    max_tokens=512,\n)\nprint(reply.choices[0].message.content)`,
    js: `const r = await fetch("${url}/chat/completions", {\n  method: "POST",\n  headers: { "Content-Type": "application/json" },\n  body: JSON.stringify(${JSON.stringify(body, null, 2).replace(/\n/g, "\n  ")}),\n});\nconsole.log((await r.json()).choices[0].message.content);`,
  }[sample];
}

function renderConnect() {
  const c = info.connection;
  draw("settings", [lang, c, origin()], () => settings().map((s) => row(s.name, s.value, { mono: true, note: s.note, copied: s.value })));
  $("note-limit").textContent = t("connect.noteLimit", { n: num(c.default_max_tokens) });
  $("note-context").hidden = !(c.model_context > c.context_window);
  $("note-context").textContent = t("connect.noteContext", { n: num(c.model_context), v: "CMF_MAX_SEQ" });
  for (const b of document.querySelectorAll("[data-sample]")) b.setAttribute("aria-pressed", String(b.dataset.sample === sample));
  const code = sampleText();
  if ($("sample").textContent !== code) $("sample").textContent = code;
  draw("addresses", [lang, origin()], () => [
    [t("addr.web"), "/", true],
    [t("addr.monitor"), "/api-monitor", true],
    [t("addr.models"), "/v1/models", true],
    [t("addr.chat"), "/v1/chat/completions", false],
    [t("addr.responses"), "/v1/responses", false],
    [t("addr.health"), "/health", true],
  ].map(([name, path, isLink]) => row(name, origin() + path, { mono: true, copied: origin() + path, link: isLink ? path : null })));
}

async function check() {
  const out = $("check-result"), b = $("check");
  const line = (ok, text) => el("li", {}, el("span", { class: `tag ${ok ? "done" : "failed"}` }, ok ? t("check.ok") : t("check.bad")), el("span", {}, text));
  b.disabled = true;
  out.replaceChildren(el("li", { class: "wait" }, t("check.running")));
  const lines = [];
  try {
    const own = { "x-cortiq-client": "Cortiq web page" };
    const models = await fetch("/v1/models", { headers: own }).then((r) => r.json());
    lines.push(line(true, t("check.models", { m: models.data.map((m) => m.id).join(", ") })));
    out.replaceChildren(...lines, el("li", { class: "wait" }, t("check.asking")));
    const t0 = performance.now();
    const r = await fetch("/v1/chat/completions", {
      method: "POST", headers: { ...own, "Content-Type": "application/json", Authorization: `Bearer ${info.connection.api_key}` },
      body: JSON.stringify({ model: info.connection.model_id, messages: [{ role: "user", content: "Hi" }], max_tokens: 8 }),
    });
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    lines.push(line(true, t("check.answered", { s: secs(performance.now() - t0) })));
    const t1 = performance.now();
    const rr = await fetch("/v1/responses", {
      method: "POST", headers: { ...own, "Content-Type": "application/json", Authorization: `Bearer ${info.connection.api_key}` },
      body: JSON.stringify({ model: info.connection.model_id, input: "Hi", max_output_tokens: 4, store: false }),
    });
    const rj = await rr.json();
    if (!rr.ok) throw new Error((rj.error && rj.error.message) || `HTTP ${rr.status}`);
    lines.push(line(true, t("check.responses", { s: secs(performance.now() - t1) })));
  } catch (e) {
    lines.push(line(false, e.message));
  }
  out.replaceChildren(...lines);
  b.disabled = false;
  poll();
}

// ── Chat ─────────────────────────────────────────────────

let chat = [];         // {role, content, reasoning, stats, error, stopped}; {make} asks a generator, {made} are its jobs, {calls} what the model asked for, {voice} the answer read aloud
let abort = null;

try { chat = JSON.parse(keepTab("chat") || "[]"); } catch { chat = []; }

// Local to this page. Neither the WAV nor a stale blob URL belongs in
// history, the exported transcript or a later model request.
const replyAudio = new WeakMap();
const canSpeak = () => Boolean(info && info.capabilities && info.capabilities.spoken_replies);
const wantsSpeech = () => canSpeak() && $("chat-spoken").checked;
function forgetAudio(m) {
  const url = replyAudio.get(m);
  if (url) URL.revokeObjectURL(url);
  replyAudio.delete(m);
}

/** The text of `s` with `code`, **bold**, *italic* and links, as nodes. */
function inline(s) {
  const out = [];
  const rx = /(`+)([\s\S]+?)\1(?!`)|\*\*([\s\S]+?)\*\*|(?<![\w*])\*(?!\s)([^*\n]+?)\*(?![\w*])|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g;
  let at = 0;
  for (const m of s.matchAll(rx)) {
    if (m.index > at) out.push(s.slice(at, m.index));
    if (m[2] !== undefined) out.push(el("code", {}, m[2].replace(/^ (.+) $/, "$1")));
    else if (m[3] !== undefined) out.push(el("strong", {}, ...inline(m[3])));
    else if (m[4] !== undefined) out.push(el("em", {}, ...inline(m[4])));
    else out.push(el("a", { href: m[6], target: "_blank", rel: "noopener noreferrer" }, m[5]));
    at = m.index + m[0].length;
  }
  if (at < s.length) out.push(s.slice(at));
  return out;
}

const cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

/** Markdown as nodes; everything else in the text stays text. */
function markdown(src) {
  const lines = src.replace(/\r/g, "").split("\n");
  const out = [];
  let i = 0;
  const item = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
  const special = (l) => /^\s*(```|~~~)/.test(l) || /^#{1,6}\s/.test(l) || /^\s*>/.test(l) || item.test(l) || /^\s*([-*_])(\s*\1){2,}\s*$/.test(l);
  while (i < lines.length) {
    const l = lines[i];
    const fence = l.match(/^\s*(```+|~~~+)\s*([\w+#.-]*)/);
    if (fence) {
      const body = [];
      for (i++; i < lines.length && !lines[i].trim().startsWith(fence[1]); i++) body.push(lines[i]);
      i++;
      const text = body.join("\n");
      out.push(el("div", { class: "code" }, copyButton(text, fence[2] || t("chat.code")), el("pre", {}, el("code", {}, text))));
      continue;
    }
    if (!l.trim()) { i++; continue; }
    const head = l.match(/^(#{1,6})\s+(.*)$/);
    if (head) { out.push(el(head[1].length < 3 ? "h3" : "h4", {}, ...inline(head[2].replace(/\s*#+$/, "")))); i++; continue; }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { out.push(el("hr")); i++; continue; }
    if (/^\s*>/.test(l)) {
      const q = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) q.push(lines[i].replace(/^\s*>\s?/, ""));
      out.push(el("blockquote", {}, ...markdown(q.join("\n"))));
      continue;
    }
    if (l.includes("|") && i + 1 < lines.length && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$/.test(lines[i + 1])) {
      const h = cells(l), body = [];
      for (i += 2; i < lines.length && lines[i].includes("|") && lines[i].trim(); i++) body.push(cells(lines[i]));
      out.push(el("div", { class: "scroll" }, el("table", {},
        el("thead", {}, el("tr", {}, ...h.map((c) => el("th", {}, ...inline(c))))),
        el("tbody", {}, ...body.map((r) => el("tr", {}, ...r.map((c) => el("td", {}, ...inline(c)))))))));
      continue;
    }
    if (item.test(l)) {
      // Nested items are kept by their indent.
      const list = [];
      for (; i < lines.length; i++) {
        const m = lines[i].match(item);
        if (m) list.push({ depth: m[1].length, ordered: /\d/.test(m[2]), start: parseInt(m[2], 10), text: m[3] });
        else if (lines[i].trim() && /^\s+/.test(lines[i]) && !/^\s*(```|~~~)/.test(lines[i])) list[list.length - 1].text += "\n" + lines[i].trim();
        else break;
      }
      const build = (from, depth) => {
        const first = list[from];
        const ul = el(first.ordered ? "ol" : "ul", first.ordered && first.start > 1 ? { start: first.start } : {});
        let k = from;
        while (k < list.length && list[k].depth >= depth) {
          if (list[k].depth > depth + 1 && ul.lastElementChild) {
            const [child, next] = build(k, list[k].depth);
            ul.lastElementChild.append(child);
            k = next;
          } else { ul.append(el("li", {}, ...inline(list[k].text))); k++; }
        }
        return [ul, k];
      };
      let k = 0;
      while (k < list.length) { const [ul, next] = build(k, list[k].depth); out.push(ul); k = next; }
      continue;
    }
    const p = [l];
    for (i++; i < lines.length && lines[i].trim() && !special(lines[i]); i++) p.push(lines[i]);
    const kids = [];
    p.forEach((x, n) => { if (n) kids.push(el("br")); kids.push(...inline(x)); });
    out.push(el("p", {}, ...kids));
  }
  return out;
}

const nearEnd = () => window.innerHeight + window.scrollY > document.documentElement.scrollHeight - 120;
const toEnd = () => window.scrollTo(0, document.documentElement.scrollHeight);
let atEnd = true;      // who reads the end of the conversation stays there while pictures arrive

function botNode(m, writing) {
  const box = el("div", { class: "msg bot" });
  const thinking = writing && !m.content;
  if (m.reasoning) {
    // Open while the model reasons, folded when the answer starts; a click
    // on the title decides from then on.
    const open = m.openThought ?? thinking;
    const title = el("summary", { class: thinking ? "wait" : null }, thinking ? t("chat.thinking") : t("chat.thought"));
    title.addEventListener("click", () => { m.openThought = !title.parentElement.open; });
    box.append(el("details", { class: "think", open }, title, el("div", {}, m.reasoning.trim())));
  }
  if (m.content) box.append(el("div", { class: "body" }, ...markdown(m.content)));
  else if (writing && !m.reasoning) box.append(el("p", { class: "wait" }, t(replyAudio.has(m) ? "chat.speaking" : "chat.reading")));
  const wav = replyAudio.get(m);
  if (wav) box.append(el("audio", { src: wav, controls: true, preload: "metadata", "aria-label": t("chat.spoken"),
    onerror: (e) => e.target.replaceWith(el("p", { class: "err" }, t("chat.noVoice"))) }));
  if (m.error) box.append(el("p", { class: "err" }, t("chat.error", { e: m.error })));
  if (m.made) box.append(...m.made.map(studio.card));
  if (m.voice) box.append(studio.card(m.voice));
  // A result has a line of its own; a call for tools goes on in the next message.
  if (!writing && !(m.made && !m.content)) {
    const s = m.stats || {};
    const facts = [
      s.tokens ? t("chat.tokens", { n: num(s.tokens) }) : null,
      s.speed ? `${speed(s.speed)} ${t("unit.tps")}` : null,
      s.first ? t("chat.first", { s: secs(s.first) }) : null,
      m.stopped ? t("chat.stopped") : s.finish === "length" ? t("chat.cut") : null,
    ].filter(Boolean).join(" · ");
    box.append(el("div", { class: "foot" }, el("span", { class: "muted" }, facts),
      m.content && copyButton(m.content, t("nav.chat")),
      m.content && !wav && !m.voice && studio.speaker() && el("button", { class: "copy", type: "button", onclick: () => studio.aloud(m) }, t("make.listen")),
      m === chat[chat.length - 1] && el("button", { class: "copy", type: "button", onclick: again }, t("chat.again"))));
  }
  return box;
}

function drawChat() {
  if (!texts.en) return;
  const box = $("log");
  if (!chat.length) {
    box.replaceChildren(el("div", { class: "start" }, ...studio.start()));
  } else {
    box.replaceChildren(...chat.filter((m) => m.role !== "tool").map((m) => (m.role === "user" ? userNode(m) : botNode(m, abort !== null && m === chat[chat.length - 1]))));
  }
  $("send").hidden = abort !== null;
  $("stop").hidden = abort === null;
  $("chat-new").disabled = $("chat-save").disabled = !chat.length;
  drawFiles();
  drawRoom();
  studio.draw();
}

/** A message with files shows the pictures and the names of the rest; the model gets the files themselves. */
function userNode(m) {
  const seen = m.pictures || [];
  const named = (m.files || []).filter((f) => !seen.some((p) => p.name === f));
  return el("div", { class: "msg user" },
    seen.length > 0 && el("div", { class: "pictures" }, ...seen.map((p) => el("img", { src: p.url, alt: p.name, title: p.name, onclick: () => studio.zoom(p.url), onerror: (e) => e.target.replaceWith(el("span", { class: "tag" }, p.name)) }))),
    ...(m.sounds || []).map((x) => (x.url ? el("audio", { src: x.url, controls: true, preload: "metadata" }) : el("span", { class: "tag" }, x.name))),
    named.length > 0 && el("div", { class: "names" }, ...named.map((f) => el("span", { class: "tag" }, f))), m.shown ?? m.content);
}

// ── Files for the next message ───────────────────────────

let files = [];        // {name, text}, a picture {name, url, clear, cut, ref}, a recording {name, url, data, sound}
let fileTrouble = "";

const canSee = () => Boolean(info && info.capabilities && info.capabilities.vision);

// When a model can inspect both kinds of attachment itself, prefer a
// direct response. An explicit setting still takes priority for text replies.
function nativeMediaTurn() {
  if (!canSee() || !studio.hears()) return false;
  const last = chat[chat.length - 1];
  return files.some((f) => f.url) || Boolean(last?.role === "user" && (last.pictures?.length || last.sounds?.length));
}

/** A picture as a data URL: upright, no side over 2048 points (a model scales a larger one down), on white where it is transparent; `clear` keeps the transparency. */
async function readPicture(f) {
  const bmp = await createImageBitmap(f);
  const k = Math.min(1, 2048 / Math.max(bmp.width, bmp.height));
  const c = el("canvas", { width: Math.max(1, Math.round(bmp.width * k)), height: Math.max(1, Math.round(bmp.height * k)) });
  const g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(bmp, 0, 0, c.width, c.height);
  const clear = f.type !== "image/jpeg" && cutout.clear(g, c.width, c.height) ? c.toDataURL("image/png") : null;
  g.fillStyle = "#fff";
  g.fillRect(0, 0, c.width, c.height);
  g.drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close();
  // A drawing or a screen stays exact while that is small; a photo is a JPEG.
  const exact = f.type === "image/jpeg" ? "" : c.toDataURL("image/png");
  return { name: f.name, url: exact && exact.length < 1.5e6 ? exact : c.toDataURL("image/jpeg", 0.92), clear };
}

async function addFiles(list) {
  fileTrouble = "";
  studio.complain("");
  for (const f of list) {
    // An SVG is text to every model.
    if (f.type.startsWith("image/") && f.type !== "image/svg+xml") {
      if (studio.mode() ? !studio.takesPicture() : !canSee() && !studio.takes("image")) { fileTrouble = t("chat.noVision", { f: f.name }); continue; }
      try { files.push(await readPicture(f)); } catch { fileTrouble = t("chat.badPicture", { f: f.name }); }
      continue;
    }
    if (studio.isSound(f)) { await studio.addSound(f); continue; }
    // A token is three characters or more; a longer file cannot fit.
    const room = info ? info.connection.context_window * 4 : 1e6;
    if (f.size > room * 2) { fileTrouble = t("chat.fileBig", { f: f.name }); continue; }
    const text = await f.text();
    if (text.includes("\u0000") || text.includes("\ufffd")) fileTrouble = t("chat.fileNotText", { f: f.name });
    else if (text.length > room) fileTrouble = t("chat.fileBig", { f: f.name });
    // A text for a voice or a song is the message itself.
    else if (studio.mode()) { if (!$("input").hidden) { $("input").value = text.trim(); fit(); } }
    else files.push({ name: f.name, text });
  }
  studio.arrived();
  if (!$("input").hidden) $("input").focus();
}

function drawFiles() {
  const making = studio.mode(), unseen = !making && !canSee() && files.some((f) => f.url && !f.sound);
  // A picture goes to a model that sees, or to something that is made of it.
  const uses = unseen ? studio.kinds().filter((k) => studio.of(k).some((m) => m.inputs.some((i) => i.key === "image"))) : [];
  const shown = files.filter((f) => !making || f.url);
  const remove = (f) => el("button", { type: "button", class: "link", "aria-label": `${t("chat.fileRemove")}: ${f.name}`, onclick: () => { files = files.filter((x) => x !== f); drawFiles(); studio.draw(); } }, "×");
  $("files").hidden = !shown.length && !fileTrouble;
  $("files").replaceChildren(...shown.map((f) => (f.sound
    ? el("span", { class: "tag sound" }, el("audio", { src: f.url, controls: true, preload: "metadata" }), f.name, remove(f))
    : el("span", { class: f.url ? "tag shot" : "tag" }, f.url && el("img", { src: making === "model3d" ? f.cut || f.clear || f.url : f.url, alt: "", class: making === "model3d" ? "clear" : null }), f.name,
      making === "model3d" && el("button", { type: "button", class: "link", onclick: () => studio.cutOut(f) }, t("cut.edit")), remove(f)))),
    ...(uses.length ? [el("span", { class: "offers" }, el("span", { class: "muted" }, t("chat.unseen")), ...uses.map((k) => el("button", { type: "button", class: "copy next", onclick: () => studio.pick(k) }, studio.next(k))))] : []),
    ...(fileTrouble ? [el("span", { class: "err" }, fileTrouble)] : []));
}

/** How much of the context the conversation takes: full, it loses its start. */
function drawRoom() {
  const last = chat.filter((m) => m.stats && m.stats.held).pop();
  const all = info ? info.connection.context_window : 0;
  $("room").hidden = !last || !all || Boolean(studio.mode());
  if ($("room").hidden) return;
  const share = Math.min(1, last.stats.held / all);
  $("room").classList.toggle("full", share > 0.8);
  $("room-text").textContent = t(share > 0.8 ? "chat.roomFull" : "chat.room", { n: num(last.stats.held), all: num(all) });
  $("room-bar").style.width = `${Math.max(1, share * 100)}%`;
}

function download(name, type, data) {
  const a = el("a", { href: URL.createObjectURL(new Blob([data], { type })), download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

function exportChat() {
  const who = { user: t("chat.you"), assistant: info ? info.model.id : "Cortiq" };
  const made = (m) => (m.made || []).flatMap((job) => (job.files || []).map((f) => `[${f.name}](${origin()}/v1/cortiq/media/files/${job.id}/${f.name})`));
  const named = (m) => (m.pictures || []).concat(m.sounds || []).map((p) => `[${p.name}]`).concat(m.content || [], made(m)).join("\n\n");
  const text = chat.filter((m) => m.role !== "tool" && named(m)).map((m) => `## ${who[m.role]}\n\n${named(m)}`).join("\n\n");
  download(`cortiq-chat-${new Date().toISOString().slice(0, 16).replace(/[T:]/g, "-")}.md`, "text/markdown", text + "\n");
}

function saveChat() {
  // A recording stays by its name, unless the server has it; so does a picture when there is no room.
  const light = (list, all) => list.filter((p) => all || p.url.startsWith("/"));
  const held = (seen) => JSON.stringify(chat.map(({ openThought, pictures, sounds, ...m }) => ({ ...m, ...(pictures ? { pictures: light(pictures, seen) } : {}),
    ...(sounds ? { sounds: sounds.map(({ name, url }) => (url && url.startsWith("/") ? { name, url } : { name })) } : {}) })));
  const all = chat.length ? held(true) : null;
  keepTab("chat", all);
  // A tab keeps a few megabytes: past that the pictures go and their names stay.
  if (all && keepTab("chat") !== all) keepTab("chat", held(false));
}

function again() {
  if (abort) return;
  while (chat.length && chat[chat.length - 1].role !== "user") forgetAudio(chat.pop());
  reply();
}

function ask(text) {
  if (abort || studio.busy()) return;
  if (studio.mode()) { studio.go(text); return; }
  text = text.trim();
  if (!text && !files.length) return;
  studio.complain("");
  // A picture the model does not see is of use when it can have something made of it.
  if (!canSee() && files.some((f) => f.url && !f.sound) && !(text && studio.tools())) { fileTrouble = t("chat.noVision", { f: files.find((f) => f.url && !f.sound).name }); drawFiles(); return; }
  if (files.length) {
    const sounds = files.filter((f) => f.sound).map(({ name, url, data }) => ({ name, url, data }));
    const held = files.filter((f) => !f.url).map((f) => `File: ${f.name}\n\n${f.text}`);
    const pictures = files.filter((f) => f.url && !f.sound).map(({ name, url, clear, ref }) => ({ name, url, ...(clear ? { clear } : {}), ...(ref ? { ref } : {}) }));
    chat.push({ role: "user", content: held.concat(text || []).join("\n\n---\n\n"), shown: text, files: files.filter((f) => !f.sound).map((f) => f.name), ...(pictures.length ? { pictures } : {}), ...(sounds.length ? { sounds } : {}) });
    files = [];
  } else chat.push({ role: "user", content: text });
  fileTrouble = "";
  $("input").value = "";
  fit();
  reply();
}

/** What the model gets of a message: its text, or its pictures and recordings and then the text. */
function content(m) {
  const pictures = m.pictures || [], sounds = (m.sounds || []).filter((x) => x.data);
  if (pictures.length && !canSee()) return `${pictures.map((p) => `[picture: ${p.name}]`).join(" ")}\n${m.content}`;
  if (!pictures.length && !sounds.length) return m.content || (m.files || []).join(", ");
  const parts = [...pictures.map((p) => ({ type: "image_url", image_url: { url: p.url } })),
    ...sounds.map((x) => ({ type: "input_audio", input_audio: { data: x.data.split(",")[1], format: "wav" } }))];
  return m.content ? [...parts, { type: "text", text: m.content }] : parts;
}

/** The request as the settings say; the reasoning of earlier turns stays out. */
function requestBody() {
  // What a person asked of a generator is not the model's conversation.
  const messages = chat.filter((m) => (m.role === "user" ? !m.make : m.content || m.calls)).map((m) => (m.role === "tool" ? { role: "tool", tool_call_id: m.tool_call_id, content: m.content }
    : { role: m.role, content: content(m), ...(m.calls ? { tool_calls: m.calls } : {}) }));
  const system = $("set-system").value.trim();
  if (system) messages.unshift({ role: "system", content: system });
  const body = { model: info ? info.connection.model_id : "cortiq", messages, stream: true };
  const limit = parseInt($("set-max").value, 10);
  body.max_tokens = limit > 0 ? limit : info ? info.connection.max_output_tokens : 2048;
  const temp = parseFloat($("set-temperature").value);
  if (temp >= 0) body.temperature = temp;
  if (wantsSpeech()) return { ...body, stream: false, modalities: ["text", "audio"],
    audio: { voice: "default", format: "wav" }, enable_thinking: false };
  const think = $("set-thinking").value;
  if (think) body.enable_thinking = think === "on";
  else if (nativeMediaTurn()) body.enable_thinking = false;
  const tools = studio.tools();
  if (tools) body.tools = tools;
  return body;
}

async function postChat(body, client, signal) {
  const r = await fetch("/v1/chat/completions", {
    method: "POST", signal, headers: { "Content-Type": "application/json", "x-cortiq-client": client }, body: JSON.stringify(body),
  });
  if (!r.ok) {
    const text = await r.text();
    let why = text;
    try { why = JSON.parse(text).error.message; } catch { /* not JSON */ }
    throw new Error(why || `HTTP ${r.status}`);
  }
  poll();
  return r;
}

/** A streamed chat request: `each` gets every event of the answer. */
async function streamChat(body, client, signal, each) {
  const r = await postChat(body, client, signal);
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    rest += value;
    const lines = rest.split("\n");
    rest = lines.pop();
    for (const l of lines) {
      const data = l.startsWith("data:") ? l.slice(5).trim() : "";
      if (data && data !== "[DONE]") each(JSON.parse(data));
    }
  }
}

/** The voice pack returns one complete answer, not a second TTS job. */
async function spokenChat(body, signal, m) {
  const response = await postChat(body, "Cortiq web chat", signal);
  const j = await response.json();
  if (signal.aborted) throw new DOMException("Aborted", "AbortError");
  const choice = j.choices?.[0], message = choice?.message, audio = message?.audio;
  const text = message?.content || audio?.transcript;
  if (typeof text === "string") m.content = text;
  m.stats.finish = choice?.finish_reason;
  if (j.usage) { m.stats.tokens = j.usage.completion_tokens; m.stats.held = j.usage.total_tokens; }
  if (!m.content || typeof audio?.data !== "string") throw new Error(t("chat.noVoice"));
  let raw;
  try { raw = atob(audio.data); } catch { throw new Error(t("chat.noVoice")); }
  if (raw.length < 44 || !raw.startsWith("RIFF") || raw.slice(8, 12) !== "WAVE") throw new Error(t("chat.noVoice"));
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = raw.charCodeAt(i);
  replyAudio.set(m, URL.createObjectURL(new Blob([bytes], { type: "audio/wav" })));
}

async function reply() {
  abort = new AbortController();
  // The model may have things made and then goes on: a few times, not for ever.
  for (let round = 0; round < 4; round++) {
    const m = await answer();
    if (!m.calls || abort.signal.aborted) break;
    await studio.perform(m, abort.signal);
    if (abort.signal.aborted) break;
  }
  abort = null;
  const stick = nearEnd();
  drawChat();
  if (stick) toEnd();
  saveChat();
  poll();
}

async function answer() {
  const m = { role: "assistant", content: "", reasoning: "", stats: {} };
  const body = requestBody(), calls = [];
  if (body.audio) replyAudio.set(m, null);
  chat.push(m);
  drawChat();
  toEnd();
  const box = $("log");
  let frame = 0;
  // One redraw a frame however fast the tokens come.
  const refresh = () => {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      if (!abort || m !== chat[chat.length - 1]) return;
      const stick = nearEnd();
      box.lastElementChild.replaceWith(botNode(m, true));
      const thought = m.content ? null : box.querySelector(".msg:last-child .think div");
      if (thought) thought.scrollTop = thought.scrollHeight;
      if (stick) toEnd();
    });
  };
  const t0 = performance.now();
  let first = 0, chunks = 0;
  try {
    if (body.audio) await spokenChat(body, abort.signal, m);
    else await streamChat(body, "Cortiq web chat", abort.signal, (j) => {
      const c = (j.choices || [])[0];
      if (c) {
        const d = c.delta || {};
        if (d.content || d.reasoning_content) { if (!first) first = performance.now() - t0; chunks++; }
        if (d.reasoning_content) m.reasoning += d.reasoning_content;
        if (d.content) m.content += d.content;
        for (const c of d.tool_calls || []) {
          const own = (calls[c.index || 0] ??= { id: "", type: "function", function: { name: "", arguments: "" } });
          if (c.id) own.id = c.id;
          own.function.name += (c.function && c.function.name) || "";
          own.function.arguments += (c.function && c.function.arguments) || "";
        }
        // A model that always reasons does so when asked not to, and the
        // server then sees an answer: the closing mark tells them apart.
        if (d.content) {
          for (const [open, close] of [["<think>", "</think>"], ["[THINK]", "[/THINK]"]]) {
            const end = m.content.indexOf(close);
            if (end >= 0) {
              m.reasoning += m.content.slice(0, end).replace(open, "");
              m.content = m.content.slice(end + close.length).trimStart();
              break;
            }
          }
        }
        if (c.finish_reason) m.stats.finish = c.finish_reason;
        if (c.finish_reason === "error") m.error = t("chat.failed");
      }
      if (j.usage) { m.stats.tokens = j.usage.completion_tokens; m.stats.held = j.usage.prompt_tokens + j.usage.completion_tokens; }
      if (j.timings) m.stats.speed = j.timings.predicted_per_second;
      refresh();
    });
  } catch (e) {
    if (e.name === "AbortError" || abort.signal.aborted) { m.stopped = true; m.stats.tokens = m.stats.tokens || chunks; }
    // The browser's own words for a broken connection say nothing to a person.
    else m.error = e instanceof TypeError ? t("chat.lost") : e.message;
  }
  m.stats.first = first;
  cancelAnimationFrame(frame);
  if (calls.length && body.tools && !m.error && !m.stopped) m.calls = calls.filter(Boolean);
  return m;
}

function fit() {
  const a = $("input");
  a.style.height = "auto";
  a.style.height = `${Math.min(220, a.scrollHeight + 2)}px`;
}

// ── Everything together ──────────────────────────────────

function render() {
  if (!texts.en) return;
  renderTop();
  if (!info || !log) return;
  $("attach").title = t(canSee() && studio.hears() ? "chat.attachMedia" : canSee() || studio.takes("image") ? "chat.attachPicture" : "chat.attach");
  $("attach").setAttribute("aria-label", $("attach").title);
  $("set-max").placeholder = info.connection.max_output_tokens;
  drawRoom();
  studio.draw();
  if (view !== "chat" || $("chat-live").hidden) liveChat.close();
  if (view === "overview") renderOverview();
  if (view === "monitor") renderMonitor();
  if (view === "connect") renderConnect();
  if (view === "test") modelTest.render();
  if (view === "tune") { serverSettings.render(); if (studio.alone()) $("auto").hidden = true; else autoTune.render(); }
}

function setTheme(next) {
  document.documentElement.dataset.theme = next;
}
const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
const theme = () => keep("theme") || (systemDark.matches ? "dark" : "light");
setTheme(theme());
systemDark.addEventListener("change", () => setTheme(theme()));

function wire() {
  document.addEventListener("click", (e) => {
    const a = e.target.closest("a[data-view]");
    if (!a || e.ctrlKey || e.metaKey || e.shiftKey || e.button) return;
    e.preventDefault();
    show(a.dataset.view, true);
  });
  window.addEventListener("popstate", () => show(viewOf(location.pathname), false));
  document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
  window.addEventListener("resize", () => { if (view === "overview") render(); });
  $("lang").addEventListener("change", (e) => { lang = e.target.value; keep("lang", lang); applyLang(); });
  $("theme").addEventListener("click", () => { const next = theme() === "dark" ? "light" : "dark"; keep("theme", next); setTheme(next); });
  for (const b of document.querySelectorAll("[data-filter]")) b.addEventListener("click", () => { filter = b.dataset.filter; render(); });
  for (const b of document.querySelectorAll("[data-sample]")) b.addEventListener("click", () => { sample = b.dataset.sample; render(); });
  $("sample-copy").addEventListener("click", (e) => copy($("sample").textContent, e.currentTarget));
  // English names: they are the ones the apps show.
  $("copy-all").addEventListener("click", (e) => info && copy(settings().map((s) => `${s.key}: ${s.value}`).join("\n"), e.currentTarget));
  $("check").addEventListener("click", () => info && check());

  modelTest.wire();
  serverSettings.wire();
  autoTune.wire();
  studio.wire();
  liveChat.wire();
  window.addEventListener("scroll", () => { atEnd = nearEnd(); }, { passive: true });
  let tall = 0;
  new ResizeObserver(() => {
    const now = $("log").offsetHeight, grew = now > tall;
    tall = now;
    if (grew && atEnd && view === "chat" && chat.length) toEnd();
  }).observe($("log"));

  for (const id of ["set-system", "set-thinking", "set-temperature", "set-max"]) {
    $(id).value = keep(id) || "";
    $(id).addEventListener("change", (e) => keep(id, e.target.value || null));
  }
  $("chat-panel").addEventListener("submit", (e) => e.preventDefault());
  $("chat-spoken").addEventListener("change", () => studio.draw());
  $("chat-settings").addEventListener("click", (e) => {
    const p = $("chat-panel");
    p.hidden = !p.hidden;
    e.currentTarget.setAttribute("aria-expanded", String(!p.hidden));
  });
  $("chat-new").addEventListener("click", () => {
    if (abort) abort.abort();
    studio.stopAll();
    chat.forEach(forgetAudio);
    chat = [];
    saveChat();
    drawChat();
    if (!$("input").hidden) $("input").focus();
  });
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); ask($("input").value); });
  $("input").addEventListener("input", fit);
  $("input").addEventListener("keydown", (e) => {
    // Enter also picks a word of an input method (Chinese): not a send.
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(e.target.value); }
  });
  document.addEventListener("paste", (e) => {
    if (view !== "chat" || document.querySelector("dialog[open]")) return;
    // A copied table or page comes as text and a picture of it: the text goes in.
    const list = [...e.clipboardData.files];
    if (!list.length || e.clipboardData.getData("text/plain")) return;
    e.preventDefault();
    addFiles(list);
  });
  $("stop").addEventListener("click", () => abort && abort.abort());
  $("chat-save").addEventListener("click", exportChat);
  $("attach").addEventListener("click", () => { $("file").accept = ""; $("file").click(); });
  $("file").addEventListener("change", (e) => { addFiles([...e.target.files]); e.target.value = ""; });
  $("chat").addEventListener("dragover", (e) => { e.preventDefault(); $("chat").classList.add("dropping"); });
  $("chat").addEventListener("dragleave", (e) => { if (!$("chat").contains(e.relatedTarget)) $("chat").classList.remove("dropping"); });
  $("chat").addEventListener("drop", (e) => { e.preventDefault(); $("chat").classList.remove("dropping"); addFiles([...e.dataTransfer.files]); });
  window.addEventListener("pagehide", () => abort && abort.abort());
}

(async () => {
  wire();
  texts = await getJson("/assets/i18n.json");
  lang = pickLang();
  applyLang();
  // What is served decides which views there are.
  await poll();
  show(viewOf(location.pathname), false);
  loadMasks();
  studio.load();
  studio.resume();
})();
