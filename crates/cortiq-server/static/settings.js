"use strict";
// The "Settings" view: how the model answers (in force at once) and how the
// engine runs it (the server starts again by itself). Every value left alone
// stays the model's or the engine's own. Loaded before app.js, whose helpers
// it calls later.

const serverSettings = (() => {
  const CONTEXTS = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
  const DEVICES = { cuda: "NVIDIA CUDA", 0: "tune.cpu" };
  const DRAFTS = { dflash: "DFlash", mtp: "MTP", lookup: "tune.draftsLookup", off: "tune.draftsOff" };
  const VISION = { on: "tune.on", off: "tune.off" };
  const ATTENTION = { off: "tune.attentionExact", all: "tune.attentionAll" };

  let data = null;        // GET /v1/cortiq/settings
  let engine = {};        // the values of the form, not applied yet
  let model = "";         // the file chosen in the list
  let wait = null;        // {start, since, name} while the server starts again
  let told = null;        // {ok, text}: how the last change went
  let fine = false;       // the finer answer settings are open
  let timer = 0;

  async function call(path, body) {
    const r = await fetch(path, body === undefined ? { cache: "no-store" }
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const text = await r.text();
    let j = {};
    try { j = JSON.parse(text); } catch { /* an error of the server's own */ }
    if (!r.ok) throw new Error((j.error && j.error.message) || text || `HTTP ${r.status}`);
    return j;
  }

  function take(j) {
    data = j;
    engine = { ...(j.engine || {}) };
    model = ((j.models || []).find((m) => m.current) || {}).file || "";
  }

  async function load() {
    try { take(await call("/v1/cortiq/settings")); } catch { return; }
    render();
  }

  // ── Answers: in force at once ────────────────────────────

  let saving = Promise.resolve();
  function setAnswer(id, value) {
    const next = { ...data.answers };
    if (value === null || value === "") delete next[id];
    else next[id] = value;
    data.answers = next;
    // One after another: the last change is the one that stays.
    saving = saving.then(async () => {
      try {
        const j = await call("/v1/cortiq/settings", next);
        told = j.not_saved ? { ok: false, text: t("tune.notSaved", { e: j.not_saved }) } : { ok: true, text: t("tune.saved") };
      } catch (e) {
        told = { ok: false, text: e instanceof TypeError ? t("chat.lost") : e.message };
        await load();
      }
      render();
      poll();
    });
  }

  // ── Engine: a start of its own ───────────────────────────

  const changed = () => {
    const was = data.engine || {};
    return [...new Set([...Object.keys(was), ...Object.keys(engine)])].filter((k) => (was[k] ?? null) !== (engine[k] ?? null));
  };
  const otherModel = () => (data.models || []).find((m) => m.file === model && !m.current);

  async function restart(body, name) {
    told = null;
    try {
      const j = await call("/v1/cortiq/restart", body);
      wait = { start: j.start, since: Date.now(), name };
    } catch (e) {
      told = { ok: false, text: e instanceof TypeError ? t("chat.lost") : e.message };
      render();
      return;
    }
    render();
    const look = async () => {
      let j = null;
      try { j = await call("/v1/cortiq/settings"); } catch { /* not up yet */ }
      if (!j || j.start === wait.start) {
        render();
        timer = setTimeout(look, 700);
        return;
      }
      const took = Date.now() - wait.since;
      wait = null;
      told = j.trouble ? { ok: false, text: t("tune.failed", { e: j.trouble }) } : { ok: true, text: t("tune.done", { s: secs(took) }) };
      take(j);
      await poll();
      if (!studio.alone()) autoTune.load();
      studio.load();
      loadMasks();
      render();
    };
    clearTimeout(timer);
    timer = setTimeout(look, 700);
  }

  // ── Fields ───────────────────────────────────────────────

  const field = (name, help, set, back, ...body) => el("div", { class: set ? "field set" : "field" },
    el("div", { class: "field-head" }, el("span", { class: "name" }, name),
      set && back ? el("button", { class: "link", type: "button", onclick: back }, t("tune.back")) : null),
    ...body, help && el("small", { class: "muted" }, help));

  /** A slider that stands at the model's own value until it is moved. */
  function slider(id, name, help, [min, max, step], own, digits) {
    const set = data.answers[id] !== undefined, value = set ? data.answers[id] : own;
    const out = el("output", {}, num(value, digits));
    const input = el("input", { type: "range", min, max, step, "aria-label": name, disabled: locked() });
    input.value = value;
    input.addEventListener("input", () => { out.textContent = num(input.value, digits); });
    input.addEventListener("change", () => setAnswer(id, Number(input.value)));
    return field(name, help, set, () => setAnswer(id, null), el("div", { class: "slide" }, input, out));
  }

  function number(id, name, help, own) {
    const set = data.answers[id] !== undefined;
    const input = el("input", { type: "number", min: id === "top_k" ? 0 : 1, step: 1, placeholder: own, "aria-label": name, disabled: locked() });
    if (set) input.value = data.answers[id];
    input.addEventListener("change", () => setAnswer(id, input.value === "" ? null : Math.max(Number(input.min), Math.round(Number(input.value)))));
    return field(name, help, set, () => setAnswer(id, null), input);
  }

  function select(name, help, options, value, set, pick, back) {
    const input = el("select", { "aria-label": name, disabled: locked() },
      ...options.map(([v, text]) => el("option", { value: v }, text)));
    input.value = value;
    input.addEventListener("change", () => pick(input.value));
    return field(name, help, set, back, input);
  }

  /** Nothing to change: not from here, or not while the server starts or auto-tune has the settings. */
  const locked = () => !!data.refused || !!wait || autoTune.running();

  function drawAnswers() {
    const a = data.answers, own = data.model_answers;
    const system = el("textarea", { rows: 3, placeholder: t("set.systemHint"), "aria-label": t("set.system"), disabled: locked() });
    system.value = a.system || "";
    system.addEventListener("change", () => setAnswer("system", system.value.trim()));
    const think = a.thinking === undefined ? "" : a.thinking ? "on" : "off";
    const more = el("details", { open: fine }, el("summary", {}, t("tune.fine")), el("div", { class: "fields" },
      slider("top_p", t("tune.topP"), t("tune.topPHelp"), [0.05, 1, 0.05], own.top_p, 2),
      number("top_k", t("tune.topK"), t("tune.topKHelp"), num(own.top_k)),
      slider("repetition_penalty", t("tune.repeat"), t("tune.repeatHelp"), [1, 1.5, 0.01], own.repetition_penalty, 2)));
    more.addEventListener("toggle", () => { fine = more.open; });
    return [
      field(t("set.system"), t("tune.systemHelp"), !!a.system, () => setAnswer("system", null), system),
      el("div", { class: "fields" },
        slider("temperature", t("set.temperature"), t("tune.temperatureHelp"), [0, 2, 0.05], own.temperature, 2),
        number("max_tokens", t("set.maxTokens"), t("tune.maxTokensHelp", { n: num(own.max_tokens) }), num(own.max_tokens)),
        info.capabilities.thinking_switch ? select(t("set.thinking"), t("tune.thinkingHelp"), [["", t("set.thinkingAuto")], ["on", t("set.thinkingOn")], ["off", t("set.thinkingOff")]],
          think, think !== "", (v) => setAnswer("thinking", v === "" ? null : v === "on")) : null),
      more,
    ];
  }

  function drawEngine() {
    // A generator alone has no context and no answers at once: only where it runs.
    const alone = Boolean(data.alone), now = data.now || {}, c = data.choices, was = data.engine || {};
    const set = (id, v) => { engine = { ...engine, [id]: v === "" ? undefined : v }; render(); };
    // `now` in brackets is what the engine chose for itself in this start.
    const auto = (id, text) => [["", was[id] === undefined && text ? t("tune.autoNow", { v: text }) : t("tune.auto")]];
    const one = (id, name, help, options, text, make = String) => {
      const v = engine[id];
      const rows = v !== undefined && !options.some(([o]) => o === String(v)) ? [...options, [String(v), String(v)]] : options;
      return select(name, help, [...auto(id, text), ...rows], v === undefined ? "" : String(v), v !== undefined, (x) => set(id, x === "" ? "" : make(x)), () => set(id, ""));
    };
    const named = (list, names) => list.map((v) => [v, (names[v] || "").startsWith("tune.") ? t(names[v]) : names[v] || v]);
    const contexts = [...new Set([...CONTEXTS.filter((n) => n < now.model_context), now.model_context])].map((n) => [String(n), t("tune.tokens", { n: num(n) })]);
    const cores = c.threads || navigator.hardwareConcurrency || 1;
    const threads = [...new Set([1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128].filter((n) => n < cores).concat(cores))].map((n) => [String(n), num(n)]);
    const gpus = { ...DEVICES, wgpu: /Mac/.test(navigator.userAgent) && info.device.api === "Metal" ? "Metal (wgpu)" : "Vulkan" };
    const cardChoices = c.cards || [];
    const selected = (engine.cards || "").split(",").map((s) => Number(s.trim())).filter((n) => Number.isInteger(n) && n >= 0);
    const activeIds = (info.device.cards || []).filter((x) => x.active).map((x) => x.index);
    const current = selected.length ? selected : (activeIds.length ? activeIds : cardChoices.map((x) => x.index));
    const selectedCards = cardChoices.filter((x) => current.includes(x.index));
    const maxCardGb = Math.ceil(selectedCards.reduce((m, x) => Math.max(m, x.memory_total_mb || 0), 0) / 1024)
      || Math.ceil((c.memory_total_mb || info.device.memory_limit_mb || 0) / 1024);
    const gbVals = [...new Set([
      ...[2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64, 80, 96, 112, 128, 160, 192, 256, 320, 384, 512]
        .filter((n) => n <= Math.max(32, maxCardGb)),
      ...(maxCardGb > 0 ? [maxCardGb] : []),
    ])].sort((a, b) => a - b);
    const gb = gbVals.map((n) => [String(n * 1024), `${num(n)} ${t("unit.gb")}`]);
    const cardSizes = selectedCards.map((x) => x.memory_total_mb || 0).filter((v) => v > 0);
    const autoMemHint = cardSizes.length
      ? (() => {
          const lo = Math.min(...cardSizes) / 1024;
          const hi = Math.max(...cardSizes) / 1024;
          return lo === hi
            ? `${num(lo, 1)} ${t("unit.gb")}`
            : `${num(lo, 0)}–${num(hi, 0)} ${t("unit.gb")}`;
        })()
      : (info.device.memory_limit_mb ? `${num(info.device.memory_limit_mb / 1024, 1)} ${t("unit.gb")}` : "");
    let cardsField = null;
    if (cardChoices.length > 1) {
      const toggle = (idx) => {
        const next = current.includes(idx) ? current.filter((x) => x !== idx) : [...current, idx].sort((a, b) => a - b);
        if (!next.length) return;
        const patch = { cards: next.join(",") };
        if (c.device.includes("cuda") && engine.device !== "cuda") patch.device = "cuda";
        engine = { ...engine, ...patch };
        render();
      };
      const chips = el("div", { class: "gpu-picks" }, ...cardChoices.map((card) =>
        el("button", {
          type: "button",
          class: "mask",
          "aria-pressed": String(current.includes(card.index)),
          disabled: locked(),
          onclick: () => toggle(card.index),
        }, el("b", {}, `GPU ${card.index}`), el("small", {}, `${card.name} · ${num(card.memory_total_mb / 1024, 0)} ${t("unit.gb")}`))));
      cardsField = field(t("tune.cards"), t("tune.cardsHelp"), engine.cards !== undefined, () => set("cards", ""), chips);
      cardsField.classList.add("wide");
    }
    const draftHint = c.drafts.includes("mtp") && was.drafts === undefined ? "MTP" : "";
    const depthChoices = c.draft_depth || [];
    const visionChoices = c.vision || [];
    return [el("div", { class: "fields" },
      alone ? null : one("context", t("tune.context"), t("tune.contextHelp", { n: num(now.model_context) }), contexts, num(now.context), Number),
      alone ? null : one("slots", t("tune.slots"), t("tune.slotsHelp"), [1, 2, 3, 4, 6, 8].map((n) => [String(n), num(n)]), num(now.slots), Number),
      one("device", t("tile.device"), t("tune.deviceHelp"), named(c.device, gpus), info.device.kind === "gpu" ? info.device.api : t("device.cpu")),
      cardsField,
      c.memory || engine.memory_mb ? one("memory_mb", t("tune.memory"), t("tune.memoryHelp"), gb, autoMemHint, Number) : null,
      c.drafts.length ? one("drafts", t("tune.drafts"), t("tune.draftsHelp"), named(c.drafts, DRAFTS), draftHint) : null,
      depthChoices.length && engine.drafts !== "off" && engine.drafts !== "lookup"
        ? one("draft_depth", t("tune.draftDepth"), t("tune.draftDepthHelp"), depthChoices.map((n) => [String(n), num(n)]), t("tune.draftDepthAuto"), Number) : null,
      visionChoices.length ? one("vision", t("tune.vision"), t("tune.visionHelp"), named(visionChoices, VISION),
        info.capabilities.vision ? t("tune.on") : t("tune.off")) : null,
      c.attention.length ? one("attention", t("tune.attention"), t("tune.attentionHelp"), named(c.attention, ATTENTION), "") : null,
      c.skill.length ? one("skill", t("tune.skill"), t("tune.skillHelp"), c.skill.map((s) => [s, s]), "") : null,
      one("threads", t("tune.threads"), t("tune.threadsHelp"), threads, now.threads ? num(now.threads) : "", Number)),
      alone ? null : drawVramEstimate(selectedCards)].filter(Boolean);
  }

  function drawVramEstimate(selectedCards) {
    const vm = data.vram_model;
    if (!vm) return null;
    if (engine.device === "0" || (engine.device === undefined && info.device.kind === "cpu")) return null;
    const c = data.choices || {};
    const now = data.now || {};
    const mib = 1024 * 1024;
    const gib = 1024 * mib;
    const fmtGb = (b) => `${num(b / gib, 1)} ${t("unit.gb")}`;
    const rawTotalsMb = selectedCards.length
      ? selectedCards.map((x) => x.memory_total_mb || 0).filter((v) => v > 0)
      : [c.memory_total_mb || info.device.memory_limit_mb || 0].filter((v) => v > 0);
    if (!rawTotalsMb.length) return null;
    const capBytes = engine.memory_mb ? engine.memory_mb * mib : Infinity;
    const perCardAvail = rawTotalsMb.map((mb) => Math.min(mb * mib, capBytes));
    const nCards = perCardAvail.length;
    const minCardAvail = Math.min(...perCardAvail);
    const totalAvail = perCardAvail.reduce((s, b) => s + b, 0);
    const ctx = engine.context !== undefined ? engine.context : (now.context || 0);
    const reqSlots = engine.slots !== undefined ? engine.slots : (now.slots || 1);
    const effSlots = vm.single_gpu_slot ? 1 : reqSlots;
    const contexts = vm.shared_contexts ? Math.min(effSlots, vm.shared_contexts) : effSlots;
    const kvBytes = vm.kv_bytes_per_token * ctx * contexts + vm.fixed_state_bytes * effSlots;
    const reservePerCard = Math.min(gib, minCardAvail * 0.15);
    const needBytes = vm.dense_base_bytes + kvBytes + reservePerCard * nCards;
    const perCardNeed = (vm.dense_base_bytes + kvBytes) / nCards + reservePerCard;
    const over = needBytes > totalAvail || perCardNeed > minCardAvail;
    const msg = over
      ? t("tune.vramEstWarn", { need: fmtGb(needBytes), avail: fmtGb(totalAvail) })
      : vm.is_moe
        ? t("tune.vramEstOk", { kv: fmtGb(kvBytes), avail: fmtGb(totalAvail), room: fmtGb(Math.max(0, totalAvail - needBytes)) })
        : t("tune.vramEstDenseOk", { weights: fmtGb(vm.dense_base_bytes), kv: fmtGb(kvBytes), avail: fmtGb(totalAvail) });
    return el("div", { class: `banner ${over ? "warn" : "good"} vram-est`, role: "status" },
      el("b", {}, t("tune.vramEstTitle")),
      el("span", {}, msg),
      vm.single_gpu_slot && reqSlots > 1 ? el("small", {}, t("tune.vramEstSlotNote")) : null);
  }

  function drawModels() {
    return data.models.map((m) => el("button", { type: "button", class: "mask", "aria-pressed": String(m.file === model), disabled: locked(),
      onclick: () => { model = m.file; render(); } },
      el("b", {}, m.id), el("small", {}, `${m.makes && m.makes.length ? `${studio.names(m.makes)} · ` : ""}${num(m.bytes / 1e9, m.bytes < 1e10 ? 1 : 0)} ${t("unit.gb")}${m.current ? ` · ${t("tune.running")}` : ""}`)));
  }

  function render() {
    if (view !== "tune" || !texts.en || !info) return;
    const busy = !!wait, held = busy || autoTune.running();
    $("tune-wait").hidden = !busy;
    if (busy) $("tune-wait-text").textContent = t("tune.loading", { m: wait.name, s: span(Math.round((Date.now() - wait.since) / 1000)) });
    $("tune-form").hidden = !data;
    if (!data) return;
    const bar = busy ? null : told || (data.refused ? { ok: false, text: t(data.refused === "remote" ? "tune.remote" : "tune.fixed") }
      : data.trouble ? { ok: false, text: t("tune.failed", { e: data.trouble }) } : null);
    $("tune-note").hidden = !bar;
    $("tune-note").textContent = bar ? bar.text : "";
    $("tune-note").className = `banner ${bar && bar.ok ? "good" : "bad"}`;

    $("tune-answers-card").hidden = Boolean(data.alone);
    $("tune-sub").textContent = t(data.alone ? "tune.subAlone" : "tune.sub");
    if (!data.alone) draw("tune-answers", [lang, data.start, data.answers, data.refused, held], drawAnswers);
    const managed = !!data.engine;
    $("tune-engine-card").hidden = !managed;
    $("tune-command-card").hidden = !data.command;
    $("tune-models-card").hidden = !(data.models && data.models.length > 1);
    if (!managed) return;
    draw("tune-engine", [lang, data.start, engine, info.device.memory_limit_mb, info.device.api, data.refused, held], drawEngine);
    if (data.models) draw("tune-models", [lang, data.models, model, held], drawModels);
    const n = changed().length, other = otherModel();
    $("tune-apply").disabled = $("tune-undo").disabled = !n || locked();
    $("tune-changes").textContent = n ? t("tune.changes", { n: num(n) }) : t("tune.noChanges");
    $("tune-reset").hidden = locked() || Boolean(data.alone) || !(Object.keys(data.engine).length || Object.keys(data.answers).length);
    // A generator beside a chat model works in the chat as it is.
    const beside = other && !data.alone && (other.makes || []).length > 0;
    $("tune-beside").hidden = !beside;
    if (beside) $("tune-beside").textContent = t("tune.beside");
    $("tune-load").hidden = !other;
    $("tune-load").disabled = locked();
    if (other) $("tune-load").textContent = t("tune.load", { m: other.id });
    $("tune-cut").hidden = !(((log && log.running > 0) || studio.running()) && (n || other));
    if (data.command) $("tune-command").textContent = data.command;
  }

  function wire() {
    const here = () => data.models && (data.models.find((m) => m.current) || {}).id || info.model.id;
    $("tune-apply").addEventListener("click", () => restart({ engine }, here()));
    $("tune-undo").addEventListener("click", () => { engine = { ...data.engine }; render(); });
    $("tune-load").addEventListener("click", () => { const m = otherModel(); if (m) restart({ model: m.file }, m.id); });
    $("tune-copy").addEventListener("click", (e) => copy($("tune-command").textContent, e.currentTarget));
    $("tune-reset").addEventListener("click", async () => {
      const again = Object.keys(data.engine).length > 0;
      try { take({ ...data, ...(await call("/v1/cortiq/settings", {})) }); } catch (e) { told = { ok: false, text: e.message }; render(); return; }
      told = { ok: true, text: t("tune.saved") };
      if (again) restart({ engine: {} }, here());
      else render();
    });
  }

  return { render, wire, load, waiting: () => !!wait };
})();
