"use strict";
// Auto-tune, the card on top of the "Settings" view: the model suggests
// settings, the engine measures them, the person takes one. The search runs
// in the server and outlives its starts; this page only shows it. Loaded
// before app.js, whose helpers it calls later.

const autoTune = (() => {
  const GOALS = [["chat", "auto.goalChat", "auto.goalChatSub"], ["long", "auto.goalLong", "auto.goalLongSub"], ["many", "auto.goalMany", "auto.goalManySub"]];
  const EFFORT = [[4, "auto.quick"], [8, "auto.normal"], [14, "auto.thorough"]];
  const EXAMPLES = ["auto.wishContext", "auto.wishTwo", "auto.wishKeep"];
  const NAMES = {
    context: "tune.context", slots: "auto.nSlots", device: "auto.nDevice", cards: "tune.cards", memory_mb: "auto.nMemory", drafts: "auto.nDrafts",
    draft_depth: "auto.nDepth", vision: "auto.nVision", attention: "auto.nAttention", threads: "auto.nThreads", skill: "tune.skill",
  };
  const VALUES = {
    drafts: { dflash: "DFlash", mtp: "MTP", lookup: "auto.vLookup", off: "auto.vOff" }, vision: { on: "auto.vOn", off: "auto.vOff" },
    attention: { off: "tune.attentionExact", all: "tune.attentionAll" }, device: { cuda: "NVIDIA CUDA", 0: "tune.cpu" },
  };
  const WHY = {
    limits: "auto.whyLimits", cap: "auto.whyCap", threads: "auto.whyThreads", drafts: "auto.whyDrafts", draftsOff: "auto.whyDraftsOff",
    device: "auto.whyDevice", processor: "auto.whyProcessor", oneCard: "auto.whyOneCard", allCards: "auto.whyAllCards", lessContext: "auto.whyLessContext",
    fewerSlots: "auto.whyFewerSlots", vision: "auto.whyVision", attention: "auto.whyAttention", depth: "auto.whyDepth", moreContext: "auto.whyMoreContext",
  };
  const STEPS = {
    warm: "auto.stepWarm", talk: "auto.stepTalk", data: "auto.stepData", read: "auto.stepRead", many: "auto.stepMany",
    listen: "auto.stepListen", ask: "auto.stepAsk", load: "auto.stepLoad",
  };
  const FOR = { best: "auto.forBest", write: "auto.forWrite", read: "auto.forRead", context: "auto.forContext", memory: "auto.forMemory", start: "auto.forStart" };
  const SOURCES = { model: "auto.fromModel", engine: "auto.fromEngine", person: "auto.fromPerson" };
  const MEASURE_S = 40;    // one variant's questions, about

  let data = null;         // GET /v1/cortiq/tuning
  let form = { goal: "chat", context: "", people: "", allow: [], wishes: "", trials: 8 };
  let open = false;        // the form is shown
  let away = false;        // the server is starting again
  let stopping = false;    // asked to stop, perhaps while the server was away
  let sending = false;
  let trouble = "";
  let talk = null;         // {prompt, answer}: the model's last task, kept over a start
  let task = "";           // the task as it would be sent now
  let skew = 0;            // the server's clock against this one
  let timer = 0, later = 0;

  const job = () => (data && data.job) || null;
  const running = () => !!job() && !job().end;
  const refused = () => !data || !!data.refused || data.possible === false;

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
    const was = data;
    data = j;
    away = false;
    skew = (j.now_ms || Date.now()) - Date.now();
    if (j.live && j.live.prompt) talk = { prompt: j.live.prompt, answer: j.live.answer };
    if (!running()) stopping = false;
    // Another process answers now, or the search has let the settings go.
    const ended = was && was.job && !was.job.end && j.job && j.job.end;
    if (was && (was.start !== j.start || ended)) { serverSettings.load(); poll(); }
  }

  /** Follow the search: often while it runs, the starts between included. */
  async function follow() {
    clearTimeout(timer);
    try {
      take(await call("/v1/cortiq/tuning"));
      if (stopping && running()) await stop();
    } catch { away = running(); }
    render();
    if (running() || away) timer = setTimeout(follow, away ? 1200 : 700);
  }

  const wish = () => {
    const w = { goal: form.goal, allow: form.allow, wishes: form.wishes.trim(), trials: form.trials, lang };
    if (form.context) w.context = Number(form.context);
    if (form.people) w.people = Number(form.people);
    return w;
  };

  function change(patch) {
    form = { ...form, ...patch };
    keep("auto", JSON.stringify(form));
    render();
    preview();
  }

  /** The task changes with the form; asked for once the typing rests. */
  function preview() {
    clearTimeout(later);
    if (!open || refused() || running()) return;
    later = setTimeout(async () => {
      try { task = (await call("/v1/cortiq/tuning/prompt", wish())).prompt; } catch (e) { task = e instanceof TypeError ? "" : e.message; }
      render();
    }, 350);
  }

  async function act(path, body) {
    if (sending) return;
    sending = true;
    trouble = "";
    render();
    try {
      const j = await call(path, body);
      take(j);
      if (j.not_saved) trouble = t("tune.notSaved", { e: j.not_saved });
      if (j.restarting) away = true;
    } catch (e) {
      trouble = e instanceof TypeError ? t("chat.lost") : e.message;
    }
    sending = false;
    render();
    clearTimeout(timer);
    timer = setTimeout(follow, 500);
  }

  async function start() {
    talk = null;
    await act("/v1/cortiq/tuning", wish());
    if (running()) { open = false; $("auto").scrollIntoView({ block: "start", behavior: "smooth" }); }
    render();
  }

  async function stop() {
    stopping = true;
    render();
    // While the server starts again nobody hears it: `follow` asks again.
    try { take(await call("/v1/cortiq/tuning/stop", {})); } catch { /* later */ }
    render();
  }

  // ── Words ────────────────────────────────────────────────

  function value(name, v) {
    if (v === undefined || v === null) return t("auto.vAuto");
    if (name === "device" && v === "wgpu") return data.facts.system.startsWith("macos") ? "Metal" : "Vulkan";
    if (name === "memory_mb") return `${num(v / 1024)} ${t("unit.gb")}`;
    const word = (VALUES[name] || {})[v];
    if (word) return word.includes(".") ? t(word) : word;
    return typeof v === "number" ? num(v) : String(v);
  }

  /** What a variant changes against the settings the search began with. */
  function changes(engine) {
    const was = job().trials[0].engine;
    return Object.keys(NAMES).filter((k) => (was[k] ?? null) !== (engine[k] ?? null)).map((k) => [t(NAMES[k]), value(k, engine[k])]);
  }
  const chips = (engine) => {
    const list = changes(engine);
    return el("span", { class: "chips" }, ...(list.length ? list.map(([k, v]) => el("span", { class: "chip" }, `${k}: `, el("b", {}, v))) : [el("span", { class: "chip" }, t("auto.asBefore"))]));
  };
  const reason = (x) => (x.from === "engine" ? (WHY[x.why] ? t(WHY[x.why]) : "") : x.from === "start" ? "" : x.why);
  const times = (g) => `×${num(g, 2)}`;
  const tps = (n) => `${speed(n)} ${t("unit.tps")}`;
  const long = (s) => (s < 90 ? t("unit.s", { n: num(Math.round(s)) }) : span(Math.round(s / 60) * 60));
  /** Loading, moving the weights to the card at a disk's pace, the questions. */
  const about = (n) => long(((data.facts.load_ms || 0) / 1000 + data.facts.size.model_bytes / 1.5e9 + MEASURE_S) * (n + 1));
  /** The speed the goal is about. */
  const main = (m) => (job().wish.goal === "many" && m.many ? m.many : m.write);

  // ── The form ─────────────────────────────────────────────

  function hardware() {
    const f = data.facts, active = f.cards.filter((c) => f.active.includes(c.index)), cards = active.length ? active : f.cards;
    return [
      ...cards.map((c) => `${c.name}${c.memory_total_mb ? ` · ${num(c.memory_total_mb / 1024)} ${t("unit.gb")}` : ""}`),
      !cards.length && f.card ? `${f.card} · ${f.api}` : null,
      f.cpu ? `${f.cpu} · ${t("tile.threads", { n: num(f.threads) })}` : t("tile.threads", { n: num(f.threads) }),
      f.ram_mb ? t("auto.ram", { n: num(f.ram_mb / 1024) }) : null,
      `${f.model} · ${num(f.size.model_bytes / 1e9, f.size.model_bytes < 1e10 ? 1 : 0)} ${t("unit.gb")}`,
    ].filter(Boolean);
  }

  function pickList(name, id, now, values, text) {
    const s = el("select", { "aria-label": name }, el("option", { value: "" }, t("auto.asNow", { v: num(now) })), ...values.map((v) => el("option", { value: v }, text(v))));
    s.value = form[id];
    s.addEventListener("change", () => change({ [id]: s.value }));
    return s;
  }
  const field = (name, help, body) => el("div", { class: "field" }, el("span", { class: "name" }, name), body, help && el("small", { class: "muted" }, help));

  function drawForm() {
    const f = data.facts, c = f.choices;
    const contexts = [4096, 8192, 16384, 32768, 65536, 131072, 262144].filter((n) => n <= f.model_context && n !== f.context);
    const wishes = el("textarea", { id: "auto-wishes", rows: 3, maxlength: 2000, placeholder: t("auto.wishesHint"), "aria-label": t("auto.wishes") });
    wishes.value = form.wishes;
    wishes.addEventListener("input", () => {
      form.wishes = wishes.value;
      keep("auto", JSON.stringify(form));
      preview();
    });
    const add = (text) => { wishes.value = wishes.value.trim() ? `${wishes.value.trim()}\n${text}` : text; wishes.dispatchEvent(new Event("input")); wishes.focus(); };
    const allow = (id, name, help) => {
      const box = el("input", { type: "checkbox", checked: form.allow.includes(id) });
      box.addEventListener("change", () => change({ allow: box.checked ? [...form.allow, id] : form.allow.filter((a) => a !== id) }));
      return el("label", { class: "check" }, box, el("span", {}, name, el("small", { class: "muted" }, help)));
    };
    const extra = [
      (c.vision || []).includes("off") ? allow("vision", t("auto.allowVision"), t("auto.allowVisionSub")) : null,
      c.attention.includes("all") ? allow("attention", t("auto.allowAttention"), t("auto.allowAttentionSub")) : null,
    ].filter(Boolean);
    return [
      el("div", { class: "chips facts" }, ...hardware().map((h) => el("span", { class: "chip" }, h))),
      field(t("auto.goal"), null, el("div", { class: "masks goals" }, ...GOALS.map(([id, name, sub]) =>
        el("button", { type: "button", class: "mask", "aria-pressed": String(form.goal === id), onclick: () => change({ goal: id }) }, el("b", {}, t(name)), el("small", {}, t(sub)))))),
      field(t("auto.wishes"), null, el("div", { class: "wishes" }, wishes,
        el("div", { class: "chips" }, ...EXAMPLES.map((k) => el("button", { type: "button", class: "chip", onclick: () => add(t(k)) }, `+ ${t(k)}`))))),
      el("div", { class: "fields three" },
        field(t("auto.context"), t("auto.contextHelp"), pickList(t("auto.context"), "context", f.context, contexts, (n) => t("tune.tokens", { n: num(n) }))),
        field(t("auto.people"), t("auto.peopleHelp"), pickList(t("auto.people"), "people", f.slots, [1, 2, 3, 4, 6, 8].filter((n) => n !== f.slots), (n) => num(n))),
        field(t("auto.effort"), t("auto.effortHelp", { n: num(form.trials), t: about(form.trials) }), el("div", { class: "seg", role: "group", "aria-label": t("auto.effort") },
          ...EFFORT.map(([n, name]) => el("button", { type: "button", "aria-pressed": String(form.trials === n), onclick: () => change({ trials: n }) }, t(name)))))),
      extra.length ? el("div", { class: "fields" }, ...extra) : null,
    ].filter(Boolean);
  }

  // ── The search ───────────────────────────────────────────

  function drawNow() {
    const j = job(), n = j.on, x = j.trials[n], first = n === 0 && !x.measure;
    const why = reason(x);
    return [
      el("div", { class: "now-what" }, first ? el("span", { class: "chips" }, el("span", { class: "chip" }, t("auto.asBefore"))) : chips(x.engine)),
      why ? el("p", { class: "why" }, x.from === "model" ? el("b", {}, `${t("auto.fromModel")}: `) : null, why) : null,
    ].filter(Boolean);
  }

  function row(x, n, top) {
    const j = job(), m = x.measure, best = j.best === n && !!m;
    const from = SOURCES[x.from] ? t(SOURCES[x.from]) : "";
    const name = el("span", { class: "variant-name" }, el("b", { class: "n" }, n ? String(n) : "•"), chips(x.engine));
    const sub = [from, reason(x)].filter(Boolean).join(" · ");
    if (x.state === "failed") {
      const r = modelTest.bar(name, sub, [], "—", t("auto.failed"), { tip: x.error || t("auto.failed") });
      r.classList.add("later");
      return r;
    }
    if (!m) {
      const r = modelTest.bar(name, sub, [], "…", "");
      r.classList.add("later");
      return r;
    }
    const tip = [
      t("auto.tipWrite", { v: tps(m.write) }), m.read ? t("auto.tipRead", { v: tps(m.read) }) : "", m.many ? t("auto.tipMany", { v: tps(m.many) }) : "",
      t("test.tipFirst", { s: secs(m.first_ms) }), m.memory_mb ? t("test.memory", { n: num(m.memory_mb / 1024, 1) }) : "",
      x.wrong ? t("auto.wrong") : "", m.others ? t("test.others") : "", m.runs > 1 ? t("auto.twice") : "",
    ].filter(Boolean).join("\n");
    const r = modelTest.bar(name, sub, [[best ? "write" : "other", (x.gain || 0) / top]], times(x.gain || 0),
      x.wrong ? t("auto.wrong") : tps(main(m)), { mark: 1 / top, tip });
    if (best) r.classList.add("best");
    return r;
  }

  function drawTrials() {
    const j = job(), top = Math.max(1.05, ...j.trials.map((x) => x.gain || 0));
    let list = j.trials.map((x, n) => [x, n]);
    if (j.end) list = list.sort((a, b) => (b[0].state !== "failed") - (a[0].state !== "failed") || (b[0].gain || 0) - (a[0].gain || 0));
    return [...list.map(([x, n]) => row(x, n, top)), el("p", { class: "legend" }, el("b", { class: "mark" }), el("span", {}, t("auto.markStart")))];
  }

  function headline() {
    const j = job(), first = j.trials[0].measure, x = j.trials[j.best], m = x.measure;
    // Stopped before a second variant was measured: nothing to compare with.
    if (!first || !m || (!running() && !j.trials.some((x, n) => n && x.measure))) return null;
    if (j.best === 0) return { big: "", text: running() ? t("auto.bestIsStart") : t("auto.already"), sub: t("auto.speedNow", { v: tps(main(first)) }) };
    const up = x.gain >= 1.005;
    // The gain is that of the whole job, so both of its parts are named.
    const both = j.wish.goal !== "many" && first.read && m.read;
    const sub = [t("auto.fromTo", { a: speed(main(first)), b: tps(main(m)) }), both && t("auto.readFromTo", { a: speed(first.read), b: tps(m.read) })];
    return { big: up ? times(x.gain) : "", text: up ? t("auto.faster") : t("auto.asAsked"), sub: sub.filter(Boolean).join(" · ") };
  }

  function drawHeadline() {
    const h = headline();
    return h ? [h.big && el("span", { class: "gain" }, h.big), el("span", {}, el("b", {}, h.text), el("small", { class: "muted" }, h.sub))].filter(Boolean) : [];
  }

  function drawVariants() {
    const j = job(), locked = refused() || away || sending;
    return j.variants.map((v) => {
      const x = j.trials[v.trial], m = x.measure, on = j.on === v.trial, kept = j.kept === v.trial;
      const facts = m ? [
        [t("tile.answer"), tps(m.write)], m.read && [t("tile.prompt"), tps(m.read)], m.many && [t("auto.together"), tps(m.many)], [t("test.first"), secs(m.first_ms)],
        [t("tune.context"), num(m.context)], m.memory_mb && [t("tile.vram"), `${num(m.memory_mb / 1024, 1)} ${t("unit.gb")}`],
      ].filter(Boolean) : [];
      const label = kept ? t("auto.keptHere") : v.trial === 0 ? t("auto.putBack") : on ? t("auto.keep") : t("auto.take");
      return el("div", { class: v.for.includes("best") ? "variant best" : "variant", "aria-current": on ? "true" : null },
        el("div", { class: "tags" }, ...v.for.map((w) => el("span", { class: w === "best" ? "tag done" : "tag" }, t(FOR[w])))),
        el("p", { class: "big" }, m && x.gain ? times(x.gain) : "—", el("small", {}, m ? ` ${tps(main(m))}` : "")),
        chips(x.engine),
        el("dl", {}, ...facts.map(([k, val]) => el("div", {}, el("dt", {}, k), el("dd", {}, val)))),
        el("button", { type: "button", class: v.for.includes("best") ? "btn primary" : "btn", disabled: locked || kept, onclick: () => act("/v1/cortiq/tuning/apply", { trial: v.trial }) }, label));
    });
  }

  // ── Drawing ──────────────────────────────────────────────

  function state() {
    const j = job();
    if (trouble) return { cls: "bad", text: trouble };
    if (!j) return data.refused ? null : data.possible === false ? { cls: "warn", text: t("auto.split") } : null;
    if (running()) return stopping ? { cls: "warn", text: t("auto.stopping") } : null;
    if (away) return { cls: "warn", text: t("auto.starting") };
    if (j.end === "failed") return { cls: "bad", text: t("auto.cannot", { e: j.error || "" }) };
    if (j.kept !== null && j.kept !== undefined) return { cls: "good", text: j.kept === 0 ? t("auto.gaveBack") : t("auto.saved") };
    if (j.end === "stopped") return { cls: "warn", text: j.on === 0 ? t("auto.stopped") : t("auto.stopping") };
    return j.best !== 0 && j.on === j.best ? { cls: "good", text: t("auto.notSaved") } : null;
  }

  function render() {
    const box = $("auto");
    if (view !== "tune" || !texts.en || !info) return;
    // A server nobody can change has nothing to tune; a search in it is still worth seeing.
    box.hidden = !data || !data.facts || (data.refused && !job());
    if (box.hidden) return;
    const j = job(), busy = running(), ended = !!j && !!j.end;
    $("auto-open").hidden = open || busy || refused();
    $("auto-open").textContent = ended ? t("auto.again") : t("auto.open");
    $("auto-open").classList.toggle("primary", !ended);
    const note = state();
    $("auto-note").hidden = !note;
    if (note) { $("auto-note").textContent = note.text; $("auto-note").className = `banner ${note.cls}`; }

    $("auto-form").hidden = !open || busy || refused();
    if (!$("auto-form").hidden) {
      draw("auto-fields", [lang, { ...form, wishes: 0 }, data.facts], drawForm);
      $("auto-prompt").textContent = task;
      $("auto-start").disabled = sending || !online;
      $("auto-cut").hidden = !(log && log.running > 0);
    }

    $("auto-run").hidden = !busy;
    if (busy) {
      const live = data.live || {}, step = away ? "load" : live.step, tried = j.trials.length - 1, again = j.trials[j.on].measure && j.trials[j.on].state === "running";
      $("auto-step").textContent = again ? t("auto.checking") : j.on === 0 && tried === 0 ? t("auto.first") : t("auto.variant", { a: num(j.on), b: num(j.wish.trials) });
      const seconds = Math.max(0, (Date.now() + skew - j.step_ms) / 1000);
      $("auto-doing").textContent = `${t(STEPS[step] || "auto.stepLoad")} · ${long(seconds)}`;
      $("auto-bar").style.width = `${Math.min(100, ((tried + (j.trials[j.on].state === "running" ? 0 : 1)) / (j.wish.trials + 1)) * 100)}%`;
      const text = step === "load" ? t("auto.loading", { t: long((data.facts.load_ms || 0) / 1000) }) : live.text || (step === "warm" && seconds > 4 ? t("auto.warming") : "");
      if ($("auto-text").textContent !== text) $("auto-text").textContent = text;
      $("auto-text").scrollTop = $("auto-text").scrollHeight;
      $("auto-speed").textContent = !away && live.speed ? tps(live.speed) : "";
      $("auto-stop").hidden = refused();
      $("auto-stop").disabled = stopping;
      draw("auto-now", [lang, j.on, j.trials[j.on]], drawNow);
    }
    $("auto-result").hidden = !j || !(ended || j.trials[0].measure);
    if (!$("auto-result").hidden) {
      draw("auto-headline", [lang, busy, j.best, j.trials[j.best]], drawHeadline);
      $("auto-variants").hidden = !ended || j.variants.length < 2;
      if (!$("auto-variants").hidden) draw("auto-variants", [lang, j.variants, j.trials, j.on, j.kept, refused(), away, sending], drawVariants);
      draw("auto-trials", [lang, j.trials, j.best, j.end], drawTrials);
      const limits = [t("auto.limitContext", { n: num(j.limits.context) }), t("auto.limitPeople", { n: num(j.limits.people) }), ...(j.limits.memory_mb ? [t("auto.limitMemory", { n: num(j.limits.memory_mb / 1024) })] : []), ...j.limits.keep.filter((k) => NAMES[k]).map((k) => t("auto.limitKeep", { v: t(NAMES[k]) }))].join(" · ");
      $("auto-limits").textContent = `${j.heard ? t("auto.understood") : t("auto.limits")}: ${limits}${j.heard === false ? `. ${t("auto.notUnderstood")}` : ""}${j.deaf ? `. ${t("auto.deaf")}` : ""}`;
    }
    $("auto-talk").hidden = !talk || !j;
    if (talk) { $("auto-asked").textContent = talk.prompt; $("auto-said").textContent = talk.answer || "…"; }
  }

  function wire() {
    try { form = { ...form, ...JSON.parse(keep("auto") || "{}") }; } catch { /* the usual form */ }
    $("auto-open").addEventListener("click", () => { open = true; trouble = ""; render(); preview(); });
    $("auto-close").addEventListener("click", () => { open = false; render(); });
    $("auto-start").addEventListener("click", start);
    $("auto-stop").addEventListener("click", stop);
    $("auto-copy").addEventListener("click", (e) => copy(task, e.currentTarget));
    // "Make it faster" of the other views opens the form at once.
    for (const a of document.querySelectorAll("[data-auto]")) a.addEventListener("click", () => { open = !running(); });
    // Coming back to the tab shows the search as it is now.
    document.addEventListener("visibilitychange", () => { if (!document.hidden && view === "tune") follow(); });
  }

  async function load() {
    await follow();
    preview();
  }

  /** For the browser's tab: how far the search is. */
  const mark = () => {
    const j = job();
    return running() ? `(${Math.min(j.trials.length - 1, j.wish.trials)}/${j.wish.trials}) ` : "";
  };

  return { render, wire, load, running, mark };
})();
