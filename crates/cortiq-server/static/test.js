"use strict";
// The "Model test" view: how fast the model writes and reads, whether it
// copes with small tasks that have a known answer, and what that means in
// waiting time. The requests go through the same address an app uses.
// Loaded before app.js, whose helpers (t, el, draw, …) it calls later.

const modelTest = (() => {
  // The tasks are in English whatever the interface language, so that the
  // figures of two machines compare. The order is fixed for the same reason:
  // a drafting model carries what it learned into the next request.
  const WRITING = [
    { id: "talk", name: "test.talk", prompt: "Explain in detail how a solar panel turns sunlight into electricity, step by step, for a curious adult. Cover the cell, the panel, the inverter and what limits the efficiency." },
    { id: "json", name: "test.json", prompt: "Write a JSON array of 60 objects, one per line, for the stock of a garden shop. Each object has the fields id, name, category, price and in_stock. Output the JSON only." },
    { id: "prose", name: "test.prose", prompt: "Write a long essay about how the sea shaped the life of coastal towns: trade, food, storms, songs and the people who left. Use full paragraphs, no lists." },
  ];
  /** Lengths of the texts to read, in tokens, with the fact hidden in each. */
  const READING = [[1000, "4817"], [4000, "2965"], [16000, "7392"], [64000, "5148"]];
  /** A longer text is left out when reading it would take more than this. */
  const READ_LIMIT_S = 15;
  /** The time one written text should take; its length follows from it. */
  const WRITE_S = 12;
  const KEEP_RUNS = 10;
  /** Silent reading of an adult, words a second (238 a minute). */
  const READER = 4;

  const plain = (s) => s.replace(/[*_`"'«»“”]/g, "").trim();
  const lastNumber = (s) => (plain(s).replace(/(\d)[,\s](?=\d{3})/g, "$1").match(/-?\d+(\.\d+)?/g) || []).pop();
  const only = (right, others) => (r) => {
    const named = plain(r.text).match(new RegExp([right, ...others].join("|"), "gi"));
    return !!named && named[named.length - 1].toLowerCase() === right.toLowerCase();
  };
  const user = (content) => [{ role: "user", content }];
  const WEATHER = [{ type: "function", function: { name: "get_weather", description: "The current weather in a city",
    parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } } }];

  /** Small tasks; `ok` decides by the answer alone, never by its style. */
  const SKILLS = [
    { id: "math", name: "skill.math", sub: "skill.mathSub", ok: (r) => lastNumber(r.text) === "42",
      messages: user("A shop had 48 apples. It sold 17 in the morning and 14 in the afternoon, then received 25 more. How many apples does it have now? Reply with the number only.") },
    { id: "logic", name: "skill.logic", sub: "skill.logicSub", ok: only("Clara", ["Anna", "Boris"]),
      messages: user("Anna is taller than Boris. Boris is taller than Clara. Who is the shortest? Reply with the name only.") },
    { id: "code", name: "skill.code", sub: "skill.codeSub", ok: (r) => lastNumber(r.text) === "30",
      messages: user("What does this Python code print? Reply with the output only.\n\nprint(sum(x * x for x in range(1, 5)))") },
    { id: "rules", name: "skill.rules", sub: "skill.rulesSub",
      ok: (r) => {
        const lines = r.text.trim().split("\n").map((l) => plain(l).toLowerCase()).filter(Boolean);
        return lines.length === 5 && lines.every((l) => /^[a-z][a-z -]*$/.test(l)) && lines.every((l, i) => !i || lines[i - 1] < l);
      },
      messages: user("Write the names of exactly five fruits, one per line, in alphabetical order. No numbers, no other text.") },
    { id: "data", name: "skill.data", sub: "skill.dataSub",
      ok: (r) => {
        try {
          const v = JSON.parse(r.text.replace(/^\s*```(json)?|```\s*$/g, ""));
          return v.name === "Maria Lopez" && Number(v.age) === 34 && v.city === "Lisbon";
        } catch { return false; }
      },
      messages: user("Maria Lopez, 34, moved from Madrid to Lisbon last spring. Return a JSON object with the fields name, age and city, where city is where she lives now. Output the JSON only.") },
    { id: "tools", name: "skill.tools", sub: "skill.toolsSub", tools: WEATHER,
      ok: (r) => r.calls.some((c) => c.function && c.function.name === "get_weather" && /paris/i.test(JSON.stringify(c.function.arguments))),
      messages: user("What is the weather in Paris right now?") },
    { id: "memory", name: "skill.memory", sub: "skill.memorySub", ok: only("Pepper", ["Biscuit"]),
      messages: [...user("My dog is called Biscuit and my cat is called Pepper."), { role: "assistant", content: "Lovely names! How can I help you?" },
        ...user("What is my cat called? Reply with the name only.")] },
    { id: "ru", name: "skill.ru", sub: "skill.ruSub", ok: (r) => /токио/i.test(r.text),
      messages: user("Назови столицу Японии. Ответь одним словом по-русски.") },
    { id: "zh", name: "skill.zh", sub: "skill.zhSub", ok: (r) => /东京/.test(r.text),
      messages: user("日本的首都是哪座城市?只回答城市名。") },
  ];

  /** Everyday jobs: tokens to read and to write. */
  const JOBS = [["job.question", 50, 150], ["job.letter", 150, 600], ["job.document", 6000, 400], ["job.agent", 20000, 800]];

  let runs = [];        // newest first
  let at = 0;           // which of them is shown
  let now = null;       // the run in progress
  let step = null;      // {name, i, n, text}
  let stop = null;
  let mode = "all";
  let trouble = "";
  const opened = new Set();

  // ── Running ──────────────────────────────────────────────

  /** A plain text of about `tokens` tokens with the fact inside. The note in
   *  front differs each time: the server must not answer from its cache. */
  function longText(tokens, code) {
    const who = ["The old captain", "A quiet gardener", "The station master", "Her younger brother", "The baker", "An engineer from the valley", "The librarian", "A travelling doctor"];
    const did = ["repaired", "painted", "described", "forgot", "measured", "carried", "sold", "found"];
    const what = ["a wooden boat", "the garden wall", "a map of the hills", "two brass lamps", "the kitchen clock", "a letter from the north", "the railway bridge", "a basket of pears"];
    const when = ["before the rain came.", "on the first warm day of spring.", "while the market was still open.", "after the evening train had left.", "and told nobody about it.", "because the winter had been long."];
    let seed = tokens;
    const pick = (list) => { seed = (seed * 1103515245 + 12345) % 2147483648; return list[Math.floor(seed / 65536) % list.length]; };
    const size = tokens * 4.9, fact = size * 0.6;
    const out = [`Note ${Math.random().toString(36).slice(2, 10)}.`];
    let length = 0, hidden = false;
    while (length < size) {
      if (!hidden && length >= fact) { out.push(`The code of the harbour locker is ${code}.`); hidden = true; }
      const s = `${pick(who)} ${pick(did)} ${pick(what)} ${pick(when)}`;
      out.push(s);
      length += s.length + 1;
    }
    return `${out.join(" ")}\n\nWhat is the code of the harbour locker? Reply with the code only.`;
  }

  async function send(messages, limit, extra = {}) {
    const body = { model: info.connection.model_id, messages, stream: true, temperature: 0, max_tokens: limit, ...extra };
    // A model without the switch reasons first: that needs room of its own.
    if (info.capabilities.thinking_switch) body.enable_thinking = false;
    else body.max_tokens = Math.max(limit, 1024);
    const r = { text: "", calls: [], first: 0, tokens: 0, speed: null, read: null, prompt: 0 };
    const t0 = performance.now();
    let pieces = 0, thought = "";
    await streamChat(body, "Cortiq model test", stop.signal, (j) => {
      const c = (j.choices || [])[0];
      if (c) {
        const d = c.delta || {};
        if (d.content || d.reasoning_content || d.tool_calls) { if (!r.first) r.first = performance.now() - t0; pieces++; }
        if (d.reasoning_content) thought += d.reasoning_content;
        if (d.content) r.text += d.content;
        if (d.tool_calls) r.calls.push(...d.tool_calls);
        if (c.finish_reason === "error") throw new Error(t("chat.failed"));
      }
      if (j.usage) { r.tokens = j.usage.completion_tokens; r.prompt = j.usage.prompt_tokens; }
      if (j.timings) { r.speed = j.timings.predicted_per_second; r.read = j.timings.prompt_per_second; r.prompt = j.timings.prompt_n; r.readMs = j.timings.prompt_ms; }
      step.text = r.text || thought;
      preview();
    });
    const total = performance.now() - t0;
    // Without the server's own figures, the browser's clock is the measure.
    if (r.speed === null && pieces > 1) { r.speed = ((r.tokens || pieces) - 1) / ((total - r.first) / 1000); now.byClock = true; }
    if (r.read === null && r.prompt && r.first) { r.read = r.prompt / (r.first / 1000); now.byClock = true; }
    r.tokens = r.tokens || pieces;
    // An answer without a visible word still took the reading.
    r.first = r.first || r.readMs || total;
    // A model that reasons though asked not to: the answer is what follows.
    const closeTag = ["</think>", "[/THINK]"]
      .map((tag) => [r.text.lastIndexOf(tag), tag.length])
      .filter(([idx]) => idx >= 0)
      .sort((a, b) => b[0] - a[0])[0];
    r.text = (closeTag ? r.text.slice(closeTag[0] + closeTag[1]) : r.text).trim();
    return r;
  }

  async function start() {
    if (now || !info) return;
    const room = info.connection.context_window;
    trouble = "";
    opened.clear();
    stop = new AbortController();
    now = {
      at: Date.now(), mode, version: info.version, model: info.model.id, weights: info.model.weights,
      device: device().gpu
        ? ((info.device.active_count || 1) > 1
          ? `${info.device.active_count} × ${info.device.name} · ${info.device.api}`
          : `${info.device.name} · ${info.device.api}`)
        : null, threads: info.device.threads,
      context: room, write: [], read: [], skills: [], first: null, words: null, others: log.running > 0, byClock: false,
    };
    let limit = 64;
    const steps = [["test.warm", async () => {
      // The first request of a server also prepares the card: not counted.
      const r = await send(user("Count from 1 to 40, separated by commas."), 96);
      if (r.speed) limit = Math.round(Math.min(1024, room / 4, Math.max(48, r.speed * WRITE_S)));
    }]];
    if (mode !== "skills") {
      for (const w of WRITING) {
        steps.push([w.name, async () => {
          const r = await send(user(w.prompt), limit);
          // A few tokens take the time of one step: that is not a speed.
          now.write.push({ id: w.id, speed: r.tokens >= 16 ? r.speed : null, tokens: r.tokens, first: r.first });
          if (w.id === "talk") now.first = r.first;
          if (w.id === "prose" && r.speed) now.words = (r.text.split(/\s+/).length / r.tokens) * r.speed;
        }]);
      }
    }
    for (const [size, code] of READING) {
      if (size * 1.3 + 64 > room || (mode === "skills" && size > 4000)) continue;
      steps.push(["test.reading", async () => {
        const before = now.read[now.read.length - 1];
        if (before && (before.skipped || size / before.speed > READ_LIMIT_S)) { now.read.push({ size, skipped: true }); return; }
        const r = await send(user(longText(size, code)), 24);
        now.read.push({ size, tokens: r.prompt, speed: r.read, first: r.first, ok: r.text.includes(code), reply: r.text.slice(0, 200), code });
      }, size]);
    }
    if (mode !== "speed") {
      for (const s of SKILLS) {
        steps.push([s.name, async () => {
          if (s.tools && !info.capabilities.tools) { now.skills.push({ id: s.id, ok: null }); return; }
          const t0 = performance.now();
          const r = await send(s.messages, 256, s.tools ? { tools: s.tools } : {});
          const reply = r.calls.length ? r.calls.map((c) => `${c.function.name}(${c.function.arguments})`).join("\n") : r.text;
          now.skills.push({ id: s.id, ok: s.ok(r), reply: reply.slice(0, 600), ms: performance.now() - t0 });
        }]);
      }
    }
    let i = 0;
    try {
      for (const [name, run, size] of steps) {
        step = { name, size, i: i++, n: steps.length, text: "" };
        render();
        await run();
        if (log && log.running > 1) now.others = true;
      }
      const read = now.read.filter((r) => !r.skipped);
      if (mode !== "speed" && read.length) now.skills.push({ id: "long", ok: read.every((r) => r.ok) });
      now.memory = info.device.memory_used_mb ? [info.device.memory_used_mb, info.device.memory_limit_mb] : null;
      runs = [now, ...runs].slice(0, KEEP_RUNS);
      at = 0;
      keep("tests", JSON.stringify(runs));
    } catch (e) {
      trouble = e.name === "AbortError" ? t("test.stopped") : e instanceof TypeError ? t("chat.lost") : t("test.broke", { e: e.message });
    }
    now = step = stop = null;
    render();
    poll();
  }

  // ── Figures ──────────────────────────────────────────────

  /** All written tokens over all the time they took. */
  function writeSpeed(run) {
    const done = run.write.filter((w) => w.speed);
    if (!done.length) return null;
    return done.reduce((a, w) => a + w.tokens, 0) / done.reduce((a, w) => a + w.tokens / w.speed, 0);
  }
  const readings = (run) => run.read.filter((r) => r.speed);
  const longest = (run) => readings(run).pop();
  function readMs(run, tokens) {
    const near = (r) => Math.abs(Math.log(r.tokens / tokens));
    const r = readings(run).sort((a, b) => near(a) - near(b))[0];
    return r ? Math.max((tokens / r.speed) * 1000, run.first || 0) : null;
  }
  const score = (run) => {
    const asked = run.skills.filter((s) => s.ok !== null);
    return asked.length ? [asked.filter((s) => s.ok).length, asked.length] : null;
  };
  const skill = (id) => SKILLS.find((s) => s.id === id) || { name: "skill.long", sub: "skill.longSub" };
  const deviceName = (run) => run.device || `${t("device.cpu")}, ${t("tile.threads", { n: num(run.threads || 0) })}`;
  const day = (ms) => new Date(ms).toLocaleString(LOCALE[lang], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  const tps = (n) => `${speed(n)} ${t("unit.tps")}`;
  function pace(run) {
    if (!run.words) return "";
    const n = run.words / READER;
    return n >= 1.5 ? t("test.faster", { n: num(n, n < 10 ? 1 : 0) }) : n >= 0.75 ? t("test.same") : t("test.slower");
  }

  // ── Drawing ──────────────────────────────────────────────

  /** A row of a bar chart. `parts` are [class, share of the width]; `mark` is
   *  where the run before stood. */
  function bar(name, sub, parts, value, note, { mark = null, tip = "" } = {}) {
    const track = el("div", { class: "track" });
    for (const [cls, share] of parts) {
      const i = el("i", { class: cls });
      i.style.width = `${Math.max(0.6, Math.min(100, share * 100))}%`;
      track.append(i);
    }
    if (mark !== null) {
      const b = el("b", { class: "mark" });
      b.style.left = `${Math.min(100, mark * 100)}%`;
      track.append(b);
    }
    const box = el("div", { class: "hbar", tabindex: tip ? "0" : null },
      el("div", { class: "k" }, name, sub && el("small", {}, sub)), track,
      el("div", { class: "v" }, value, note && el("small", {}, note)));
    if (tip) {
      for (const on of ["pointerenter", "focus"]) box.addEventListener(on, () => showTip(track, tip));
      for (const off of ["pointerleave", "blur"]) box.addEventListener(off, () => { $("tip").hidden = true; });
    }
    return box;
  }
  const waiting = (name, sub) => el("div", { class: "hbar later" }, el("div", { class: "k" }, name, sub && el("small", {}, sub)), el("div", { class: "track" }), el("div", { class: "v" }, "—"));

  function drawWriting(run, old) {
    const before = (id) => { const w = old && old.write.find((x) => x.id === id); return w ? w.speed : null; };
    const max = Math.max(1, ...run.write.map((w) => w.speed || 0), ...WRITING.map((w) => before(w.id) || 0));
    const rows = WRITING.map((w) => {
      const r = run.write.find((x) => x.id === w.id);
      if (!r) return waiting(t(w.name));
      if (!r.speed) return bar(t(w.name), "", [], "—", t("test.short"));
      const was = before(w.id);
      return bar(t(w.name), "", [["write", r.speed / max]], tps(r.speed), "", {
        mark: was ? was / max : null,
        tip: [t("test.tipWrite", { n: num(r.tokens), s: secs((r.tokens / r.speed) * 1000) }), t("test.tipFirst", { s: secs(r.first) }), was ? t("test.tipWas", { n: speed(was) }) : ""].filter(Boolean).join("\n"),
      });
    });
    if (run.write.some((w) => before(w.id))) rows.push(el("p", { class: "legend" }, el("b", { class: "mark" }), t("test.markBefore", { d: day(old.at) })));
    return rows;
  }

  function drawReading(run, busy) {
    const max = Math.max(1, ...readings(run).map((r) => r.speed));
    const rows = run.read.map((r) => {
      if (r.skipped) return bar(t("test.tokens", { n: num(r.size) }), "", [], "—", t("test.skipped"));
      return bar(t("test.tokens", { n: num(r.tokens) }), r.ok ? `✓ ${t("test.found")}` : `✗ ${t("test.lost")}`, [["read", r.speed / max]], tps(r.speed), t("test.after", { s: secs(r.first) }),
        { tip: `${t("test.tipRead", { n: num(r.tokens), s: secs((r.tokens / r.speed) * 1000) })}\n${t("test.tipReply", { a: r.reply || "—" })}` });
    });
    if (!rows.length) rows.push(busy ? waiting(t("test.tokens", { n: num(1000) })) : el("p", { class: "muted" }, t("test.none")));
    return rows;
  }

  function drawJobs(run) {
    const w = writeSpeed(run);
    const list = JOBS.filter(([, p, a]) => p + a < run.context).map(([name, p, a]) => ({ name, p, a, read: readMs(run, p), write: w ? (a / w) * 1000 : null }));
    if (!w || list.some((j) => j.read === null)) return [el("p", { class: "muted" }, t("test.jobsLater"))];
    const max = Math.max(...list.map((j) => j.read + j.write));
    return [
      ...list.map((j) => bar(t(j.name), t("job.size", { p: num(j.p), a: num(j.a) }), [["read", j.read / max], ["write", j.write / max]],
        wait(j.read + j.write), "", { tip: `${t("job.read")}: ${secs(j.read)}\n${t("job.write")}: ${secs(j.write)}` })),
      el("p", { class: "legend" }, el("i", { class: "read" }), t("job.read"), el("i", { class: "write" }), t("job.write")),
    ];
  }
  const wait = (ms) => (ms < 60000 ? secs(ms) : t("unit.ms", { m: num(Math.floor(ms / 60000)), s: num(Math.round((ms % 60000) / 1000)) }));

  function drawSkills(run, busy) {
    const all = [...SKILLS.map((s) => s.id), "long"];
    return all.filter((id) => busy || run.skills.some((s) => s.id === id)).map((id) => {
      const s = skill(id), r = run.skills.find((x) => x.id === id);
      const state = !r ? ["", "…", "test.later"] : r.ok === null ? ["none", "–", "test.noTools"] : r.ok ? ["ok", "✓", "test.right"] : ["bad", "✗", "test.wrong"];
      const head = [el("span", { class: "sign", "aria-hidden": "true" }, state[1]), el("span", { class: "what" }, el("b", {}, t(s.name)), el("small", {}, t(s.sub))), el("span", { class: "sr" }, t(state[2]))];
      if (!r || r.ok === null) return el("div", { class: `skill ${state[0]}`, title: t(state[2]) }, el("div", { class: "head" }, ...head));
      const talk = id === "long"
        ? run.read.filter((x) => !x.skipped).map((x) => [t("test.askedCode", { n: num(x.tokens), c: x.code }), x.reply])
        : [[s.messages.filter((m) => m.role === "user").map((m) => m.content).join("\n\n"), r.reply]];
      const d = el("details", { class: `skill ${state[0]}`, open: opened.has(id) },
        el("summary", { class: "head" }, ...head),
        ...talk.flatMap(([q, a]) => [el("p", { class: "muted" }, t("test.asked")), el("p", { class: "said" }, q), el("p", { class: "muted" }, t("test.answered")), el("p", { class: "said" }, a || t("test.silence"))]));
      d.addEventListener("toggle", () => (d.open ? opened.add(id) : opened.delete(id)));
      return d;
    });
  }

  function drawRuns() {
    const cols = [["", "col.time"], ["", "conn.model"], ["", "tile.device"], ["n", "tile.answer"], ["n", "tile.prompt"], ["n", "test.first"], ["n", "test.skills"]];
    return el("table", { class: "req runs" },
      el("thead", {}, el("tr", {}, ...cols.map(([c, k]) => el("th", { class: c || null, scope: "col" }, t(k))))),
      el("tbody", {}, ...runs.map((r, i) => {
        const w = writeSpeed(r), l = longest(r), s = score(r);
        return el("tr", { "aria-current": i === at && !now ? "true" : null },
          el("td", { class: "time" }, el("button", { type: "button", class: "link", disabled: !!now, onclick: () => { at = i; opened.clear(); render(); } }, day(r.at))),
          el("td", { class: "what" }, r.model, el("small", {}, `cortiq ${r.version}`)),
          el("td", { class: "phase" }, deviceName(r)),
          el("td", { class: "n", "data-k": t("tile.answer") }, w ? tps(w) : "—"),
          el("td", { class: "n", "data-k": t("tile.prompt") }, l ? tps(l.speed) : "—"),
          el("td", { class: "n", "data-k": t("test.first") }, r.first ? secs(r.first) : "—"),
          el("td", { class: "n", "data-k": t("test.skills") }, s ? t("test.of", { a: num(s[0]), b: num(s[1]) }) : "—"));
      })));
  }

  function preview() {
    if (view !== "test" || !step) return;
    const p = $("test-live");
    if (p.textContent !== step.text) p.textContent = step.text.slice(-600);
    p.scrollTop = p.scrollHeight;
  }

  function render() {
    if (view !== "test" || !info || !texts.en) return;
    const busy = !!now, run = now || runs[at] || null;
    const old = run ? runs.slice(busy ? 0 : at + 1).find((r) => r.model === run.model && r.write.length) : null;
    for (const b of document.querySelectorAll("[data-mode]")) {
      b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
      b.disabled = busy;
    }
    $("test-run").hidden = busy;
    $("test-run").disabled = !online;
    $("test-run").textContent = run ? t("test.again") : t("test.start");
    $("test-stop").hidden = !busy;

    $("test-progress").hidden = !busy;
    if (busy) {
      const live = log && log.requests.find((r) => r.phase === "writing" && r.decode_per_second);
      $("test-step").textContent = step.size ? t(step.name, { n: num(step.size) }) : step.name === "test.warm" ? t(step.name) : t("test.step", { what: t(step.name) });
      $("test-count").textContent = t("test.of", { a: num(step.i + 1), b: num(step.n) });
      $("test-bar").style.width = `${(step.i / step.n) * 100}%`;
      $("test-speed").textContent = live ? tps(live.decode_per_second) : "";
      preview();
    }
    const note = trouble || (run && run.others ? t("test.others") : run && run.byClock ? t("test.byClock") : "");
    $("test-note").hidden = !note;
    $("test-note").textContent = note;

    $("test-empty").hidden = !!run;
    $("test-result").hidden = !run;
    $("test-runs-card").hidden = !runs.length;
    if (runs.length) draw("test-runs", [lang, at, busy, runs.map((r) => r.at)], drawRuns);
    if (!run) return;

    const w = writeSpeed(run), l = longest(run), s = score(run);
    $("test-title").textContent = run.model;
    $("test-facts").textContent = [deviceName(run), run.weights.map((x) => x.format).join(" + "),
      run.memory ? t("test.memory", { n: num(run.memory[0] / 1024, 1) }) : null, `cortiq ${run.version}`, day(run.at)].filter(Boolean).join(" · ");
    $("test-save").hidden = $("test-copy").hidden = busy;
    $("tt-write").textContent = w ? speed(w) : "—";
    $("tt-write-sub").textContent = pace(run) || t("test.writeSub");
    $("tt-read").textContent = l ? speed(l.speed) : "—";
    $("tt-read-sub").textContent = l ? t("test.readSub", { n: num(l.tokens), s: secs(l.first) }) : "";
    $("tt-first").textContent = run.first ? secs(run.first) : "—";
    $("tt-skills").textContent = s ? t("test.of", { a: num(s[0]), b: num(s[1]) }) : "—";
    draw("tt-dots", run.skills, () => run.skills.map((x) => el("i", { class: x.ok === null ? "none" : x.ok ? "ok" : "bad" })));

    const speedPart = run.mode !== "skills", skillPart = run.mode !== "speed";
    $("test-write-card").hidden = $("test-jobs-card").hidden = !speedPart;
    $("test-skills-card").hidden = !skillPart;
    draw("test-write", [lang, run.at, run.write, old && old.at], () => drawWriting(run, old));
    draw("test-read", [lang, run.at, run.read, busy], () => drawReading(run, busy));
    draw("test-jobs", [lang, run.at, run.read, run.write, busy], () => drawJobs(run));
    draw("test-skills", [lang, run.at, run.skills, busy], () => drawSkills(run, busy));
  }

  // ── Taking the result away ───────────────────────────────

  function report(run) {
    const w = writeSpeed(run), s = score(run);
    return [
      `${run.model} · ${deviceName(run)} · cortiq ${run.version} · ${day(run.at)}`,
      run.weights.map((x) => `${x.format} ${num(x.share * 100)} %`).join(", "),
      w && `${t("tile.answer")}: ${tps(w)}`,
      ...run.write.filter((x) => x.speed).map((x) => `  ${t(WRITING.find((y) => y.id === x.id).name)}: ${tps(x.speed)}`),
      readings(run).length && `${t("tile.prompt")}:`,
      ...readings(run).map((r) => `  ${t("test.tokens", { n: num(r.tokens) })}: ${tps(r.speed)}, ${t("test.after", { s: secs(r.first) })}, ${r.ok ? t("test.found") : t("test.lost")}`),
      run.first && `${t("test.first")}: ${secs(run.first)}`,
      s && `${t("test.skills")}: ${t("test.of", { a: s[0], b: s[1] })}`,
      ...run.skills.filter((x) => x.ok !== null).map((x) => `  ${x.ok ? "✓" : "✗"} ${t(skill(x.id).name)}`),
    ].filter(Boolean).join("\n");
  }

  /** The result as a picture, drawn in the colours of the page. */
  async function picture(run) {
    const W = 1200, H = 675, pad = 56, c = el("canvas", { width: W * 2, height: H * 2 }), g = c.getContext("2d");
    const css = getComputedStyle(document.documentElement), ink = (name) => css.getPropertyValue(name).trim();
    const text = (s, x, y, size, colour, weight = 400, align = "left", room = W) => {
      g.font = `${weight} ${size}px ${ink("--sans")}`;
      g.fillStyle = ink(colour);
      g.textAlign = align;
      while (s.length > 2 && g.measureText(s).width > room) s = `${s.slice(0, -2).trimEnd()}…`;
      g.fillText(s, x, y);
      return g.measureText(s).width;
    };
    const box = (x, y, w, h, r, colour) => { g.fillStyle = ink(colour); g.beginPath(); g.roundRect(x, y, w, h, r); g.fill(); };
    g.scale(2, 2);
    box(0, 0, W, H, 0, "--bg");
    const icon = new Image();
    icon.src = "/assets/icon.svg";
    await icon.decode().then(() => g.drawImage(icon, pad, 44, 40, 40), () => {});
    text("Cortiq", pad + 54, 73, 26, "--ink", 650);
    text(`cortiq ${run.version} · ${day(run.at)}`, W - pad, 71, 18, "--ink-2", 400, "right");
    text(run.model, pad, 138, 38, "--ink", 650, "left", W - pad * 2);
    text(deviceName(run), pad, 170, 20, "--ink-2", 400, "left", W - pad * 2);

    const w = writeSpeed(run), l = longest(run), s = score(run), tile = (W - pad * 2 - 48) / 4;
    [[t("tile.answer"), w ? speed(w) : "—", t("unit.tps")], [t("tile.prompt"), l ? speed(l.speed) : "—", t("unit.tps")],
      [t("test.first"), run.first ? secs(run.first) : "—", ""], [t("test.skills"), s ? t("test.of", { a: s[0], b: s[1] }) : "—", ""],
    ].forEach(([name, value, unit], i) => {
      const x = pad + i * (tile + 16);
      box(x, 200, tile, 122, 14, "--surface");
      text(name, x + 20, 234, 17, "--ink-2", 500, "left", tile - 40);
      const at = text(value, x + 20, 290, 42, "--ink", 650, "left", tile - 40);
      if (unit) text(unit, x + 28 + at, 290, 18, "--ink-2");
    });

    const half = (W - pad * 2 - 16) / 2, top = 338, high = H - top - 44;
    const rows = run.write.filter((x) => x.speed).map((x) => [t(WRITING.find((y) => y.id === x.id).name), x.speed, "--series"]);
    const reads = readings(run).map((r) => [t("test.tokens", { n: num(r.tokens) }), r.speed, "--series-2"]);
    const left = run.write.length ? [[t("test.writeTitle"), rows], [t("test.readTitle"), reads]] : [[t("test.readTitle"), reads]];
    const wide = run.skills.length ? half : W - pad * 2;
    box(pad, top, wide, high, 14, "--surface");
    let y = top + 34;
    for (const [title, list] of left) {
      if (!list.length) continue;
      text(title, pad + 20, y, 17, "--ink", 600, "left", wide - 40);
      const max = Math.max(...list.map((r) => r[1]));
      for (const [name, v, colour] of list) {
        y += 28;
        text(name, pad + 20, y, 16, "--ink-2", 400, "left", 180);
        box(pad + 210, y - 12, Math.max(4, (v / max) * (wide - 370)), 13, 4, colour);
        text(tps(v), pad + wide - 20, y, 16, "--ink", 550, "right");
      }
      y += 40;
    }
    if (run.skills.length) {
      const x = pad + half + 16, asked = run.skills.filter((k) => k.ok !== null);
      box(x, top, half, high, 14, "--surface");
      text(t("test.skills"), x + 20, top + 34, 17, "--ink", 600);
      asked.forEach((k, i) => {
        const cx = x + 20 + (i % 2) * (half / 2 - 10), cy = top + 74 + Math.floor(i / 2) * 42;
        text(k.ok ? "✓" : "✗", cx, cy, 19, k.ok ? "--good" : "--bad", 700);
        text(t(skill(k.id).name), cx + 28, cy, 17, "--ink", 450, "left", half / 2 - 60);
      });
    }
    const blob = await new Promise((done) => c.toBlob(done, "image/png"));
    download(`cortiq-test-${run.model.replace(/[^\w.-]+/g, "-")}.png`, "image/png", blob);
  }

  function wire() {
    try { runs = JSON.parse(keep("tests")) || []; } catch { runs = []; }
    for (const b of document.querySelectorAll("[data-mode]")) b.addEventListener("click", () => { mode = b.dataset.mode; render(); });
    $("test-run").addEventListener("click", start);
    $("test-stop").addEventListener("click", () => stop && stop.abort());
    $("test-copy").addEventListener("click", (e) => runs[at] && copy(report(runs[at]), e.currentTarget));
    $("test-save").addEventListener("click", () => runs[at] && picture(runs[at]));
    $("test-clear").addEventListener("click", () => { if (now) return; runs = []; at = 0; keep("tests", null); render(); });
    window.addEventListener("pagehide", () => stop && stop.abort());
  }

  return { render, wire, bar };
})();
