"use strict";
// What the chat makes beside text: pictures, 3-D objects, speech, music,
// video, larger pictures, recordings in words. The generator files lie
// beside the chat model; the server runs them one job at a time. Loaded
// before app.js, whose helpers it calls later.

const studio = (() => {
  const KINDS = {
    picture: { name: "make.picture", go: "go.make", hint: "make.pictureHint", title: "make.pictureTitle", sub: "make.pictureSub", next: "next.picture",
      ideas: ["idea.picture1", "idea.picture2", "idea.picture3"], icon: "M3 4h14v12H3zM3 13l4-4 4 4 2-2 4 4M13 7.5h.01" },
    model3d: { name: "make.model3d", go: "go.model3d", title: "make.model3dTitle", sub: "make.model3dSub", next: "next.model3d",
      ideas: [], icon: "M10 2.5l6.5 3.7v7.6L10 17.5l-6.5-3.7V6.2zM3.5 6.2L10 10l6.5-3.8M10 10v7.5" },
    speech: { name: "make.speech", go: "go.speech", hint: "make.speechHint", title: "make.speechTitle", sub: "make.speechSub", next: "next.speech",
      ideas: ["idea.speech1", "idea.speech2"], icon: "M3 8v4h3l4 3.5v-11L6 8zM13 7.5a3.5 3.5 0 0 1 0 5M15 5a7 7 0 0 1 0 10" },
    music: { name: "make.music", go: "go.make", hint: "make.musicHint", title: "make.musicTitle", sub: "make.musicSub", next: "next.speech",
      ideas: ["idea.music1", "idea.music2", "idea.music3"], icon: "M7 15V4.5l9-1.5v10.5M7 15a2 2 0 1 1-4 0 2 2 0 0 1 4 0zM16 13.500a2 2 0 1 1-4 0 2 2 0 0 1 4 0z" },
    video: { name: "make.video", go: "go.make", hint: "make.videoHint", title: "make.videoTitle", sub: "make.videoSub", next: "next.video",
      ideas: ["idea.video1", "idea.video2"], icon: "M2.5 5h10.500v10H2.500zM13 9l4.5-2.500v7L13 11" },
    upscale: { name: "make.upscale", go: "go.upscale", title: "make.upscaleTitle", sub: "make.upscaleSub", next: "next.upscale",
      ideas: [], icon: "M11.5 3H17v5.500M17 3l-6 6M8.5 17H3v-5.500M3 17l6-6" },
    transcript: { name: "make.transcript", go: "go.transcript", title: "make.transcriptTitle", sub: "make.transcriptSub", next: "next.transcript",
      ideas: [], icon: "M10 2.500a2.5 2.5 0 0 1 2.5 2.500v4a2.5 2.5 0 0 1-5 0V5A2.5 2.5 0 0 1 10 2.500zM5 9a5 5 0 0 0 10 0M10 14v3.500M7 17.500h6" },
  };
  const FIELDS = {
    size: "opt.size", count: "opt.count", steps: "opt.steps", seed: "opt.seed", negative: "opt.negative", scale: "opt.scale", creativity: "opt.creativity",
    language: "opt.language", voice: "opt.voice", instruct: "opt.instruct", ref_text: "opt.refText", speed: "opt.speed", seconds: "opt.seconds", lyrics: "opt.lyrics", task: "opt.task",
  };
  const HELP = { seed: "opt.seedHelp", steps: "opt.stepsHelp", creativity: "opt.creativityHelp", instruct: "opt.instructHelp", ref_text: "opt.refTextHelp", lyrics: "opt.lyricsHelp" };
  const VALUES = { female: "opt.female", male: "opt.male", transcribe: "opt.transcribe", translate: "opt.translate" };
  let makers = null;       // nothing is known yet; then what the server can make: one entry an ability of a file
  let resources = null;    // GET /v1/cortiq/media & /shelf: live GPU VRAM and host RAM snapshot
  let kept = true;
  let installs = false;    // the server can install models
  let shelf = null;        // GET /v1/cortiq/media/shelf: the models that can be installed
  let mode = "";           // a kind of KINDS, "" while talking
  let set = {};            // {"file kind": {option: value}}, kept in the browser
  let chosen = {};         // {kind: file}, when several files make the same
  let fine = false;        // the finer options are open
  let trouble = "";
  let rec = null;          // the recording that goes on
  let askingMic = false;   // waiting for browser permission, not safe to start another recording
  let hearing = "";        // what is being put in words for the message
  let doneAway = false;    // something was finished while the tab was hidden

  const remember = () => keep("make", JSON.stringify({ set, chosen }));

  // ── What there is ────────────────────────────────────────

  const alone = () => Boolean(info && info.capabilities && info.capabilities.chat === false);
  const input = (m, key) => m.inputs.find((i) => i.key === key) || { min: 0, max: 0 };
  const of = (kind) => (makers || []).filter((m) => m.kind === kind);
  const kinds = () => Object.keys(KINDS).filter((k) => of(k).length);
  const id = (m) => `${m.file} ${m.kind}`;

  /** The file for a kind: the chosen one, the one that is served, then the one that asks least. */
  function maker(kind = mode) {
    const list = of(kind);
    return list.find((m) => m.file === chosen[kind]) || (alone() && list.find((m) => m.file === info.model.file))
      || [...list].sort((a, b) => a.inputs.reduce((s, i) => s + i.min, 0) - b.inputs.reduce((s, i) => s + i.min, 0))[0];
  }
  const takes = (key) => (makers || []).some((m) => input(m, key).max > 0);
  const speaker = () => { const m = of("speech").find((x) => x.file === chosen.speech && !input(x, "audio").min); return m || of("speech").find((x) => !input(x, "audio").min); };

  async function load() {
    let j;
    // A server that starts again right now has what it had.
    try { j = await getJson("/v1/cortiq/media"); } catch { if (makers) return; j = {}; }
    const was = JSON.stringify(makers);
    const wasRes = JSON.stringify(resources);
    [makers, kept, installs] = [j.makers || [], j.kept !== false, j.installing != null];
    if (j.resources) resources = j.resources;
    if (JSON.stringify(makers) !== was) {
      const old = mode;
      settle();
      // The model of the mode was deleted: the same as a change of the mode.
      if (mode !== old && was !== "null") pick(mode);
      else drawChat();
      drawn["add-list"] = null;
      drawShelf();
    } else if (JSON.stringify(resources) !== wasRes) {
      refresh();
    }
    if (j.installing && !coming().length) watchShelf();
  }

  /** The mode must be one there is. */
  function settle() {
    if (!makers) return;
    const all = kinds();
    if (mode && !all.includes(mode)) mode = "";
    if (alone() && !mode) mode = all.includes((info.model.makes || [])[0]) ? info.model.makes[0] : all[0] || "";
  }

  async function pick(next) {
    // Studio jobs exchange {job,file} references. Chat instead requires
    // actual inline data, including when switching modes with files attached.
    if (!next && canSee() && hears()) {
      for (const f of files) {
        if (!f.url?.startsWith("/v1/cortiq/media/files/")) continue;
        try {
          if (f.sound && typeof f.data !== "string") f.data = await inlined(f.url);
          else if (!f.sound) f.url = await inlined(f.url);
        } catch (e) { complain(e.message); return; }
      }
    }
    // What the new mode has no use for is left behind.
    files = files.filter((f) => !f.url || (next ? of(next).some((m) => input(m, kindOf(f)).max) : !f.sound || hears()));
    mode = next;
    keepTab("mode", next || null);
    trouble = "";
    fileTrouble = "";
    drawChat();
    arrived();
    fit();
    const on = document.querySelector('.mode[aria-pressed="true"]');
    if (on) on.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (!$("input").hidden) $("input").focus({ preventScroll: true });
  }

  // ── The values of a request ──────────────────────────────

  const LATIN = { en: /\b(the|and|is|of|to|you|that|with|for|this)\b/gi, de: /\b(der|die|und|ist|das|nicht|ein|ich|mit|sie)\b/gi, fr: /\b(le|la|les|et|est|des|une|que|vous|dans|je)\b/gi,
    es: /\b(el|los|las|que|y|es|una|por|con|para|está)\b/gi, it: /\b(il|che|di|è|una|per|sono|non|con|gli)\b/gi, pt: /\b(o|os|que|não|uma|para|com|você|é|em)\b/gi,
    nl: /\b(het|een|en|van|niet|dat|ik|zijn)\b/gi, pl: /\b(jest|nie|się|że|na|to|jak|dla)\b/gi };
  /** The language a text is written in. */
  function tongue(text) {
    for (const [code, rx] of [["ja", /[぀-ヿ]/], ["ko", /[가-힯]/], ["zh", /[一-鿿]/], ["uk", /[іїєґ]/i], ["ru", /[а-яё]/i], ["ar", /[؀-ۿ]/], ["he", /[֐-׿]/], ["el", /[Ͱ-Ͽ]/], ["hi", /[ऀ-ॿ]/]]) if (rx.test(text)) return code;
    let best = "en", most = 0;
    for (const [code, rx] of Object.entries(LATIN)) { const n = (text.match(rx) || []).length; if (n > most) { most = n; best = code; } }
    return best;
  }

  /** The value a field has before anybody touches it. */
  function usual(m, f) {
    // Speech goes by its text; a recording most likely speaks the page's language.
    // a default of "" is the model finding the language by itself
    if (f.key === "language") return m.kind === "speech" || f.default === "" ? "" : f.options.includes(lang) ? lang : f.default || "";
    return f.default || "";
  }
  const value = (m, f) => (set[id(m)] || {})[f.key] ?? usual(m, f);
  function change(m, key, v) {
    const all = { ...set[id(m)] };
    const f = m.fields.find((x) => x.key === key);
    if (v === usual(m, f)) delete all[key]; else all[key] = v;
    set[id(m)] = all;
    remember();
    if (key === "size" || key === "seconds" || key === "scale") refresh();
  }

  /** What the request says; `sound`: a voice goes with it. */
  function options(m, text, sound) {
    const out = {};
    for (const f of m.fields) {
      let v = value(m, f);
      if (f.key === "ref_text" && !sound) continue;
      if (f.key === "language" && !v && m.kind === "speech") {
        const l = tongue(text);
        if (!f.options.includes(l)) throw new Error(t("make.noTongue", { l: tongueName(l), m: m.name }));
        v = l;
      }
      if (v !== "") out[f.key] = f.type === "number" ? Number(v) : v;
    }
    return out;
  }

  const tongueName = (code) => {
    try { const s = new Intl.DisplayNames([LOCALE[lang]], { type: "language" }).of(code); return s[0].toUpperCase() + s.slice(1); } catch { return code; }
  };
  function say(key, v) {
    if (key === "size") return v.replace("x", " × ");
    if (key === "language") return tongueName(v);
    if (key === "scale") return `× ${v}`;
    if (key === "seconds") return t("unit.s", { n: v });
    return VALUES[v] ? t(VALUES[v]) : v;
  }

  // ── The form over the message ────────────────────────────

  const icon = (kind) => svg("svg", { viewBox: "0 0 20 20", width: 17, height: 17, "aria-hidden": "true" },
    svg("path", { d: kind ? KINDS[kind].icon : "M3 4.500h14v9H9l-4 3v-3H3z", fill: "none", stroke: "currentColor", "stroke-width": 1.5, "stroke-linecap": "round", "stroke-linejoin": "round" }));

  function control(m, f) {
    const name = t(FIELDS[f.key] || f.key), help = HELP[f.key] ? t(HELP[f.key]) : null;
    let e;
    if (f.type === "choice") {
      const v = value(m, f), first = f.key === "language" && m.kind === "speech" ? [["", t("opt.byText")]] : f.default ? [] : [["", t("opt.auto")]];
      e = el("select", { "aria-label": name }, ...[...first, ...f.options.map((o) => [o, say(f.key, o)])].map(([o, text]) => el("option", { value: o }, text)));
      e.value = v;
    } else {
      e = f.key === "lyrics" ? el("textarea", { rows: 2, "aria-label": name, placeholder: help })
        : el("input", f.type === "number" ? { type: "number", min: f.min, max: f.max, step: f.step, placeholder: t("opt.auto"), "aria-label": name } : { type: "text", placeholder: help, "aria-label": name });
      e.value = value(m, f);
    }
    e.addEventListener("change", () => change(m, f.key, e.value.trim()));
    const wide = f.type === "text";
    return el("label", { class: wide ? "opt wide" : "opt", title: help }, el("span", {}, name), e);
  }

  function drawOptions(m, sound) {
    const list = of(mode), show = m.fields.filter((f) => f.key !== "ref_text" || sound);
    const main = show.filter((f) => f.main || f.key === "ref_text"), more = show.filter((f) => !main.includes(f));
    const which = list.length > 1
      ? (() => {
        const s = el("select", { "aria-label": t("opt.model") }, ...list.map((x) => el("option", { value: x.file }, x.name)));
        s.value = m.file;
        s.addEventListener("change", () => {
          chosen[mode] = s.value;
          remember();
          files = files.filter((f) => !f.url || input(maker(), kindOf(f)).max);
          drawChat();
          arrived();
        });
        return el("label", { class: "opt" }, el("span", {}, t("opt.model")), s);
      })()
      : el("span", { class: "opt" }, el("span", {}, t("opt.model")), el("b", { title: `${num(m.bytes / 1e9, 1)} ${t("unit.gb")}` }, m.name));
    const rest = more.length > 0 && el("details", { class: "more", open: fine }, el("summary", {}, t("opt.more")), el("div", { class: "opts" }, ...more.map((f) => control(m, f))));
    if (rest) rest.addEventListener("toggle", () => { fine = rest.open; });
    return [el("div", { class: "opts" }, which, ...main.map((f) => control(m, f))), rest || ""];
  }

  /** What still has to be given: a place to drop it, choose it or record it. */
  function zones(m) {
    const out = [], pictures = given("image"), sound = given("audio")[0];
    const image = input(m, "image"), audio = input(m, "audio");
    const choose = (accept) => () => { $("file").accept = accept; $("file").click(); };
    if (image.max && pictures.length < image.max) {
      const text = image.cutout ? t("zone.object") : pictures.length < image.min ? t("zone.image") : t(m.kind === "video" ? "zone.first" : "zone.reference");
      out.push(el("button", { type: "button", class: pictures.length < image.min ? "zone" : "zone small", onclick: choose("image/*") }, icon("picture"), text));
    }
    if (audio.max && !sound) {
      const text = t(m.kind === "speech" ? "zone.voice" : "zone.audio");
      out.push(el("button", { type: "button", class: audio.min ? "zone" : "zone small", onclick: choose("audio/*,video/*") }, icon("speech"), text));
      out.push(el("button", { type: "button", class: rec ? "btn rec on" : "btn rec", onclick: record }, icon("transcript"), rec ? t("mic.stop") : t("mic.record")));
    }
    return out;
  }

  /** The parts of the page this script keeps. `drawChat` calls it. */
  function refresh() {
    if (!texts.en || !info) return;
    settle();
    const m = (mode && maker()) || null, all = kinds(), sound = given("audio")[0];
    const tabs = [...(alone() ? [] : [""]), ...all];
    // A download shows on the button of the window it was started in.
    const get = coming().sort((a, b) => b.at - a.at)[0], going = get && `${percent(get)} %`;
    $("modes").hidden = tabs.length < 2 && !installs;
    draw("modes", [lang, tabs, mode, going], () => [
      ...(tabs.length < 2 ? [] : tabs).map((k) => el("button", { type: "button", class: "mode", "aria-pressed": String(k === mode), onclick: () => pick(k) }, icon(k), t(k ? KINDS[k].name : "nav.chat"))),
      installs && el("button", { type: "button", class: "mode", title: get ? t("add.going", { f: get.name, n: percent(get) }) : t("add.title"), "aria-label": t("add.title"), onclick: add }, `+ ${going || (tabs.length < 2 ? t("add.short") : "")}`.trim())].filter(Boolean));
    $("make").hidden = !m;
    if (m) draw("make", [lang, m, of(mode).map((x) => x.file), Boolean(sound), (set[id(m)] || {}).ref_text], () => drawOptions(m, sound));
    drawForecast(m);
    const wait = m ? zones(m) : [];
    $("zones").hidden = !wait.length;
    $("zones").replaceChildren(...wait);

    const words = !m || m.words !== "none";
    $("input").hidden = !words;
    $("input").placeholder = t(m ? KINDS[mode].hint || "make.words" : "chat.placeholder");
    $("input").setAttribute("aria-label", $("input").placeholder);
    $("attach").hidden = Boolean(m);
    $("mic").hidden = Boolean(m) || !(hears() || of("transcript").length);
    $("mic").classList.toggle("on", Boolean(rec));
    $("mic").title = t(rec ? "mic.stop" : "mic.speak");
    $("mic").setAttribute("aria-label", $("mic").title);
    $("send").textContent = t(m ? KINDS[mode].go : "chat.send");
    $("composer").classList.toggle("wordless", !words);
    $("chat-settings").hidden = Boolean(m) || alone();
    if (m || alone()) { $("chat-panel").hidden = true; $("chat-settings").setAttribute("aria-expanded", "false"); $("room").hidden = true; }
    $("chat-spoken-row").hidden = Boolean(m) || alone() || !canSpeak();
    if (!canSpeak()) $("chat-spoken").checked = false;
    $("chat-spoken").disabled = Boolean(abort);
    $("chat-live").hidden = Boolean(m) || alone() || info.capabilities?.live_duplex !== true;
    $("chat-live").disabled = Boolean(abort || rec || askingMic || hearing);
    const spoken = wantsSpeech();
    const thinking = $("set-thinking");
    if (spoken && !thinking.disabled) {
      thinking.dataset.beforeSpeech = thinking.value;
      thinking.value = "off";
    } else if (!spoken && thinking.disabled) {
      thinking.value = thinking.dataset.beforeSpeech || "";
      delete thinking.dataset.beforeSpeech;
    }
    thinking.disabled = spoken;
    $("set-tools-row").hidden = !toolable();
    $("set-tools").disabled = spoken;
    $("set-tools").checked = !spoken && useTools();
    $("chat-title").textContent = t(alone() ? title() : "nav.chat");
    $("chat-new").textContent = t(alone() ? "make.clear" : "chat.new");
    $("chat-model").textContent = m ? m.name : info.model.id;
    $("chat-hint").textContent = m ? t(kept ? "make.hintKept" : "make.hint") : t("chat.hint");
    $("note").hidden = !(trouble || rec || hearing);
    $("note").className = `muted note${trouble ? " err" : " wait"}`;
    $("note").textContent = trouble || (rec ? t("mic.on", { s: span(Math.floor((Date.now() - rec.since) / 1000)) }) : hearing);
  }

  /** What the chat is called where nothing answers in words. */
  const title = () => (kinds().length === 1 ? KINDS[kinds()[0]].name : "nav.create");

  function complain(text) {
    trouble = text;
    refresh();
  }

  /** The first screen of a mode. */
  function start() {
    const k = KINDS[mode];
    if (!k) {
      return [el("h2", {}, t("chat.start")), el("p", { class: "muted" }, t("chat.startSub")),
        el("div", { class: "ideas" }, ...["idea.explain", "idea.code", "idea.plan"].map((x) => el("button", { class: "btn idea", type: "button", onclick: () => ask(t(x)) }, t(x)))),
        kinds().length || !installs ? null : el("button", { class: "link", type: "button", onclick: add }, t("add.offer"))].filter(Boolean);
    }
    return [el("h2", {}, t(k.title)), el("p", { class: "muted" }, t(k.sub)),
      el("div", { class: "ideas" }, ...k.ideas.map((x) => el("button", { class: "btn idea", type: "button", onclick: () => { $("input").value = t(x); fit(); $("input").focus(); } }, t(x))))];
  }

  // ── What goes in: pictures and recordings ────────────────

  const kindOf = (f) => (f.sound ? "audio" : "image");
  const given = (key) => files.filter((f) => f.url && kindOf(f) === key);
  /** Whether the mode can use a file of this kind. */
  const fits = (key) => of(mode).some((m) => input(m, key).max > 0);
  const hears = () => Boolean(info && info.capabilities && info.capabilities.hearing);
  const isSound = (f) => /^(audio|video)\//.test(f.type) || /\.(wav|mp3|m4a|aac|ogg|oga|opus|flac|webm|mp4|mov|mkv)$/i.test(f.name);

  /** A mode keeps as many files as it takes, the newest ones. */
  function arrived() {
    let m = mode && maker();
    if (m) {
      // Another file of the mode may take what the chosen one does not.
      const can = (x) => ["image", "audio"].every((key) => !given(key).length || input(x, key).max > 0);
      if (!can(m) && of(mode).some(can)) { m = of(mode).find(can); chosen[mode] = m.file; }
      for (const key of ["image", "audio"]) {
        const have = given(key), max = input(m, key).max;
        if (have.length > max && max) files = files.filter((f) => !have.slice(0, have.length - max).includes(f));
      }
      const f = given("image")[0];
      if (f && input(m, "image").cutout && !f.clear && !f.cut && !f.asked) { f.asked = true; cutOut(f); }
      const voice = given("audio")[0], words = m.fields.find((x) => x.key === "ref_text");
      if (voice && words && !voice.read && of("transcript").length) {
        // The words of the voice are written down for it.
        voice.read = true;
        hear(voice).then((text) => { change(m, "ref_text", text); drawChat(); }).catch(() => { /* a person writes them */ });
      }
    }
    drawFiles();
    refresh();
  }

  async function cutOut(f) {
    const png = await cutout.open(f.clear || f.url);
    if (png) f.cut = png;
    drawFiles();
    refresh();
  }

  /** Any recording a browser can play as a WAV of one channel. */
  async function sound(file) {
    const rate = mode === "speech" ? 24000 : 16000, bytes = await file.arrayBuffer();
    const pcm = await new OfflineAudioContext(1, 1, rate).decodeAudioData(bytes);
    if (pcm.duration > 80 * 60) throw new Error(t("mic.long"));
    const n = pcm.length, all = new Int16Array(n), k = pcm.numberOfChannels, lines = Array.from({ length: k }, (_, c) => pcm.getChannelData(c));
    for (let i = 0; i < n; i++) { let v = 0; for (const l of lines) v += l[i]; all[i] = Math.max(-1, Math.min(1, v / k)) * 32767; }
    const wav = viewers.wav([new Uint8Array(all.buffer)], rate, 1);
    return { name: file.name, sound: true, url: URL.createObjectURL(wav), data: await dataUrl(wav), seconds: pcm.duration };
  }

  const dataUrl = (blob) => new Promise((ok, no) => {
    const r = new FileReader();
    r.onload = () => ok(r.result);
    r.onerror = () => no(r.error);
    r.readAsDataURL(blob);
  });

  /** A recording has come: from a file or, `spoken`, from the microphone. */
  async function addSound(file, spoken = false) {
    let f;
    try { f = await sound(file); } catch (e) { complain(e.message && !(e instanceof DOMException) ? e.message : t("mic.bad", { f: file.name })); return; }
    trouble = "";
    const m = mode && maker();
    if (m) {
      if (!fits("audio")) { complain(t("make.noAudio", { m: m.name })); return; }
      files.push(f);
      arrived();
    } else if (hears() && (!spoken || canSee())) {
      // A model that handles both images and audio takes the original
      // microphone track, even if an optional transcription job is installed.
      files.push(f);
      drawFiles();
    } else if (of("transcript").length) {
      try {
        const text = await hear(f);
        if (!text) complain(t("mic.nothing"));
        else if (spoken) { const box = $("input"); box.value = `${box.value.trim()} ${text}`.trim(); fit(); box.focus(); } else files.push({ name: `${f.name}.txt`, text });
      } catch (e) { complain(e.message); }
      drawFiles();
    } else if (hears()) { files.push(f); drawFiles(); } else { complain(t("mic.noModel")); add(); }
  }

  /** The words of a recording, beside the conversation. */
  async function hear(f) {
    const m = maker("transcript");
    hearing = t("mic.hearing", { f: f.name });
    refresh();
    try {
      const job = await order({ m, prompt: "", options: options(m, "", true), images: [], audio: f.data });
      await follow(job);
      if (job.state !== "done") throw new Error(job.error || t("make.stopped"));
      return await words(job);
    } finally { hearing = ""; refresh(); }
  }

  async function record() {
    if (rec) { rec.stop(); return; }
    if (askingMic) return;
    if (!navigator.mediaDevices || !window.MediaRecorder) { complain(t("mic.insecure")); return; }
    askingMic = true;
    refresh();
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
    catch { askingMic = false; complain(t("mic.denied")); return; }
    askingMic = false;
    const parts = [], r = new MediaRecorder(stream), tick = setInterval(refresh, 1000);
    r.ondataavailable = (e) => parts.push(e.data);
    r.onstop = () => {
      clearInterval(tick);
      for (const x of stream.getTracks()) x.stop();
      rec = null;
      refresh();
      addSound(new File(parts, t("mic.name"), { type: r.mimeType }), true);
    };
    trouble = "";
    rec = { stop: () => r.stop(), since: Date.now() };
    r.start();
    refresh();
  }

  // ── Resource forecasting ─────────────────────────────────

  function parseSize(s, defW, defH) {
    const m = /^(\d+)x(\d+)$/.exec(String(s || ""));
    return m ? [Number(m[1]), Number(m[2])] : [defW, defH];
  }

  function estimateNeedMb(mem, kind, vals = {}) {
    if (!mem) return null;
    let extra = 0;
    if (kind === "picture" || mem.scale_kind === "picture") {
      const [w, h] = parseSize(vals.size, 1024, 1024);
      extra = Math.round(((w * h) / (1024 * 1024)) * 900);
    } else if (kind === "video" || mem.scale_kind === "video") {
      const [w, h] = parseSize(vals.size, 512, 288);
      const secs = Math.max(1, Number(vals.seconds) || 2);
      extra = Math.round(((w * h) / (512 * 288)) * secs * 220);
    } else if (kind === "music" || mem.scale_kind === "music") {
      const secs = Math.max(1, Number(vals.seconds) || 10);
      extra = Math.round(secs * 12);
    } else if (kind === "upscale" || mem.scale_kind === "upscale") {
      const scale = Number(vals.scale) || 2;
      extra = scale >= 4 ? 1024 : scale >= 2 ? 384 : 128;
    }
    return (mem.base_mb || 0) + (mem.workspace_mb || 0) + extra;
  }

  function assessResources(needMb, res) {
    if (!needMb || !res) return null;
    const needGb = num(needMb / 1024, 1);
    if (res.gpu_api && !res.unified_memory && res.best_free_vram_mb != null) {
      const free = res.best_free_vram_mb;
      const dev = res.best_card != null ? `GPU ${res.best_card}` : res.gpu_api;
      const freeGb = num(free / 1024, 1);
      const ram = res.ram_available_mb;
      const ramGb = ram != null ? num(ram / 1024, 1) : "—";
      if (needMb <= free * 0.85) return { level: "good", needGb, text: t("make.resGoodGpu", { need: needGb, free: freeGb, dev }) };
      if (needMb <= free) return { level: "warn", needGb, text: t("make.resTightGpu", { need: needGb, free: freeGb, dev }) };
      if (ram != null && ram >= needMb * 1.2) return { level: "warn", needGb, text: t("make.resOverGpu", { need: needGb, free: freeGb, dev, ram: ramGb }) };
      return { level: "bad", needGb, text: t("make.resOverGpu", { need: needGb, free: freeGb, dev, ram: ramGb }) };
    }
    const avail = res.unified_memory
      ? Math.min(res.best_free_vram_mb ?? Infinity, res.ram_available_mb ?? Infinity)
      : res.ram_available_mb;
    if (!Number.isFinite(avail) || avail == null) return null;
    const freeGb = num(avail / 1024, 1);
    if (needMb <= avail * 0.75) return { level: "good", needGb, text: t("make.resGoodRam", { need: needGb, free: freeGb }) };
    if (needMb <= avail * 0.95) return { level: "warn", needGb, text: t("make.resTightRam", { need: needGb, free: freeGb }) };
    return { level: "bad", needGb, text: t("make.resOverRam", { need: needGb, free: freeGb }) };
  }

  /** The forecast stands beside the form, not in it: its figures move while a person types there. */
  function drawForecast(m) {
    const vals = m && Object.fromEntries(m.fields.map((f) => [f.key, value(m, f)]));
    const a = m && assessResources(estimateNeedMb(m.memory, m.kind, vals), resources);
    $("forecast").hidden = !a;
    if (!a) return;
    $("forecast").className = `banner ${a.level} media-res`;
    draw("forecast", [lang, a.text], () => [el("b", {}, `${t("make.resTitle")}:`), el("span", {}, a.text)]);
  }

  // ── Jobs ─────────────────────────────────────────────────

  const open = (job) => job.state === "waiting" || job.state === "running";
  const at = (job, name) => `/v1/cortiq/media/files/${job.id}/${encodeURIComponent(name)}`;
  const ending = (job, end) => (job.files || []).filter((f) => f.name.endsWith(end));
  const following = new Map();
  const cancelling = new WeakMap(); // job -> true after Cancel is pressed
  const held = new WeakMap();       // job -> the pictures and the recording it was given, until the server has them

  /** Ask the server for something: the job, once it has taken it. */
  async function order({ m, prompt, options: o, images, audio }, job = {}) {
    // `gave`: after a reload the page knows that another go would lack something.
    Object.assign(job, { state: "waiting", kind: m.kind, maker: m.file, name: m.name, order: { prompt, options: o, gave: images.length > 0 || Boolean(audio) } });
    held.set(job, { images, audio });
    const r = await fetch("/v1/cortiq/media/jobs", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ maker: m.file, kind: m.kind, prompt, options: o, images, audio: audio || null }),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    Object.assign(job, j);
    // The server holds what was given: another go needs no upload.
    const refs = (job.given || []).map((f) => ({ job: job.id, file: f.name }));
    job.order.images = refs.filter((f) => !f.file.endsWith(".wav"));
    job.order.audio = refs.find((f) => f.file.endsWith(".wav")) || null;
    held.delete(job);
    return job;
  }

  /** The server did not take a job: cancelled where a person asked for that, else failed. */
  function untaken(job, error) {
    [job.state, job.error] = cancelling.delete(job) ? ["cancelled", null] : ["failed", error];
    paint(job);
    saveChat();
    renderTop();
  }

  /** Look after a job until it is over. */
  function follow(job) {
    if (!following.has(job.id)) following.set(job.id, watchJob(job).finally(() => following.delete(job.id)));
    return following.get(job.id);
  }
  async function watchJob(job) {
    let lastSec = job.seconds || 0;
    let tickStart = Date.now();
    const ticker = setInterval(() => {
      if (!open(job)) return;
      job._liveSec = lastSec + (Date.now() - tickStart) / 1000;
      const c = cards.get(job);
      if (c && c.move) c.move();
    }, 500);
    try {
      for (;;) {
        paint(job);
        if (!open(job)) break;
        const waitMs = cancelling.has(job) ? 200 : (job.seconds || 0) > 20 ? 1000 : 350;
        await new Promise((ok) => setTimeout(ok, waitMs));
        if (cancelling.has(job) && job.stage !== "cancelling" && job.id) {
          try {
            const cr = await fetch(`/v1/cortiq/media/jobs/${job.id}/cancel`, { method: "POST" });
            if (cr.status === 404) { job.state = "gone"; break; }
            if (cr.ok) {
              const cj = await cr.json().catch(() => ({}));
              if (cj.state) { const { cancelled: _, ...rest } = cj; Object.assign(job, rest); }
            }
          } catch { /* retry on next tick */ }
        }
        try {
          const r = await fetch(`/v1/cortiq/media/jobs/${job.id}`, { cache: "no-store" });
          if (r.status === 404) { job.state = "gone"; break; }
          if (r.ok) {
            const next = await r.json();
            Object.assign(job, next);
            lastSec = job.seconds || 0;
            tickStart = Date.now();
            job._liveSec = lastSec;
          }
        } catch { /* the server starts again: it will know */ }
      }
    } finally {
      clearInterval(ticker);
      delete job._liveSec;
      if (!open(job)) cancelling.delete(job);
      paint(job);
    }
    if (document.hidden) { doneAway = true; renderTop(); }
    saveChat();
    renderTop();
  }
  async function cancel(job) {
    cancelling.set(job, true);
    paint(job);
    // The server may have it already: its answer brings the id, and watchJob cancels by that.
    if (!job.id) return;
    try {
      const r = await fetch(`/v1/cortiq/media/jobs/${job.id}/cancel`, { method: "POST" });
      if (r.status === 404) {
        job.state = "gone";
        cancelling.delete(job);
      } else if (r.ok) {
        const j = await r.json().catch(() => ({}));
        if (j.state) {
          const { cancelled: _, ...rest } = j;
          Object.assign(job, rest);
        }
        if (!open(job)) cancelling.delete(job);
      }
    } catch { /* watchJob retries while cancelling is set */ }
    paint(job);
    saveChat();
    renderTop();
  }

  /** Every job of the conversation. */
  const jobs = () => chat.flatMap((m) => [...(m.made || []), ...(m.voice ? [m.voice] : [])]);
  const running = () => jobs().filter(open).length;
  const stopAll = () => { for (const job of jobs()) if (open(job)) cancel(job); };

  /** Make what the form says. */
  function go(text) {
    const m = maker();
    if (!m) return;
    text = m.words === "none" ? "" : text.trim();
    const pictures = given("image").slice(0, input(m, "image").max), voice = input(m, "audio").max ? given("audio")[0] : null;
    if (rec) { rec.stop(); return; }
    if (hearing) return;
    if (pictures.length < input(m, "image").min) { complain(t("make.needPicture")); return; }
    if (!voice && input(m, "audio").min) { complain(t("make.needAudio")); return; }
    if (m.words === "needed" && !text) { complain(t("make.needWords")); $("input").focus(); return; }
    if (input(m, "image").cutout && !pictures[0].cut && !pictures[0].clear) { cutOut(pictures[0]); return; }
    let o;
    try { o = options(m, text, Boolean(voice)); } catch (e) { complain(e.message); return; }
    if (voice && m.fields.some((f) => f.key === "ref_text") && !o.ref_text) { complain(t("make.needRefText")); return; }
    trouble = "";
    const best = (f) => (input(m, "image").cutout ? f.cut || f.clear : f.ref || f.url);
    const user = { role: "user", make: m.kind, content: text, pictures: pictures.map((f) => ({ name: f.name, url: input(m, "image").cutout ? f.cut || f.clear : f.url })), sounds: voice ? [{ name: voice.name, url: voice.url }] : [] };
    // A voice stays for the next text; the rest has done its work.
    files = files.filter((f) => (!pictures.includes(f) && f !== voice) || (f === voice && m.kind === "speech"));
    $("input").value = "";
    fit();
    begin(user, { m, prompt: text, options: o, images: pictures.map(best), audio: voice && voice.data });
  }

  async function begin(user, what) {
    const job = { state: "waiting", kind: what.m.kind, maker: what.m.file, name: what.m.name, order: { prompt: what.prompt, options: what.options } };
    if (user) chat.push(user);
    chat.push({ role: "assistant", content: "", made: [job] });
    drawChat();
    toEnd();
    try {
      await order(what, job);
      if (user) {
        // The server's copies serve from now on: the tab's memory is small.
        const seen = job.order.images, heard = job.order.audio;
        user.pictures = user.pictures.map((p, i) => (seen[i] ? { ...p, url: at(job, seen[i].file) } : p));
        user.sounds = user.sounds.map((s) => (heard ? { ...s, url: at(job, heard.file) } : s));
      }
    } catch (e) {
      untaken(job, e instanceof TypeError ? t("chat.lost") : e.message);
      return;
    }
    saveChat();
    await follow(job);
  }

  /** The same again, with another seed. */
  function repeat(job) {
    const m = of(job.kind).find((x) => x.file === job.maker);
    if (!m) { complain(t("make.noMaker", { m: job.name || job.maker })); return; }
    const own = held.get(job) || {};
    begin(null, { m, prompt: job.order.prompt, options: job.order.options, images: job.order.images || own.images || [], audio: job.order.audio || own.audio });
  }

  // ── Results ──────────────────────────────────────────────

  const cards = new WeakMap();   // a job → its place on the page, so that a player goes on while the chat is redrawn

  function card(job) {
    if (!cards.has(job)) cards.set(job, { box: el("div", { class: "made" }), key: "" });
    paint(job);
    return cards.get(job).box;
  }

  function paint(job) {
    const c = cards.get(job);
    if (!c) return;
    const key = JSON.stringify([lang, job.state, open(job) ? 0 : (makers || []).map(id)]);
    if (c.key !== key) {
      c.key = key;
      c.box.replaceChildren(...(open(job) ? progress(job, c) : result(job, c)));
    }
    if (open(job)) c.move();
  }

  /** The steps of the main work: after the last one only the result is put together. "ar" is not one, the denoising follows it. */
  const stepping = (job) => job.of > 0 && /step|denoise|tile/i.test(job.stage || "");

  function stageText(job) {
    if (cancelling.has(job) || job.stage === "cancelling") return t("make.cancelling");
    if (job.state === "waiting") return job.ahead ? t("make.queue", { n: num(job.ahead) }) : t("make.starting");
    const st = String(job.stage || "").toLowerCase();
    if (stepping(job) && job.at >= job.of) return t("make.finishing");
    let label = "";
    if (st.includes("loading")) label = t("make.loading");
    else if (st.includes("transcribing")) label = t("make.stageTranscribing");
    else if (st.includes("text encoder")) label = t("make.stageText");
    else if (st.includes("reading")) label = t("make.stageReading");
    else if (st.includes("encoding")) label = t("make.stageEncoding");
    else if (st.includes("decoding")) label = t("make.stageDecoding");
    else if (st.includes("saving")) label = t("make.stageSaving");
    else if (st.includes("upscale") || st.includes("tile")) label = t("make.stageUpscaling");
    else if (st.includes("generating") || st.includes("denoise") || st.includes("step") || st === "ar") label = t("make.stageGenerating");
    else if (!job.of) label = t("make.loading");
    else if (job.at >= job.of) label = t("make.finishing");
    else label = t("make.working");
    if (job.of > 1) return `${label} · ${t("make.step", { a: num(job.at), b: num(job.of) })}`;
    return label;
  }

  const paces = new WeakMap();   // job → where its stage was first seen and the last step since: [step, second]

  /** Seconds a job still needs: by the last one like it, else by the pace of its steps. 0: nothing to go by yet. */
  function remaining(job, s) {
    if (job.usual) return job.usual - s;
    if (!stepping(job)) return 0;
    let p = paces.get(job);
    if (!p || p.stage !== job.stage || p.of !== job.of || job.at < p.last[0]) {
      const now = [job.at, job.seconds || 0];
      p = { stage: job.stage, of: job.of, first: now, last: now };
      paces.set(job, p);
    }
    if (job.at > p.last[0]) p.last = [job.at, job.seconds || 0];
    const [at, sec] = p.last, done = at - p.first[0];
    // The first step may have been seen halfway: two make a pace.
    return done < 2 ? 0 : ((sec - p.first[1]) / done) * (job.of - at) - (s - sec);
  }

  function progress(job, c) {
    const doing = el("b", {}), bar = el("i", {}), left = el("span", { class: "muted" });
    const meta = el("div", { class: "doing-meta" });
    const cancelBtn = el("button", { type: "button", class: "copy", onclick: () => cancel(job) }, t("make.cancel"));
    c.live = true;
    c.move = () => {
      const s = job._liveSec != null ? job._liveSec : (job.seconds || 0);
      const waits = job.state === "waiting";
      const isCancelling = cancelling.has(job) || job.stage === "cancelling";
      const steps = job.of > 2;
      const share = waits || isCancelling ? 0 : job.usual ? Math.min(0.97, s / job.usual) : steps ? Math.min(0.97, job.at / job.of) : 0;
      const label = stageText(job);
      doing.textContent = share > 0 && !waits ? `${label} (${Math.round(share * 100)}%)` : label;
      bar.parentElement.classList.toggle("unsure", !waits && !share);
      bar.style.width = share || waits ? `${share * 100}%` : "";
      const rest = remaining(job, s);
      left.textContent = waits ? "" : [span(s), !isCancelling && rest > 2 ? t("make.left", { s: span(Math.ceil(rest)) }) : !isCancelling && !job.usual && !job.of && s > 10 ? t("make.first") : null].filter(Boolean).join(" · ");
      meta.textContent = [job.name || job.maker, job.device].filter(Boolean).join(" · ");
      meta.hidden = !meta.textContent;
      cancelBtn.disabled = isCancelling;
    };
    return [el("div", { class: "card doing" },
      el("div", { class: "doing-head" }, el("span", { class: "doing-icon" }, icon(job.kind)), doing, left, cancelBtn),
      el("div", { class: "bar tall" }, bar),
      meta)];
  }

  function result(job, c) {
    const fresh = c.live;
    c.live = false;
    const whole = job.order && (job.order.images || !job.order.gave || held.has(job));
    const redo = whole && of(job.kind).some((x) => x.file === job.maker) && el("button", { type: "button", class: "copy", onclick: () => repeat(job) }, t("make.again"));
    if (job.state === "failed") {
      const need = /espeak-ng not found[^`]*`([^`]+)`/.exec(job.error || "");
      if (need) return [el("p", { class: "err" }, t("make.espeak")),
        el("div", { class: "foot" }, el("code", {}, need[1]), copyButton(need[1], "espeak-ng"), redo || "")];
      const full = /memory|out of|alloc/i.test(job.error || "");
      return [el("p", { class: "err" }, t("make.failed", { e: job.error || "" })), full && el("p", { class: "muted" }, t(alone() ? "make.memoryAlone" : "make.memory")), el("div", { class: "foot" }, redo || "")].filter(Boolean);
    }
    if (job.state === "gone") return [el("p", { class: "muted" }, t("make.gone"))];
    if (job.state !== "done") return [el("p", { class: "muted" }, t("make.stopped")), el("div", { class: "foot" }, redo || "")];
    const v = job.values || {};
    const facts = [job.name || job.maker, v.size && say("size", v.size), v.seconds && !["transcript"].includes(job.kind) && say("seconds", v.seconds), v.language && job.kind === "speech" && tongueName(v.language), secs(job.seconds * 1000)].filter(Boolean).join(" · ");
    return [view(job, fresh), el("div", { class: "foot" }, el("span", { class: "muted", title: v.seed ? `${t("opt.seed")}: ${v.seed}` : null }, facts), ...downloads(job), redo || "", ...further(job))];
  }

  function view(job, fresh) {
    // The files are kept for a time: later the card says so.
    const onerror = () => { job.state = "gone"; paint(job); };
    const [w, h] = job.kind === "picture" ? String((job.values || {}).size || "").split("x").map(Number) : [];
    const img = (f, alt) => {
      const i = el("img", { src: at(job, f.name), alt, class: "result", onerror, onclick: () => zoom(at(job, f.name), job, f) });
      if (h) { i.style.aspectRatio = `${w} / ${h}`; i.style.width = `min(100%, ${w}px, var(--tall) * ${w / h})`; }   // its place is kept while it loads
      return i;
    };
    const failed = (box) => (e) => box.append(el("p", { class: "err" }, t("make.noShow", { e: e.message })));
    if (job.kind === "model3d") {
      const box = el("div", { class: "object" }), splat = ending(job, ".splat")[0], poster = ending(job, ".png")[0];
      const turn = () => viewers.object(at(job, splat.name), box).catch(failed(box));
      if (poster) { const p = img(poster, t("make.model3d")); p.onclick = turn; box.append(p); }
      if (splat) box.append(el("button", { type: "button", class: "btn primary over", onclick: turn }, t("make.turn")));
      if (fresh && splat && !$("chat").hidden && !document.hidden) setTimeout(turn, 0);
      return box;
    }
    if (job.kind === "video") {
      const mp4 = ending(job, ".mp4")[0], avi = ending(job, ".avi")[0], box = el("div", { class: "clip-box" });
      if (mp4) box.append(el("video", { src: at(job, mp4.name), controls: true, playsinline: true, loop: true, class: "result", preload: "metadata", onerror }));
      else if (avi) viewers.clip(at(job, avi.name), box).catch(failed(box));
      return box;
    }
    if ((job.kind === "speech" || job.kind === "music") && ending(job, ".wav").length) return el("audio", { src: at(job, ending(job, ".wav")[0].name), controls: true, preload: "metadata", onerror });
    if (job.kind === "transcript") {
      const box = el("div", { class: "body transcript" }, el("p", { class: "wait" }, t("chat.reading")));
      words(job).then((text) => box.replaceChildren(text || el("span", { class: "muted" }, t("mic.nothing")))).catch(failed(box));
      return box;
    }
    const shown = ending(job, ".png"), before = job.kind === "upscale" && (job.given || [])[0];
    if (before && shown[0]) return compare(job, at(job, before.name), at(job, shown[0].name));
    return el("div", { class: shown.length > 1 ? "results many" : "results" }, ...shown.map((f) => img(f, (job.order || {}).prompt || t("make.picture"))));
  }

  /** Before and after, with a line to move. */
  function compare(job, before, after) {
    const old = el("img", { src: before, alt: t("make.before") }), now = el("img", { src: after, alt: t("make.after"), class: "result" });
    const line = el("input", { type: "range", min: 0, max: 100, step: 0.5, "aria-label": t("make.compare") }), box = el("div", { class: "compare" }, now, old, el("i", {}), line);
    line.value = 50;
    const move = () => box.style.setProperty("--at", `${line.value}%`);
    line.addEventListener("input", move);
    move();
    return el("div", { class: "compared" }, box, el("div", { class: "compare-names muted" }, el("span", {}, t("make.before")), el("button", { type: "button", class: "link", onclick: () => zoom(after, job, ending(job, ".png")[0]) }, t("make.zoom")), el("span", {}, t("make.after"))));
  }

  async function words(job) {
    const r = await fetch(at(job, "transcript.txt"));
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return (await r.text()).trim();
  }

  /** A picture large; one of a result with what can be done with it. */
  function zoom(url, job, f) {
    $("zoom-image").src = url;
    $("zoom-foot").replaceChildren(...(job ? [saving(job, f, t("make.download")), ...further(job, f)] : []));
    $("zoom").showModal();
  }
  const saving = (job, f, text) => el("a", { class: "copy", href: at(job, f.name), download: `cortiq-${job.kind}-${job.id.slice(0, 6)}${(f.name.match(/_\d+/) || [""])[0]}.${f.name.split(".").pop()}` }, text);

  function downloads(job) {
    const twin = ending(job, ".mp4").length > 0;
    const list = (job.files || []).filter((f) => !f.name.endsWith(".splat") && !(twin && f.name.endsWith(".avi")) && !(job.kind === "model3d" && f.name.endsWith(".png")));
    const text = job.kind === "transcript" && el("button", { type: "button", class: "copy", onclick: async (e) => { const b = e.currentTarget; copy(await words(job), b); } }, t("copy.copy"));
    return [text || "", ...list.map((f, i) => {
      const end = f.name.split(".").pop(), a = saving(job, f, `↓ ${end.toUpperCase()}${ending(job, `.${end}`).length > 1 ? ` ${i + 1}` : ""}`);
      a.setAttribute("aria-label", `${t("make.download")} ${a.textContent.slice(2)}`);
      return a;
    })];
  }

  /** What can be done with a result next. */
  function further(job, one) {
    const pictures = ["picture", "upscale"].includes(job.kind) ? ending(job, ".png") : [], png = one || pictures[0];
    // Of several pictures a person chooses one: it opens large, with its actions.
    if (!one && pictures.length > 1) return [el("span", { class: "muted" }, t("make.choose"))];
    const wav = ["speech", "music"].includes(job.kind) && ending(job, ".wav")[0];
    const chip = (text, act) => el("button", { type: "button", class: "copy next", onclick: async () => {
      $("zoom").close();
      try { await act(); } catch (e) { complain(e.message); }
    } }, text);
    const use = async (kind, f, key) => {
      const url = at(job, f.name), name = (job.order.prompt || t(KINDS[job.kind].name)).slice(0, 40);
      if (key === "image") files.push({ name, url, ref: { job: job.id, file: f.name } });
      else files.push({ name, sound: true, url, data: { job: job.id, file: f.name } });
      pick(kind);
      toEnd();
    };
    const out = [];
    for (const [f, key] of [[png, "image"], [wav, "audio"]]) if (f) {
      for (const k of kinds()) if (of(k).some((m) => input(m, key).max) && !(key === "audio" && k !== "video") && !(k === job.kind && k === "upscale")) out.push(chip(t(KINDS[k].next), () => use(k, f, key)));
    }
    if (alone()) return out;
    if (png && canSee()) out.push(chip(t("next.ask"), async () => { files.push({ name: t(KINDS[job.kind].name), url: await inlined(at(job, png.name)) }); pick(""); }));
    if (job.kind === "transcript") out.push(chip(t("next.askText"), async () => { files.push({ name: "transcript.txt", text: await words(job) }); pick(""); }));
    return out;
  }
  /** A file of the server as a data URL: the chat model gets the picture itself. */
  const inlined = async (url) => {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return dataUrl(await response.blob());
  };

  // ── An answer read aloud ─────────────────────────────────

  const plain = (s) => s.replace(/```[\s\S]*?(```|$)/g, " ").replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/^\s*[|:\s-]+$/gm, "").replace(/[*_`#>|~]+/g, " ").replace(/[ \t]+/g, " ").trim();

  async function aloud(m) {
    const by = speaker(), text = plain(m.content);
    if (!by || !text) return;
    const job = { state: "waiting", kind: "speech", maker: by.file, name: by.name };
    m.voice = job;
    try {
      const o = options(by, text, false);
      drawChat();
      await order({ m: by, prompt: text.slice(0, 6000), options: o, images: [], audio: null }, job);
      await follow(job);
      const c = cards.get(job), player = c && c.box.querySelector("audio");
      if (player) player.play().catch(() => { /* a click plays it */ });
    } catch (e) {
      if (!cancelling.has(job)) delete job.order;
      untaken(job, e.message);
      drawChat();
    }
  }

  // ── The chat model makes things itself ───────────────────

  const TOOLS = {
    picture: ["create_picture", "Draw a new picture from a description.", { description: ["string", "What the picture shows, in detail"] }],
    model3d: ["create_3d", "Turn a picture of an object into a 3-D object.", { picture: ["integer", ""] }],
    speech: ["create_speech", "Read a text aloud with a voice.", { text: ["string", "The words to say"] }],
    music: ["create_music", "Compose a piece of music or a song.", { description: ["string", "Style, mood, instruments"], lyrics: ["string", "Words of the song; leave out for instrumental music", true] }],
    video: ["create_video", "Film a short clip from a description.", { description: ["string", "What happens in the clip"] }],
    upscale: ["upscale_picture", "Make a picture larger and sharper.", { picture: ["integer", ""] }],
  };
  const free = (kind) => of(kind).find((m) => m.file === chosen[kind] && !input(m, "audio").min && (!input(m, "image").min || TOOLS[kind][2].picture)) || of(kind).find((m) => !input(m, "audio").min && (!input(m, "image").min || TOOLS[kind][2].picture));
  const toolable = () => Boolean(!alone() && info.capabilities.tools && Object.keys(TOOLS).some(free));
  // A small model reaches for a tool when nobody asked: it gets them only when a person turns them on.
  const useTools = () => toolable() && (keep("set-tools") || (info.model.params >= 2e9 && !nativeMediaTurn() ? "on" : "off")) === "on";

  /** The pictures of the conversation in their order: the model names them by number. */
  const gallery = () => chat.flatMap((m) => [...(m.pictures || []), ...(m.made || []).flatMap((job) => (job.state === "done" && ["picture", "upscale"].includes(job.kind) ? ending(job, ".png").map((f) => ({ name: (job.order || {}).prompt || job.kind, url: at(job, f.name), ref: { job: job.id, file: f.name } })) : []))]);

  function tools() {
    if (!useTools()) return null;
    const seen = gallery(), list = seen.map((p, i) => `${i + 1} = ${p.name.slice(0, 40)}`).join(", ");
    const out = Object.entries(TOOLS).filter(([k, [, , args]]) => free(k) && (!args.picture || seen.length)).map(([, [name, description, args]]) => ({
      type: "function",
      function: { name, description: `${description} Only when the user asks for one.`, parameters: { type: "object",
        properties: Object.fromEntries(Object.entries(args).map(([k, [type, text]]) => [k, { type, description: k === "picture" ? `Number of the picture: ${list}` : text }])),
        required: Object.keys(args).filter((k) => !args[k][2]) } },
    }));
    return out.length ? out : null;
  }

  /** Do what the model asked for; its results become messages of the conversation. */
  async function perform(m, signal) {
    const seen = gallery();
    m.made = [];
    for (const call of m.calls) {
      const kind = Object.keys(TOOLS).find((k) => TOOLS[k][0] === call.function.name), by = kind && free(kind);
      let told;
      try {
        if (!by) throw new Error(`no tool ${call.function.name}`);
        if (signal.aborted) throw new Error("stopped by the user");
        const args = JSON.parse(call.function.arguments || "{}"), prompt = String(args.description || args.text || "");
        const picture = TOOLS[kind][2].picture ? seen[Number(args.picture) - 1] || seen[seen.length - 1] : null;
        if (TOOLS[kind][2].picture && !picture) throw new Error("there is no picture in the conversation yet");
        const o = options(by, prompt, false), job = { state: "waiting", kind, maker: by.file, name: by.name };
        if (args.lyrics && by.fields.some((f) => f.key === "lyrics")) o.lyrics = String(args.lyrics);
        m.made.push(job);
        drawChat();
        toEnd();
        try {
          const image = picture && (input(by, "image").cutout ? picture.clear || await cutout.auto(picture.url) : picture.ref || picture.url);
          // Cancel may have been pressed while the object was cut out.
          if (cancelling.has(job)) throw new Error("stopped by the user");
          await order({ m: by, prompt, options: o, images: image ? [image] : [], audio: null }, job);
        } catch (e) {
          const wanted = cancelling.has(job);
          if (!wanted) delete job.order;
          untaken(job, e.message);
          throw wanted ? new Error("stopped by the user") : e;
        }
        const stop = () => cancel(job);
        signal.addEventListener("abort", stop);
        await follow(job);
        signal.removeEventListener("abort", stop);
        if (job.state !== "done") throw new Error(job.error || "stopped by the user");
        told = { done: true, note: "The user already sees the result under your message. Say in one short sentence what was made; give no link." };
      } catch (e) { told = { done: false, error: e.message }; }
      chat.push({ role: "tool", tool_call_id: call.id, name: call.function.name, content: JSON.stringify(told) });
    }
  }

  // ── Models to install ────────────────────────────────────

  const FAULTS = { space: "add.space", net: "add.net", gone: "add.gone", write: "add.write", sum: "add.sum" };
  const gb = (n) => num(n / 1e9, 1);
  const moving = (f) => ["waiting", "running", "checking"].includes(f.state);
  const coming = () => ((shelf && shelf.files) || []).filter(moving);
  const percent = (f) => Math.floor((100 * f.at) / Math.max(1, f.bytes));
  let shelfTimer = 0;
  let flow = {};           // {file: [[ms, bytes]]}: the last seconds of a download, for its speed
  let rows = {};           // {file: the parts of its row that change with each look}
  let asking = "";         // the file whose deletion is asked about
  let stays = {};          // {file: why it could not be deleted}

  function takeShelf(j) {
    const before = shelf;
    shelf = j;
    if (j.resources) resources = j.resources;
    for (const f of j.files) {
      const seen = (flow[f.file] || []).filter(([ms, at]) => Date.now() - ms < 10000 && at <= f.at);
      flow[f.file] = f.state === "running" ? [...seen, [Date.now(), f.at]] : [];
    }
    const have = (s) => s.files.filter((f) => f.state === "have").map((f) => f.file).join();
    if (before && have(before) !== have(j)) load();
    drawShelf();
    refresh();
  }

  /** Look again and again while something comes or the window is open; the download itself needs no page. */
  async function watchShelf() {
    clearTimeout(shelfTimer);
    // A server that starts again right now goes on with it afterwards.
    try { takeShelf(await getJson("/v1/cortiq/media/shelf")); } catch { /* not up yet */ }
    clearTimeout(shelfTimer);
    if ($("add").open || coming().length) shelfTimer = setTimeout(watchShelf, $("add").open ? 700 : 2000);
  }

  async function act(f, what) {
    try {
      const r = await fetch(`/v1/cortiq/media/shelf/${encodeURIComponent(f.file)}/${what}`, { method: "POST" });
      const j = await r.json();
      asking = "";
      stays = { [f.file]: r.ok || !j.error.fault ? "" : j.error.fault.code === "busy" ? t("add.busy") : t("add.stays", { e: j.error.fault.text || "" }) };
      if (r.ok) takeShelf(j);
      else drawShelf();
    } catch { /* the next look tells */ }
    watchShelf();
  }

  /** What a download says of itself. */
  function news(f) {
    if (f.state === "waiting") return t("add.queue");
    const [by, digits, unit] = f.bytes < 1e9 ? [1e6, 0, "unit.mb"] : [1e9, 1, "unit.gb"];
    const share = t("add.at", { a: num(f.at / by, digits), b: `${num(f.bytes / by, digits)} ${t(unit)}` });
    if (f.state === "stopped") return `${t("add.stopped")} · ${share}`;
    if (f.state === "checking") return t("add.check");
    if (f.lost) return `${share} · ${t("add.lost")}`;
    const seen = flow[f.file] || [], [from, to] = [seen[0], seen[seen.length - 1]];
    const rate = seen.length > 2 ? (to[1] - from[1]) / Math.max(1, to[0] - from[0]) * 1000 : 0;
    if (!rate) return share;
    return [share, t("add.rate", { n: num(rate / 1e6, rate < 1e7 ? 1 : 0) }), t("make.left", { s: span(Math.ceil((f.bytes - f.at) / rate)) })].join(" · ");
  }

  function drawShelf() {
    if (!$("add").open || !shelf) return;
    const own = !shelf.refused;
    $("add-folder").textContent = own ? [t("add.folder", { d: shelf.folder }), shelf.free != null && t("add.free", { n: gb(shelf.free) })].filter(Boolean).join(" · ") : t("add.remote");
    draw("add-list", [lang, own, asking, stays, shelf.files.map((f) => [f.file, f.state, f.fault, f.path])], () => {
      rows = {};
      return shelf.files.map((f) => {
        const button = (key, what, cls = "btn small") => el("button", { type: "button", class: cls, "aria-label": `${t(key)}: ${f.name}`, onclick: (e) => { const b = e.currentTarget; b.disabled = true; act(f, what).finally(() => { b.disabled = false; }); } }, t(key));
        const open = () => { $("add").close(); chosen[f.kind] = f.file; remember(); pick(f.kind); };
        const ask = (file) => () => { [asking, stays] = [file, {}]; drawShelf(); $("add-list").querySelector(file ? "[data-no]" : "button").focus(); };
        const sure = f.state === "have" && f.path && asking === f.file;
        const buttons = sure ? [el("button", { type: "button", class: "btn small", "data-no": "", onclick: ask("") }, t("add.no")), button("add.remove", "remove", "btn small bad")]
          : f.state === "have" ? [el("span", { class: "tag done" }, t("add.have")), f.path && el("button", { type: "button", class: "link", "aria-label": `${t("add.remove")}: ${f.name}`, onclick: ask(f.file) }, t("add.remove")), of(f.kind).some((m) => m.file === f.file) && el("button", { type: "button", class: "btn small", onclick: open }, t("add.open"))]
          : !own ? [] : moving(f) ? [button("add.stop", "stop")]
          : f.state === "stopped" ? [button("add.drop", "discard", "link"), button("add.resume", "install", "btn small get")]
          : f.state === "failed" ? [f.at > 0 && button("add.drop", "discard", "link"), button("add.again", "install", "btn small get")]
          : [button("add.get", "install", "btn small get")];
        const bar = el("i", {}), text = el("small", { class: "muted" }), badge = el("span", { hidden: true });
        const shows = moving(f) || f.state === "stopped";
        rows[f.file] = { badge, bar: shows && bar, text };
        const why = stays[f.file] || f.state === "failed" && f.fault && t(FAULTS[f.fault.code], { a: gb(f.fault.need || 0), b: gb(f.fault.free || 0), e: f.fault.text || "" });
        return el("div", { class: "shelf" }, icon(f.kind),
          el("div", {}, el("b", {}, t(KINDS[f.kind].name)), el("small", { class: "muted" }, el("a", { href: f.page, target: "_blank", rel: "noopener" }, f.name), ` · ${gb(f.bytes)} ${t("unit.gb")}`), badge),
          el("div", { class: "shelf-do" }, ...buttons),
          shows && el("div", { class: "shelf-way" }, el("div", { class: "bar tall" }, bar), text),
          sure && el("p", { class: "shelf-way" }, t("add.sure", { n: gb(f.bytes) }), el("small", { class: "muted" }, f.path)),
          why && el("p", { class: "shelf-way err" }, why));
      });
    });
    for (const f of shelf.files) {
      const r = rows[f.file];
      if (!r) continue;
      const fit = assessResources(estimateNeedMb(f.memory, f.kind), shelf.resources);
      r.badge.hidden = !fit;
      if (fit) {
        r.badge.className = `shelf-fit ${fit.level}`;
        r.badge.title = fit.text;
        r.badge.textContent = t(fit.level === "good" ? "add.fitGood" : fit.level === "warn" ? "add.fitTight" : "add.fitOver", { need: fit.needGb });
      }
      if (!r.bar) continue;
      r.bar.style.width = `${(100 * f.at) / Math.max(1, f.bytes)}%`;
      r.text.textContent = news(f);
    }
  }

  function add() {
    drawn["add-list"] = null;
    [asking, stays] = ["", {}];
    $("add").showModal();
    drawShelf();
    watchShelf();
  }

  // ── Together ─────────────────────────────────────────────

  function wire() {
    mode = keepTab("mode") || "";
    try { ({ set = {}, chosen = {} } = JSON.parse(keep("make") || "{}")); } catch { /* the usual values */ }
    $("mic").addEventListener("click", record);
    $("set-tools").addEventListener("change", (e) => keep("set-tools", e.target.checked ? "on" : "off"));
    for (const d of document.querySelectorAll("dialog")) d.addEventListener("click", (e) => { if (e.target === d || e.target.closest("[data-close]")) d.close(); });
    $("add").addEventListener("close", load);
    // A file downloaded meanwhile shows when the tab does.
    document.addEventListener("visibilitychange", () => { if (!document.hidden) { doneAway = false; load(); renderTop(); } });
  }

  /** Jobs of a page that was closed go on in the server. */
  function resume() {
    for (const job of jobs()) if (open(job)) { if (job.id) follow(job); else job.state = "cancelled"; }
  }

  const mark = () => (doneAway ? "✓ " : "");
  const names = (list) => list.filter((k) => KINDS[k]).map((k) => t(KINDS[k].name)).join(", ");

  return { load, wire, resume, draw: refresh, start, go, card, addSound, isSound, arrived, cutOut, alone, kinds, names, title, takes, pick, running, stopAll, mark, speaker, aloud, tools, perform, gallery, complain, hears, zoom, of,
    mode: () => mode, icon, next: (k) => t(KINDS[k].next), busy: () => Boolean(hearing || rec), takesPicture: () => fits("image") };
})();
