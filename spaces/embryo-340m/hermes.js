"use strict";

// Hermes Agent: whole recorded conversations; each model step runs live through /api/hermes and is compared with
// the recorded right step. Tool results are the recorded ones. Shares el(), $(), lang and state with app.js.
const HER = {
  tab: ["Hermes Agent", "Hermes Agent", "Hermes Agent"],
  callout: ["New · Hermes Agent: watch the model run whole tool chains live  →", "Новое · Hermes Agent: смотрите, как модель вживую проходит целые цепочки инструментов  →", "新 · Hermes Agent：实时观看模型完成整条工具调用链  →"],
  title: ["It drives Hermes Agent's tools, step by step", "Ведёт инструменты Hermes Agent шаг за шагом", "一步步调用 Hermes Agent 的工具"],
  lead: ["Hermes Agent sends its own system prompt of about {tokens} tokens and its own tools: files, a task list, a search over deferred tools. The same 340M file answers it through a second lane trained on Hermes conversations. Below are whole conversations the model never saw in training. Press Run live: every model step is computed live on this Space's two CPU cores and compared with the recorded right step.",
         "Hermes Agent присылает свой системный промпт примерно на {tokens} токенов и свои инструменты: файлы, список дел, поиск отложенных инструментов. Тот же файл на 340M отвечает ему через вторую ветку, обученную на разговорах Hermes. Ниже целые разговоры, которых модель не видела при обучении. Нажмите «Запустить»: каждый шаг модели считается вживую на двух ядрах процессора этого Space и сравнивается с записанным верным шагом.",
         "Hermes Agent 会发送约 {tokens} 个 token 的系统提示词和它自己的工具：文件、待办清单、延迟加载工具的搜索。同一个 340M 文件通过第二条分支回答它，这条分支在 Hermes 对话上训练。下面是模型训练时从未见过的完整对话。点击“实时运行”：模型的每一步都在本 Space 的两个 CPU 核心上实时计算，并与录制的正确步骤比较。"],
  f1: ["held-out calls written exactly as the reference (the file before: 13)", "отложенных вызовов написаны точно как в эталоне (прежний файл: 13)", "个留出调用与参考完全一致（旧文件：13）"],
  f2: ["recorded steps of real Hermes sessions (the file before: 6)", "записанных шагов настоящих сессий Hermes (прежний файл: 6)", "个真实 Hermes 会话的录制步骤（旧文件：6）"],
  f3: ["unseen tasks with real files finished alone; in 90 it wrote a change nobody asked for", "незнакомых задач с настоящими файлами довела до конца сама; в 90 записала ненужное изменение", "个使用真实文件的新任务独立完成；其中 90 个写入了不需要的修改"],
  chains: ["Conversations from the held-out set", "Разговоры из отложенной части набора", "留出集中的对话"],
  chainsNote: ["None of their questions was in training. The Space runs no tools and touches no files: each tool result is what Hermes Agent's own function returned on a real folder when the conversation was recorded, and the system prompt and the tool list are Hermes's own.",
               "Ни одного их вопроса не было в обучении. Space не запускает инструменты и не трогает файлы: каждый результат инструмента вернула собственная функция Hermes Agent на настоящей папке, когда разговор записывали, а системный промпт и список инструментов взяты у самого Hermes.",
               "这些对话中的问题都没有出现在训练中。Space 不运行任何工具，也不碰任何文件：每个工具结果都是录制对话时 Hermes Agent 自己的函数在真实文件夹上返回的，系统提示词和工具列表也都来自 Hermes 本身。"],
  picked: ["These {k} were picked from the {ok} of {n} held-out conversations (one or two of each kind) that went right at every step in a run on this CPU build; in that run {s} of {t} model steps were right. The first step reads Hermes's whole prompt and takes the longest; the next ones reuse it.",
           "Эти {k} выбраны из {ok} разговоров из {n} отложенных (по одному-два каждого вида), которые в прогоне на этой сборке для процессора прошли верно на каждом шаге; всего в том прогоне верны {s} шагов модели из {t}. Первый шаг читает весь промпт Hermes и идёт дольше всех, следующие используют уже прочитанное.",
           "这 {k} 个示例选自 {n} 个留出对话（每类一到两个）中，在本 CPU 版本上每一步都正确的 {ok} 个；该次运行中模型步骤正确 {s} / {t}。第一步要读完 Hermes 的整个提示词，耗时最长；之后的步骤复用已读内容。"],
  runAll: ["Run all", "Запустить все", "全部运行"],
  run: ["Run live", "Запустить", "实时运行"],
  again: ["Run again", "Ещё раз", "再次运行"],
  running: ["Running…", "Идёт…", "运行中…"],
  stop: ["Stop", "Остановить", "停止"],
  user: ["User", "Пользователь", "用户"],
  call: ["Model · call", "Модель · вызов", "模型 · 调用"],
  answer: ["Model · answer", "Модель · ответ", "模型 · 回答"],
  think: ["Model · reasoning", "Модель · рассуждение", "模型 · 推理"],
  tool: ["Hermes · result", "Hermes · результат", "Hermes · 结果"],
  givenCall: ["In the history: a wrong call, not the model's", "В истории: неверный вызов, не от модели", "历史中：一次错误调用，并非模型所写"],
  givenText: ["Said earlier, not by the model", "Сказано раньше, не моделью", "此前所说，并非模型所写"],
  recorded: ["recorded", "запись", "录制"],
  live: ["live, as recorded", "вживую, как в записи", "实时，与录制一致"],
  differs: ["live, differs from the recorded step", "вживую, не как в записи", "实时，与录制步骤不同"],
  wait: ["computing…", "считаю…", "计算中…"],
  stopped: ["The model went another way here, so the recorded tool result no longer fits; the replay stops.", "Здесь модель пошла другим путём, записанный результат инструмента больше не подходит, поэтому прогон остановлен.", "模型在这里走了另一条路，录制的工具结果不再适用，因此回放停止。"],
  summary: ["{ok} of {n} model steps as recorded · {s} s", "{ok} из {n} шагов модели как в записи · {s} с", "{n} 个模型步骤中 {ok} 个与录制一致 · {s} 秒"],
  summary1: ["{ok} of {n} model step as recorded · {s} s", "{ok} из {n} шага модели как в записи · {s} с", "{n} 个模型步骤中 {ok} 个与录制一致 · {s} 秒"],
  steps: ["{n} model steps", "шагов модели: {n}", "{n} 个模型步骤"],
  steps1: ["{n} model step", "шагов модели: {n}", "{n} 个模型步骤"],
  sec: ["s", "с", "秒"],
  prompt: ["prompt {n} tokens", "токенов в промпте: {n}", "提示词 {n} 个 token"],
  sys: ["Hermes's system prompt and tools: {c} characters, {k} tools", "Системный промпт и инструменты Hermes: {c} символов, инструментов: {k}", "Hermes 的系统提示词和工具：{c} 个字符，{k} 个工具"],
  more: ["whole result", "весь результат", "完整结果"],
  connect: ["Connect your Hermes Agent", "Подключите свой Hermes Agent", "连接你自己的 Hermes Agent"],
  c1: ["1 · Start the server with the model file:", "1 · Запустите сервер с файлом модели:", "1 · 用模型文件启动服务器："],
  c2: ["2 · Point Hermes at it in ~/.hermes/config.yaml:", "2 · Укажите его Hermes в ~/.hermes/config.yaml:", "2 · 在 ~/.hermes/config.yaml 中让 Hermes 指向它："],
  c3: ["3 · Start Hermes with the toolsets these conversations used:", "3 · Запустите Hermes с наборами инструментов, как в этих разговорах:", "3 · 使用这些对话所用的工具集启动 Hermes："],
  cNote: ["The router sends Hermes's requests to the hermes lane by itself; other requests go to the tools lane or the core. The model proposes calls and does not know which change you want: give it read-only tools or confirm every write yourself.",
          "Маршрутизатор сам отправляет запросы Hermes в ветку hermes, остальные идут в ветку tools или в ядро. Модель предлагает вызовы и не знает, какое изменение вам нужно: давайте ей инструменты только для чтения или подтверждайте каждую запись сами.",
          "路由器会自动把 Hermes 的请求送到 hermes 分支，其他请求进入 tools 分支或核心。模型只提出调用，并不知道你想要什么修改：请只给它只读工具，或亲自确认每一次写入。"],
  failed: ["The Space did not answer. Try again in a moment.", "Space не ответил. Попробуйте ещё раз чуть позже.", "Space 没有响应，请稍后再试。"],
};
const H = (key, vars = {}) => (HER[key] || [key, key, key])[{en: 0, ru: 1, zh: 2}[lang]].replace(/\{(\w+)\}/g, (_, k) => vars[k] ?? "");
const her = {chains: [], live: {}, busy: null, stopAsked: false, tokens: 3300, checked: null};

const hNum = n => Number(n).toLocaleString({en: "en-US", ru: "ru-RU", zh: "zh-CN"}[lang]);

function pick(v) {
  return typeof v === "string" ? v : (v[lang] || v.en);
}

function callText(c) {
  return `${c.name} ${JSON.stringify(c.arguments, null, 1).replace(/\n\s*/g, " ")}`;
}

function toolBlock(text) {
  const d = el("div", "step cards");
  d.appendChild(el("span", "lbl", H("tool")));
  let shown = text;
  try { shown = JSON.stringify(JSON.parse(text)); } catch (e) { /* plain text, as Hermes returned it */ }
  if (shown.length <= 260) {
    d.appendChild(document.createTextNode(shown));
    return d;
  }
  const det = el("details");
  det.appendChild(el("summary", "", shown.slice(0, 200) + "…"));
  det.appendChild(el("div", "hfull", shown));
  d.appendChild(det);
  return d;
}

function stepBlock(c, i) {
  const t = c.turns[i], wrap = el("div", "hstep");
  if (t.role === "user") {
    const m = el("div", "msg user", t.content);
    m.setAttribute("aria-label", H("user"));
    wrap.className = "hstep user";
    wrap.appendChild(m);
    return wrap;
  }
  if (t.role === "tool") {
    wrap.appendChild(toolBlock(t.content));
    return wrap;
  }
  if (t.given) {
    const d = el("div", "step " + (t.calls ? "call given" : "answer given"));
    d.appendChild(el("span", "lbl", H(t.calls ? "givenCall" : "givenText")));
    d.appendChild(document.createTextNode(t.calls ? t.calls.map(callText).join("\n") : t.text));
    wrap.appendChild(d);
    return wrap;
  }
  const live = (her.live[c.id] || {})[i];
  const think = live && live !== "wait" ? live.think : t.think;
  if (think) {
    const th = el("div", "step think");
    th.appendChild(el("span", "lbl", H("think")));
    th.appendChild(document.createTextNode(think));
    wrap.appendChild(th);
  }
  const isCall = live && live !== "wait" ? live.calls.length > 0 : !!t.calls;
  const d = el("div", "step " + (isCall ? "call" : "answer") + (live === "wait" ? " pending" : live ? " live" : ""));
  const head = el("span", "lbl", H(isCall ? "call" : "answer"));
  const tag = el("span", "htag");
  if (live === "wait") { tag.className = "htag wait"; tag.textContent = H("wait"); }
  else if (live) {
    tag.className = "htag " + (live.ok ? "ok" : "miss");
    tag.textContent = (live.ok ? "✓ " : "✗ ") + H(live.ok ? "live" : "differs") + ` · ${live.seconds.toFixed(1)} ${H("sec")} · ` + H("prompt", {n: hNum(live.prompt_tokens)});
  } else { tag.className = "htag rec"; tag.textContent = H("recorded"); }
  head.appendChild(tag);
  d.appendChild(head);
  const body = live && live !== "wait" ? (isCall ? live.calls.map(callText).join("\n") : live.text) : (t.calls ? t.calls.map(callText).join("\n") : t.text);
  d.appendChild(document.createTextNode(body));
  wrap.appendChild(d);
  if (live && live !== "wait" && !live.ok) {
    const rec = el("div", "step " + (t.calls ? "call" : "answer") + " given");
    rec.appendChild(el("span", "lbl", H("recorded")));
    rec.appendChild(document.createTextNode(t.calls ? t.calls.map(callText).join("\n") : t.text));
    wrap.appendChild(rec);
  }
  return wrap;
}

function modelSteps(c) {
  return c.turns.map((t, i) => (t.role === "assistant" && !t.given ? i : -1)).filter(i => i >= 0);
}

function drawChain(c) {
  const card = $("hc-" + c.id);
  if (!card) return;
  card.replaceChildren();
  const head = el("div", "hhead");
  head.appendChild(el("span", "badge info", c.lang.toUpperCase()));
  head.appendChild(el("h3", "", pick(c.title)));
  card.appendChild(head);
  card.appendChild(el("p", "muted hwhat", pick(c.what)));
  const tools = el("div", "chips htools");
  for (const n of c.tools.map(t => t.function.name)) tools.appendChild(el("span", "chip", n));
  card.appendChild(tools);
  const sys = el("details", "hsys"), sysText = c.system + "\n\n" + c.tools.map(t => JSON.stringify(t.function)).join("\n");
  sys.appendChild(el("summary", "", H("sys", {c: hNum(sysText.length), k: c.tools.length})));
  sys.appendChild(el("pre", "", sysText));
  card.appendChild(sys);
  const log = el("div", "hlog");
  const live = her.live[c.id] || {}, steps = modelSteps(c);
  let stopAt = Infinity;
  for (const i of steps) if (live[i] && live[i] !== "wait" && !live[i].ok) { stopAt = i; break; }
  c.turns.forEach((_, i) => { if (i <= stopAt) log.appendChild(stepBlock(c, i)); });
  if (stopAt !== Infinity) log.appendChild(el("p", "hstop", H("stopped")));
  card.appendChild(log);
  const bar = el("div", "controls hbar");
  const run = el("button", "primary", her.busy === c.id ? H("running") : H(Object.keys(live).length ? "again" : "run"));
  run.type = "button";
  run.disabled = !state.ready || her.busy !== null;
  run.onclick = () => runChains([c]);
  bar.appendChild(run);
  const done = steps.filter(i => live[i] && live[i] !== "wait");
  const note = el("span", "muted");
  if (done.length) {
    const ok = done.filter(i => live[i].ok).length, s = done.reduce((a, i) => a + live[i].seconds, 0);
    note.textContent = H(steps.length === 1 ? "summary1" : "summary", {ok, n: steps.length, s: s.toFixed(1)});
    if (ok === steps.length) note.className = "hdone";
  } else note.textContent = H(steps.length === 1 ? "steps1" : "steps", {n: steps.length});
  bar.appendChild(note);
  card.appendChild(bar);
}

function drawHermes() {
  if (!$("hermes")) return;
  $("hRunAll").disabled = !state.ready || her.busy !== null;
  $("hStop").hidden = her.busy === null;
  her.chains.forEach(drawChain);
}

async function runChains(list) {
  if (her.busy !== null) return;
  her.stopAsked = false;
  try {
    for (const c of list) {
      her.busy = c.id;
      her.live[c.id] = {};
      for (const i of modelSteps(c)) {
        if (her.stopAsked) break;
        her.live[c.id][i] = "wait";
        drawHermes();
        const t0 = performance.now();
        const res = await fetch("api/hermes", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({chain: c.id, step: i})});
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.error || H("failed"));
        data.seconds = data.seconds || (performance.now() - t0) / 1000;
        her.live[c.id][i] = data;
        if (!data.ok) break;
      }
      if (her.stopAsked) break;
    }
  } catch (e) {
    for (const c of list) for (const [i, v] of Object.entries(her.live[c.id] || {})) if (v === "wait") delete her.live[c.id][i];
    $("hError").textContent = e.message;
  } finally {
    her.busy = null;
    drawHermes();
  }
}

function updateHermes() {
  if (!$("hermes")) return;
  document.querySelectorAll("[data-h]").forEach(e => { e.textContent = H(e.dataset.h); });
  $("hLead").textContent = H("lead", {tokens: hNum(Math.round(her.tokens / 100) * 100)});
  const k = her.checked;
  $("hPicked").textContent = k ? H("picked", {k: her.chains.length, ok: k.all_right, n: k.conversations, s: k.steps_right, t: k.steps}) : "";
  drawHermes();
}

function initHermes() {
  $("hRunAll").onclick = () => runChains(her.chains);
  $("hStop").onclick = () => { her.stopAsked = true; };
  fetch("hermes_chains.json").then(r => r.json()).then(data => {
    her.chains = data.chains;
    her.tokens = data.prompt_tokens || her.tokens;
    her.checked = data.checked || null;
    const list = $("hChains");
    list.replaceChildren();
    for (const c of her.chains) {
      const card = el("article", "paper hchain");
      card.id = "hc-" + c.id;
      list.appendChild(card);
    }
    updateHermes();
  }).catch(e => { $("hError").textContent = e.message; });
}
