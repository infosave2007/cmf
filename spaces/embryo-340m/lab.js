"use strict";

// Space UI, in the same script scope as app.js. All remote text goes through textContent.
const COPY = {
  constrained: ["Constrained", "С ограничениями", "约束生成"],
  unconstrained: ["Unconstrained", "Без ограничений", "无约束生成"],
  seed: ["seed", "зерно", "种子"],
  table: ["Table", "таблица", "表"],
  filter: ["Filter", "Фильтр", "筛选"],
  lab: ["Live demo","Демо","现场演示"],
  charts: ["Benchmarks","Бенчмарки","评测"],
  fields: ["FCD explorer","Модули FCD","FCD 实验"],
  tests: ["83 tests","83 теста","83 个测试"],
  selected: ["Selected examples the model solved in earlier runs, not a random sample. The server grades fresh output. Terminal commands are never executed.","Здесь примеры, которые модель уже решала, а не случайная выборка. Сервер проверит новые ответы. Команды терминала не выполняются.","这些是以前答对过的精选示例，不是随机样本。服务器会检查本次输出。不会执行终端命令。"],
  title: ["Can a small model pick the right tool?","Как маленькая модель выбирает инструмент?","小模型会选对工具吗？"],
  lead: ["Change the numbers. Embryo chooses the operation and the rows. The engine does the math. Check both the call and the answer.","Поменяйте числа. Embryo выбирает операцию и строки, движок считает. Проверим и вызов, и ответ.","改动数字。Embryo 选择操作和行，引擎负责运算。检查调用和答案。"],
  live: ["Live","На связи","在线"],
  warm: ["Starting","Запуск","启动中"],
  sum: ["Sum","Сумма","求和"], max: ["Largest file","Максимум","最多"], count: ["Count","Подсчёт","计数"],
  qsum: ["How many lines are in boot.log and debug.log together?","Сколько всего строк в boot.log и debug.log?","boot.log 和 debug.log 共有多少行？"],
  qmax: ["Which file has the most lines?","В каком файле больше всего строк?","哪个文件的行数最多？"],
  qcount: ["How many files exceed 2,692 bytes?","Сколько файлов больше 2692 байт?","有多少个文件大于 2692 字节？"],
  launch: ["Run model  →","Запустить  →","运行模型  →"],
  shuffle: ["New numbers","Другие числа","换数字"],
  rules: ["Simulated file data · English prompt · No shell access","Данные вымышлены · Запрос на английском · Без запуска команд","模拟文件 · 英文提示 · 不执行命令"],
  trace: ["Execution trace","Ход выполнения","执行记录"],
  raw: ["Model input & raw steps","Текст задачи и все шаги","输入与完整步骤"],
  ready: ["Ready for your data","Готово к запуску","等待运行"],
  empty: ["Run the model to see which tool it picks and what the engine returns.","Нажмите «Запустить», чтобы увидеть выбор модели и результат движка.","运行后可查看模型选择的工具和引擎结果。"],
  working: ["Running…","Выполняется…","运行中…"],
  tool: ["Tool & arguments","Инструмент и аргументы","工具与参数"],
  none: ["No tool call","Нет вызова","未调用工具"],
  given: ["Model output","Ответ модели","模型输出"],
  gold: ["Expected","Эталон","标准答案"],
  good: ["Both checks passed","Обе проверки пройдены","两项都通过"],
  bad: ["Check the trace","Есть ошибка","查看错误"],
  answer: ["Answer","Ответ","答案"],
  rtitle: ["Which quantity does the question ask for?","О какой величине спрашивают?","问题问的是哪个量？"],
  rlead: ["Two tiny trained heads choose a field: groups, units per group or their product. Inspect all 80 decisions, including mistakes.","Два небольших обученных модуля выбирают поле: число групп, единицы на группу или произведение. Откройте любое из 80 решений, включая ошибки.","两个小型训练模块选择字段：组数、每组数量或乘积。可查看所有 80 个判断，包括错误。"],
  split: ["Disagreements","Разногласия","结果不一致"],
  correct: ["Correct","Верно","正确"],
  review: ["Load into demo →","Открыть в демо →","加载到演示 →"],
  variations: ["24 number changes · 3 fixed questions","24 набора чисел · 3 фиксированных вопроса","24 组数字 · 3 种固定问题"],
  control: ["Local macOS CPU, Tools Q8. Only the numbers changed. A pass requires the right table call and final answer. This does not test new wording. Pick a case to rerun on the Space CPU; results can differ.","Локально, CPU macOS, Tools Q8. Меняли только числа. Нужны и правильный вызов table, и верный ответ. Новые формулировки не проверялись. Выберите пример и запустите на CPU в Space. Ответ может отличаться.","本地 macOS CPU 上的 Tools Q8，仅改变数字。工具调用与最终答案都对才算通过。未测试新措辞。可选择样例在 Space CPU 上重跑，结果可能不同。"],
  agree: ["Heads agree","Модули согласны","两者一致"],
  roleNote: ["The CPU scores fixed Q12 vectors once per server process. The topic is given. Questions are display labels, not live text input. This is field selection, not tool execution.","При первом запросе сервер считает результаты на CPU по готовым векторам Q12. Тема дана. Вопросы — подписи к векторам, не свободный ввод. Это выбор поля, не выполнение инструмента.","服务器首次请求时用 CPU 对固定 Q12 向量打分，主题已知。问题只是展示标签，不是实时文本输入。这只是字段选择，不执行工具。"],
  getRoles: ["Download the heads and replay locally ↗","Скачать веса и повторить локально ↗","下载权重并本地复现 ↗"],
  btitle: ["Tools, memory and the trade-offs","Инструменты, память и ограничения","工具、内存与取舍"],
  blead: ["Recorded measurements, separate from this live demo. Each panel shows the system and protocol behind its numbers.","Архивные измерения, а не результаты этого запуска. Для каждого сравнения указан состав системы и способ проверки.","以下是存档数据，不是此次演示的实时结果。每组数据均注明系统和评测方法。"],
  qa: ["Set R · F16","Set R · F16","Set R · F16"],
  tables: ["Table tasks · 137/362 overall","Задачи по таблицам · Всего 137/362","表格任务 · 总计 137/362"],
  state: ["Sequence state","На последовательность","单序列状态"],
  bounded: ["512 → 131,072 tokens · not total RAM","512 → 131 072 токена · не вся RAM","512 → 131,072 词元 · 非总内存"],
  field: ["FCD · RU + EN","FCD · RU + EN","FCD · RU + EN"],
  topic: ["Field choice with topic given","Выбор поля при заданной теме","已知主题下的字段选择"],
  local: ["Author measurements","Измерения автора","作者测量"],
  trade: ["Set R uses Embryo’s agent format. SmolLM2 leads on instructions and knowledge. F16 except SmolLM2 BFCL (Q8); IFEval averages strict prompt and instruction scores.","Set R использует формат агента Embryo. В инструкциях и знаниях лидирует SmolLM2. F16, кроме BFCL у SmolLM2 (Q8). IFEval — среднее строгих оценок по запросам и инструкциям.","Set R 使用 Embryo 的智能体格式，SmolLM2 在指令和知识上更好。除 SmolLM2 的 BFCL 为 Q8 外均为 F16。IFEval 取严格提示和指令分的平均。"],
  speed: ["Sequence state at 8,192 tokens · Q8 / M4, lower is better","Состояние при 8192 токенах · Q8 / M4, меньше лучше","8192 词元的序列状态 · Q8 / M4，越低越好"],
  pick: ["S1 · select","S1 · выбор","S1 · 选择"], decline: ["S3 · decline","S3 · отказ","S3 · 拒绝"],
  meta: ["Published context, not a leaderboard. Embryo + φ7 ranked 10 tools on 995 English questions. Lee tested generation on 200 examples per task with two shuffles. Other models were not rerun.","Ориентир, не рейтинг. Embryo + φ7 ранжирует 10 инструментов на 995 английских вопросах. В статье Lee — генерация на 200 примерах на задачу с двумя перестановками. Чужие модели здесь не перезапускались.","仅供参考，并非排名。Embryo + φ7 在 995 个英文问题上给 10 个工具排序。Lee 在每项 200 个示例、两次打乱下测试生成。未重跑其他模型。"],
  paired: ["Both right","Оба верны","两者均正确"],
  recall: ["S2 · top 3 before abstention","S2 · в тройке до отказа","S2 · 拒绝前的前三"],
  choice: ["S2 · final choice","S2 · итоговый выбор","S2 · 最终选择"],
  labNote: ["Separate supervised lab, not the Space. After one example per new tool family the system reused verified cards across restarts. Fewer model calls, no more tasks solved. Different tasks in each run.","Отдельный эксперимент с оператором, не функция Space. После одного примера на семейство инструментов система повторно применяла проверенные карточки после перезапуска. Вызовов меньше, решено столько же задач. Наборы разные.","独立的人工监督实验，不是在线功能。每类工具示范一次，重启后复用经验证的卡片。模型调用减少，解题数不变。两轮任务不同。"],
  before: ["No target card","Без нужной карточки","无目标卡"],
  after: ["Own card available","Со своей памятью","使用自身记忆"],
  calls: ["model calls","вызовов модели","次模型调用"],
  via: ["via own card","через свою карточку","通过自己的卡片"],
  solved: ["solved in both arms","решено в обоих режимах","两种设置都解决"],
  details: ["Methods, data & checks ↗","Методика, данные и проверка ↗","方法、数据和验证 ↗"],
};
const L = (key) => COPY[key][{en: 0, ru: 1, zh: 2}[lang]];
const lab = { mode: "sum", active: false, result: null, error: "", report: null, row: 1, evidence: null };
const inputs = () => [...document.querySelectorAll(".values input")];

function showProbe() {
  $("status").textContent = L(state.ready ? "live" : "warm");
  $("status").classList.toggle("live", state.ready);
  $("runProbe").disabled = !state.ready || lab.active || state.running;
  $("runProbe").textContent = L(lab.active || state.running ? "working" : "launch");
  $("shuffle").disabled = lab.active;
  if ($("reviewProbe")) $("reviewProbe").disabled = lab.active;
  inputs().forEach(i => { i.disabled = lab.active; });
  document.querySelectorAll("[data-probe]").forEach(b => {
    const selected = b.dataset.probe === lab.mode;
    b.disabled = lab.active;
    b.classList.toggle("on", selected);
    b.setAttribute("aria-pressed", selected);
  });
  $("question").textContent = L("q" + lab.mode);
  const host = $("trace"), r = lab.result;
  host.replaceChildren();
  $("raw").hidden = !r;
  $("latency").textContent = r ? r.seconds.toFixed(2) + " s" : "";
  if (!r) {
    const icon = el("span", lab.active ? "spin" : "prompt-glyph", lab.active ? "" : "›_");
    host.append(icon, el("h3", "", lab.error || L(lab.active ? "working" : "ready")));
    if (!lab.active && !lab.error) host.append(el("p", "", L("empty")));
    return;
  }
  const calls = r.steps.filter(s => s.kind === "call" || s.kind === "engine");
  const callText = s => s.name + " " + JSON.stringify(s.arguments) + (s.kind === "engine" ? " → " + s.result : "");
  host.append(el("b", r.ok ? "ok-tag" : "fail-tag", (r.ok ? "✓ " : "× ") + L(r.ok ? "good" : "bad")),
              el("pre", "", calls.map(callText).join("\n") || L("none")));
  const values = el("div", "compare");
  for (const [k, v] of [["given", r.answer || "—"], ["gold", r.expected]]) {
    const cell = el("div");
    cell.append(el("small", "", L(k)), el("b", "", String(v)));
    values.append(cell);
  }
  host.append(values);
  for (const [key, pass] of [["tool", r.tool_ok], ["answer", r.answer_ok]]) {
    host.append(el("span", pass ? "pass-check" : "miss-check", (pass ? "✓ " : "× ") + L(key)));
  }
  $("rawText").textContent = r.task + "\n\n" + JSON.stringify(r.steps, null, 2);
}

async function jsonFrom(path, params) {
  const response = await fetch(path, params);
  if (!response.ok) throw new Error(t("failed") + " · HTTP " + response.status);
  return response.json();
}

function clearProbe() {
  lab.error = "";
  lab.result = null;
  $("raw").open = false;
  $("rawText").textContent = "";
  showProbe();
}

async function runProbe(e) {
  e.preventDefault();
  if (lab.active || !state.ready || state.running) return;
  const values = inputs().map(i => i.valueAsNumber);
  lab.active = true;
  clearProbe();
  try {
    lab.result = await jsonFrom("api/probe", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({probe: lab.mode, values, lang})
    });
  } catch (error) {
    lab.error = error.message;
  } finally {
    lab.active = false;
    showProbe();
  }
}

function drawRoles() {
  if (!lab.report) return;
  const {rows, correct, agree} = lab.report;
  const mode = $("roleFilter").value;
  const selected = rows.filter(r => mode === "all" || mode === r.lang ||
    (mode === "miss" && r.predicted !== r.expected) ||
    (mode === "split" && r.seeds[0] !== r.seeds[1]));
  const r = selected.find(item => item.id === lab.row) || selected[0];
  $("roleStats").textContent = L("correct") + ": " + correct + "/" + rows.length + "   ·   " + L("agree") + ": " + agree + "/" + rows.length;
  $("tiles").replaceChildren();
  $("roleDetail").replaceChildren();
  if (!r) return;
  lab.row = r.id;
  for (const item of selected) {
    const ok = item.expected === item.predicted;
    const b = el("button", ok ? "match" : "mismatch", String(item.id));
    b.title = item.question;
    b.setAttribute("aria-label", item.id + " · " + t(ok ? "pass" : "miss") + " · " + item.question);
    b.setAttribute("aria-pressed", r.id === item.id);
    b.onclick = () => {
      lab.row = item.id;
      drawRoles();
      $("tiles").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
    };
    $("tiles").append(b);
  }
  const label = key => r.quantities[key] || key || "—";
  const correctField = r.predicted === r.expected;
  $("roleDetail").append(el("span", "eyebrow", "#" + r.id + "  /  " + r.lang + "  /  " + r.topic),
    el("h3", "", r.question), el("strong", correctField ? "right" : "wrong",
      (correctField ? "✓ " : "× ") + L("given") + ": " + label(r.predicted) + "  ·  " + L("gold") + ": " + label(r.expected)),
    el("p", "mono", "FCD 17 → " + label(r.seeds[0]) + "     /     FCD 18 → " + label(r.seeds[1])));
}

function linkTo(label, target) {
  const a = el("a", "link", label);
  a.href = target;
  a.target = "_blank";
  a.rel = "noopener";
  return a;
}

function bar(value, label, alt = false) {
  const box = el("div", "bar-score"), track = el("div", "track");
  const fill = el("span", alt ? "alt" : "");
  fill.style.width = value + "%";
  track.append(fill);
  box.append(track, el("b", "", label));
  return box;
}

function panel(label, title, note) {
  const box = el("article", "paper chart");
  box.append(el("div", "eyebrow", label), el("h3", "", title), el("p", "muted", note));
  $("charts").append(box);
  return box;
}

function scoreGrid(box, titles, rows) {
  const grid = el("div", "scores");
  grid.append(el("div"), ...titles.map(title => el("b", "chart-name", title)));
  for (const [name, left, right, detail] of rows) {
    const label = el("div", "model-name", name);
    if (detail) label.append(el("small", "", detail));
    grid.append(label, bar(...left), bar(...right, true));
  }
  box.append(grid);
}

function drawCharts() {
  if (!lab.evidence) return;
  $("charts").replaceChildren();
  const {metatool: m, hermes: h} = lab.evidence;
  const author = panel("01  /  " + L("local"), "Embryo-340M  ×  SmolLM2-360M-Instruct", L("trade"));
  const names = ["Embryo", "SmolLM2"];
  const pct = n => [n, n + "%"];
  scoreGrid(author, names, [
    ["BFCL v4", pct(37.8), pct(12.6)],
    ["Set R", [137/362*100, "137/362"], [11/362*100, "11/362"]],
    ["IFEval", pct(31.7), pct(38.5)],
    ["MMLU", pct(26.8), pct(32)]
  ]);
  author.append(el("b", "caption", L("speed")));
  scoreGrid(author, names, [["8K", [100*20.1/336, "20.1 MB"], [100, "336 MB"]]]);
  if (lab.checks) {
    const check = panel("TOOLS Q8  /  " + lab.checks.correct + "/" + lab.checks.n, L("variations"), L("control"));
    const actions = el("div", "role-head"), choose = el("select");
    choose.setAttribute("aria-label", L("variations"));
    lab.checks.rows.forEach((r, i) => {
      const item = el("option", "", (r.ok ? "✓ " : "× ") + (i + 1) + " · " + L(r.probe) + " · " + r.values.join(", "));
      item.value = String(i);
      if (!r.ok) item.selected = true;
      choose.append(item);
    });
    const open = el("button", "", L("review"));
    open.id = "reviewProbe";
    open.disabled = lab.active;
    open.onclick = () => {
      if (lab.active) return;
      const row = lab.checks.rows[Number(choose.value)];
      lab.mode = row.probe;
      inputs().forEach((i, index) => { i.value = row.values[index]; });
      clearProbe();
      document.querySelector('[data-tab="lab"]').click();
      $("runProbe").focus();
    };
    actions.append(choose, open);
    check.append(actions, linkTo("JSON · " + L("seed") + " " + lab.checks.seed + " ↗", "probe_results.json"));
  }
  const meta = panel("02  /  MetaTool · EN", "Embryo + φ7  ×  Qwen3  ×  Granite", L("meta"));
  scoreGrid(meta, [L("pick"), L("decline")], [
    ["Embryo-340M", pct(m.s1.pct), pct(m.s3.pct), "φ7 · Q8_2f"],
    ...m.references.map(r => [r.model, pct(r.s1_pct), pct(r.s3_pct), L(r.mode)])
  ]);
  const facts = el("div", "facts");
  for (const [tag, n, d] of [["paired", m.both.correct, m.both.n], ["recall", m.s2.top3, m.s2.n], ["choice", m.s2.correct, m.s2.n]]) {
    const cell = el("div");
    cell.append(el("small", "", L(tag)), el("b", "", n + "/" + d + " · " + (100*n/d).toFixed(2) + "%"));
    facts.append(cell);
  }
  meta.append(facts, linkTo("Lee · " + L("table") + " 3 ↗", m.sources.s1), linkTo("Lee · " + L("table") + " 4 ↗", m.sources.s3));
  const labPanel = panel("03  /  Hermes · RU + EN", "R95  /  R97 · " + L("calls"), L("labNote"));
  for (const [key, row] of [["R95", h.r95], ["R97", h.r97]]) {
    labPanel.append(el("strong", "caption", key + " · " + row.solved + "/" + row.n + " " + L("solved") +
      " · " + row.used + "/" + row.n + " " + L("via")));
    scoreGrid(labPanel, [L("before"), L("after")], [[key, [100, row.without_calls], [100*row.calls/row.without_calls, row.calls]]]);
  }
  labPanel.append(linkTo(L("details"), docURL("benchmarks/BENCHMARKS")),
                  linkTo("JSON ↗", "benchmarks.json"));
}

function docURL(stem) {
  return "https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/" + stem + (lang === "en" ? "" : "." + lang) + ".md";
}

function updateLab() {
  document.querySelector('[data-l="getRoles"]').href = docURL("roles/README");
  $("roleFilter").setAttribute("aria-label", L("filter"));
  document.querySelectorAll("[data-l]").forEach(e => { e.textContent = L(e.dataset.l); });
  showProbe();
  drawRoles();
  drawCharts();
}

function initLab() {
  $("probeForm").onsubmit = runProbe;
  inputs().forEach(i => { i.oninput = clearProbe; });
  $("shuffle").onclick = () => {
    inputs().forEach(i => { i.value = 1 + Math.floor(Math.random() * (lab.mode === "count" ? 5500 : 999)); });
    clearProbe();
  };
  document.querySelectorAll("[data-probe]").forEach(b => {
    b.onclick = () => {
      const next = b.dataset.probe;
      if (lab.mode === next) return;
      // Preserve the visitor's values across the two line-count questions.
      if ((lab.mode === "count") !== (next === "count")) {
        const values = next === "count" ? [7243, 602, 4072, 2719] : [542, 391, 272, 220];
        inputs().forEach((i, index) => { i.value = values[index]; });
      }
      lab.mode = next;
      clearProbe();
    };
  });
  $("roleFilter").onchange = drawRoles;
  jsonFrom("benchmarks.json").then(data => {
    lab.evidence = data;
    drawCharts();
  }).catch(e => { $("charts").textContent = e.message; });
  jsonFrom("probe_results.json").then(data => {
    lab.checks = data;
    drawCharts();
  }).catch(e => { console.warn(e.message); });
  jsonFrom("api/roles").then(data => {
    lab.report = data;
    lab.row = data.rows.find(r => r.lang === lang)?.id || 1;
    drawRoles();
  }).catch(e => { $("roleStats").textContent = e.message; });
  const tabs = [...document.querySelectorAll("[data-tab]")];
  function followHash() {
    selectTab(tabs.find(b => b.dataset.tab === location.hash.slice(1))?.dataset.tab || "lab");
  }
  function go(name) {
    history.replaceState(null, "", "#" + name);
    selectTab(name);
    window.scrollTo(0, 0);
  }
  document.querySelectorAll(".quick-links a").forEach(a => {
    a.onclick = e => {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      go(a.hash.slice(1));
    };
  });
  tabs.forEach((b, i) => {
    b.onclick = () => go(b.dataset.tab);
    b.onkeydown = e => {
      if (!["ArrowRight", "ArrowLeft"].includes(e.key)) return;
      e.preventDefault();
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
      next.focus();
      next.click();
    };
  });
  window.addEventListener("hashchange", followHash);
  followHash();
}
