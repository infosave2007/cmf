"use strict";

// Table memory: ask the ready topics, or teach one of your own. Shares el(), $(), lang and state with app.js.
const MEM = {
  tab: ["Table memory", "Память таблиц", "表格记忆"],
  title: ["Ask your table in plain words", "Спросите таблицу обычными словами", "用日常语言询问表格"],
  lead: ["Every method here was taught with one English question. Ask in English or Russian, in your own words, and change any number. The model picks the operation and the column, the engine does the math. If the question needs more than the table holds, it says so.",
         "Каждому действию здесь научили одним английским вопросом. Спрашивайте по-русски или по-английски своими словами и меняйте любые числа. Модель выбирает операцию и колонку, считает движок. Если таблицы для ответа мало, она так и скажет.",
         "这里的每种操作都只用一个英文问题教会。可用英语或俄语自由提问，也可修改任何数字。模型选择运算和列，引擎负责计算。若表格不足以回答，它会直接说明。"],
  question: ["Your question", "Ваш вопрос", "你的问题"],
  run: ["Ask  →", "Спросить  →", "提问  →"],
  busy: ["Reading the question…", "Читаю вопрос…", "正在理解问题…"],
  shuffle: ["New numbers", "Другие числа", "换数字"],
  answer: ["Answer", "Ответ", "答案"],
  ready: ["Pick a question or write your own", "Выберите вопрос или напишите свой", "选择一个问题或自己写"],
  readyNote: ["The questions with a dashed border ask for something the table does not hold or use a word the topic does not know.", "Вопросы в пунктирной рамке просят то, чего в таблице нет, или содержат незнакомое теме слово.", "虚线框中的问题超出了表格的内容，或用了该主题不认识的词。"],
  refused: ["Not answered", "Без ответа", "未作答"],
  sum: ["Sum", "Сумма", "求和"], min: ["Smallest", "Наименьшее", "最小"], max: ["Largest", "Наибольшее", "最大"],
  argmin: ["Which has the least", "Где меньше всего", "哪一行最少"], argmax: ["Which has the most", "Где больше всего", "哪一行最多"],
  unexplained_words: ["These words are new to this topic, and the table cannot apply them as a condition:", "Эти слова теме незнакомы, а условие по ним таблица применить не может:", "该主题不认识这些词，表格也无法据此筛选："],
  unnamed_quantity: ["The question does not say what to count. This table has:", "В вопросе не сказано, что считать. В этой таблице есть:", "问题没有说明要数什么。这张表包含："],
  more_than_the_table: ["The question is about something these columns do not hold.", "Вопрос о том, чего в этих колонках нет.", "问题涉及这些列中没有的内容。"],
  no_consensus: ["The model is not sure which operation or column you mean. Try other words.", "Модель не уверена, какую операцию или колонку вы имеете в виду. Спросите другими словами.", "模型不确定你指的是哪种运算或哪一列，请换种说法。"],
  conflicting_quantity: ["The wording points to another column than the one the model picked. Name it as in the column headings.", "Слова вопроса указывают не на ту колонку, которую выбрала модель. Назовите её так же, как в заголовке.", "问题的措辞指向另一列，与模型所选的列不符。请使用列标题中的名称。"],
  question_too_long: ["The question is too long. Ask it in one short sentence.", "Вопрос слишком длинный. Задайте его одним коротким предложением.", "问题太长，请用一句简短的话提问。"],
  absent_topic: ["This file has not been taught this topic.", "Этой теме файл ещё не учили.", "该文件尚未学过这个主题。"],
  unsupported_question: ["Conditions, thresholds, averages and comparisons are not supported: the engine always takes the whole table.", "Условия, пороги, средние и сравнения не поддерживаются: движок всегда берёт всю таблицу.", "不支持条件、阈值、平均值和比较：引擎总是计算整张表。"],
  absent_method: ["This operation has not been taught for the topic yet.", "Этой операции тему ещё не учили.", "该主题尚未学过此操作。"],
  uncertain_topic: ["No taught topic matches this question closely enough.", "Ни одна изученная тема не подходит к вопросу достаточно близко.", "没有已学主题与问题足够匹配。"],
  meant: ["Did you mean", "Вы имели в виду", "你是想问"],
  how: ["How it decided", "Как принято решение", "判断过程"],
  sure: ["confidence in the column", "уверенность в колонке", "列的置信度"],
  taught: ["Taught with", "Выучено на примере", "教学示例"],
  ttitle: ["Teach it a table of your own", "Научите своей таблице", "教它你自己的表格"],
  tlead: ["One example is enough. Name the things in English and Russian, ask one question, confirm what the model understood. The method is written into a temporary copy of the model file; then a new process opens the copy and answers in the other language.",
          "Хватит одного примера. Назовите величины по-английски и по-русски, задайте один вопрос и подтвердите, что модель поняла верно. Действие записывается во временную копию файла модели, затем новый процесс открывает её и отвечает на другом языке.",
          "一个例子就够了。用英语和俄语写出名称，提一个问题，并确认模型的理解。该方法会写入模型文件的临时副本，随后新进程打开副本，用另一种语言回答。"],
  entity: ["One row is a…", "Одна строка это…", "一行代表…"], a: ["It has a number of…", "В ней сколько-то…", "其中有若干…"],
  b: ["Each of them holds…", "В каждой из них…", "每个包含…"], mul: ["Altogether these are…", "Всего это…", "总计为…"],
  s1: ["1 · Show one example", "1 · Покажите один пример", "1 · 给出一个示例"],
  s2: ["2 · Confirm", "2 · Подтвердите", "2 · 确认"],
  s3: ["3 · Ask again, differently", "3 · Спросите иначе", "3 · 换种方式再问"],
  check: ["What did it understand?", "Что модель поняла?", "它理解了什么？"],
  understood: ["The model read your question as", "Модель поняла вопрос так", "模型将问题理解为"],
  fine: ["Correct, remember it", "Верно, запомнить", "正确，记住"],
  stored: ["Stored. The file grew by", "Записано. Файл вырос на", "已保存。文件增大"],
  again: ["Ask in a new process  →", "Спросить в новом процессе  →", "在新进程中提问  →"],
  temp: ["The copy is yours for 15 minutes, then it is deleted. Do not enter private data.", "Копия живёт 15 минут, затем удаляется. Не вводите личные данные.", "副本保留 15 分钟后删除。请勿输入私人数据。"],
  presets: ["Examples", "Примеры", "示例"],
};
const M = key => (MEM[key] || [key, key, key])[{en: 0, ru: 1, zh: 2}[lang]];
const mem = {topics: [], topic: 0, active: false, result: null, error: "", asked: "", ms: 0,
             teach: {preset: 0, stage: 0, busy: false, error: "", preview: null, token: null, bytes: 0, reply: null}};

const LESSONS = [
  {id: "aquarium", rows: [["Coral", 14, 9], ["Reef", 8, 21], ["Tide", 11, 12]], next: [["Coral", 5, 30], ["Reef", 16, 7], ["Bay", 20, 11]],
   en: ["aquarium", "tanks", "fish per tank", "fish"], ru: ["аквариум", "резервуары", "рыбы в одном резервуаре", "рыбы"],
   ask: "Which aquarium has the most fish in total?", again: "В каком аквариуме больше всего рыб в сумме?"},
  {id: "bakery", rows: [["Anna", 12, 24], ["Bella", 20, 16], ["Carlo", 9, 30]], next: [["Anna", 10, 12], ["Bella", 6, 36], ["Dora", 18, 20]],
   en: ["bakery", "trays", "buns per tray", "buns"], ru: ["пекарня", "противни", "булочки на одном противне", "булочки"],
   ask: "How many buns are there in all the bakeries together?", again: "Сколько всего булочек во всех пекарнях?"},
  {id: "server", rows: [["Alpha", 8, 40], ["Beta", 12, 32], ["Gamma", 5, 42]], next: [["Alpha", 9, 36], ["Beta", 4, 48], ["Delta", 14, 24]],
   en: ["data center", "racks", "servers per rack", "servers"], ru: ["дата-центр", "стойки", "серверы в одной стойке", "серверы"],
   ask: "What is the largest number of servers per rack?", again: "В дата-центрах какое наибольшее число серверов в одной стойке?"},
];

const post = async (path, body) => {
  const r = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || "HTTP " + r.status);
  return data;
};
const group = n => Number(n).toLocaleString({en: "en-US", ru: "ru-RU", zh: "zh-CN"}[lang]);
const shown = r => /^\d+$/.test(r.answer || "") ? group(r.answer) : r.answer;
const readRows = table => [...table.querySelectorAll("tbody tr")].map(tr => {
  const [id, a, b] = tr.querySelectorAll("input");
  return {id: id.value.trim(), a: a.valueAsNumber, b: b.valueAsNumber};
});

// One editable sheet: name, groups, per group, and their product that only the engine fills in.
function sheet(table, heads, rows, onEdit) {
  const top = el("tr");
  heads.forEach((h, i) => top.append(el("th", i ? "num" : "", h)));
  const body = el("tbody");
  for (const [id, a, b] of rows) {
    const tr = el("tr"), total = el("td", "num total");
    const refresh = () => {
      const [x, y] = [...tr.querySelectorAll("input[type=number]")].map(i => i.valueAsNumber);
      total.textContent = Number.isFinite(x * y) ? group(x * y) : "—";
    };
    for (const [v, kind] of [[id, "text"], [a, "number"], [b, "number"]]) {
      const i = el("input"), td = el("td", kind === "number" ? "num" : "");
      i.type = kind; i.value = v; i.required = true; i.setAttribute("aria-label", heads[tr.childNodes.length] + " · " + id);
      if (kind === "number") { i.min = 0; i.max = 1000000; i.step = 1; i.inputMode = "numeric"; } else { i.maxLength = 32; i.pattern = "[A-Za-z][A-Za-z0-9_\\-]*"; }
      i.oninput = () => { refresh(); onEdit(); };
      td.append(i); tr.append(td);
    }
    tr.append(total); refresh(); body.append(tr);
  }
  const head = el("thead"); head.append(top);
  table.replaceChildren(head, body);
}

function mark(table, r) {
  const col = r && !r.blocked ? {a: 1, b: 2, mul: 3}[r.column] : 0;
  const names = r && !r.blocked && r.op.startsWith("arg") ? r.answer.split(", ") : [];
  table.querySelectorAll("tr").forEach(tr => {
    [...tr.children].forEach((c, i) => c.classList.toggle("used", !!col && i === col));
    const name = tr.querySelector("input");
    tr.classList.toggle("hit", !!name && names.includes(name.value.trim()));
  });
}

// A question the model could read in spite of a new word: offer the plain wording, the visitor decides.
function offer(host, r) {
  const key = r.reading && r.reading.op + ":" + r.reading.column, plain = mem.topics[mem.topic].plain;
  const own = lang === "ru" && plain.ru[key] ? "ru" : "en", q = plain[own][key];
  if (!q) return;
  const b = el("button", "meant", M("meant") + ": " + q);
  b.type = "button"; b.lang = own;
  b.onclick = () => { $("askText").value = q; ask(); };
  host.append(b);
}

// Why a question got no answer, with the words or the columns it is about.
function why(r) {
  const list = r.reason === "unnamed_quantity" ? r.columns : r.words;
  return M(r.reason) + (list.length ? " " + list.join(", ") : "");
}

function reply(host, r, heads, ms, asked) {
  if (asked) host.append(el("p", "asked", "“" + asked + "”"));
  if (r.blocked) {
    host.append(el("b", "fail-tag", M("refused")), el("p", "why", why(r)));
    return;
  }
  host.append(el("small", "", M("answer")), el("strong", "big", shown(r)));
  const chain = el("div", "chain");
  chain.append(el("span", "", M(r.op)), el("span", "", heads[{a: 1, b: 2, mul: 3}[r.column]]));
  host.append(chain, el("pre", "call", `table {"op":"${r.op}","column":"${r.column}"} → ${r.answer}`));
  if (r.skill && r.skill.role === r.column) host.append(el("p", "sure", M("sure") + ": " + (r.skill.p >= .9995 ? "> 99.9" : (100 * r.skill.p).toFixed(1)) + " %"));
}

const topicHeads = t => t[lang];

function drawAsk() {
  if (!mem.topics.length) return;
  const t = mem.topics[mem.topic], busy = mem.active;
  $("askRun").disabled = busy || !state.ready;
  $("askRun").textContent = M(busy ? "busy" : "run");
  $("memStatus").textContent = L(state.ready ? "live" : "warm");
  $("memStatus").classList.toggle("live", state.ready);
  $("askTopics").querySelectorAll("button").forEach((b, i) => {
    b.textContent = mem.topics[i][lang][0];
    b.classList.toggle("on", i === mem.topic);
    b.setAttribute("aria-pressed", i === mem.topic);
    b.disabled = busy;
  });
  const out = $("askOut");
  out.replaceChildren();
  $("askTime").textContent = mem.result ? Math.round(mem.ms) + " ms" : "";
  if (mem.result) {
    reply(out, mem.result, topicHeads(t), mem.ms, mem.asked);
    if (mem.result.blocked) offer(out, mem.result);
  }
  else if (busy) out.append(el("span", "spin"), el("h3", "", M("busy")));
  else if (mem.error) out.append(el("b", "fail-tag", mem.error));
  else out.append(el("h3", "", M("ready")), el("p", "", M("readyNote")));
  mark($("askTable"), mem.result);
}

function clearAsk() { mem.result = null; mem.error = ""; drawAsk(); }

function showTopic(i, rows) {
  mem.topic = i;
  const t = mem.topics[i];
  sheet($("askTable"), topicHeads(t), rows || t.rows, clearAsk);
  const chips = $("askChips");
  chips.replaceChildren();
  // The visitor's language first; both are always there.
  const own = lang === "ru" ? "ru" : "en";
  for (const [l, q, want] of [...t.ask].sort((x, y) => (y[0] === own) - (x[0] === own) || (y[2] !== null) - (x[2] !== null))) {
    const b = el("button", want ? "" : "off", q);
    b.type = "button"; b.lang = l;
    b.onclick = () => { $("askText").value = q; ask(); };
    chips.append(b);
  }
  $("askTaught").textContent = M("taught") + ": “" + t.taught + "”";
  clearAsk();
}

async function ask(e) {
  if (e) e.preventDefault();
  const q = $("askText").value.trim(), form = $("askForm");
  if (mem.active || !state.ready || !q || !form.reportValidity()) return;
  mem.active = true; mem.result = null; mem.error = ""; mem.asked = q; drawAsk();
  try {
    const r = await post("api/table", {topic: mem.topics[mem.topic].id, question: q, rows: readRows($("askTable"))});
    mem.result = r; mem.ms = r.seconds * 1000;
  } catch (err) { mem.error = err.message; }
  mem.active = false; drawAsk();
}

// ---- teaching

const teachSchema = () => {
  const s = {en: {}, ru: {}};
  $("teachNames").querySelectorAll("input").forEach(i => { s[i.dataset.l2][i.dataset.k] = i.value.trim(); });
  return s;
};
const teachHeads = () => {
  const s = teachSchema()[lang === "ru" ? "ru" : "en"];
  return [s.entity, s.a, s.b, s.mul];
};

function setLesson(i) {
  const T = mem.teach, p = LESSONS[i];
  Object.assign(T, {preset: i, stage: 0, busy: false, error: "", preview: null, token: null, reply: null});
  const box = $("teachNames");
  box.replaceChildren(el("span"), el("b", "", "English"), el("b", "", "Русский"));
  ["entity", "a", "b", "mul"].forEach((k, n) => {
    box.append(el("label", "", M(k)));
    for (const l of ["en", "ru"]) {
      const input = el("input");
      input.value = p[l][n]; input.dataset.l2 = l; input.dataset.k = k; input.required = true; input.maxLength = 48; input.lang = l;
      input.setAttribute("aria-label", M(k) + " · " + (l === "en" ? "English" : "Русский"));
      input.oninput = resetTeach;
      box.append(input);
    }
  });
  $("teachAsk").value = p.ask; $("teachAgain").value = p.again;
  sheet($("teachTable"), [p.en[0], p.en[1], p.en[2], p.en[3]], p.rows, resetTeach);
  sheet($("teachFresh"), [p.en[0], p.en[1], p.en[2], p.en[3]], p.next, () => { T.reply = null; drawTeach(); });
  drawTeach();
}
function resetTeach() { Object.assign(mem.teach, {stage: 0, error: "", preview: null, token: null, reply: null}); drawTeach(); }

function drawTeach() {
  const T = mem.teach, heads = teachHeads();
  for (const id of ["teachTable", "teachFresh"]) $(id).querySelectorAll("th").forEach((th, i) => { th.textContent = heads[i]; });
  $("teachPresets").querySelectorAll("button").forEach((b, i) => {
    b.textContent = LESSONS[i][lang === "ru" ? "ru" : "en"][0]; b.classList.toggle("on", i === T.preset); b.disabled = T.busy; b.setAttribute("aria-pressed", i === T.preset);
  });
  $("teachCheck").disabled = T.busy || !state.ready;
  $("teachCheck").textContent = M(T.busy && T.stage === 0 ? "busy" : "check");
  const out = $("teachOut");
  out.replaceChildren();
  if (T.error) out.append(el("p", "chat-error", T.error));
  if (T.preview) {
    if (T.preview.blocked) out.append(el("b", "miss", M("refused")), el("p", "", why(T.preview)));
    else out.append(el("small", "muted", M("understood")), el("strong", "", M(T.preview.op) + " · " + heads[{a: 1, b: 2, mul: 3}[T.preview.column]] + " = " + shown(T.preview)));
  }
  mark($("teachTable"), T.preview);
  $("teachLearn").hidden = !T.preview || T.preview.blocked || T.stage >= 2;
  $("teachLearn").disabled = T.busy;
  $("teachLearn").textContent = M(T.busy && T.stage === 1 ? "busy" : "fine");
  $("teachStored").textContent = T.stage >= 2 ? "✓ " + M("stored") + " " + group(Math.max(0, T.bytes)) + " B" : "";
  $("teachLast").classList.toggle("locked", T.stage < 2);
  $("teachRun").disabled = T.busy || T.stage < 2;
  $("teachRun").textContent = M(T.busy && T.stage >= 2 ? "busy" : "again");
  const last = $("teachReply");
  last.replaceChildren();
  if (T.reply) reply(last, T.reply, heads, 0, "");
  mark($("teachFresh"), T.reply);
}

async function teachStep(step, body, done) {
  const T = mem.teach;
  if (T.busy || !state.ready) return;
  T.busy = true; T.error = ""; drawTeach();
  try { done(await post("api/teach", {step, ...body})); } catch (err) { T.error = err.message; }
  T.busy = false; drawTeach();
}

function initMemory() {
  $("askForm").onsubmit = ask;
  $("askText").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey) ask(e); };
  $("askShuffle").onclick = () => {
    const t = mem.topics[mem.topic], f = () => .5 + Math.random();
    showTopic(mem.topic, t.rows.map(([id, a, b]) => [id, Math.max(1, Math.round(a * f())), Math.max(1, Math.round(b * f()))]));
  };
  LESSONS.forEach((_, i) => { const b = el("button"); b.type = "button"; b.onclick = () => setLesson(i); $("teachPresets").append(b); });
  const T = mem.teach;
  $("teachForm").onsubmit = e => {
    e.preventDefault();
    T.stage = 0; T.preview = null; T.reply = null;
    teachStep("preview", {schema: teachSchema(), question: $("teachAsk").value, rows: readRows($("teachTable"))}, r => { T.preview = r; if (!r.blocked) T.stage = 1; });
  };
  $("teachAsk").oninput = resetTeach;
  $("teachLearn").onclick = () => teachStep("learn", {schema: teachSchema(), question: $("teachAsk").value, rows: readRows($("teachTable")),
    op: T.preview.op, column: T.preview.column, answer: T.preview.answer, token: T.token}, r => { T.token = r.token; T.bytes = r.bytes; T.stage = 2; });
  $("teachRun").onclick = () => { T.reply = null; teachStep("ask", {token: T.token, question: $("teachAgain").value, rows: readRows($("teachFresh"))}, r => { T.reply = r; }); };
  setLesson(0);
  fetch("topics.json").then(r => r.json()).then(d => {
    mem.topics = d.topics;
    mem.topics.forEach((_, i) => { const b = el("button"); b.type = "button"; b.onclick = () => { $("askText").value = ""; showTopic(i); }; $("askTopics").append(b); });
    showTopic(0);
  });
}

function updateMemory() {
  document.querySelectorAll("[data-m]").forEach(e => { e.textContent = M(e.dataset.m); });
  $("askText").placeholder = M("question");
  $("teachNames").querySelectorAll("label").forEach((l, i) => { l.textContent = M(["entity", "a", "b", "mul"][i]); });
  if (mem.topics.length) {
    const rows = readRows($("askTable")).map(r => [r.id, r.a, r.b]), {result, ms, asked} = mem;
    showTopic(mem.topic, rows);
    Object.assign(mem, {result, ms, asked});
    drawAsk();
  }
  drawTeach();
}
