"use strict";

// Only complete (user, assistant) pairs are eligible for the next request.
// Keep the latest contiguous pairs within both limits of app.py.
const chat = { turns: [], active: null };
const chatLabels = {
  pending: ["Waiting for the model…", "Жду ответа модели…", "等待模型回复…"],
  composing: ["Generating…", "Формирую ответ…", "正在生成…"],
  history: ["Previous turns sent", "Передано предыдущих пар", "已发送的历史问答对"],
  cut: ["Older turns did not fit.", "Ранние реплики не поместились.", "较早的对话未能放入。"],
  notSaved: ["Not added to context.", "В контекст не добавлено.", "未加入上下文。"],
  partial: ["No complete answer. Try a shorter question.", "Нет полного ответа. Попробуйте более короткий вопрос.", "回复不完整，请尝试更短的问题。"],
  tool: ["The model proposed a tool. Chat did not run it.", "Модель предложила инструмент. В чате он не запускался.", "模型提议调用工具。对话中未执行。"],
  tooLong: ["The message exceeds 1,500 characters.", "Сообщение длиннее 1500 символов.", "消息超过 1500 个字符。"],
};
const chatLabel = key => chatLabels[key][{en:0, ru:1, zh:2}[lang]];

function chatRequest(turns, text) {
  const user = {role:"user", content:text.trim()};
  const messages = [user];
  const payload = {messages, stream:true, max_tokens:320};
  const encoder = new TextEncoder();
  for (const pair of turns.slice(-7).reverse()) {
    messages.unshift(...pair);
    if (encoder.encode(JSON.stringify(payload)).length > 32768) {
      messages.splice(0, 2);
      break;
    }
  }
  return payload;
}

function visibleAnswer(text) {
  // Some runtimes send a separate reasoning_content stream; others use tags.
  const end = text.lastIndexOf("</think>");
  if (end >= 0) text = text.slice(end + 8);
  if (text.includes("<think>")) return "";
  return text.trim();
}

async function readChatStream(reader, update) {
  const decoder = new TextDecoder("utf-8", {fatal:true});
  let buffer = "", text = "", finish = null, ended = false, tool = false, tokens = 0;
  for (;;) {
    const {value, done} = await reader.read();
    buffer += decoder.decode(value, {stream:!done});
    const lines = buffer.split("\n");
    buffer = done ? "" : lines.pop();
    for (const line of lines) {
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      if (payload === "[DONE]") { ended = true; break; }
      const event = JSON.parse(payload);
      if (event.error) throw new Error("Stream error");
      tokens = event.usage?.completion_tokens || tokens;
      const choice = event.choices?.[0];
      if (!choice) continue;
      if (choice.finish_reason) finish = choice.finish_reason;
      const delta = choice.delta || {};
      if (delta.tool_calls?.length) tool = true;
      if (delta.content) text += delta.content;
      if (delta.content || delta.reasoning_content) update(visibleAnswer(text));
    }
    if (done || ended) break;
  }
  const answer = visibleAnswer(text);
  const nonText = tool || finish === "tool_calls" || /<\/?tool_call>/.test(answer);
  let issue = null;
  if (nonText) issue = "tool";
  else if (!ended || finish !== "stop" || !answer || answer === "…") issue = "partial";
  else if ([...answer].length > 1500) issue = "tooLong";
  return {answer, issue, tokens};
}

function chatControls() {
  const busy = !state.ready || !!chat.active;
  const long = [...$("input").value.trim()].length > 1500;
  $("send").disabled = busy || long;
  $("chatWarning").textContent = long ? chatLabel("tooLong") : "";
  $("examples").querySelectorAll("button").forEach(b => { b.disabled = busy; });
}

function drawEmptyLog() {
  if (!$("log").childElementCount || $("log").querySelector(".empty")) {
    $("log").replaceChildren(el("div", "empty", t("chatEmpty")));
  }
  chatControls();
}

function resetChat() {
  chat.active?.abort();
  chat.active = null;
  chat.turns.length = 0;
  $("log").replaceChildren();
  drawEmptyLog();
}

async function sendChat(text, fromInput = false) {
  if (chat.active || !state.ready || !text.trim() || [...text.trim()].length > 1500) return;
  const controller = new AbortController();
  chat.active = controller;
  const payload = chatRequest(chat.turns, text);
  const count = (payload.messages.length - 1) / 2;
  if (fromInput) $("input").value = "";
  chatControls();
  $("log").querySelector(".empty")?.remove();
  const box = el("div", "msg bot");
  const body = el("div", "chat-text", chatLabel("pending"));
  const meta = el("div", "meta", chatLabel("history") + ": " + count + " / " + chat.turns.length +
    (count < chat.turns.length ? " · " + chatLabel("cut") : ""));
  box.append(body, meta);
  $("log").append(el("div", "msg user", text.trim()), box);
  box.scrollIntoView({block:"nearest"});
  const t0 = performance.now();
  try {
    const res = await fetch("api/chat", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(payload), signal:controller.signal,
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const result = await readChatStream(res.body.getReader(), value => {
      if (chat.active === controller) body.textContent = value || chatLabel("composing");
    });
    if (chat.active !== controller) return;
    body.textContent = result.answer;
    if (result.issue) {
      box.append(el("div", "chat-error", chatLabel(result.issue) + " " + chatLabel("notSaved")));
    } else {
      chat.turns.push([payload.messages.at(-1), {role:"assistant", content:result.answer}]);
    }
    const ms = performance.now() - t0;
    meta.append(el("span", "", fmtMs(ms) + (result.tokens ? " · " + Math.round(result.tokens*1000/ms) + " tok/s" : "")));
  } catch (error) {
    if (chat.active !== controller) return;
    body.textContent = t("failed") + ". " + chatLabel("notSaved");
    if (fromInput && !$("input").value) $("input").value = text;
  } finally {
    if (chat.active === controller) {
      chat.active = null;
      chatControls();
      if (!$("chat").hidden) box.scrollIntoView({block:"nearest"});
    }
  }
}

function initChat() {
  $("form").onsubmit = e => {
    e.preventDefault();
    sendChat($("input").value, true);
  };
  $("input").oninput = chatControls;
  $("input").onkeydown = e => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      if (!chat.active && state.ready) $("form").requestSubmit();
    }
  };
  $("reset").onclick = resetChat;
}

if (typeof module !== "undefined") module.exports = {chatRequest, readChatStream};
