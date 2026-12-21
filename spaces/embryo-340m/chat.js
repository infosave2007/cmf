"use strict";

// Every message goes to the model alone: unrelated earlier turns often pull a
// small model off the question. A follow-up carries the one answered pair the
// person picked with the button under it.
const chat = { link: null, active: null };
const chatLabels = {
  pending: ["Waiting for the model…", "Жду ответа модели…", "等待模型回复…"],
  composing: ["Generating…", "Формирую ответ…", "正在生成…"],
  follow: ["Follow up", "Продолжить", "继续追问"],
  linked: ["Follow-up to", "Продолжение", "追问"],
  unlink: ["Ask separately", "Спросить отдельно", "单独提问"],
  partial: ["No complete answer. Try a shorter question.", "Нет полного ответа. Попробуйте более короткий вопрос.", "回复不完整，请尝试更短的问题。"],
  tool: ["The model proposed a tool. Chat did not run it.", "Модель предложила инструмент. В чате он не запускался.", "模型提议调用工具。对话中未执行。"],
  tooLong: ["The message exceeds 1,500 characters.", "Сообщение длиннее 1500 символов.", "消息超过 1500 个字符。"],
};
const chatLabel = key => chatLabels[key][{en:0, ru:1, zh:2}[lang]];

// Three messages of at most 1,500 characters fit within both limits of app.py.
function chatRequest(text, pair = null) {
  return {messages:[...(pair || []), {role:"user", content:text.trim()}], stream:true, max_tokens:320};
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

function linkChat(pair) {
  chat.link = pair;
  const line = $("chatLink");
  line.hidden = !pair;
  line.replaceChildren();
  if (!pair) return;
  const off = el("button", "", "×");
  off.type = "button";
  off.title = chatLabel("unlink");
  off.setAttribute("aria-label", chatLabel("unlink"));
  off.onclick = () => { linkChat(null); $("input").focus(); };
  line.append(el("span", "", chatLabel("linked") + ": " + pair[0].content), off);
}

function drawEmptyLog() {
  linkChat(chat.link);
  if (!$("log").childElementCount || $("log").querySelector(".empty")) {
    $("log").replaceChildren(el("div", "empty", t("chatEmpty")));
  }
  chatControls();
}

function resetChat() {
  chat.active?.abort();
  chat.active = null;
  chat.link = null;
  $("log").replaceChildren();
  drawEmptyLog();
}

async function sendChat(text, fromInput = false) {
  if (chat.active || !state.ready || !text.trim() || [...text.trim()].length > 1500) return;
  const controller = new AbortController();
  chat.active = controller;
  // The example buttons always ask on their own.
  const pair = fromInput ? chat.link : null;
  const payload = chatRequest(text, pair);
  linkChat(null);
  if (fromInput) $("input").value = "";
  chatControls();
  $("log").querySelector(".empty")?.remove();
  const box = el("div", "msg bot");
  const body = el("div", "chat-text", chatLabel("pending"));
  const meta = el("div", "meta");
  if (pair) meta.append(el("span", "", chatLabel("linked") + ": " + pair[0].content));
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
      box.append(el("div", "chat-error", chatLabel(result.issue)));
    }
    const ms = performance.now() - t0;
    meta.append(el("span", "", fmtMs(ms) + (result.tokens ? " · " + Math.round(result.tokens*1000/ms) + " tok/s" : "")));
    if (!result.issue) {
      const next = el("button", "", chatLabel("follow"));
      next.type = "button";
      next.onclick = () => {
        linkChat([payload.messages.at(-1), {role:"assistant", content:result.answer}]);
        $("input").focus();
      };
      meta.append(next);
    }
  } catch (error) {
    if (chat.active !== controller) return;
    body.textContent = t("failed") + ".";
    if (fromInput && !$("input").value) {
      $("input").value = text;
      linkChat(pair);
    }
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
