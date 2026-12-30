"use strict";
// node --test crates/cortiq-server/static/spoken.test.cjs (Node 20+, no server)
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolveObjectURL } = require("node:buffer");
const { test } = require("node:test");
const vm = require("node:vm");

const source = readFileSync(__dirname + "/app.js", "utf8");
const locales = JSON.parse(readFileSync(__dirname + "/i18n.json", "utf8"));
const wav = Buffer.alloc(46);
wav.write("RIFF");
wav.write("WAVE", 8);
const result = { choices: [{ message: { content: "Hi", audio: { data: wav.toString("base64") } },
  finish_reason: "stop" }], usage: { completion_tokens: 2, total_tokens: 40 } };

function page(fetch) {
  const fields = {}, values = {};
  const storage = { getItem: (key) => values[key], setItem: (key, value) => { values[key] = value; } };
  const context = vm.createContext({
    AbortController, Blob, DOMException, URL, atob, performance, fetch, TextDecoderStream,
    FileReader: class {
      async readAsDataURL(blob) {
        this.result = `data:${blob.type};base64,${Buffer.from(await blob.arrayBuffer()).toString("base64")}`;
        this.onload();
      }
    },
    requestAnimationFrame: () => 1, cancelAnimationFrame() {},
    window: { localStorage: storage, sessionStorage: storage, scrollTo() {}, matchMedia: () => ({ addEventListener() {} }) },
    document: { documentElement: { dataset: {} }, getElementById: (id) => fields[id] ??= { value: "" } },
    studio: { tools: () => ["example"] },
  });
  const run = (js) => vm.runInContext(js, context);
  // Load the actual chat handlers, without the dashboard's startup/polling loop.
  run(source.slice(0, source.lastIndexOf("\n(async () => {")));
  run(`
    info = { capabilities: { spoken_replies: true }, connection: { model_id: "Mini", max_output_tokens: 50 } };
    chat = [{ role: "user", content: "Hello" }];
    $("set-thinking").value = "on";
    abort = new AbortController();
    drawChat = poll = () => {};
  `);
  return { run, values, request: () => JSON.parse(run("JSON.stringify(requestBody())")) };
}

test("spoken replies require both the model and an explicit opt-in", async () => {
  const { run, request } = page(() => new Response('data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n'));
  assert.equal(request().stream, true);
  run('$("chat-spoken").checked = true');
  assert.deepEqual(request(), { model: "Mini", messages: [{ role: "user", content: "Hello" }], max_tokens: 50,
    stream: false, modalities: ["text", "audio"], audio: { voice: "default", format: "wav" }, enable_thinking: false });
  run("info.capabilities.spoken_replies = false");
  assert.equal(request().stream, true);
  assert.equal(request().enable_thinking, true);
  assert.equal(request().audio, undefined);
  assert.deepEqual(request().tools, ["example"]);
  assert.equal((await run("answer()")).content, "ok");
});

test("the WAV lives only in a blob; a new request carries just the assistant text", async () => {
  const { run, request, values } = page(() => Response.json(result));
  const reply = await run('$("chat-spoken").checked = true; answer()');
  assert.equal(reply.stats.tokens, 2);
  assert.equal(reply.stats.held, 40);
  const url = run("saveChat(); replyAudio.get(chat[1])");
  assert.deepEqual(Buffer.from(await resolveObjectURL(url).arrayBuffer()), wav);
  assert.doesNotMatch(JSON.stringify(values), /UklGR|blob:|input_audio/);
  assert.deepEqual(request().messages[1], { role: "assistant", content: "Hi" });
  run("forgetAudio(chat.pop())");
  assert.equal(resolveObjectURL(url), undefined);
});

test("abort, missing audio and HTTP errors do not produce a player", async () => {
  for (const [response, stop, error] of [
    [Response.json(result), true, undefined],
    [Response.json({ choices: [{ message: { content: "No voice" } }] }), false, "chat.noVoice"],
    [Response.json({ error: { message: "No pack" } }, { status: 400 }), false, "No pack"],
  ]) {
    const { run } = page(() => response);
    const pending = run('$("chat-spoken").checked = true; answer()');
    if (stop) run("abort.abort()");
    const reply = await pending;
    assert.equal(Boolean(reply.stopped), stop);
    assert.equal(reply.error, error);
    assert.equal(run("replyAudio.get(chat[1])"), null);
  }
});

test("voice controls and errors are localized", () => {
  for (const language of ["en", "ru", "zh"]) {
    for (const key of ["spoken", "spokenHelp", "speaking", "noVoice", "attachMedia"]) assert.ok(locales[language]["chat." + key]);
  }
});

test("native microphone and picture use inline OpenAI media, not installed generators", async () => {
  const { run, request } = page((path) => {
    assert.equal(path, "/v1/cortiq/media");
    return Response.json({ makers: [{ kind: "transcript", inputs: [] }, { kind: "speech", inputs: [] }] });
  });
  run(readFileSync(__dirname + "/viewers.js", "utf8"));
  run(readFileSync(__dirname + "/studio.js", "utf8"));
  run(`
    info.capabilities = {vision:true, hearing:true, tools:true, spoken_replies:true};
    info.model = {params: 36e9};
    $("set-system").value = "Answer concisely";
    $("set-thinking").value = "";
    drawFiles = fit = reply = () => {};
    abort = null;
    chat = [];
    class OfflineAudioContext {
      async decodeAudioData() {
        return {duration:1, length:16000, numberOfChannels:1, getChannelData: () => new Float32Array(16000)};
      }
    }
  `);
  await run("studio.load()");
  assert.ok(request().tools.length, "the installed speech tool is normally offered for text chat");
  await run('studio.addSound(new Blob(["clip"]), true)');
  run('files.push({name:"img", url:"data:image/png;base64,AA=="}); ask("Describe both")');
  const body = request();
  assert.equal(body.stream, true);
  assert.equal(body.enable_thinking, false);
  assert.equal(body.tools, undefined);
  assert.deepEqual(body.messages[0], {role: "system", content: "Answer concisely"});
  const parts = body.messages[1].content;
  assert.deepEqual(parts[0], {type: "image_url", image_url: {url: "data:image/png;base64,AA=="}});
  assert.equal(parts[1].type, "input_audio");
  assert.equal(parts[1].input_audio.format, "wav");
  const bytes = Buffer.from(parts[1].input_audio.data, "base64");
  assert.equal(bytes.toString("ascii", 0, 4), "RIFF");
  assert.equal(bytes.readUInt32LE(24), 16000);
  assert.equal(bytes.readUInt16LE(22), 1);
  assert.equal(bytes.readUInt16LE(34), 16);
  assert.deepEqual(parts[2], {type: "text", text: "Describe both"});
  run('keep("set-tools", "on"); $("set-thinking").value = "on"; $("chat-spoken").checked = true');
  const spoken = request();
  assert.deepEqual(spoken.messages, body.messages);
  assert.equal(spoken.stream, false);
  assert.equal(spoken.enable_thinking, false);
  assert.equal(spoken.tools, undefined);
  run("URL.revokeObjectURL(chat[0].sounds[0].url)");
});

test("switching from Studio to a native chat inlines generated attachments", async () => {
  const { run, request } = page((url) => {
    const audio = url.endsWith(".wav");
    return new Response(audio ? wav : Buffer.from([0]), {headers: {"Content-Type": audio ? "audio/wav" : "image/png"}});
  });
  run(readFileSync(__dirname + "/studio.js", "utf8"));
  await run(`
    info.capabilities = {vision:true, hearing:true};
    document.querySelector = () => null;
    $("input").focus = drawFiles = fit = reply = () => {};
    abort = null;
    chat = [];
    files = [
      {url:"/v1/cortiq/media/files/a/result.png",ref:{job:"a",file:"result.png"}},
      {url:"/v1/cortiq/media/files/b/result.wav",sound:true,data:{job:"b",file:"result.wav"}}
    ];
    studio.pick("")
  `);
  run('ask("Describe both")');
  const parts = request().messages[0].content;
  assert.equal(parts[0].image_url.url, "data:image/png;base64,AA==");
  assert.equal(parts[1].input_audio.data, wav.toString("base64"));
});
