"use strict";
// node --test crates/cortiq-server/static/live.test.cjs (no server or media permissions)
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");
const file = name => readFileSync(__dirname + "/" + name, "utf8");
const locales = JSON.parse(file("i18n.json"));

function worklet(sampleRate) {
  const events = [];
  let capture;
  vm.runInNewContext(file("live-capture.js"), {
    AudioWorkletProcessor: class { port = { postMessage: message => events.push(message) }; },
    sampleRate, registerProcessor(name, Capture) { capture = new Capture(); },
  });
  function feed(seconds, signal, reply = 0) {
    const samples = Math.round(seconds * sampleRate);
    for (let i = 0; i < samples; i += 128) {
      const mic = new Float32Array(Math.min(128, samples - i));
      for (let j = 0; j < mic.length; j++) mic[j] = typeof signal === "number" ? signal : signal(i + j);
      capture.process([[mic], reply ? [new Float32Array(mic.length).fill(reply)] : []]);
    }
  }
  return { events, feed };
}

test("capture preserves the integer sample clock, packet boundaries and PCM16 byte order", () => {
  for (const rate of [16000, 44100, 48000, 96000]) {
    const { events, feed } = worklet(rate);
    feed(.5, .25);
    feed(.5, -.5);
    assert.equal(events.length, 10);
    events.forEach(({ pcm }, i) => {
      assert.equal(pcm.byteLength, 3200);
      const samples = new DataView(pcm);
      for (let j = 128; j < 3200; j += 2) assert.equal(samples.getInt16(j, true), i < 5 ? 8192 : -16384);
    });
  }
  const { events, feed } = worklet(48000);
  feed(.1, i => Math.sin(i * Math.PI / 2)); // 12 kHz would alias to 4 kHz
  const samples = new DataView(events[0].pcm);
  for (let j = 128; j < 3200; j += 2) assert.ok(Math.abs(samples.getInt16(j, true)) < 100);
});

test("barge-in requires sustained voice during audible playback, not clicks, silence or a queued reply", () => {
  const { events, feed } = worklet(48000);
  feed(1, .25); // ordinary speech with no playback
  feed(.2, 0, .2);
  feed(.2, i => +(i === 10), .2);
  feed(.4, .01, .2); // quiet residual echo
  feed(.14, .2, .2);
  feed(.02, .2); // a pause; never fire on a silent output window
  assert.ok(!events.some(x => x.interrupt));
  feed(.4, .2, .2);
  assert.equal(events.filter(x => x.interrupt).length, 1);
});

function stream() {
  const track = { stop() { this.stopped = true; } };
  return { track, getTracks: () => [track], getAudioTracks: () => [track], getVideoTracks: () => [track] };
}

function page(protocol = "https:") {
  class Elem {
    dataset = {}; classList = { toggle() {} }; children = []; textContent = ""; handlers = {};
    readyState = 2; videoWidth = 640; videoHeight = 480;
    setAttribute(k, v) { this[k] = v; }
    append(...items) {
      for (const item of items) typeof item === "string" ? this.textContent += item : this.children.push(item);
    }
    replaceChildren(...items) { this.children = items; }
    addEventListener(name, fn) { this.handlers[name] = fn; }
    showModal() { this.open = true; }
    close() { this.open = false; this.handlers.close(); }
    play() {} focus() {}
    getContext() { return { drawImage() {} }; }
    toDataURL(type) { return "data:" + type + ";base64,YWJj"; }
  }
  const elements = {}, $ = id => elements[id] ??= new Elem();
  const env = { now: 0, requests: [], streams: [], sources: [], packets: [], stores: [] };
  const storage = { getItem() {}, setItem(k, v) { env.stores.push([k, v]); } };
  const document = Object.assign(new Elem(), {
    getElementById: $, querySelectorAll: () => [], createElement: () => new Elem(), documentElement: new Elem(),
  });
  const window = Object.assign(new Elem(), { isSecureContext: true, localStorage: storage, sessionStorage: storage,
    matchMedia: () => new Elem() });
  const navigator = { mediaDevices: { async getUserMedia(request) {
    env.requests.push(request);
    const result = stream();
    env.streams.push(result);
    return result;
  } } };
  class AudioContext {
    currentTime = 1;
    audioWorklet = { addModule(path) { assert.equal(path, "/assets/live-capture.js"); } };
    constructor() { env.context = this; }
    resume() {}
    async close() { this.closed = true; }
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    createBuffer(channels, count, rate) {
      assert.equal(channels, 1);
      assert.equal(rate, 24000);
      const samples = new Float32Array(count);
      return { samples, getChannelData: () => samples, duration: count / rate };
    }
    createBufferSource() {
      const node = { connect() {}, disconnect() { this.disconnected = true; },
        start(time) { this.at = time; }, stop() { this.stopped = true; } };
      env.sources.push(node);
      return node;
    }
  }
  class AudioWorkletNode {
    port = { close() {} };
    constructor(ctx, name, options) {
      assert.equal(options.numberOfInputs, 2);
      assert.equal(options.channelCount, 1);
      env.node = this;
    }
    connect() {} disconnect() {}
  }
  class WebSocket {
    bufferedAmount = 0;
    constructor(url) { env.ws = this; env.url = String(url); }
    send(data) { env.packets.push(typeof data === "string" ? JSON.parse(data) : data); }
    close() { this.closed = true; }
  }
  const context = vm.createContext({ window, document, navigator, AudioContext, AudioWorkletNode, WebSocket, URL, locales,
    location: { protocol, origin: protocol + "//localhost:8123" }, performance: { now: () => env.now }, setTimeout() {}, clearTimeout() {} });
  const run = js => vm.runInContext(js, context);
  const app = file("app.js");
  run(file("studio.js"));
  run(file("live.js"));
  run(app.slice(0, app.lastIndexOf("\n(async () => {")));
  run('texts = locales; info = {capabilities: {}, model: {id: "Mini"}}; liveChat.wire(); studio.draw()');
  const click = id => $(id).handlers.click();
  const message = (type, body) => env.ws.onmessage({ data: JSON.stringify({ type, ...body }) });
  const pcm = new Uint8Array([0x00, 0x80, 0x00, 0x40]).buffer;
  const input = () => env.node.port.onmessage({ data: { pcm, level: .02 } });
  const output = () => env.ws.onmessage({ data: pcm });
  const open = () => { run("info.capabilities.live_duplex = true; studio.draw()"); click("chat-live"); };
  async function begin() { open(); await click("call-start"); message("ready"); }
  return { $, run, click, env, message, pcm, input, output, open, begin, navigator, document, window };
}

test("capability and explicit consent gate a same-origin call; nothing sent before ready", async () => {
  for (const protocol of ["https:", "http:"]) {
    const { $, open, env, click, output, input, message, run } = page(protocol);
    assert.equal($("chat-live").hidden, true);
    click("chat-live");
    await click("call-start");
    assert.equal(env.context, undefined);
    open();
    assert.equal($("chat-live").hidden, false);
    assert.equal(env.requests.length, 0);
    await click("call-start");
    assert.equal(env.url, (protocol === "https:" ? "wss:" : "ws:") + "//localhost:8123/v1/realtime");
    assert.equal(env.ws.binaryType, "arraybuffer");
    assert.deepEqual(JSON.parse(JSON.stringify(env.requests)), [
      { audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }, video: false },
    ]);
    output();
    await click("call-camera");
    assert.equal(env.requests.length, 1);
    assert.equal(env.node, undefined);
    assert.equal(env.sources.length, 0);
    message("ready");
    input();
    assert.equal(env.packets.length, 1);
    click("call-stop");
    assert.ok(env.context.closed && env.ws.closed && env.streams[0].track.stopped);
    run("abort = {}; studio.draw()");
    assert.equal($("chat-live").disabled, true);
  }
});

test("duplex playback runs on the audio clock; interrupts cut all sources and exclude stale packets", async () => {
  const { $, env, begin, click, message, input, output, pcm, run } = page();
  await begin();
  message("unit", { speaking: true, text: "hi <b>" });
  output(); input(); output();
  message("unit", { text: "!", end_of_turn: true });
  assert.equal($("call-lines").children[0].textContent, "hi <b>!");
  assert.equal(env.packets[0], pcm);
  const [first, second] = env.sources;
  assert.equal(second.at, first.at + first.buffer.duration);
  assert.deepEqual([...first.buffer.samples], [-1, .5]);
  click("call-cut");
  click("call-cut");
  assert.ok(env.sources.every(x => x.stopped && x.disconnected));
  assert.deepEqual(env.packets.slice(1), [{ type: "interrupt" }]);
  output(); input();
  assert.equal(env.packets[2], pcm);
  assert.equal(env.sources.length, 2);
  message("interrupted");
  output();
  assert.equal(env.sources[2].at, first.at);
  env.node.port.onmessage({ data: { interrupt: true } });
  assert.ok(env.sources[2].stopped);
  assert.deepEqual(env.packets[3], { type: "interrupt" });
  message("interrupted");
  output(); output();
  message("interrupted"); // independent server-side barge-in
  assert.ok(env.sources.every(x => x.stopped && x.disconnected));
  message("unit", { text: "next turn" });
  assert.equal($("call-lines").children.length, 2);
  env.ws.onclose();
  assert.equal($("call-lines").children.length, 0);
  assert.equal(run("chat.length"), 0);
  assert.deepEqual(env.stores, []);
});

test("camera is independent, capped to one JPEG per second and released when the tab hides", async () => {
  const { $, env, begin, click, input, pcm, document } = page();
  await begin();
  await click("call-camera");
  assert.equal(env.requests[1].audio, false);
  input(); input();
  await click("call-camera");
  assert.ok(env.streams[1].track.stopped);
  input();
  assert.deepEqual(env.packets.slice(-2), [{ type: "camera_off" }, pcm]);
  await click("call-camera");
  env.now = 999; input();
  env.now = 1000; input();
  const frame = { type: "frame", data: "YWJj" };
  assert.deepEqual(env.packets.filter(x => x.type === "frame"), [frame, frame]);
  document.hidden = true;
  document.handlers.visibilitychange();
  assert.ok(env.streams.every(x => x.track.stopped));
  assert.equal($("call-preview").srcObject, null);
  assert.equal($("call").open, false);
});

test("a camera track ending clears the pending JPEG before more audio, without ending the call", async () => {
  const { env, begin, click, input, pcm } = page();
  await begin();
  await click("call-camera");
  input();
  env.streams[1].track.onended();
  env.now = 1000;
  input();
  assert.deepEqual(env.packets, [pcm, { type: "frame", data: "YWJj" }, { type: "camera_off" }, pcm]);
});

test("late permission grants and socket events cannot cross session boundaries", async () => {
  for (const camera of [false, true]) {
    const { $, begin, open, click, env, navigator } = page();
    if (camera) await begin();
    else open();
    const late = stream();
    let release;
    navigator.mediaDevices.getUserMedia = () => new Promise(resolve => { release = resolve; });
    const pending = click(camera ? "call-camera" : "call-start");
    await new Promise(resolve => setImmediate(resolve));
    const message = env.ws?.onmessage;
    click("call-stop");
    release(late);
    await pending;
    assert.ok(late.track.stopped);
    if (camera) message({ data: new ArrayBuffer(2) });
    else assert.equal(env.ws, undefined);
    assert.equal(env.sources.length, 0);
    assert.equal($("call-preview").srcObject, null);
  }
});

test("permission, transport and model errors release devices, clear replies and allow retry", async () => {
  const { $, env, open, click, message, navigator } = page();
  const grant = navigator.mediaDevices.getUserMedia;
  navigator.mediaDevices.getUserMedia = () => Promise.reject(new Error("denied"));
  open(); await click("call-start");
  assert.ok(env.context.closed);
  assert.equal($("call-error").textContent, locales.en["mic.denied"]);
  navigator.mediaDevices.getUserMedia = grant;
  await click("call-start");
  message("ready");
  message("unit", { text: "transient" });
  message("error", { message: "busy" });
  assert.equal($("call-lines").children.length, 0);
  assert.equal($("call-error").textContent, "busy");
  assert.ok(env.context.closed && env.ws.closed && env.streams[0].track.stopped);
});

test("speech and capture backlogs have distinct localized retry messages", async () => {
  for (const [stage, key] of [["Speech synthesis", "speechLag"], ["Audio processing", "inputLag"]]) {
    const { $, begin, message } = page();
    await begin();
    message("error", { message: stage + " fell behind real time" });
    assert.equal($("call-error").textContent, locales.en["live." + key]);
    assert.equal($("call-start").hidden, false);
  }
});
