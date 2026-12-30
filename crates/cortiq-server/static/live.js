"use strict";

// A conversation is one socket and one open dialog. Never put its data
// in chat, URLs, local storage or the export. Permissions are asynchronous:
// a callback from a previous conversation must never revive it.
const liveChat = (() => {
  let current = null;
  const allowed = () => info?.capabilities?.live_duplex === true && !$("chat-live").hidden && !$("chat-live").disabled;

  function status(s) {
    const text = t(!s.ready ? "live.wait" : s.pending ? "live.cutting" :
      s.sources.size ? "live.talking" : s.speaking ? "live.replying" : "live.listening");
    if ($("call-state").textContent !== text) $("call-state").textContent = text;
    $("call-cut").disabled = !s.ready || s.pending;
    $("call-camera").disabled = !s.ready;
  }

  function notice(text = "") {
    $("call-error").textContent = text;
    $("call-error").hidden = !text;
  }

  function release(stream) {
    for (const track of stream?.getTracks() || []) {
      track.onended = null;
      track.stop();
    }
  }

  function cameraOff(s) {
    const camera = s.camera;
    s.camera = null;
    release(camera?.stream);
    $("call-preview").srcObject = null;
    $("call-preview").hidden = true;
    $("call-camera").setAttribute("aria-pressed", "false");
    // Flush the server's pending JPEG before the next microphone packet.
    if (camera && current === s) {
      try { s.ws.send(JSON.stringify({ type: "camera_off" })); }
      catch { stop(t("live.closed")); }
    }
  }

  async function cameraToggle() {
    const s = current;
    if (!s?.ready) return;
    notice();
    if (s.camera) { cameraOff(s); return; }
    const c = s.camera = {};
    $("call-camera").setAttribute("aria-pressed", "true");
    try {
      c.stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: "user",
        width: { ideal: 640 }, height: { ideal: 480 } } });
      if (s.camera !== c) { release(c.stream); return; }
      c.stream.getVideoTracks()[0].onended = () => { if (s.camera === c) cameraOff(s); };
      const video = $("call-preview");
      video.srcObject = c.stream;
      video.hidden = false;
      await video.play();
      if (s.camera === c) c.canvas = document.createElement("canvas");
    } catch {
      if (s.camera === c) { cameraOff(s); notice(t("live.noCamera")); }
    }
  }

  // Send at most one frame per second, even across camera toggles. Drop
  // pictures before letting a busy network delay microphone packets.
  function frame(s) {
    const canvas = s.camera?.canvas, video = $("call-preview");
    if (!canvas || video.readyState < 2 || performance.now() < s.nextFrame || s.ws.bufferedAmount > 8192) return;
    try {
      const w = video.videoWidth, h = video.videoHeight, scale = Math.min(1, 384 / Math.max(w, h));
      canvas.width = Math.round(w * scale);
      canvas.height = Math.round(h * scale);
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      const jpeg = canvas.toDataURL("image/jpeg", .72);
      if (!jpeg.startsWith("data:image/jpeg;base64,")) throw new Error();
      s.ws.send(JSON.stringify({ type: "frame", data: jpeg.split(",")[1] }));
      s.nextFrame = performance.now() + 1000;
    } catch { cameraOff(s); notice(t("live.noCamera")); }
  }

  function silence(s) {
    for (const source of s.sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    s.sources.clear();
    s.next = 0;
    s.speaking = false;
    s.line = null;
  }

  function stop(error = "") {
    const s = current;
    current = null;
    if (s) {
      clearTimeout(s.timeout);
      silence(s);
      cameraOff(s);
      release(s.mic);
      s.input?.disconnect();
      if (s.capture) {
        s.capture.port.onmessage = s.capture.onprocessorerror = null;
        s.capture.port.close();
        s.capture.disconnect();
      }
      if (s.ws) {
        s.ws.onmessage = s.ws.onclose = s.ws.onerror = null;
        s.ws.close();
      }
      if (s.audio) s.audio.close().catch(() => {});
    }
    $("call-panel").hidden = $("call-stop").hidden = $("call-camera").hidden = $("call-cut").hidden = true;
    $("call-start").hidden = $("call-close").hidden = false;
    $("call-state").textContent = "";
    $("call-level").value = 0;
    $("call-lines").replaceChildren();
    notice(error);
  }

  function close() {
    if (current || $("call").open) stop();
    if ($("call").open) $("call").close();
  }

  function interrupt() {
    const s = current;
    if (!s?.ready || s.pending) return;
    // Cut locally first. Ignore in-flight audio and text until the server
    // acknowledges this interrupt. Mic packets continue in both states.
    silence(s);
    s.pending = true;
    status(s);
    try { s.ws.send(JSON.stringify({ type: "interrupt" })); }
    catch { stop(t("live.closed")); }
  }

  function play(s, data) {
    if (!data.byteLength || s.pending) return;
    const ctx = s.audio;
    if (data.byteLength % 2 || data.byteLength > 48000 * 15) throw new Error();
    if (s.next - ctx.currentTime > 15) { stop(t("live.lag")); return; }
    const pcm = new DataView(data), buffer = ctx.createBuffer(1, data.byteLength / 2, 24000);
    const out = buffer.getChannelData(0);
    for (let i = 0; i < out.length; i++) out[i] = pcm.getInt16(i * 2, true) / 32768;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    source.connect(s.capture, 0, 1); // worklet sees the actual playback clock
    source.onended = () => {
      source.disconnect();
      s.sources.delete(source);
      if (current === s) status(s);
    };
    // Small startup cushion only after an underrun. Schedule adjacent
    // chunks on the audio clock, not a JS timer or the end of a turn.
    if (s.next <= ctx.currentTime) s.next = ctx.currentTime + .03;
    source.start(s.next);
    s.next += buffer.duration;
    s.sources.add(source);
    status(s);
  }

  function unit(s, event) {
    if (s.pending) return;
    const lines = $("call-lines");
    if (typeof event.text === "string" && event.text) {
      const follow = lines.scrollHeight - lines.scrollTop - lines.clientHeight < 50;
      if (!s.line || s.line.textContent.length > 16000) {
        s.line = el("p");
        lines.append(s.line);
        if (lines.childElementCount > 64) lines.firstElementChild.remove();
      }
      s.line.append(event.text); // text, not Markdown or HTML
      if (follow) lines.scrollTop = lines.scrollHeight;
    }
    if (event.end_of_turn) s.line = null;
    s.speaking = event.speaking && !event.end_of_turn;
    status(s);
  }

  function listen(s) {
    s.capture = new AudioWorkletNode(s.audio, "cortiq-live-capture", {
      numberOfInputs: 2, channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1],
    });
    s.capture.onprocessorerror = () => { if (current === s) stop(t("live.audio")); };
    s.capture.port.onmessage = ({ data }) => {
      if (current !== s) return;
      if (data.interrupt) {
        if (s.sources.size) interrupt();
        return;
      }
      $("call-level").value = Math.min(1, data.level * 5);
      if (s.ws.bufferedAmount > 256 * 1024) { stop(t("live.lag")); return; }
      try { s.ws.send(data.pcm); }
      catch { stop(t("live.closed")); return; }
      frame(s);
    };
    s.input = s.audio.createMediaStreamSource(s.mic);
    s.input.connect(s.capture);
    s.capture.connect(s.audio.destination); // silent output keeps the worklet running
    s.ready = true;
    status(s);
  }

  function receive(s, data) {
    clearTimeout(s.timeout);
    s.timeout = setTimeout(() => { if (current === s) stop(t("live.closed")); }, 60000);
    if (typeof data !== "string") {
      if (s.ready) play(s, data);
      return;
    }
    const event = JSON.parse(data);
    if (event.type === "error") {
      const message = String(event.message || t("live.closed")).slice(0, 500);
      if (message === "Speech synthesis fell behind real time") stop(t("live.speechLag"));
      else if (message === "Audio processing fell behind real time") stop(t("live.inputLag"));
      else stop(message);
      return;
    }
    if (!s.ready) {
      if (event.type === "ready") listen(s);
      return;
    }
    if (event.type === "unit") unit(s, event);
    if (event.type === "interrupted") {
      silence(s);
      s.pending = false;
      status(s);
    }
  }

  async function start() {
    if (current || !allowed() || !$("call").open || document.hidden) return;
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) { notice(t("mic.insecure")); return; }
    const s = current = { sources: new Set(), next: 0, nextFrame: 0 };
    notice();
    $("call-start").hidden = $("call-close").hidden = true;
    $("call-panel").hidden = $("call-stop").hidden = $("call-camera").hidden = $("call-cut").hidden = false;
    $("call-stop").focus();
    status(s);
    let error = "live.audio";
    try {
      for (const player of document.querySelectorAll("#chat audio, #chat video")) player.pause();
      s.audio = new AudioContext({ latencyHint: "interactive" });
      await Promise.all([s.audio.resume(), s.audio.audioWorklet.addModule("/assets/live-capture.js")]);
      if (current !== s) return;
      error = "mic.denied";
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }, video: false,
      });
      if (current !== s) { release(stream); return; }
      s.mic = stream;
      stream.getAudioTracks()[0].onended = () => { if (current === s) stop(t("mic.denied")); };
      error = "live.closed";
      const url = new URL("/v1/realtime", location.origin);
      url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
      const ws = s.ws = new WebSocket(url);
      ws.binaryType = "arraybuffer";
      ws.onclose = ws.onerror = () => { if (current === s) stop(t("live.closed")); };
      ws.onmessage = ({ data }) => {
        if (current !== s) return;
        try { receive(s, data); }
        catch { stop(t("live.audio")); }
      };
      s.timeout = setTimeout(() => { if (current === s) stop(t("live.closed")); }, 180000);
    } catch { if (current === s) stop(t(error)); }
  }

  function wire() {
    $("chat-live").addEventListener("click", () => { if (allowed()) $("call").showModal(); });
    $("call-start").addEventListener("click", start);
    $("call-stop").addEventListener("click", close);
    $("call-cut").addEventListener("click", interrupt);
    $("call-camera").addEventListener("click", cameraToggle);
    $("call").addEventListener("close", () => { if (!$("call").open) stop(); });
    window.addEventListener("pagehide", close);
    document.addEventListener("visibilitychange", () => { if (document.hidden) close(); });
  }

  return { wire, close };
})();
