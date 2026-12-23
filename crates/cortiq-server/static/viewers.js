"use strict";
// What a browser does not show by itself: a 3-D object of Gaussians
// (.splat, 32 bytes each) and a clip of JPEG frames with PCM sound (.avi).
// Loaded before app.js, whose helpers it calls later.

const viewers = (() => {
  // ── A 3-D object ─────────────────────────────────────────

  const VERTEX = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform usampler2D data;
uniform mat4 view;
uniform vec2 size;
uniform float focal;
in vec2 corner;
in uint which;
out vec2 at;
out vec4 colour;
vec4 bytes(uint v) { return vec4(v & 255u, (v >> 8) & 255u, (v >> 16) & 255u, v >> 24); }
void main() {
  ivec2 p = ivec2(int(which & 1023u) * 2, int(which >> 10));
  uvec4 a = texelFetch(data, p, 0), b = texelFetch(data, p + ivec2(1, 0), 0);
  vec3 c = (view * vec4(uintBitsToFloat(a.xyz), 1.0)).xyz;
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
  float z = -c.z;
  if (z < 0.05) return;
  vec3 s = uintBitsToFloat(uvec3(a.w, b.x, b.y));
  vec4 q = normalize((bytes(b.w) - 128.0) / 128.0);
  float w = q.x, x = q.y, y = q.z, k = q.w;
  mat3 turn = mat3(
    1.0 - 2.0 * (y * y + k * k), 2.0 * (x * y + w * k), 2.0 * (x * k - w * y),
    2.0 * (x * y - w * k), 1.0 - 2.0 * (x * x + k * k), 2.0 * (y * k + w * x),
    2.0 * (x * k + w * y), 2.0 * (y * k - w * x), 1.0 - 2.0 * (x * x + y * y));
  mat3 m = mat3(view) * turn * mat3(s.x, 0.0, 0.0, 0.0, s.y, 0.0, 0.0, 0.0, s.z);
  // The ellipsoid on the screen, in pixels.
  vec3 u = focal / z * (vec3(m[0].x, m[1].x, m[2].x) + c.x / z * vec3(m[0].z, m[1].z, m[2].z));
  vec3 v = focal / z * (vec3(m[0].y, m[1].y, m[2].y) + c.y / z * vec3(m[0].z, m[1].z, m[2].z));
  float uu = dot(u, u) + 0.1, vv = dot(v, v) + 0.1, uv = dot(u, v);
  float mid = 0.5 * (uu + vv), far = length(vec2(0.5 * (uu - vv), uv));
  float one = mid + far, two = max(mid - far, 0.05);
  vec2 way = abs(uv) < 1e-6 ? (uu >= vv ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(vec2(uv, one - uu));
  vec2 major = min(sqrt(2.0 * one), 1024.0) * way, minor = min(sqrt(2.0 * two), 1024.0) * vec2(-way.y, way.x);
  at = corner;
  colour = bytes(b.z) / 255.0;
  vec2 centre = focal * c.xy / z;
  gl_Position = vec4((centre + corner.x * major + corner.y * minor) * 2.0 / size, 0.0, 1.0);
}`;
  const FRAGMENT = `#version 300 es
precision highp float;
in vec2 at;
in vec4 colour;
out vec4 result;
void main() {
  float d = dot(at, at);
  if (d > 4.0) discard;
  float a = exp(-d) * colour.a;
  result = vec4(colour.rgb * a, a);
}`;

  let open = null;       // one object is turned at a time: a browser gives few WebGL contexts

  /** Show the .splat at `url` in `box`, to turn and to come closer. */
  async function object(url, box) {
    if (open) open.close();
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const raw = await r.arrayBuffer(), n = Math.floor(raw.byteLength / 32);
    const canvas = el("canvas", { class: "stage", tabindex: 0, role: "img", "aria-label": t("make.turn") });
    const gl = canvas.getContext("webgl2", { antialias: false, premultipliedAlpha: true });
    if (!gl) throw new Error(t("make.noWebgl"));

    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FRAGMENT));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    gl.useProgram(prog);

    // 1024 Gaussians a row, two texels each: the file as it is.
    const rows = Math.max(1, Math.ceil(n / 1024)), all = new Uint32Array(rows * 1024 * 8);
    all.set(new Uint32Array(raw, 0, n * 8));
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, 2048, rows, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, all);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);

    const corner = gl.getAttribLocation(prog, "corner"), which = gl.getAttribLocation(prog, "which");
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-2, -2, 2, -2, -2, 2, 2, 2]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(corner);
    gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.enableVertexAttribArray(which);
    gl.vertexAttribIPointer(which, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(which, 1);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const place = (name) => gl.getUniformLocation(prog, name);
    const uView = place("view"), uSize = place("size"), uFocal = place("focal");

    // The middle and the reach of the object, without its few stray points.
    const f = new Float32Array(raw, 0, n * 8), step = Math.max(1, Math.floor(n / 20000));
    const side = [0, 1, 2].map((d) => {
      const v = [];
      for (let i = 0; i < n; i += step) v.push(f[i * 8 + d]);
      v.sort((a, b) => a - b);
      return [v[Math.floor(v.length * 0.01)] || 0, v[Math.floor(v.length * 0.99)] || 0];
    });
    const middle = side.map(([a, b]) => (a + b) / 2);
    const reach = Math.max(1e-3, Math.hypot(...side.map(([a, b]) => b - a)) / 2);
    const FOV = (40 * Math.PI) / 180, home = { yaw: 0, pitch: 0.12, far: (reach / Math.sin(FOV / 2)) * 0.95 };
    let cam = { ...home }, turning = !window.matchMedia("(prefers-reduced-motion: reduce)").matches, frame = 0, last = 0, dead = false;

    // Farthest first: 16 bits of the depth, sorted by counting.
    const order = new Uint32Array(n), depth = new Uint16Array(n), counts = new Uint32Array(65537);
    let sorted = null;
    function sort(m) {
      const z = [m[2], m[6], m[10]];
      if (sorted && z[0] * sorted[0] + z[1] * sorted[1] + z[2] * sorted[2] > 0.9995) return;
      sorted = z;
      let lo = Infinity, hi = -Infinity;
      const d = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const v = f[i * 8] * z[0] + f[i * 8 + 1] * z[1] + f[i * 8 + 2] * z[2];
        d[i] = v;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      const k = 65535 / Math.max(1e-9, hi - lo);
      counts.fill(0);
      for (let i = 0; i < n; i++) { depth[i] = (d[i] - lo) * k; counts[depth[i] + 1]++; }
      for (let i = 0; i < 65536; i++) counts[i + 1] += counts[i];
      for (let i = 0; i < n; i++) order[counts[depth[i]]++] = i;
      gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW);
    }

    function paint(now) {
      frame = 0;
      if (dead) return;
      if (!canvas.isConnected) { close(); return; }
      if (turning) cam.yaw += Math.min(50, now - (last || now)) * 0.0004;
      last = now;
      const ratio = Math.min(2, window.devicePixelRatio || 1), w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h);
      // The object stands on its z axis; the first look is along +y.
      const [sy, cy, sp, cp] = [Math.sin(cam.yaw), Math.cos(cam.yaw), Math.sin(cam.pitch), Math.cos(cam.pitch)];
      const right = [cy, sy, 0], back = [sy * cp, -cy * cp, sp], up = [-sy * sp, cy * sp, cp];
      const dot = (a) => a[0] * middle[0] + a[1] * middle[1] + a[2] * middle[2];
      const m = new Float32Array([right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0,
        -dot(right), -dot(up), -dot(back) - cam.far, 1]);
      sort(m);
      gl.uniformMatrix4fv(uView, false, m);
      gl.uniform2f(uSize, w, h);
      gl.uniform1f(uFocal, Math.min(w, h) / 2 / Math.tan(FOV / 2));
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n);
      if (turning) ask();
    }
    const ask = () => { if (!frame && !dead) frame = requestAnimationFrame(paint); };
    const look = (yaw, pitch, k = 1) => {
      turning = false;
      cam.yaw += yaw;
      cam.pitch = Math.max(-1.5, Math.min(1.5, cam.pitch + pitch));
      cam.far = Math.max(reach * 0.6, Math.min(home.far * 4, cam.far * k));
      ask();
    };

    const held = new Map();
    let apart = 0;
    canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); held.set(e.pointerId, [e.clientX, e.clientY]); apart = 0; turning = false; });
    canvas.addEventListener("pointermove", (e) => {
      const was = held.get(e.pointerId);
      if (!was) return;
      held.set(e.pointerId, [e.clientX, e.clientY]);
      if (held.size === 1) { look(-(e.clientX - was[0]) * 0.008, (e.clientY - was[1]) * 0.008); return; }
      const [a, b] = [...held.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (apart) look(0, 0, apart / Math.max(1, d));
      apart = d;
    });
    for (const off of ["pointerup", "pointercancel"]) canvas.addEventListener(off, (e) => { held.delete(e.pointerId); apart = 0; });
    // With the page: a wheel over the object scrolls unless Ctrl is held or the object fills the screen.
    canvas.addEventListener("wheel", (e) => {
      if (!e.ctrlKey && !e.metaKey && document.fullscreenElement !== box) return;
      e.preventDefault();
      look(0, 0, Math.exp(e.deltaY * 0.002));
    }, { passive: false });
    canvas.addEventListener("dblclick", () => { cam = { ...home }; look(0, 0); });
    canvas.addEventListener("keydown", (e) => {
      const go = { ArrowLeft: [0.15, 0], ArrowRight: [-0.15, 0], ArrowUp: [0, 0.12], ArrowDown: [0, -0.12], "+": [0, 0, 0.9], "=": [0, 0, 0.9], "-": [0, 0, 1.1] }[e.key];
      if (go) { e.preventDefault(); look(...go); }
    });
    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); close(); });

    const was = [...box.childNodes];
    const size = new ResizeObserver(ask);
    const button = (name, label, act) => el("button", { type: "button", class: "btn small", "aria-label": label, title: label, onclick: act }, name);
    const bar = el("div", { class: "stage-bar" },
      button("+", t("make.closer"), () => look(0, 0, 0.85)), button("−", t("make.farther"), () => look(0, 0, 1.18)),
      button("⟲", t("make.spin"), () => { turning = !turning; last = 0; ask(); }),
      box.requestFullscreen ? button("⛶", t("make.full"), () => (document.fullscreenElement ? document.exitFullscreen() : box.requestFullscreen())) : null);
    function close() {
      if (dead) return;
      dead = true;
      cancelAnimationFrame(frame);
      size.disconnect();
      const lose = gl.getExtension("WEBGL_lose_context");
      if (lose) lose.loseContext();
      box.replaceChildren(...was);
      if (open === me) open = null;
    }
    const me = { close };
    open = me;
    box.replaceChildren(canvas, bar);
    size.observe(canvas);
    ask();
    return { count: n, close };
  }

  // ── A clip of JPEG frames ────────────────────────────────

  /** The frames, the rate and the sound of an .avi of this program's commands. */
  function readAvi(buf) {
    const v = new DataView(buf), name = (i) => String.fromCharCode(v.getUint8(i), v.getUint8(i + 1), v.getUint8(i + 2), v.getUint8(i + 3));
    if (name(0) !== "RIFF" || name(8) !== "AVI ") throw new Error("not an AVI");
    const clip = { frames: [], sound: [], fps: 24, rate: 0, channels: 2 };
    let stream = "";
    const walk = (from, to) => {
      for (let i = from; i + 8 <= to;) {
        const tag = name(i), len = v.getUint32(i + 4, true), at = i + 8;
        if (tag === "LIST") walk(at + 4, Math.min(to, at + len));
        else if (tag === "avih") clip.fps = 1e6 / v.getUint32(at, true);
        else if (tag === "strh") { stream = name(at); if (stream === "vids") clip.fps = v.getUint32(at + 24, true) / v.getUint32(at + 20, true); }
        else if (tag === "strf" && stream === "auds") { clip.channels = v.getUint16(at + 2, true); clip.rate = v.getUint32(at + 4, true); }
        else if (tag === "00dc") clip.frames.push(new Blob([new Uint8Array(buf, at, len)], { type: "image/jpeg" }));
        else if (tag === "01wb") clip.sound.push(new Uint8Array(buf, at, len));
        i = at + len + (len & 1);
      }
    };
    walk(12, buf.byteLength);
    return clip;
  }

  function wav(parts, rate, channels) {
    const len = parts.reduce((s, p) => s + p.byteLength, 0), h = new DataView(new ArrayBuffer(44));
    [..."RIFF"].forEach((c, i) => h.setUint8(i, c.charCodeAt(0)));
    [..."WAVEfmt "].forEach((c, i) => h.setUint8(8 + i, c.charCodeAt(0)));
    [..."data"].forEach((c, i) => h.setUint8(36 + i, c.charCodeAt(0)));
    h.setUint32(4, 36 + len, true); h.setUint32(16, 16, true); h.setUint16(20, 1, true); h.setUint16(22, channels, true);
    h.setUint32(24, rate, true); h.setUint32(28, rate * channels * 2, true); h.setUint16(32, channels * 2, true); h.setUint16(34, 16, true);
    h.setUint32(40, len, true);
    return new Blob([h, ...parts], { type: "audio/wav" });
  }

  /** Play the .avi at `url` in `box`. */
  async function clip(url, box) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const c = readAvi(await r.arrayBuffer());
    if (!c.frames.length) throw new Error("an AVI without frames");
    const canvas = el("canvas", { class: "clip" }), g = canvas.getContext("2d");
    const long = c.frames.length / c.fps, silent = !c.rate || !c.sound.length;
    const audio = el("audio", {});
    audio.src = URL.createObjectURL(wav(silent ? [new Uint8Array(Math.ceil(long * 8000) * 2)] : c.sound, silent ? 8000 : c.rate, silent ? 1 : c.channels));
    const ready = new Map();
    const frame = (i) => {
      if (!ready.has(i)) ready.set(i, createImageBitmap(c.frames[i]));
      for (const [k, b] of ready) if (k < i - 2 || k > i + 8) { ready.delete(k); b.then((x) => x.close()); }
      return ready.get(i);
    };
    const button = el("button", { type: "button", class: "btn small", "aria-label": t("make.play") }, "▶");
    const range = el("input", { type: "range", min: 0, max: c.frames.length - 1, step: 1, value: 0, "aria-label": t("make.position") });
    const time = el("span", { class: "muted" });
    let shown = -1;
    async function draw(i) {
      if (i === shown) return;
      shown = i;
      const b = await frame(i);
      if (shown !== i) return;
      if (canvas.width !== b.width || canvas.height !== b.height) { canvas.width = b.width; canvas.height = b.height; }
      g.drawImage(b, 0, 0);
      range.value = i;
      time.textContent = `${num(i / c.fps, 1)} / ${num(long, 1)}`;
      for (let k = i + 1; k < Math.min(c.frames.length, i + 6); k++) frame(k);
    }
    const tick = () => {
      if (!canvas.isConnected) audio.pause();
      if (audio.paused) return;
      draw(Math.min(c.frames.length - 1, Math.floor(audio.currentTime * c.fps)));
      requestAnimationFrame(tick);
    };
    const toggle = () => (audio.paused ? audio.play() : audio.pause());
    audio.addEventListener("play", () => { button.textContent = "❚❚"; tick(); });
    audio.addEventListener("pause", () => { button.textContent = "▶"; });
    audio.addEventListener("ended", () => { audio.currentTime = 0; draw(0); });
    button.addEventListener("click", toggle);
    canvas.addEventListener("click", toggle);
    range.addEventListener("input", () => { audio.currentTime = range.value / c.fps + 1e-3; draw(Number(range.value)); });
    box.replaceChildren(canvas, el("div", { class: "clip-bar" }, button, range, time), audio);
    await draw(0);
  }

  return { object, clip, wav };
})();
