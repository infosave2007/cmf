"use strict";
// An object cut out of its picture, in the browser: the parts are told apart
// by their colours (GrabCut), the edge follows the picture (a guided filter),
// a person corrects it with a frame and two brushes. Loaded before app.js,
// whose helpers it calls later.

const cutout = (() => {
  const LOW = 300, FULL = 1280;           // the longer side the parts are told apart at, and that of the result
  const OUT = 0, IN = 1, MAYBE = 2;       // what is known of a pixel

  // ── The least cut (Boykov and Kolmogorov) ────────────────

  /** 1 where a pixel stays with the source. `tr`: its tie to the source
   *  (above zero) or the sink; `cap`: its ties to the 8 neighbours, those of
   *  the outermost pixels zero. */
  function cut(W, H, tr, cap) {
    const off = [1, W, W + 1, W - 1, -1, -W, -W - 1, -W + 1], FREE = -1, ROOT = 8, ORPHAN = 9;
    const n = W * H, tree = new Uint8Array(n), up = new Int8Array(n).fill(FREE);
    const seen = new Int32Array(n), dist = new Int32Array(n), queued = new Uint8Array(n);
    let active = [], next = [], orphans = [], time = 0;
    const wake = (i) => { if (!queued[i]) { queued[i] = 1; next.push(i); } };
    for (let i = 0; i < n; i++) if (tr[i]) { tree[i] = tr[i] > 0 ? 1 : 2; up[i] = ROOT; dist[i] = 1; wake(i); }
    const orphan = (i) => { up[i] = ORPHAN; orphans.push(i); };

    /** How far the root is, or -1 when the way up is broken. */
    const root = (j) => {
      let d = 0, k = j;
      for (;;) {
        if (seen[k] === time) { d += dist[k]; break; }
        d++;
        if (up[k] === ROOT) { seen[k] = time; dist[k] = 1; break; }
        if (up[k] === ORPHAN || up[k] === FREE) return -1;
        k += off[up[k]];
      }
      let left = d;
      for (k = j; seen[k] !== time; k += off[up[k]]) { seen[k] = time; dist[k] = left--; }
      return d;
    };

    const push = (s, d, e) => {
      let flow = cap[s * 8 + d], i;
      for (i = s; up[i] !== ROOT; i += off[up[i]]) flow = Math.min(flow, cap[(i + off[up[i]]) * 8 + (up[i] ^ 4)]);
      flow = Math.min(flow, tr[i]);
      for (i = e; up[i] !== ROOT; i += off[up[i]]) flow = Math.min(flow, cap[i * 8 + up[i]]);
      flow = Math.min(flow, -tr[i]);
      cap[s * 8 + d] -= flow;
      cap[e * 8 + (d ^ 4)] += flow;
      for (i = s; up[i] !== ROOT;) {
        const p = i + off[up[i]], down = p * 8 + (up[i] ^ 4);
        cap[i * 8 + up[i]] += flow;
        cap[down] -= flow;
        if (cap[down] <= 1e-6) { cap[down] = 0; orphan(i); }
        i = p;
      }
      tr[i] -= flow;
      if (tr[i] <= 1e-6) { tr[i] = 0; orphan(i); }
      for (i = e; up[i] !== ROOT;) {
        const p = i + off[up[i]], own = i * 8 + up[i];
        cap[p * 8 + (up[i] ^ 4)] += flow;
        cap[own] -= flow;
        if (cap[own] <= 1e-6) { cap[own] = 0; orphan(i); }
        i = p;
      }
      tr[i] += flow;
      if (tr[i] >= -1e-6) { tr[i] = 0; orphan(i); }
    };

    const adopt = () => {
      for (let q = 0; q < orphans.length; q++) {
        const i = orphans[q], mine = tree[i];
        let best = -1, least = Infinity;
        for (let d = 0; d < 8; d++) {
          const j = i + off[d];
          if (tree[j] !== mine || up[j] === FREE || !((mine === 1 ? cap[j * 8 + (d ^ 4)] : cap[i * 8 + d]) > 0)) continue;
          const far = root(j);
          if (far > 0 && far < least) { least = far; best = d; }
        }
        if (best >= 0) { up[i] = best; seen[i] = time; dist[i] = least + 1; continue; }
        for (let d = 0; d < 8; d++) {
          const j = i + off[d];
          if (tree[j] !== mine || up[j] === FREE) continue;
          if ((mine === 1 ? cap[j * 8 + (d ^ 4)] : cap[i * 8 + d]) > 0) wake(j);
          if (up[j] < ROOT && j + off[up[j]] === i) orphan(j);
        }
        up[i] = FREE;
        tree[i] = 0;
      }
      orphans = [];
    };

    let held = -1;
    for (;;) {
      let i = held;
      held = -1;
      while (i < 0 || up[i] === FREE) {
        if (!active.length) { if (!next.length) return tree.map((x) => (x === 1 ? 1 : 0)); active = next.reverse(); next = []; }
        i = active.pop();
        queued[i] = 0;
      }
      const mine = tree[i];
      for (let d = 0; d < 8; d++) {
        const j = i + off[d];
        if (!((mine === 1 ? cap[i * 8 + d] : cap[j * 8 + (d ^ 4)]) > 0)) continue;
        if (up[j] === FREE) { tree[j] = mine; up[j] = d ^ 4; seen[j] = seen[i]; dist[j] = dist[i] + 1; wake(j); }
        else if (tree[j] !== mine) {
          time++;
          if (mine === 1) push(i, d, j); else push(j, d ^ 4, i);
          adopt();
          held = i;
          break;
        } else if (seen[j] <= seen[i] && dist[j] > dist[i]) { up[j] = d ^ 4; seen[j] = seen[i]; dist[j] = dist[i] + 1; }
      }
    }
  }

  // ── Colours: five groups on each side ────────────────────

  function groups(px, of) {
    const K = 5, list = [];
    for (let i = 0; i < of.length; i++) if (of[i]) list.push(i);
    if (!list.length) return null;
    const step = Math.max(1, Math.floor(list.length / 6000)), some = list.filter((_, i) => i % step === 0);
    // Begin far apart, then settle.
    const mid = [[0, 1, 2].map((c) => px[some[0] * 3 + c])], away = (i, m) => (px[i * 3] - m[0]) ** 2 + (px[i * 3 + 1] - m[1]) ** 2 + (px[i * 3 + 2] - m[2]) ** 2;
    while (mid.length < K) {
      let far = some[0], most = -1;
      for (const i of some) { const d = Math.min(...mid.map((m) => away(i, m))); if (d > most) { most = d; far = i; } }
      mid.push([0, 1, 2].map((c) => px[far * 3 + c]));
    }
    const sums = () => Array.from({ length: K }, () => new Float64Array(10));
    let sum = sums();
    for (let round = 0; round < 6; round++) {
      sum = sums();
      for (const i of some) {
        let k = 0, least = Infinity;
        for (let g = 0; g < K; g++) { const d = away(i, mid[g]); if (d < least) { least = d; k = g; } }
        const s = sum[k], r = px[i * 3], g = px[i * 3 + 1], b = px[i * 3 + 2];
        s[0]++; s[1] += r; s[2] += g; s[3] += b; s[4] += r * r; s[5] += g * g; s[6] += b * b; s[7] += r * g; s[8] += r * b; s[9] += g * b;
      }
      sum.forEach((s, k) => { if (s[0]) mid[k] = [s[1] / s[0], s[2] / s[0], s[3] / s[0]]; });
    }
    return sum.filter((s) => s[0] > 0).map((s) => {
      const n = s[0], [r, g, b] = [s[1] / n, s[2] / n, s[3] / n], soft = 12;
      const a = s[4] / n - r * r + soft, d = s[5] / n - g * g + soft, f = s[6] / n - b * b + soft, x = s[7] / n - r * g, y = s[8] / n - r * b, z = s[9] / n - g * b;
      const det = a * (d * f - z * z) - x * (x * f - z * y) + y * (x * z - d * y);
      return { r, g, b, k: n / some.length / Math.sqrt(det),
        i: [(d * f - z * z) / det, (a * f - y * y) / det, (a * d - x * x) / det, (y * z - x * f) / det, (x * z - y * d) / det, (x * y - a * z) / det] };
    });
  }

  function unlike(gs, r, g, b) {
    let p = 0;
    for (const m of gs) {
      const x = r - m.r, y = g - m.g, z = b - m.b, q = m.i;
      p += m.k * Math.exp(-0.5 * (x * x * q[0] + y * y * q[1] + z * z * q[2] + 2 * (x * y * q[3] + x * z * q[4] + y * z * q[5])));
    }
    return -Math.log(p + 1e-30);
  }

  /** The object by its colours: `known` says what a person has said. */
  function part(pic, known, before) {
    const { w, h, px } = pic, n = w * h, W = w + 2, H = h + 2;
    let is = before || known.map((v) => (v === OUT ? 0 : 1));
    // How different neighbours usually are: an edge is where they differ more.
    let sum = 0, pairs = 0;
    const diff = (i, j) => (px[i * 3] - px[j * 3]) ** 2 + (px[i * 3 + 1] - px[j * 3 + 1]) ** 2 + (px[i * 3 + 2] - px[j * 3 + 2]) ** 2;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (x + 1 < w) { sum += diff(i, i + 1); pairs++; }
      if (y + 1 < h) { sum += diff(i, i + w); pairs++; }
    }
    const beta = sum ? pairs / (2 * sum) : 0, ways = [[1, 0], [0, 1], [1, 1], [-1, 1]];
    const ties = new Float32Array(W * H * 8);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) ways.forEach(([dx, dy], d) => {
      if (x + dx < 0 || x + dx >= w || y + dy >= h) return;
      const i = y * w + x, a = (y + 1) * W + x + 1, b = a + dy * W + dx, v = (50 / Math.hypot(dx, dy)) * Math.exp(-beta * diff(i, i + dy * w + dx));
      ties[a * 8 + d] = v;
      ties[b * 8 + (d ^ 4)] = v;
    });
    let holes = null;
    for (let round = 0, last = before ? 2 : 4; round < last; round++) {
      const inside = groups(px, is), outside = groups(px, is.map((v) => 1 - v));
      if (!inside || !outside) return is;
      const tr = new Float32Array(W * H);
      for (let i = 0; i < n; i++) {
        const a = (Math.floor(i / w) + 1) * W + (i % w) + 1;
        tr[a] = known[i] === IN ? 1e5 : known[i] === OUT ? -1e5 : holes && holes[i] ? -60 : unlike(outside, px[i * 3], px[i * 3 + 1], px[i * 3 + 2]) - unlike(inside, px[i * 3], px[i * 3 + 1], px[i * 3 + 2]);
      }
      const side = cut(W, H, tr, ties.slice()), now = new Uint8Array(n);
      let moved = 0;
      for (let i = 0; i < n; i++) { now[i] = side[(Math.floor(i / w) + 1) * W + (i % w) + 1]; moved += now[i] !== is[i]; }
      is = now;
      if (moved >= n / 2000 && round < last - 1) continue;
      // Settled: what the background shows through goes too, and the edges are found anew.
      if (holes || !(holes = pockets(pic, is, known))) break;
      for (let i = 0; i < n; i++) if (holes[i]) is[i] = 0;
      [round, last] = [-1, 2];
    }
    return tidy(filled(pic, is, known), known, w, h);
  }

  /** The background drawn on across the object: smooth where it is seen, and
   *  from there like a stretched skin. `near` says whether a pixel looks like
   *  it. Null when too little of it is seen or it is too busy to be guessed. */
  function behind({ w, h, px }, out) {
    const n = w * h;
    let count = 0;
    for (let i = 0; i < n; i++) count += out[i];
    if (count < n / 50 || count === n) return null;
    const share = blur(out, w, h, 3), back = new Float32Array(n * 3), mean = [0, 0, 0];
    let noise = 0;
    for (let c = 0; c < 3; c++) {
      const one = blur(out.map((v, i) => (v ? px[i * 3 + c] : 0)), w, h, 3);
      for (let i = 0; i < n; i++) if (out[i]) { back[i * 3 + c] = one[i] / share[i]; mean[c] += px[i * 3 + c] / count; noise += (px[i * 3 + c] - one[i] / share[i]) ** 2; }
    }
    noise = Math.sqrt(noise / count / 3);
    if (noise > 24) return null;
    const inner = [];
    for (let i = 0; i < n; i++) if (!out[i]) { inner.push(i); for (let c = 0; c < 3; c++) back[i * 3 + c] = mean[c]; }
    for (let turn = 0; turn < 240; turn++) for (const i of inner) {
      const x = i % w, l = x ? i - 1 : i + 1, r = x < w - 1 ? i + 1 : i - 1, u = i >= w ? i - w : i + w, d = i + w < n ? i + w : i - w;
      for (let c = 0; c < 3; c++) back[i * 3 + c] += 1.9 * ((back[l * 3 + c] + back[r * 3 + c] + back[u * 3 + c] + back[d * 3 + c]) / 4 - back[i * 3 + c]);
    }
    return { back, inner, near: (i) => Math.hypot(px[i * 3] - back[i * 3], px[i * 3 + 1] - back[i * 3 + 1], px[i * 3 + 2] - back[i * 3 + 2]) < 14 + noise * 3 };
  }

  /** Where the background shows through the object (between legs, in a
   *  handle): a place that looks the same as the background drawn on across
   *  it, on the whole, is a part of the background. Null when there is none. */
  function pockets(pic, is, known) {
    const { w, h, px } = pic, n = w * h, least = Math.max(12, n / 1500), b = behind(pic, Float32Array.from(is, (v) => 1 - v));
    if (!b) return null;
    const { back, inner } = b, near = (i) => is[i] && b.near(i);
    const seen = new Uint8Array(n), holes = new Uint8Array(n);
    let any = false;
    for (const s of inner) {
      if (seen[s] || !near(s)) continue;
      const place = [s], off = [0, 0, 0];
      let kept = false;
      seen[s] = 1;
      for (let q = 0; q < place.length; q++) {
        const i = place[q], x = i % w;
        if (known[i] === IN) kept = true;
        for (let c = 0; c < 3; c++) off[c] += px[i * 3 + c] - back[i * 3 + c];
        for (const j of [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) if (j >= 0 && j < n && !seen[j] && near(j)) { seen[j] = 1; place.push(j); }
      }
      // The same light as around: the object's own paint of that colour is rarely lit so.
      if (kept || place.length < least || Math.max(...off.map(Math.abs)) / place.length > 5) continue;
      any = true;
      for (const i of place) holes[i] = 1;
    }
    return any ? holes : null;
  }

  /** A hole that does not show the background is the object's own paint (the
   *  white of an eye on a white table): it closes. */
  function filled(pic, is, known) {
    const { w, h, px } = pic, n = w * h, rim = new Uint8Array(n), stack = [];
    const around = (i) => { const x = i % w; return [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w].filter((j) => j >= 0 && j < n && !is[j] && !rim[j]); };
    const grow = (from) => { const place = [from]; rim[from] = 1; for (let q = 0; q < place.length; q++) for (const j of around(place[q])) { rim[j] = 1; place.push(j); } return place; };
    for (let i = 0; i < n; i++) { const x = i % w; if ((!x || x === w - 1 || i < w || i >= n - w) && !is[i] && !rim[i]) grow(i); }
    for (let i = 0; i < n; i++) if (!is[i] && !rim[i]) stack.push(i);
    const b = stack.length && behind(pic, Float32Array.from(rim));
    if (!b) return is;
    // The background in another light, such as the shadow between two legs: darker, of the same tint.
    const shows = (i) => {
      const [r, g, u] = [0, 1, 2].map((c) => px[i * 3 + c] - b.back[i * 3 + c]), was = b.back[i * 3 + 1];
      return b.near(i) || (g > -0.45 * was && g < 0.15 * was && Math.max(r, g, u) - Math.min(r, g, u) < 14);
    };
    for (const s of stack) {
      if (rim[s]) continue;
      const place = grow(s);
      if (place.some((i) => known[i] === OUT) || place.filter(shows).length > place.length * 0.7) continue;
      for (const i of place) is[i] = 1;
    }
    return is;
  }

  /** Specks go, small holes close. */
  function tidy(is, known, w, h) {
    const n = w * h, name = new Int32Array(n), size = [0], kind = [0], edge = [false], kept = [false];
    for (let s = 0; s < n; s++) {
      if (name[s]) continue;
      const id = size.length, stack = [s];
      name[s] = id;
      let count = 0, rim = false, said = false;
      while (stack.length) {
        const i = stack.pop(), x = i % w, y = (i - x) / w;
        count++;
        if (known[i] !== MAYBE && (known[i] === IN) === (is[i] === 1)) said = said || is[i] === 1;
        if (!x || !y || x === w - 1 || y === h - 1) rim = true;
        for (const j of [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) if (j >= 0 && j < n && !name[j] && is[j] === is[s]) { name[j] = id; stack.push(j); }
      }
      size.push(count); kind.push(is[s]); edge.push(rim); kept.push(said);
    }
    const largest = Math.max(1, ...size.filter((_, i) => kind[i] === 1));
    return is.map((v, i) => {
      const k = name[i];
      if (v) return size[k] < largest * 0.04 && !kept[k] ? 0 : 1;
      return !edge[k] && size[k] < n * 0.0004 && known[i] !== OUT ? 1 : 0;
    });
  }

  // ── The edge at full size ────────────────────────────────

  function blur(a, w, h, r) {
    const mid = new Float32Array(a.length), out = new Float32Array(a.length);
    const pass = (from, to, count, len, step, stride) => {
      for (let k = 0; k < count; k++) {
        const o = k * stride;
        let sum = 0, held = 0;
        for (let i = 0; i < Math.min(r, len); i++) { sum += from[o + i * step]; held++; }
        for (let i = 0; i < len; i++) {
          if (i + r < len) { sum += from[o + (i + r) * step]; held++; }
          if (i - r - 1 >= 0) { sum -= from[o + (i - r - 1) * step]; held--; }
          to[o + i * step] = sum / held;
        }
      }
    };
    pass(a, mid, h, w, 1, w);
    pass(mid, out, w, h, w, 1);
    return out;
  }

  /** The parts of the small picture as the alpha of the large one (He's guided filter). */
  function alpha(full, is, low) {
    const { w, h, data } = full, n = w * h, light = new Float32Array(n), p = new Float32Array(n);
    for (let y = 0, i = 0; y < h; y++) {
      const v = Math.min(low.h - 1, Math.max(0, ((y + 0.5) * low.h) / h - 0.5)), y0 = Math.floor(v), y1 = Math.min(low.h - 1, y0 + 1), fy = v - y0;
      for (let x = 0; x < w; x++, i++) {
        const u = Math.min(low.w - 1, Math.max(0, ((x + 0.5) * low.w) / w - 0.5)), x0 = Math.floor(u), x1 = Math.min(low.w - 1, x0 + 1), fx = u - x0;
        light[i] = (0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]) / 255;
        p[i] = (is[y0 * low.w + x0] * (1 - fx) + is[y0 * low.w + x1] * fx) * (1 - fy) + (is[y1 * low.w + x0] * (1 - fx) + is[y1 * low.w + x1] * fx) * fy;
      }
    }
    const r = Math.max(2, Math.round((w / low.w) * 1.5)), mul = (a, b) => a.map((v, i) => v * b[i]);
    const ml = blur(light, w, h, r), mp = blur(p, w, h, r), lp = blur(mul(light, p), w, h, r), ll = blur(mul(light, light), w, h, r);
    const a = new Float32Array(n), b = new Float32Array(n);
    for (let i = 0; i < n; i++) { a[i] = (lp[i] - ml[i] * mp[i]) / (ll[i] - ml[i] * ml[i] + 1e-4); b[i] = mp[i] - a[i] * ml[i]; }
    const ma = blur(a, w, h, r), mb = blur(b, w, h, r), out = new Uint8ClampedArray(n);
    for (let i = 0; i < n; i++) out[i] = Math.max(0, Math.min(1, (ma[i] * light[i] + mb[i] - 0.12) / 0.76)) * 255;
    return out;
  }

  // ── A picture ────────────────────────────────────────────

  const sheet = (w, h) => {
    const c = el("canvas", { width: w, height: h });
    return [c, c.getContext("2d", { willReadFrequently: true })];
  };

  async function read(url) {
    const img = el("img", {});
    img.src = url;
    await img.decode();
    const long = Math.max(img.naturalWidth, img.naturalHeight), sized = (side) => {
      const k = Math.min(1, side / long), w = Math.max(8, Math.round(img.naturalWidth * k)), h = Math.max(8, Math.round(img.naturalHeight * k)), [, g] = sheet(w, h);
      g.fillStyle = "#fff";
      g.fillRect(0, 0, w, h);
      g.imageSmoothingQuality = "high";
      g.drawImage(img, 0, 0, w, h);
      return { w, h, data: g.getImageData(0, 0, w, h).data };
    };
    const full = sized(FULL), low = sized(LOW);
    low.px = new Float32Array(low.w * low.h * 3);
    for (let i = 0; i < low.w * low.h; i++) for (let c = 0; c < 3; c++) low.px[i * 3 + c] = low.data[i * 4 + c];
    return { full, low };
  }

  /** What is outside the frame is background; the frame is in shares of the sides. */
  function framed({ w, h }, [x0, y0, x1, y1]) {
    const known = new Uint8Array(w * h).fill(OUT);
    for (let y = Math.round(y0 * h); y < Math.round(y1 * h); y++) for (let x = Math.round(x0 * w); x < Math.round(x1 * w); x++) known[y * w + x] = MAYBE;
    return known;
  }
  const ALL = [0.02, 0.02, 0.98, 0.98];

  function finish(pic, is) {
    const { w, h, data } = pic.full, a = alpha(pic.full, is, pic.low), [c, g] = sheet(w, h), out = g.createImageData(w, h);
    out.data.set(data);
    for (let i = 0; i < w * h; i++) out.data[i * 4 + 3] = a[i];
    g.putImageData(out, 0, 0);
    return c;
  }

  /** The object of the picture at `url` as a PNG with a clear background, nobody asked. */
  async function auto(url) {
    const pic = await read(url), known = framed(pic.low, ALL);
    return finish(pic, part(pic.low, known)).toDataURL("image/png");
  }

  /** Whether a drawn picture already has a clear background. */
  function clear(g, w, h) {
    const d = g.getImageData(0, 0, w, h).data;
    let n = 0;
    for (let i = 3; i < d.length; i += 4) if (d[i] < 128) n++;
    return n > (w * h) / 200;
  }

  // ── The window ───────────────────────────────────────────

  /** Let a person check and correct it: the PNG, or null when closed. */
  function open(url) {
    const box = $("cut"), c = $("cut-stage"), g = c.getContext("2d");
    let pic = null, known = null, is = null, shown = null, tool = "frame", past = [], stroke = null, at = null;

    const paint = () => {
      if (!pic) return;
      const { w, h } = pic.full;
      if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
      g.clearRect(0, 0, w, h);
      if (shown) {
        g.globalAlpha = 0.1;
        g.drawImage(pic.canvas, 0, 0);
        g.globalAlpha = 1;
        g.drawImage(shown, 0, 0);
      } else g.drawImage(pic.canvas, 0, 0);
      const line = Math.max(2, w / 300);
      if (stroke && tool === "frame") {
        g.lineWidth = line;
        g.strokeStyle = "#8f7bff";
        g.strokeRect(stroke[0][0] * w, stroke[0][1] * h, (at[0] - stroke[0][0]) * w, (at[1] - stroke[0][1]) * h);
      } else if (stroke) {
        g.lineWidth = Math.max(w, h) * 0.03;
        g.lineCap = g.lineJoin = "round";
        g.strokeStyle = tool === "keep" ? "rgba(40,190,90,.6)" : "rgba(230,60,60,.6)";
        g.beginPath();
        stroke.forEach(([x, y], i) => (i ? g.lineTo(x * w, y * h) : g.moveTo(x * w, y * h)));
        g.lineTo(at[0] * w, at[1] * h);
        g.stroke();
      }
    };
    const buttons = () => {
      for (const b of box.querySelectorAll("[data-tool]")) b.setAttribute("aria-pressed", String(b.dataset.tool === tool));
      $("cut-undo").disabled = !past.length;
      $("cut-use").disabled = !is || !is.includes(1);
    };
    const work = (before) => {
      $("cut-note").textContent = t("cut.working");
      $("cut-note").className = "muted wait";
      // The words first, then the work that holds the page.
      return new Promise((done) => setTimeout(() => {
        is = part(pic.low, known, before);
        shown = finish(pic, is);
        const some = is.includes(1);
        $("cut-note").textContent = t(some ? "cut.check" : "cut.nothing");
        $("cut-note").className = some ? "muted" : "err";
        paint();
        buttons();
        done();
      }, 30));
    };
    const spot = (e) => {
      const r = c.getBoundingClientRect(), k = Math.min(r.width / c.width, r.height / c.height), w = c.width * k, h = c.height * k;
      const share = (v) => Math.max(0, Math.min(1, v));
      return [share((e.clientX - r.left - (r.width - w) / 2) / w), share((e.clientY - r.top - (r.height - h) / 2) / h)];
    };
    const end = () => {
      if (!stroke) return;
      const from = stroke, { w, h } = pic.low;
      stroke = null;
      if (tool === "frame") {
        const f = [Math.min(from[0][0], at[0]), Math.min(from[0][1], at[1]), Math.max(from[0][0], at[0]), Math.max(from[0][1], at[1])];
        if (f[2] - f[0] < 0.03 || f[3] - f[1] < 0.03) { paint(); return; }
        past.push([known, is]);
        known = framed(pic.low, f);
        work(null);
        return;
      }
      past.push([known, is]);
      known = known.slice();
      const r = Math.max(w, h) * 0.015, mark = tool === "keep" ? IN : OUT, line = [...from, at];
      for (let i = 0; i < line.length; i++) {
        const [ax, ay] = line[Math.max(0, i - 1)], [bx, by] = line[i], steps = Math.max(1, Math.ceil(Math.hypot((bx - ax) * w, (by - ay) * h)));
        for (let s = 0; s <= steps; s++) {
          const x = (ax + ((bx - ax) * s) / steps) * w, y = (ay + ((by - ay) * s) / steps) * h;
          for (let yy = Math.max(0, Math.floor(y - r)); yy <= Math.min(h - 1, y + r); yy++) for (let xx = Math.max(0, Math.floor(x - r)); xx <= Math.min(w - 1, x + r); xx++) if (Math.hypot(xx - x, yy - y) <= r) known[yy * w + xx] = mark;
        }
      }
      work(is.map((v, i) => (known[i] === IN ? 1 : known[i] === OUT ? 0 : v)));
    };

    c.onpointerdown = (e) => { if (!pic) return; c.setPointerCapture(e.pointerId); at = spot(e); stroke = [at]; paint(); };
    c.onpointermove = (e) => { if (!stroke) return; at = spot(e); if (tool !== "frame") stroke.push(at); paint(); };
    c.onpointerup = end;
    c.onpointercancel = () => { stroke = null; paint(); };
    for (const b of box.querySelectorAll("[data-tool]")) b.onclick = () => { tool = b.dataset.tool; buttons(); };
    $("cut-undo").onclick = () => {
      [known, is] = past.pop();
      shown = finish(pic, is);
      paint();
      buttons();
    };
    $("cut-again").onclick = () => { past.push([known, is]); known = framed(pic.low, ALL); work(null); };
    $("cut-note").textContent = "";
    buttons();
    box.showModal();
    return new Promise((done) => {
      let result = null;
      $("cut-use").onclick = () => { result = shown.toDataURL("image/png"); box.close(); };
      $("cut-close").onclick = () => box.close();
      box.onclose = () => done(result);
      read(url).then(async (p) => {
        pic = p;
        const [canvas, pg] = sheet(p.full.w, p.full.h);
        pg.putImageData(new ImageData(p.full.data, p.full.w, p.full.h), 0, 0);
        pic.canvas = canvas;
        known = framed(p.low, ALL);
        paint();
        await work(null);
      }).catch(() => { $("cut-note").textContent = t("chat.badPicture", { f: "" }); $("cut-note").className = "err"; });
    });
  }

  return { open, auto, clear };
})();
