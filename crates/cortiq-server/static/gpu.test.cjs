"use strict";
// node --test crates/cortiq-server/static/gpu.test.cjs (Node 20+, no server or GPU)
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

const source = readFileSync(__dirname + "/app.js", "utf8");
const locales = JSON.parse(readFileSync(__dirname + "/i18n.json", "utf8"));
const html = readFileSync(__dirname + "/index.html", "utf8");

class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.style = {}; }
  setAttribute(name, value) { this[name] = value; }
  addEventListener() {}
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  get textContent() { return this.children.map((c) => c.textContent ?? c).join(""); }
  set textContent(text) { this.replaceChildren(text); }
  find(tag) {
    if (this.tag === tag) return this;
    for (const child of this.children) {
      const match = child.find?.(tag);
      if (match) return match;
    }
  }
}

function page() {
  const fields = Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(([, id]) => [id, new Element(id)]));
  fields["t-device"].parentElement = { classList: { toggle() {} } };
  const context = vm.createContext({
    locales, studio: { kinds: () => [] },
    window: { location: { origin: "" }, matchMedia: () => ({ addEventListener() {} }) },
    document: { documentElement: { dataset: {} }, getElementById: (id) => fields[id],
      createElement: (tag) => new Element(tag), querySelectorAll: () => [] },
  });
  const run = (js) => vm.runInContext(js, context);
  // Run the page's real rendering functions, not its startup and polling loop.
  run(source.slice(0, source.lastIndexOf("\n(async () => {")));
  run(`
    texts = locales;
    info = { model: { layers: 32, params: 1e9, weights: [], skills: [] }, slots: { total: 1 },
      connection: {}, capabilities: {}, performance: { uptime_seconds: 3 } };
    log = { running: 0, totals: { requests: 1 }, requests: [{ phase: "done", path: "/example", started_ms: 1 }] };
  `);
  return (cards, language = "en", connected = true) => {
    context.deviceInfo = cards ? { kind: "gpu", cards, memory_used_mb: 512 } : { kind: "cpu", threads: 4 };
    context.language = language;
    context.connected = connected;
    run("info.device = deviceInfo; lang = language; online = connected; renderOverview(); renderMonitor();");
    return { memoryTitle: fields["t-device-title"], single: fields["gpu-link"], monitor: fields["monitor-gpus"], details: fields["gpus-card"],
      cards: fields.gpus, note: fields["gpus-traffic"], requests: fields.requests };
  };
}

test("one GPU: current and maximum, narrower width, transfer direction and real zero", () => {
  const render = page();
  const c = { index: 0, name: "Test", pcie: { gen: 3, max_gen: 4, width: 8, max_width: 16, rx_kb_s: 1230000, tx_kb_s: 0 } };
  const { single, monitor, details, requests } = render([c], "ru");
  assert.equal(details.hidden, true);
  for (const box of [single, monitor]) {
    assert.equal(box.hidden, false);
    assert.match(box.textContent, /GPU 0.*PCIe Gen3 ×8.*макс. Gen4 ×16/);
    assert.equal(box.find("mark").textContent, "×8");
    assert.match(box.textContent, /8 GT\/s на линию/);
    assert.match(box.textContent, /RX 1,23 ГБ\/с.*TX 0 КБ\/с.*все процессы.*20 мс/);
  }
  assert.match(requests.textContent, /example/);
  assert.doesNotMatch(requests.textContent, /PCIe|RX|TX/);
  const table = requests.children[0];
  c.pcie.rx_kb_s = 42;
  render([c], "ru");
  assert.match(monitor.textContent, /RX 42 КБ\/с/);
  assert.equal(requests.children[0], table);
  assert.equal(render([c], "ru", false).monitor.hidden, true);
});

test("partial per-card samples: idle Gen reduction is not a width warning", () => {
  const render = page();
  const a = { index: 0, active: true, pcie: { gen: 1, max_gen: 4, width: 16, max_width: 16 } };
  const b = { index: 2, pcie: { tx_kb_s: 12300 } };
  const { single, monitor, details, cards, note } = render([a, b]);
  assert.equal(single.hidden, true);
  assert.equal(details.hidden, false);
  assert.equal(note.hidden, false);
  assert.match(cards.children[0].textContent, /PCIe Gen1 ×16.*max Gen4 ×16/);
  assert.match(cards.children[0].textContent, /2\.5 GT\/s per lane/);
  assert.doesNotMatch(cards.children[0].textContent, /RX|TX/);
  assert.match(cards.children[1].textContent, /GPU 2.*TX 12.3 MB\/s/);
  assert.doesNotMatch(cards.children[1].textContent, /RX|Gen/);
  assert.equal(cards.find("mark"), undefined);
  assert.match(monitor.textContent, /GPU 0.*GPU 2.*all processes/);
  render([a, { index: 1, pcie: { max_width: 8 } }], "zh");
  assert.equal(note.hidden, true);
  assert.match(monitor.textContent, /最高 ×8/);
  assert.doesNotMatch(monitor.textContent, /undefined|NaN|RX|TX/);
});

test("unified memory is explicit, CPU and missing telemetry show no bus", () => {
  const render = page();
  for (const lang of ["en", "ru", "zh"]) {
    const { single, monitor, memoryTitle } = render([{ index: 0, name: "Apple", unified_memory: true }], lang);
    assert.equal(memoryTitle.textContent, locales[lang]["tile.unified"]);
    for (const box of [single, monitor]) {
      assert.ok(box.textContent.includes(locales[lang]["gpus.unified"]));
      assert.doesNotMatch(box.textContent, /RX|TX|Gen/);
    }
  }
  for (const cards of [null, [], [{ index: 0 }], [{ pcie: { width: 0, rx_kb_s: null } }]]) {
    const result = render(cards);
    assert.ok(result.single.hidden && result.monitor.hidden && result.details.hidden);
  }
});
