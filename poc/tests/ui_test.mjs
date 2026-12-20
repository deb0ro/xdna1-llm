// The chat page's own script (ui/index.html) in a Node VM with a stub DOM,
// fetch and timers: conversation reset during a request, stream endings,
// polling after errors, API key, chart reset after a server restart.
//     node tests/ui_test.mjs        (run by tests/test_ui.py)
import { readFileSync } from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";

const html = readFileSync(new URL("../ui/index.html", import.meta.url), "utf8");
const script = html.slice(html.lastIndexOf("<script>") + 8, html.lastIndexOf("</script>"));

// -- stub DOM: every element accepts any property/method -----------------------------
function element(id = "") {
  const classes = new Set();
  const el = {
    id, value: "", textContent: "", innerHTML: "", style: {}, children: [], disabled: false,
    className: "", scrollTop: 0, scrollHeight: 0, clientWidth: 100, clientHeight: 30, width: 0, height: 0,
    classList: { add: c => classes.add(c), remove: c => classes.delete(c), toggle: (c, on) => (on ?? !classes.has(c)) ? classes.add(c) : classes.delete(c), contains: c => classes.has(c) },
    appendChild(c) { el.children.push(c); return c; },
    append(...c) { el.children.push(...c); },
    replaceChildren(...c) { el.children.splice(0, el.children.length, ...c); },
    get firstChild() { return el.children[0]; },
    remove() {}, focus() {}, showModal() {}, close() {}, addEventListener() {},
    querySelector: () => element(), getContext: () => new Proxy({}, { get: () => () => {} }),
  };
  return el;
}
function world() {
  const els = {};
  const timers = [];
  const store = {};
  const intervals = [];          // the waiting status' clock (send)
  const w = {
    els, timers, calls: [], routes: [],
    document: {
      getElementById: id => els[id] ??= element(id),
      createElement: () => element(),
      querySelector: () => null,
      documentElement: {},
    },
    localStorage: { getItem: k => store[k] ?? null, setItem: (k, v) => { store[k] = String(v); } },
    setTimeout: (f, ms) => { timers.push({ f, ms }); return timers.length; },
    intervals,
    setInterval: (f, ms) => { intervals.push({ f, ms, on: true }); return intervals.length; },
    clearInterval: id => { if (intervals[id - 1]) intervals[id - 1].on = false; },
    getComputedStyle: () => ({ getPropertyValue: () => "#000" }),
    TextDecoder, AbortController, JSON, Math, Object, Array, Promise, Error, console,
    window: { addEventListener() {}, devicePixelRatio: 1 },
  };
  // fetch: the first route whose test matches answers
  w.fetch = async (url, opts = {}) => {
    w.calls.push({ url, opts });
    for (const r of w.routes) if (r.test(url, opts)) return r.reply(url, opts);
    throw new TypeError("fetch failed: " + url);
  };
  vm.createContext(w);
  return w;
}
const json = (obj, status = 200) => ({
  ok: status < 300, status, statusText: String(status), json: async () => obj,
});
// a streaming response fed by the test through push()/end()
function stream() {
  const queue = []; let wake = null, ended = false;
  const enc = new TextEncoder();
  const poke = () => { const f = wake; wake = null; f?.(); };
  return {
    push(text) { queue.push(enc.encode(text)); poke(); },
    end() { ended = true; poke(); },
    response: (signal) => ({
      ok: true, status: 200,
      body: { getReader: () => ({ read: () => new Promise((res, rej) => {
        signal?.addEventListener("abort", () => { const e = new Error("aborted"); e.name = "AbortError"; rej(e); });
        const next = () => queue.length ? res({ value: queue.shift(), done: false }) : ended ? res({ done: true }) : (wake = next);
        next();
      }) }) },
    }),
  };
}
const tick = () => new Promise(r => setImmediate(r));
async function settle(n = 20) { for (let i = 0; i < n; i++) await tick(); }
const chunk = obj => `data: ${JSON.stringify(obj)}\n\n`;
const delta = t => chunk({ choices: [{ delta: { content: t } }] });

const HEALTH = { instance: "A", status: "ok", state: "ready", busy: false, loaded_model: "m-xdna1", target_model: "m-xdna1" };
const MODELS = { data: [{ id: "m-xdna1", context_length: 2048, x_loaded: true }] };

function boot(extra = []) {
  const w = world();
  w.routes.push(...extra,
    { test: u => u === "/health", reply: () => json(HEALTH) },
    { test: u => u === "/v1/models", reply: () => json(MODELS) },
    { test: u => u.startsWith("/v1/x/system"), reply: () => json({ instance: "A", seq: 0, samples: [] }) });
  vm.runInContext(script, w);
  return w;
}
function chatRoute(w, s) {
  w.routes.unshift({ test: u => u === "/v1/chat/completions", reply: (u, o) => s.response(o.signal) });
}
const history = w => JSON.parse(JSON.stringify(vm.runInContext("state.messages", w)));
async function sendText(w, text) { w.els.input.value = text; vm.runInContext("send()", w); await settle(); }

const tests = {
  async "new chat while waiting leaves the new history empty"() {
    const w = boot(); await settle();
    const s = stream(); chatRoute(w, s);
    await sendText(w, "first");
    vm.runInContext("newChat()", w); await settle();
    assert.deepEqual(history(w), []);
  },
  async "new chat mid-stream leaves the new history empty"() {
    const w = boot(); await settle();
    const s = stream(); chatRoute(w, s);
    await sendText(w, "first");
    s.push(delta("partial ")); await settle();
    vm.runInContext("newChat()", w); await settle();
    s.push(delta("late")); s.push("data: [DONE]\n\n"); s.end(); await settle();
    assert.deepEqual(history(w), []);
    assert.equal(vm.runInContext("state.busy", w), false);
  },
  async "the waiting clock runs until the first token and stops on an error"() {
    const w = boot(); await settle();
    let s = stream(); chatRoute(w, s);
    await sendText(w, "hi");
    assert.equal(w.intervals.length, 1); assert.equal(w.intervals[0].on, true);
    s.push(delta("Hello")); await settle();
    assert.equal(w.intervals[0].on, false);
    s.push("data: [DONE]\n\n"); s.end(); await settle();
    s = stream(); chatRoute(w, s);
    await sendText(w, "again");
    s.end(); await settle();                          // no token, no [DONE]
    assert.equal(w.intervals[1].on, false);
  },
  async "only from documents is strict x_rag; an ungrounded answer is labelled with the related excerpt"() {
    const w = boot(); await settle();
    w.els.ragOn.checked = true; w.els.strictOn.checked = true;
    let s = stream(); chatRoute(w, s);
    await sendText(w, "q1");
    const sent = () => JSON.parse(w.calls.filter(c => c.url === "/v1/chat/completions").at(-1).opts.body);
    assert.deepEqual(sent().x_rag, { strict: true });
    s.push("data: [DONE]\n\n"); s.end(); await settle();
    w.els.strictOn.checked = false;
    s = stream(); chatRoute(w, s);
    await sendText(w, "q2");
    assert.equal(sent().x_rag, true);
    s.push(delta("Canberra"));
    s.push(chunk({ choices: [{ delta: {}, finish_reason: "stop" }], x_xdna1_stats: { ttft_ms: 1, device_ms: {} },
                   x_xdna1_sources: [], x_xdna1_grounded: false,
                   x_xdna1_related: [{ name: "manual.pdf", loc: "p. 3", snippet: "x" }] }));
    s.push("data: [DONE]\n\n"); s.end(); await settle();
    const msg = w.els.log.children.at(-1);
    const box = msg.children.find(c => c.className === "sources");
    assert.match(box.innerHTML, /Not based on your documents/);
    assert.match(box.innerHTML, /may be related: .*manual\.pdf \(p\. 3\)/);
  },
  async "a complete stream is kept"() {
    const w = boot(); await settle();
    const s = stream(); chatRoute(w, s);
    await sendText(w, "hi");
    s.push(delta("Hello")); s.push(chunk({ choices: [{ delta: {}, finish_reason: "stop" }], x_xdna1_stats: { ttft_ms: 1, device_ms: {} } }));
    s.push("data: [DONE]\n\n"); s.end(); await settle();
    assert.deepEqual(history(w), [{ role: "user", content: "hi" }, { role: "assistant", content: "Hello" }]);
  },
  async "stream ending without [DONE] is an error, not an answer"() {
    const w = boot(); await settle();
    const s = stream(); chatRoute(w, s);
    await sendText(w, "hi");
    s.push(delta("Hel")); s.end(); await settle();
    assert.deepEqual(history(w), []);
  },
  async "SSE error event is an error, not an answer"() {
    const w = boot(); await settle();
    const s = stream(); chatRoute(w, s);
    await sendText(w, "hi");
    s.push(delta("Hel")); s.push(chunk({ error: { message: "NPU timeout" } })); s.end(); await settle();
    assert.deepEqual(history(w), []);
  },
  async "Stop keeps the partial answer"() {
    const w = boot(); await settle();
    const s = stream(); chatRoute(w, s);
    await sendText(w, "hi");
    s.push(delta("Hel")); await settle();
    vm.runInContext("state.ctrl.abort()", w); await settle();
    assert.deepEqual(history(w), [{ role: "user", content: "hi" }, { role: "assistant", content: "Hel" }]);
  },
  async "documents: scanned pages and an unreadable index are shown"() {
    const w = boot([{ test: u => u === "/v1/x/docs", reply: () => json({ index_error: "DPAPI cannot decrypt it", data: [
      { id: "a", name: "sken.pdf", bytes: 2048, status: "ready", chunks: 3, pages: 10, blank_pages: [2, 5] }] }) }]);
    await settle();
    await vm.runInContext("refreshDocs()", w);
    const ul = w.els.docList;
    assert.match(ul.innerHTML, /document index could not be read/);
    assert.match(ul.children[0].innerHTML, /2 of 10 pages without text .*p\. 2, 5/);
  },
  async "Stop asks the server to cancel the request by its id"() {
    const w = boot(); await settle();
    const s = stream(); chatRoute(w, s);
    w.routes.unshift({ test: u => u === "/v1/x/cancel", reply: () => json({ cancelled: true }) });
    await sendText(w, "hi");                      // still in the prefill: no text yet
    vm.runInContext("stop()", w); await settle();
    const sent = JSON.parse(w.calls.find(c => c.url === "/v1/chat/completions").opts.body);
    const cancel = w.calls.find(c => c.url === "/v1/x/cancel");
    assert.ok(sent.x_request_id && cancel, "request id sent and cancel called");
    assert.equal(JSON.parse(cancel.opts.body).id, sent.x_request_id);
    assert.equal(vm.runInContext("state.busy", w), false);
    assert.deepEqual(history(w), [{ role: "user", content: "hi" }, { role: "assistant", content: "(zastaveno)" }]);
  },
  async "HTTP error status is an error with the server's message"() {
    const w = boot([{ test: u => u === "/v1/chat/completions", reply: () => json({ error: { message: "bad temperature" } }, 400) }]);
    await settle();
    await sendText(w, "hi");
    assert.deepEqual(history(w), []);
  },
  async "polling survives a failing model list"() {
    const w = boot([{ test: u => u === "/v1/models", reply: () => json({ error: { message: "invalid API key" } }, 401) }]);
    await settle();
    assert.match(w.els.statusText.textContent, /API key/);
    assert.ok(w.timers.some(t => t.f.name === "poll"), "the next poll must be scheduled");
  },
  async "polling survives an unreachable server"() {
    const w = world(); vm.runInContext(script, w); await settle();
    assert.ok(w.timers.some(t => t.f.name === "poll"));
  },
  async "the API key is sent when set"() {
    const w = boot(); await settle();
    w.els.apiKey.value = "secret";
    vm.runInContext("loadModels()", w); await settle();
    const call = w.calls.filter(c => c.url === "/v1/models").at(-1);
    assert.equal(call.opts.headers.Authorization, "Bearer secret");
  },
  async "charts start over after a server restart"() {
    let instance = "A", samples = [{ seq: 500, npu: 1, gpu: 1, cpu: 1, ram_gb: 1, ram_pct: 1, npu_mem_mb: 1, gpu_mem_gb: 1, busy: false }];
    const w = boot([{ test: u => u.startsWith("/v1/x/system"), reply: u => {
      const since = +u.split("since=")[1];
      return json({ instance, seq: samples.at(-1)?.seq ?? 0, samples: samples.filter(x => x.seq > since) });
    } }]);
    await settle();
    assert.equal(vm.runInContext("mon.seq", w), 500);
    instance = "B"; samples = [{ ...samples[0], seq: 1 }, { ...samples[0], seq: 2 }];
    vm.runInContext("pollSystem()", w); await settle();
    assert.equal(vm.runInContext("mon.seq", w), 2);
    assert.equal(vm.runInContext("mon.samples.length", w), 2);
  },
  async "the side panel shows who holds video memory and RAM"() {
    const memory = { budget_gb: 15.58, used_gb: 14.9, npu_gb: 1.2,
                     video: [{ name: "llama-server.exe", gb: 13.1 }, { name: "dwm.exe", gb: 1.8 }],
                     ram: [{ name: "vmmemWSL", gb: 5.3 }] };
    const w = boot([{ test: u => u.startsWith("/v1/x/system"), reply: () => json({ instance: "A", seq: 0, samples: [], memory }) }]);
    await settle();
    const card = w.els["card-mem"], video = w.els["mem-video"].children, ram = w.els["mem-ram"].children;
    assert.equal(card.hidden, false);
    assert.deepEqual(video.map(li => li.children.map(x => x.textContent)), [["llama-server.exe", "13.1 GB"], ["dwm.exe", "1.8 GB"]]);
    assert.deepEqual(ram[0].children.map(x => x.textContent), ["vmmemWSL", "5.3 GB"]);
    vm.runInContext("drawMemory(null)", w);
    assert.equal(card.hidden, true);
  },
};

let failed = 0;
for (const [name, fn] of Object.entries(tests)) {
  try { await fn(); console.log("ok  ", name); }
  catch (e) { failed++; console.log("FAIL", name, "\n     ", e.message); }
}
process.exit(failed ? 1 : 0);
