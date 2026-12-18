// Connect to a running Tauri (WebView2) window over its remote-debugging port.
// Start the app with:  set WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--remote-debugging-port=9444
const PORT = Number(process.argv[2] || 9444);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let page = null;
for (let i = 0; i < 120 && !page; i++) {
  try {
    const list = await (await fetch('http://127.0.0.1:' + PORT + '/json/list')).json();
    page = list.find((t) => t.type === 'page');
  } catch {}
  if (!page) await sleep(1000);
}
if (!page) { console.log('no webview target on ' + PORT); process.exit(1); }
console.log('target:', page.url);
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
let id = 0; const pending = new Map();
ws.onmessage = (ev) => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } };
const send = (method, params) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params: params || {} })); });
const ev = async (expr) => { const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }); return r.result && r.result.result ? r.result.result.value : r; };
await send('Runtime.enable');
let st = null;
for (let i = 0; i < 40; i++) {
  st = await ev("({ title: document.title, ready: !!(window.__hypha && window.__hypha.ready), frames: window.__hypha ? window.__hypha.frames() : -1, log: document.getElementById('log') ? document.getElementById('log').textContent : null })");
  if (st && st.ready) break;
  await sleep(500);
}
console.log('state:', JSON.stringify(st));
if (st && st.ready && process.argv[3] === 'swap') {
  const s0 = await ev("window.__hypha.kernel()");
  await ev("window.__hypha.swap('swirl')");
  await sleep(1200);
  const s1 = await ev("({ k: window.__hypha.kernel(), f: window.__hypha.frames(), log: document.getElementById('log').textContent })");
  console.log('after swap:', s0, '->', JSON.stringify(s1).slice(-300));
}
ws.close();
process.exit(st && st.ready ? 0 : 1);