// Headless Edge CDP probe for the model workbench (models.html).
import { spawn } from 'node:child_process';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const EDGE = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const PAGE_URL = process.argv[2] || 'http://127.0.0.1:8137/models.html';
const PORT = 9334;
const profile = mkdtempSync(join(tmpdir(), 'hypha-edge-m-'));
const args = ['--headless=new', '--remote-debugging-port=' + PORT, '--user-data-dir=' + profile,
  '--disable-gpu-sandbox', '--enable-unsafe-webgpu', '--enable-features=WebGPU',
  '--window-size=1500,1100', '--no-first-run', '--no-default-browser-check', PAGE_URL];
const child = spawn(EDGE, args, { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let page = null;
for (let i = 0; i < 80 && !page; i++) {
  try {
    const list = await (await fetch('http://127.0.0.1:' + PORT + '/json/list')).json();
    page = list.find((t) => t.type === 'page' && t.url.includes('models.html'));
  } catch {}
  if (!page) await sleep(250);
}
if (!page) { console.log('no page target'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
let id = 0; const pending = new Map(); const events = [];
ws.onmessage = (ev) => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } else if (m.method) events.push(m); };
const send = (method, params) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params: params || {} })); });
async function evaluate(expr) {
  const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.result && r.result.exceptionDetails) return { error: JSON.stringify(r.result.exceptionDetails).slice(0, 400) };
  return r.result && r.result.result ? r.result.result.value : undefined;
}
await send('Runtime.enable'); await send('Page.enable');
let st = null;
for (let i = 0; i < 80; i++) {
  st = await evaluate("({ ready: !!window.__modelsReady, title: document.title, report: (document.getElementById('report')||{}).textContent })");
  if (st && st.ready) break;
  await sleep(500);
}
console.log('state:', JSON.stringify(st));
if (st && st.ready) {
  console.log('report:', JSON.stringify(await evaluate('window.__model.report')));
  console.log('volume:', await evaluate('import("./models_bake.js").then(m => m.signedVolume(window.__model.lods[0]))'));
  await sleep(500);
  const shot = await send('Page.captureScreenshot', { format: 'png' });
  if (shot.result && shot.result.data) { writeFileSync(new URL('../_model_shot.png', import.meta.url), Buffer.from(shot.result.data, 'base64')); console.log('screenshot saved'); }
  // cycle samples
  for (const name of ['tree', 'sword', 'fence']) {
    const r = await evaluate("document.getElementById('sample').value='" + name + "'; document.getElementById('sample').dispatchEvent(new Event('change'))");
    await sleep(800);
    console.log(name, JSON.stringify(await evaluate('window.__model.report.lodTris')));
  }
}
const errs = events.filter(e => e.method === 'Runtime.exceptionThrown').map(e => JSON.stringify(e.params).slice(0, 300));
if (errs.length) console.log('exceptions:', errs.slice(0, 5).join('\n'));
ws.close(); child.kill(); process.exit(0);