// Minimal CDP driver for the headless WebGPU smoke test.
import { spawn } from 'node:child_process';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const EDGE = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const URL = process.argv[2] || 'http://127.0.0.1:8123/index.html?test=1';
const PORT = 9333;
const profile = mkdtempSync(join(tmpdir(), 'hypha-edge-'));
const args = ['--headless=new', '--remote-debugging-port=' + PORT, '--user-data-dir=' + profile,
  '--disable-gpu-sandbox', '--enable-unsafe-webgpu', '--enable-features=WebGPU',
  '--window-size=1280,900', '--no-first-run', '--no-default-browser-check', URL];
const child = spawn(EDGE, args, { stdio: 'ignore', detached: false });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function getTarget() {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch('http://127.0.0.1:' + PORT + '/json/list');
      const list = await r.json();
      const page = list.find((t) => t.type === 'page' && t.url.includes('index.html'));
      if (page) return page;
    } catch {}
    await sleep(250);
  }
  throw new Error('no page target');
}
const target = await getTarget();
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
let id = 0;
const pending = new Map();
const events = [];
ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
  else if (msg.method) events.push(msg);
};
function send(method, params) {
  return new Promise((res) => {
    const myId = ++id;
    pending.set(myId, res);
    ws.send(JSON.stringify({ id: myId, method, params: params || {} }));
  });
}
async function evaluate(expr) {
  const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.result && r.result.exceptionDetails) return { error: JSON.stringify(r.result.exceptionDetails).slice(0, 500) };
  return r.result && r.result.result ? r.result.result.value : undefined;
}
await send('Runtime.enable');
await send('Console.enable');
await send('Page.enable');
await sleep(1500);
const probe = await evaluate("({ gpu: !!navigator.gpu, title: document.title, log: document.getElementById('log') ? document.getElementById('log').textContent : null })");
console.log('probe:', JSON.stringify(probe));
// wait for ready / test-done
let state = null;
for (let i = 0; i < 60; i++) {
  state = await evaluate("({ title: document.title, ready: !!(window.__hypha && window.__hypha.ready), frames: window.__hypha ? window.__hypha.frames() : -1, kernel: window.__hypha ? window.__hypha.kernel() : null, log: document.getElementById('log') ? document.getElementById('log').textContent : null })");
  if (state && (state.title === 'test-done' || state.title === 'error' || state.title === 'no-webgpu' || state.title === 'no-adapter')) break;
  await sleep(500);
}
console.log('state:', JSON.stringify(state));
const errors = events.filter((e) => e.method === 'Runtime.exceptionThrown' || e.method === 'Console.messageAdded').map((e) => JSON.stringify(e.params).slice(0, 400));
if (errors.length) console.log('events:', errors.slice(0, 8).join('\n'));
if (state && state.ready) {
  const shot = await send('Page.captureScreenshot', { format: 'png' });
  if (shot.result && shot.result.data) { writeFileSync(new URL('../_shot.png', import.meta.url), Buffer.from(shot.result.data, 'base64')); console.log('screenshot saved'); }
}
ws.close();
try { child.kill(); } catch {}
process.exit(0);