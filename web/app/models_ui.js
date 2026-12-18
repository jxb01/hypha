// models_ui.js — model workbench: <h-model> HTML -> bake -> optimize -> WebGPU
import { bakeModel } from './models_bake.js';

const canvas = document.getElementById('c');
const srcEl = document.getElementById('src');
const reportEl = document.getElementById('report');
const sampleEl = document.getElementById('sample');
const savedEl = document.getElementById('saved');
const statusEl = document.getElementById('status');

let device, context, format, pipeline, depthView, uniformBuf, bindGroup;
let vb = null, ib = null, idxCount = 0;
let currentBaked = null;
let lodIndex = 0;
let angle = 0.7;

const SHADER = `
struct U { viewProj: mat4x4<f32>, light: vec4<f32>, eye: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) col: vec3<f32>,
};

@vertex
fn vs(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec3<f32>) -> VOut {
  var o: VOut;
  o.pos = u.viewProj * vec4<f32>(p, 1.0);
  o.wpos = p; o.nrm = n; o.col = c;
  return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
  let n = normalize(i.nrm);
  let l = normalize(u.light.xyz);
  let v = normalize(u.eye.xyz - i.wpos);
  let ndl = max(dot(n, l), 0.0);
  let h = normalize(l + v);
  let spec = pow(max(dot(n, h), 0.0), 32.0) * 0.30;
  let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.15;
  let c = i.col * (0.28 + 0.85 * ndl) + vec3<f32>(spec + rim);
  return vec4<f32>(c, 1.0);
}
`;

// ---- column-major matrices for the shader --------------------------------
function perspective(fovY, aspect, near, far) {
  const f = 1 / Math.tan(fovY / 2);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far / (near - far), -1,
    0, 0, near * far / (near - far), 0,
  ]);
}
function lookAt(eye, center, up) {
  const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  const norm = (a) => { const l = Math.hypot(...a) || 1; return [a[0]/l, a[1]/l, a[2]/l]; };
  const z = norm(sub(eye, center));
  const x = norm(cross(up, z));
  const y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
  ]);
}
function mul4(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0; for (let k = 0; k < 4; k++) s += a[k*4+r] * b[c*4+k];
    o[c*4+r] = s;
  }
  return o;
}

async function initGpu() {
  if (!navigator.gpu) throw new Error('navigator.gpu not available (need Chrome/Edge 113+ or Safari 26+)');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('no WebGPU adapter');
  device = await adapter.requestDevice();
  context = canvas.getContext('webgpu');
  format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  const module = device.createShaderModule({ code: SHADER });
  pipeline = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: {
      module, entryPoint: 'vs',
      buffers: [{
        arrayStride: 36,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x3' },
        ],
      }],
    },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });

  uniformBuf = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: uniformBuf } }],
  });
  const depthTex = device.createTexture({ size: [canvas.width, canvas.height], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  depthView = depthTex.createView();
}

function upload(mesh) {
  if (vb) vb.destroy();
  if (ib) ib.destroy();
  const n = mesh.pos.length / 3;
  const inter = new Float32Array(n * 9);
  for (let i = 0; i < n; i++) {
    inter.set(mesh.pos.subarray(i*3, i*3+3), i*9);
    inter.set(mesh.nrm.subarray(i*3, i*3+3), i*9+3);
    inter.set(mesh.col.subarray(i*3, i*3+3), i*9+6);
  }
  vb = device.createBuffer({ size: inter.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(vb, 0, inter);
  ib = device.createBuffer({ size: mesh.idx.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(ib, 0, mesh.idx);
  idxCount = mesh.idx.length;
}

function fmtInt(n) { return n.toLocaleString('en-US'); }

function showReport(b) {
  const r = b.report;
  reportEl.textContent = [
    r.name + '  ·  ' + fmtInt(r.parts) + ' parts',
    'source  ' + fmtInt(r.sourceTris) + ' triangles (unindexed)',
    'welded  ' + fmtInt(r.weldedTris) + ' triangles, ' + fmtInt(r.weldedVerts) + ' vertices, ' + (r.bytes[0] / 1024).toFixed(1) + ' KB',
    'LOD     ' + r.lodTris.map(fmtInt).join('  →  '),
    'bytes   ' + r.bytes.map(x => (x / 1024).toFixed(1) + ' KB').join('  /  '),
    'AABB    [' + r.aabb.min.map(x => x.toFixed(2)).join(', ') + '] .. [' + r.aabb.max.map(x => x.toFixed(2)).join(', ') + ']',
    'bake    ' + r.ms + ' ms',
  ].join('\n');
}

function setLod(i) {
  if (!currentBaked) return;
  lodIndex = i;
  upload(currentBaked.lods[i]);
  for (const b of document.querySelectorAll('button[data-lod]')) b.classList.toggle('on', +b.dataset.lod === i);
  statusEl.textContent = currentBaked.report.name + ' · LOD' + i + ' · ' + fmtInt(currentBaked.report.lodTris[i]) + ' △';
}

function doBake(src) {
  try {
    const b = bakeModel(src);
    currentBaked = b;
    setLod(0);
    showReport(b);
    window.__model = b;
    document.title = 'model:' + b.name;
  } catch (e) {
    reportEl.textContent = '烘焙失败: ' + (e && e.message ? e.message : e);
    statusEl.textContent = 'error';
  }
}

// ---- saved models (localStorage) -----------------------------------------
const KEY = 'hypha.models.v1';
function loadDb() { try { return JSON.parse(localStorage.getItem(KEY) || '{}'); } catch { return {}; } }
function saveDb(db) { localStorage.setItem(KEY, JSON.stringify(db)); }
function refreshSaved(select) {
  const db = loadDb();
  savedEl.innerHTML = '<option value="">已保存的模型…</option>';
  for (const k of Object.keys(db)) {
    const o = document.createElement('option');
    o.value = k; o.textContent = k;
    savedEl.appendChild(o);
  }
  if (select) savedEl.value = select;
}

function frame(t) {
  angle += 0.005;
  const eye = [Math.sin(angle) * 2.7, 1.8, Math.cos(angle) * 2.7];
  const view = lookAt(eye, [0, 0.55, 0], [0, 1, 0]);
  const proj = perspective(50 * Math.PI / 180, canvas.width / canvas.height, 0.05, 50);
  const vp = mul4(proj, view);
  const u = new Float32Array(24);
  u.set(vp, 0);
  u.set([0.55, 0.8, 0.35, 0], 16);
  u.set([eye[0], eye[1], eye[2], 0], 20);
  device.queue.writeBuffer(uniformBuf, 0, u);

  const enc = device.createCommandEncoder();
  const pass = enc.beginRenderPass({
    colorAttachments: [{
      view: context.getCurrentTexture().createView(),
      clearValue: { r: 0.025, g: 0.03, b: 0.05, a: 1 },
      loadOp: 'clear', storeOp: 'store',
    }],
    depthStencilAttachment: { view: depthView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  if (idxCount > 0) {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.setVertexBuffer(0, vb);
    pass.setIndexBuffer(ib, 'uint32');
    pass.drawIndexed(idxCount);
  }
  pass.end();
  device.queue.submit([enc.finish()]);
  requestAnimationFrame(frame);
}

async function main() {
  await initGpu();
  for (const b of document.querySelectorAll('button[data-lod]')) {
    b.addEventListener('click', () => setLod(+b.dataset.lod));
  }
  document.getElementById('bake').addEventListener('click', () => doBake(srcEl.value));
  document.getElementById('save').addEventListener('click', () => {
    if (!currentBaked) return;
    const name = prompt('模型名', currentBaked.name);
    if (!name) return;
    const db = loadDb(); db[name] = srcEl.value; saveDb(db); refreshSaved(name);
    statusEl.textContent = '已保存 ' + name;
  });
  sampleEl.addEventListener('change', async () => {
    if (!sampleEl.value) return;
    const r = await fetch('./models/' + sampleEl.value + '.html');
    srcEl.value = await r.text();
    doBake(srcEl.value);
  });
  savedEl.addEventListener('change', () => {
    const db = loadDb();
    if (!db[savedEl.value]) return;
    srcEl.value = db[savedEl.value];
    doBake(srcEl.value);
  });
  refreshSaved();
  const r = await fetch('./models/crate.html');
  srcEl.value = await r.text();
  doBake(srcEl.value);
  requestAnimationFrame(frame);
  window.__modelsReady = true;
}

main().catch((e) => { reportEl.textContent = 'ERROR: ' + (e && e.stack ? e.stack : e); document.title = 'error'; });