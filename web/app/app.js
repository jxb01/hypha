// Hypha on WebGPU: the T0 WGSL interpreter runs the bytecode in VRAM; the render
// pipeline reads particle state from the same arena buffer. Swapping a kernel
// is just writing new words into the code/const/jump buffers.

const N = 8192;
const DT = 1 / 60;
const G = 0.6;
const HEADER_WORDS = 4;
const PART_STRIDE = 4;
const ARENA_BYTES = HEADER_WORDS * 4 + N * PART_STRIDE * 4;
const OUTS_BYTES = N * 3 * 4;
const CODE_WORDS = 4096;
const CONST_WORDS = 256;
const JUMPS_WORDS = 4096;
const STEP_LIMIT = 100000;

const logEl = document.getElementById('log');
const logs = [];
function log(s) { logs.push(s); logEl.textContent = logs.join('\n'); }

const canvas = document.getElementById('c');

async function main() {
  const params = new URLSearchParams(location.search);
  const testMode = params.has('test');
  if (!navigator.gpu) { log('ERROR: navigator.gpu is not available in this browser'); document.title = 'no-webgpu'; return; }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) { log('ERROR: requestAdapter() returned null'); document.title = 'no-adapter'; return; }
  const device = await adapter.requestDevice();
  const info = adapter.info || {};
  log('adapter: ' + [info.vendor || '?', info.architecture || '?', info.device || '?'].join(' / '));

  const [kernels, interpSrc, renderSrc] = await Promise.all([
    fetch('./kernels.json').then((r) => r.json()),
    fetch('./interp.wgsl').then((r) => r.text()),
    fetch('./render.wgsl').then((r) => r.text()),
  ]);

  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const codeBuf = device.createBuffer({ size: CODE_WORDS * 4, usage });
  const constBuf = device.createBuffer({ size: CONST_WORDS * 4, usage });
  const jumpBuf = device.createBuffer({ size: JUMPS_WORDS * 4, usage });
  const arenaBuf = device.createBuffer({ size: ARENA_BYTES, usage });
  const outsBuf = device.createBuffer({ size: OUTS_BYTES, usage });
  const hdrBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  // ---- initial arena: header words + particles ----
  const arena = new ArrayBuffer(ARENA_BYTES);
  const u32 = new Uint32Array(arena);
  const f32 = new Float32Array(arena);
  u32[0] = HEADER_WORDS * 4; // byte offset of the particle array
  u32[1] = N;
  f32[2] = DT;
  f32[3] = G;
  let seed = 0x12345678;
  function rnd() { seed = (seed * 1664525 + 1013904223) >>> 0; return (seed >>> 8) / 16777216; }
  for (let i = 0; i < N; i++) {
    const w = HEADER_WORDS + i * PART_STRIDE;
    f32[w] = 0.05 + 0.9 * rnd();
    f32[w + 1] = 0.05 + 0.9 * rnd();
    f32[w + 2] = (rnd() - 0.5) * 0.3;
    f32[w + 3] = (rnd() - 0.5) * 0.3;
  }
  device.queue.writeBuffer(arenaBuf, 0, arena);

  // ---- compute pipeline: the Hypha T0 interpreter ----
  const computeModule = device.createShaderModule({ code: interpSrc });
  const computeInfo = await computeModule.getCompilationInfo();
  for (const m of computeInfo.messages) if (m.type === 'error') log('interp.wgsl: ' + m.message);
  const computePipeline = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module: computeModule, entryPoint: 'main' },
  });
  const computeBind = device.createBindGroup({
    layout: computePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: codeBuf } },
      { binding: 1, resource: { buffer: constBuf } },
      { binding: 2, resource: { buffer: jumpBuf } },
      { binding: 3, resource: { buffer: arenaBuf } },
      { binding: 4, resource: { buffer: outsBuf } },
      { binding: 5, resource: { buffer: hdrBuf } },
    ],
  });

  // ---- render pipeline: reads the same arena buffer in the vertex shader ----
  const renderModule = device.createShaderModule({ code: renderSrc });
  const renderPipeline = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module: renderModule, entryPoint: 'vs' },
    fragment: {
      module: renderModule,
      entryPoint: 'fs',
      targets: [{
        format: navigator.gpu.getPreferredCanvasFormat(),
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        },
      }],
    },
    primitive: { topology: 'triangle-list' },
  });
  const renderBind = device.createBindGroup({
    layout: renderPipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: arenaBuf } }],
  });

  const ctx = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });

  // ---- kernel management ----
  let current = null;
  function setKernel(name) {
    const k = kernels.kernels[name];
    if (!k) return;
    const t0 = performance.now();
    device.queue.writeBuffer(codeBuf, 0, new Uint32Array(k.code));
    device.queue.writeBuffer(constBuf, 0, new Uint32Array(k.consts));
    device.queue.writeBuffer(jumpBuf, 0, new Uint32Array(k.jumps));
    device.queue.writeBuffer(hdrBuf, 0, new Uint32Array([N, k.n_params, k.entry, STEP_LIMIT]));
    const ms = performance.now() - t0;
    current = name;
    document.getElementById('kname').textContent = name;
    document.getElementById('swap').textContent = ms.toFixed(2);
    for (const b of document.querySelectorAll('button[data-k]')) b.classList.toggle('on', b.dataset.k === name);
    log('kernel -> ' + name + ' (' + k.code.length + ' words, swap ' + ms.toFixed(2) + ' ms)');
  }
  for (const b of document.querySelectorAll('button[data-k]')) {
    b.addEventListener('click', () => setKernel(b.dataset.k));
  }
  setKernel('gravity');

  // ---- frame loop ----
  let frames = 0;
  let fpsFrames = 0;
  let fpsT = performance.now();
  function frame() {
    const enc = device.createCommandEncoder();
    const cpass = enc.beginComputePass();
    cpass.setPipeline(computePipeline);
    cpass.setBindGroup(0, computeBind);
    cpass.dispatchWorkgroups(Math.ceil(N / 32));
    cpass.end();
    const rpass = enc.beginRenderPass({
      colorAttachments: [{
        view: ctx.getCurrentTexture().createView(),
        clearValue: { r: 0.016, g: 0.02, b: 0.035, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    rpass.setPipeline(renderPipeline);
    rpass.setBindGroup(0, renderBind);
    rpass.draw(6, N);
    rpass.end();
    device.queue.submit([enc.finish()]);
    frames++;
    fpsFrames++;
    const now = performance.now();
    if (now - fpsT >= 500) {
      document.getElementById('fps').textContent = (fpsFrames * 1000 / (now - fpsT)).toFixed(0);
      fpsFrames = 0;
      fpsT = now;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  async function readArena() {
    const staging = device.createBuffer({ size: ARENA_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(arenaBuf, 0, staging, 0, ARENA_BYTES);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return out;
  }
  async function readTraps() {
    const staging = device.createBuffer({ size: OUTS_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(outsBuf, 0, staging, 0, OUTS_BYTES);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    let traps = 0;
    for (let i = 0; i < N; i++) if (out[i * 3] !== 0) traps++;
    return traps;
  }

  window.__hypha = { ready: true, frames: () => frames, kernel: () => current, swap: setKernel, readArena, readTraps, log };
  if (window.__TAURI__ && window.__TAURI__.core) {
    try {
      const info = await window.__TAURI__.core.invoke('host_info');
      log('tauri: ' + JSON.stringify(info));
    } catch (e) { log('tauri ipc failed: ' + e); }
  }
  document.title = 'ready';

  if (testMode) {
    // headless smoke test: run, swap, run, check the arena actually moved
    await new Promise((r) => setTimeout(r, 900));
    const before = await readArena();
    const f0 = frames;
    setKernel('swirl');
    await new Promise((r) => setTimeout(r, 900));
    const after = await readArena();
    const trapsAfter = await readTraps();
    let moved = 0;
    for (let i = 0; i < N; i++) {
      const w = HEADER_WORDS + i * PART_STRIDE;
      if (before[w] !== after[w] || before[w + 1] !== after[w + 1]) moved++;
    }
    let nan = 0;
    for (let i = 0; i < N; i++) {
      const w = HEADER_WORDS + i * PART_STRIDE;
      if (!Number.isFinite(after[w]) || !Number.isFinite(after[w + 1])) nan++;
    }
    log('TEST frames=' + frames + ' f0=' + f0 + ' moved=' + moved + '/' + N + ' traps=' + trapsAfter + ' nan=' + nan);
    document.title = 'test-done';
  }
}

main().catch((e) => { log('ERROR: ' + (e && e.stack ? e.stack : e)); document.title = 'error'; });