# Hypha → WebGPU

A single HTML page: the Hypha T0 WGSL interpreter runs bytecode inside the browser's
WebGPU device, and the render pipeline reads particle state from the same arena storage
buffer the interpreter writes. Switching the kernel rewrites `code` / `konst` / `jumps`,
leaves the arena alone — the simulation continues under new rules.

![screenshot](../docs/webgpu-demo.png)

## Run

```bash
python web/build_kernels.py                 # compile the demo kernels -> web/app/kernels.json
node web/tools/serve.mjs web/app 8137       # any static server works
# open http://127.0.0.1:8137/index.html
```

Requires a WebGPU-capable browser: Chrome / Edge 113+, Safari 26+.

Headless smoke test (Edge with the DevTools protocol, no display needed):

```bash
node web/tools/cdp_probe.mjs http://127.0.0.1:8137/index.html?test=1
```

It prints `TEST frames=... moved=8192/8192 traps=0 nan=0` when the arena is really moving
and the hot swap was applied.

## What is where

| file | role |
|---|---|
| `app/index.html`, `app/app.js` | page, WebGPU setup, frame loop, kernel buttons |
| `app/interp.wgsl` | the T0 interpreter, made Tint-uniform for WebGPU |
| `app/render.wgsl` | instanced quads; the vertex shader reads arena words directly |
| `build_kernels.py` | compiles the three demo kernels (Python subset) to code/const/jumps |
| `tools/cdp_probe.mjs` | headless Edge CDP smoke test |
| `tools/tauri_probe.mjs` | same against a running Tauri WebView2 |
| `tools/serve.mjs` | tiny static server (no dependencies) |
| `tauri/` | Tauri 2 shell around `app/` |

## How the hot swap works

```
compute pass:  interp.wgsl --(code, konst, jumps)--> arena (storage buffer, f32/u32)
render pass:   render.wgsl --(same arena buffer, vertex shader)--> canvas
swap:          queue.writeBuffer(codeBuf, new words)   // no pipeline rebuild
```

- The arena is a normal `GPUBuffer` with `STORAGE | COPY_DST`. The compute and the render
  pipeline share it; there is no CPU round-trip.
- T0 is an interpreter: swapping a kernel is just replacing the code words. Measured at
  0.10 ms for a 114-word kernel (the `writeBuffer` call); state is untouched.
- 8192 particles, 960x540, 180 fps on an RTX 5060 (headless Edge), traps 0.

### Difference from the Vulkan WGSL

Tint's uniformity analysis rejects `workgroupBarrier` inside a loop whose `break` /
`continue` depends on workgroup-shared state. `app/interp.wgsl` therefore:

1. loads the shared flags with `workgroupUniformLoad` (uniform by construction), and
2. replaces the `continue`s with nested `if` / `else` branches.

The language semantics are unchanged: the Rust/Vulkan interpreter and this one execute the
same tokens. (Verified by the same kernels + the spot checks above; the Vulkan WGSL is the
reference.)

## Tauri

`web/tauri` is a Tauri 2 shell that loads `web/app` as its frontend (`frontendDist`), with a
`host_info` command to prove the IPC path:

```bash
cd web/tauri
npm install
npx tauri dev        # Windows: WebView2 (Chromium) -> WebGPU works
```

Verified on Windows: WebView2 shows the same page (`adapter: nvidia / blackwell`), the
`tauri: {"name":"hypha-webgpu",...}` line comes back from `invoke('host_info')`, and swapping
`gravity -> swirl` inside the running window works (0.10 ms).

To debug the WebView2 from outside:

```powershell
$env:WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS='--remote-debugging-port=9444'
npx tauri dev
# other terminal:
node web/tools/tauri_probe.mjs 9444 swap
```

## Platform notes

| platform | WebGPU |
|---|---|
| Chrome / Edge (Windows) | yes |
| Tauri WebView2 (Windows) | yes (verified) |
| Safari 26+ (macOS/iOS) | yes |
| Linux WebKitGTK (Tauri) | no WebGPU |

The tests above ran with a real GPU (NVIDIA RTX 5060 Laptop, WebGPU adapter `nvidia/blackwell`).