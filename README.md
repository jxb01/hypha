# Hypha

[![CI](https://github.com/jxb01/hypha/actions/workflows/ci.yml/badge.svg)](https://github.com/jxb01/hypha/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Powered by DeepSeek](https://img.shields.io/badge/powered%20by-DeepSeek-4D6BFE)](https://www.deepseek.com)

**English** · [中文](README.zh-CN.md)

> A bytecode runtime that lives on the GPU: kernels hot-reload in a running frame,
> one bytecode runs on CUDA and Vulkan, and every backend produces bit-identical results.

Hypha separates *how* to run from *what* to run. The compiler emits a 32-bit fixed-width
bytecode; the runtime uploads it to VRAM and either interprets it on the GPU or JIT-compiles
it to native code. **Swapping code does not restart anything, does not re-upload data, and
does not drop a frame.**

---

## Two layers, on purpose

Hypha is two things, and they are meant to be used separately.

**1. The runtime** - the product. A bytecode VM that lives on the GPU: code slots, epochs,
dispatch batching, three backends (CPU / CUDA / Vulkan), capability tables. It consumes bytecode
and nothing else. You can drive it from Rust, C (`hypha-capi`) or Python (`python/`) - the Python
emitter never touches the Hypha language.

**2. The language** - one front end that targets the runtime. A small SPMD language (`kernel`,
`buf<T>`, `lane_id()`) with a verifier in front. It exists to prove the runtime can host a real
language, and to keep the examples readable.

The only contract between them is the instruction encoding in [docs/IR.md](docs/IR.md).
Nothing in the runtime knows the language exists.

---

## Why this exists

GPU programming has three recurring pains:

1. **Hot reload is hard.** Editing one shader means recompiling, rebuilding the pipeline, and
   usually hitching for a whole frame.
2. **Nothing is portable.** CUDA, Vulkan, Metal and D3D12 each need their own implementation,
   and their semantics quietly differ.
3. **Interpretation is a toy.** Existing GPU interpreters are too slow at real occupancy.

Hypha's answer is to make **the bytecode the contract**. A CPU reference implementation pins
down the semantics; every backend only has to make the same bytecode produce the same answer.

---

## Quick start

```bash
cargo build --release

# See what a program compiles to
cargo run -q -p hypha-cli -- check examples/particles.hy

# A live window. Edit examples/particles.hy and save while it runs -> it changes immediately.
cargo run -q --release -p hypha-cli -- window examples/particles.hy \
          --lanes 4000 --arg dt=0.016 --arg g=0.6

# Headless: watch an FPS counter, hot-reload it by saving the file
cargo run -q -p hypha-cli -- watch examples/counter.hy --lanes 256 --seconds 9

# File in, file out
cargo run -q -p hypha-cli -- run examples/scale.hy \
          --lanes 16 --arena 256 --in in.bin --save out.bin --dump 4
```

No GPU needed to build or test: GPU tests skip themselves, and the CUDA backend reports
`no GPU` at runtime instead of failing to link.

---

## Architecture

```
.hy source
   |  lexer / parser / codegen (front end, pure Rust)
   v
bytecode (32-bit fixed width, 64 opcodes)
   |  verifier: structured control flow, register bounds, effect checks, no recursion
   v
+--------------+------------------+--------------------+
| CPU ref interp| CUDA  T0 / T1     | Vulkan T0 / T1      |
| semantic base | interpret / NVRTC | interpret / naga    |
+--------------+------------------+--------------------+
   |                 |                   |
   +-----------------+-------------------+
                     v
              arena (VRAM <-> RAM)
```

Three invariants:

* **One bytecode, three backends, bit-identical results** (return values, trap codes, whole arena).
* **Hot reload is a pointer swap.** The old version is reclaimed only after its last in-flight dispatch.
* **Capabilities are part of the interface.** What a backend can do is declared in `Caps`, not in prose.

---

## The language today

```rust
type Particle = { px: f32, py: f32, vx: f32, vy: f32 }

fn drag(v: f32) -> f32 {
  return v * 0.995;
}

kernel step(p: buf<Particle>, n: i32, dt: f32, g: f32) {
  var i = lane_id();
  if i >= n { return; }

  var q = p[i];            // local struct value
  assert(q.py >= 0.0);     // traps with code 7

  q.vy = drag(q.vy) + g * dt;
  q.px = q.px + q.vx * dt;
  q.py = q.py + q.vy * dt;

  if q.px < 0.0 { q.px = 0.0 - q.px; q.vx = 0.0 - q.vx; }
  if q.px > 1.0 { q.px = 2.0 - q.px; q.vx = 0.0 - q.vx; }

  p[i] = q;
}
```

Supported: `i32` / `f32`, structs, `buf<T>` buffers, multiple kernels, functions (inlined),
`var` / `if` / `while` / `return`, `assert`, `print`, and the cross-lane `ballot` / `compact` / `scan`.


### A second front end, in Python

`python/hypha_py.py` compiles a restricted Python subset straight to the same bytecode -
no Rust involved, because the runtime only ever sees bytecode:

```python
class Particle(Struct):
    px: f32
    py: f32
    vx: f32
    vy: f32

@kernel
def step(p: buf(Particle), n: i32, dt: f32, g: f32):
    i = lane_id()
    if i >= n:
        return
    q = p[i]
    q.vy = q.vy + g * dt
    p[i] = q
```

`python python/test_particles.py` compiles this, runs the result through the C ABI (CPU) and
the CUDA backend, and checks both against a plain Python loop:

```
python source -> 488 byte module, kernels ['step']
python vs cpu interpreter : max diff 3.725e-09
python vs cuda backend    : max diff 3.725e-09
```


### Driving it from Python (RL-shaped workloads)

`python/hypha_runtime.py` wraps the C ABI and lets Python choose a backend at runtime.
The arena is a numpy buffer, updated in place:

```python
from hypha_runtime import Runtime

rt = Runtime(backend="cuda", lanes=65536)
mod = rt.load(blob)
rt.run(mod, arena)          # 65 536 environments stepped in one launch
```

`examples/env_grid.py` runs that many grid-world environments in parallel. Each environment
draws its own action from a per-lane PRNG, so a whole rollout fits in one dispatch:

```python
rt.run(mod, arena)              # one step, one round trip
rt.run_batch(mod, arena, 100)   # 100 steps, one round trip
```

64 lanes x 50 steps are checked against a plain Python reference, both single-step and
batched. Throughput:

| envs | steps per dispatch | backend | env-steps/s |
|---|---|---|---|
| 4 096 | 1 | cuda | 8.7 M |
| 4 096 | 100 | cuda | **131.6 M** |
| 4 096 | 100 | cpu | 6.8 M |
| 65 536 | 1 | cuda | 29.4 M |
| 65 536 | 100 | cuda | **1.48 B** |

Batching is the whole story: one upload, N dispatches, one readback. At 65 536 environments
it is a 50x difference over one-step-per-dispatch.


### Multi-kernel pipelines

An RL step is rarely one kernel: it is policy then env. A pipeline runs a plan of
(function, repeats) pairs, so several kernels and several steps share one round trip:

```python
plan = [(policy_index, 1), (env_index, 1)]
rt.run_pipeline(mod, arena, steps=100, plan=plan)
```

`examples/env_pipeline.py` - 4096 environments, two kernels per step, checked against a
plain Python reference in both modes:

| mode | steps/s | env-steps/s |
|---|---|---|
| sequential, 2 round trips per step | 1 886 | 7.7 M |
| 100 steps per dispatch | 53 785 | **220 M** |


### Neural translation with DeepSeek, and a compile gate

The translator below is powered by [DeepSeek](https://www.deepseek.com) (`deepseek-chat`).

**What is model-driven here, and what is not.** The translator is model-driven; the runtime,
the ISA, the three backends and the tests are not. That split is the point: the bytecode
contract is strict enough that a model can write kernels against it, and the verifier, the CPU
oracle and the differential gate catch everything it gets wrong. Model-written code is only
safe to accept because the target is checkable.

`python/translate.py` asks DeepSeek to rewrite kernels into Hypha, then refuses anything that
does not compile and run:

```bash
python python/translate.py examples/to_translate.py              # one file
python python/translate.py --dir kernels --glob '*.cu' --from cuda  # batch
```

The loop is translate -> compile (verifier) -> run -> on failure, feed the error back and
retry. The model is the replaceable part; the gate is the point.

```
translating to_translate (python) with deepseek-chat
  round 1: compiled -> 904 bytes, ['integrate', 'spring_force']
  round 1: ran on the CPU backend without traps
```

A CUDA C file comes out just as clean:

```python
@kernel
def saxpy(y: buf(f32), x: buf(f32), a: f32, n: i32):
    i = lane_id()
    if i >= n:
        return
    y[i] = a * x[i] + y[i]
```

The API key is never committed: it comes from `DEEPSEEK_API_KEY` or a gitignored
`.deepseek_key` file. Any OpenAI-compatible endpoint can be swapped in, but DeepSeek is the
default and the configuration this project is developed and measured against.


The gate checks math, not just syntax. `python/difftest.py` generates random inputs, runs the
original function and the translated kernel, and compares the results:

```
round 1: compile error: unsupported call Particle
round 2: compiled -> 664 bytes, ['integrate', 'spring_force']
    differential harness error: unknown element type Particle
round 3: compiled -> 256 bytes, ['integrate', 'spring_force']
    integrate: max abs diff 0.000e+00, rel 0.000e+00 -> match
    spring_force: max abs diff 0.000e+00, rel 0.000e+00 -> match
  round 3: differential test passed
```

Two failures got repaired automatically there: the model first invented a `Particle()`, then used
a struct the harness could not compare. The contract it enforces:

* one buffer per source array parameter, same name and order
* one extra buffer named `out` that receives the return value
* then `n: i32`, then the scalar parameters

CUDA C has no executable reference, so those files pass the compile gate only.


#### Configuration

Defaults point at DeepSeek; any OpenAI-compatible endpoint works:

```bash
# key: --key, or DEEPSEEK_API_KEY / HYPHA_API_KEY / OPENAI_API_KEY, or .deepseek_key
python python/translate.py examples/to_translate.py --key sk-...

# endpoint: DeepSeek by default, override for OpenAI / Ollama / vLLM
python python/translate.py examples/to_translate.py \
    --api-url https://api.openai.com/v1 --model gpt-4o-mini
```

See `python/translate.env.example`. Missing keys are never committed: `.deepseek_key` is
gitignored, and the script prints only a masked key.


### Policy head on the GPU

`examples/nn_kernels.py` has matmul, relu and argmax-row kernels written in the Python
subset, verified against NumPy:

```
matmul   : 64x128x32, max rel diff 3.06e-07 -> match
relu     : 256 elements, max diff 0.00e+00 -> match
argmax   : 64x32, match
forward  : 4096 envs x (128x32), 3.76 ms/pass, 8.9 GFLOP/s
```

`python/hypha_arena.py` lays the arena out by name, so kernels and host code agree on
offsets without either side hard-coding numbers.


### Application example: an RL environment on the GPU

`examples/dla_env.py` is a 2-agent resource-arena environment as a Hypha kernel, ported
from a numpy reference and verified against it (`max obs diff 2.98e-08`, 0 bad steps).
`examples/dla_train.py` trains a PyTorch policy on top of it:

```
update   1  mean return   0.22
update  30  mean return   2.64
update  60  mean return   3.26       (13x, end to end 181k env-steps/s)
```

The training loop only swaps the env; observation, reward and done keep the shapes of
the numpy original, and obs/rew/done are views into the arena.

---

## Measured numbers

| Metric | Value | Where |
|---|---|---|
| Particle kernel, compiled | **25 bytecode words** | - |
| Counter kernel module | **116 bytes** | - |
| CUDA T0 -> T1 speedup | **14-19x** | desktop |
| CUDA T0 -> T1 speedup | **26.7x** | Adreno 810 phone |
| CUDA batched dispatch | **10.4 us/launch** (25.5x) | RTX 5060 |
| Vulkan batched dispatch | **17 us/launch** | RTX 5060 |
| 10 000 particles | **96 000 fps** | CUDA, batched |
| Hot-reload worst frame | **0.399 ms** (CUDA) / 2.02 ms (Vulkan) | compile on a worker thread |
| Live window | **80 fps, 10.6 ms/frame** | 4000 particles, incl. CPU rasterisation |

---

## Verified on

| Platform | Implementation | Result |
|---|---|---|
| CPU | sequential interpreter + lockstep SIMT oracle | semantic baseline |
| NVIDIA RTX 5060 | CUDA + Vulkan | everything passes |
| Intel UHD 770 | Vulkan | everything passes (subgroups 8/16/32) |
| WSL / lavapipe | Vulkan (pure CPU, no GPU) | tests pass |
| Android emulator | Vulkan (gfxstream) | benchmarks pass |
| **vivo V2456A / Adreno 810** | Vulkan 1.3.284 | T1 26.7x, cross-lane all pass (**hardware subgroup 64**) |

Cross-lane units are fixed at 32 lanes, **independent of the hardware subgroup width**.
That was the riskiest design assumption; it now has real-device evidence on hardware whose
subgroups are 64 wide.

---

## What works / what does not

**Works:**

* Write kernels over buffers, run them on CPU / CUDA / Vulkan with bit-identical results
* Hot-reload a running program by saving the file (also inside the live window)
* File in, file out; `print` to the terminal
* Emit bytecode from Python (or any language) without touching Hypha source

**Does not work yet:**

* No `for`, arrays, strings, modules, standard library or package manager
* `print` only takes integers; the Vulkan backend does not implement it yet
* No early `return` from functions, no recursion
* Vulkan T1 rejects cross-lane ops (explicit error); CUDA T1 does not detect divergence
* Android deployment is `adb push` only, there is no APK

---

## Layout

```
crates/
  runtime/            the GPU runtime: consumes bytecode, knows nothing about the language
    hypha-core/         ISA, verifier, CPU interpreter, lockstep oracle, code slots, backend trait
    hypha-cuda/         CUDA backend: T0 interpreter (two kernels) + T1 codegen + NVRTC
    hypha-vk/           Vulkan backend: T0 interpreter (two variants) + T1 WGSL codegen + naga
    hypha-capi/         C ABI (embed it from any language)
    hypha-cli/          hypha command line: check / build / run / watch / window
  language/           a front end that targets the runtime
    hypha-lang/         lexer / parser / types / codegen (inlining, struct lowering)
python/               another front end: emits bytecode without Hypha source
docs/                 protocol, IR, cross-lane, specialization, portability, ...
examples/             runnable .hy programs
```

---

## Docs

| Document | Contents |
|---|---|
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | code slots, dispatch, fallback, verification (incl. R1.8) |
| [docs/LANGUAGE.md](docs/LANGUAGE.md) | lane / group / grid semantics, effects, hot-reload epochs |
| [docs/IR.md](docs/IR.md) | 32-bit instruction format, 64 opcodes, verifier invariants |
| [docs/OPTIMIZER.md](docs/OPTIMIZER.md) | tiers (T0/T0.5/T1/T2), thresholds, recorded negative results |
| [docs/CROSSLANE.md](docs/CROSSLANE.md) | cross-lane semantics: unit, divergence trap, per-backend implementation |
| [docs/SPECIALIZATION.md](docs/SPECIALIZATION.md) | general vs. specialised: when platform-specific code is allowed |
| [docs/PORTABILITY.md](docs/PORTABILITY.md) | platform matrix, capability table |
| [docs/VULKAN.md](docs/VULKAN.md) | Vulkan backend notes (incl. real-device data) |
| [docs/EMBEDDING.md](docs/EMBEDDING.md) | C ABI and Python embedding example |
| [docs/WM_ARENA.md](docs/WM_ARENA.md) | a real port: 220x over NumPy, and the two levers that got there |
| [web/README.md](web/README.md) | WebGPU demo: the T0 interpreter runs in the browser, render reads the same arena, kernel hot swap |
| [hypha-model](https://github.com/jxb01/hypha-model) | separate repo: HTML-like model authoring (`<h-model>` → bake → optimize → WebGPU) |

---

## Security posture

A kernel can only touch the arena the host hands it. There is no allocation, no file or
network access, no pointer arithmetic, no self-modifying code, no recursion (`CALL` no longer
exists), and no persistence: the module lives in VRAM only while it is loaded. Bounds and a
watchdog are enforced on every backend.

14 adversarial cases (out-of-bounds read/write, wild registers, infinite loops, hand-built
bytecode that skips the front end, cross-lane abuse) stop on CPU, CUDA and Vulkan:
`N cases, 0 did NOT stop the attack`. See [docs/SECURITY.md](docs/SECURITY.md).

The sandbox prevents memory unsafety and runaway execution, not resource abuse by the host;
that boundary is stated explicitly there.

## Status

**84 tests**, three backends, six hardware implementations (CPU / NVIDIA CUDA / NVIDIA Vulkan /
Intel Vulkan / llvmpipe / Adreno).

Three front ends share one runtime: the Hypha language (`crates/language`), a Python subset
(`python/hypha_py.py`), and a model-driven translator (`python/translate.py`) that refuses any
kernel that fails to compile or to match the original math.

What it has been used for:

* a live particle window (hot reload, 80 fps)
* a parallel-env RL loop (multi-kernel pipelines, 220M env-steps/s)
* a 2-agent resource-arena environment ported from numpy, verified bit-for-bit
  (`max obs diff 2.98e-08`) and trained end to end (mean return 0.22 -> 3.26)

Known gaps, in the order they would bite:

1. `EXP` is the only instruction whose results may differ across backends (up to 2 ulp); everything else is bit-identical
2. no softmax kernel yet, so sampling still happens on the host
3. Vulkan does not implement `print`, and T1-Vulkan rejects cross-lane ops
4. no zero-copy sharing with CUDA tensors (every dispatch copies the arena both ways)
5. Android is `adb push` only, there is no APK

```bash
cargo test                       # 84 tests
python examples/dla_env.py --check   # differential test vs the numpy reference
python examples/dla_train.py         # the RL showcase
```

---

## 中文简介

Hypha 是一个**跑在 GPU 上的字节码运行时**：代码常驻显存、改一行热更新不掉帧、
同一份字节码在 CUDA 与 Vulkan 上给出逐位一致的结果。

完整中文文档见 [README.zh-CN.md](README.zh-CN.md)：

* 已用六种硬件验证（含真机 Adreno 810，跨 lane 在子组宽度 64 的硬件上仍按 32 单元工作）
* 后端接近完成；语言还是「能写 kernel 的 DSL」，离「能写程序」差宿主语言、标准库、打包

协议、IR、跨 lane、特化等设计文档都在 [docs/](docs/)。