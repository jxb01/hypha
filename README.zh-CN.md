# Hypha

[![CI](https://github.com/jxb01/hypha/actions/workflows/ci.yml/badge.svg)](https://github.com/jxb01/hypha/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Powered by DeepSeek](https://img.shields.io/badge/powered%20by-DeepSeek-4D6BFE)](https://www.deepseek.com)

[English](README.md) · **中文**

> 一个跑在 GPU 上的字节码运行时：代码常驻显存，改一行热更新，CUDA 与 Vulkan 共用同一份字节码。

Hypha 把「怎么跑」和「跑什么」彻底分开：编译器产出一段 32 位定长字节码，运行时把它上传进显存，
GPU 上要么直接解释执行，要么即时编译成机器码。**换代码不需要重启、不需要重新上传数据、不掉帧。**

---

## 两层，故意分开

Hypha 是两样东西，而且**应该分开用**。

**① 运行时（产品本体）**：跑在 GPU 上的字节码虚拟机——代码槽、epoch、批处理派发、
三个后端（CPU / CUDA / Vulkan）、能力表。它**只吃字节码**，不认识任何源码语言。
你可以从 Rust、C（`hypha-capi`）或 Python（`python/`）驱动它——那个 Python 发射器
从来没碰过 Hypha 语言。

**② 语言（一个前端）**：面向这个运行时的 SPMD 语言（`kernel`、`buf<T>`、`lane_id()`），
前面有验证器。它的作用是证明「运行时能承载一门真正的语言」，并让示例可读。

两者之间唯一的契约是 [docs/IR.md](docs/IR.md) 里的指令编码。
**运行时里没有任何一行代码知道这门语言存在。**

---

## 为什么做这个

现在的 GPU 编程有三个痛点：

1. **热更新很难**：改一个 shader 要重编译、重建管线，游戏里通常停一整帧
2. **跨平台不通用**：CUDA / Vulkan / Metal / D3D12 各写一遍，语义还各不相同
3. **解释执行不可用**：现有 GPU 解释器在宽并发下性能太差，只能做玩具

Hypha 的答案是：**字节码当契约**。语义由 CPU 参考实现钉死，每个后端只需让同一份字节码给出同一个答案。

---

## 快速开始

```bash
cargo build --release

# 看一个程序编译成什么
cargo run -q -p hypha-cli -- check examples/particles.hy

# 开一个实时窗口；运行中改 examples/particles.hy 并保存 -> 立刻生效
cargo run -q --release -p hypha-cli -- window examples/particles.hy \
          --lanes 4000 --arg dt=0.016 --arg g=0.6

# 不开窗口：终端里看帧率，存盘即热更新
cargo run -q -p hypha-cli -- watch examples/counter.hy --lanes 256 --seconds 9

# 数据从文件进、结果写到文件
cargo run -q -p hypha-cli -- run examples/scale.hy \
          --lanes 16 --arena 256 --in in.bin --save out.bin --dump 4
```

没有 GPU 也能构建和测试：GPU 测试自己跳过，CUDA 后端在运行时报 `no GPU` 而不是链接失败。

---

## 架构

```
.hy 源码
   │  lexer / parser / codegen（前端，纯 Rust）
   ▼
字节码（32 位定长，64 条指令）
   │  验证器：结构化控制流、寄存器边界、效果检查、无递归
   ▼
┌──────────────┬──────────────────┬────────────────────┐
│ CPU 参考解释器 │ CUDA   T0 / T1    │ Vulkan T0 / T1      │
│ 语义基准       │ 解释 / NVRTC 编译 │ 解释 / naga 编译     │
└──────────────┴──────────────────┴────────────────────┘
   │                    │                   │
   └────────────────────┴───────────────────┘
                        ▼
                    arena（显存 ↔ 内存）
```

三条不变量：

* **同一份字节码，三个后端逐位一致**（返回值、陷阱码、整个 arena）
* **热更新 = 换指针**：旧版本在最后一个 in-flight 派发结束后才回收
* **能力表是接口的一部分**：后端能做什么写在 `Caps` 里，调用方查得到

---

## 语言一览

```rust
type Particle = { px: f32, py: f32, vx: f32, vy: f32 }

fn drag(v: f32) -> f32 {
  return v * 0.995;
}

kernel step(p: buf<Particle>, n: i32, dt: f32, g: f32) {
  var i = lane_id();
  if i >= n { return; }

  var q = p[i];            // 局部结构体变量
  assert(q.py >= 0.0);     // 失败即 trap 7

  q.vy = drag(q.vy) + g * dt;
  q.px = q.px + q.vx * dt;
  q.py = q.py + q.vy * dt;

  if q.px < 0.0 { q.px = 0.0 - q.px; q.vx = 0.0 - q.vx; }
  if q.px > 1.0 { q.px = 2.0 - q.px; q.vx = 0.0 - q.vx; }

  p[i] = q;
}
```

支持：`i32` / `f32`、结构体、`buf<T>` 缓冲区、多个 kernel、函数（内联）、`var/if/while/return`、
`assert`、`print`、以及跨 lane 的 `ballot` / `compact` / `scan`。


### 第二个前端：Python 语法

`python/hypha_py.py` 把一个受限的 Python 子集直接编译成同一份字节码——**不经过任何 Rust 代码**，
因为运行时只认字节码：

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

`python python/test_particles.py` 编译这段代码，分别通过 C ABI（CPU）和 CUDA 后端执行，
再和一段纯 Python 循环对比：

```
python source -> 488 byte module, kernels ['step']
python vs cpu interpreter : max diff 3.725e-09
python vs cuda backend    : max diff 3.725e-09
```


### 从 Python 驱动（强化学习形态）

`python/hypha_runtime.py` 包了 C ABI，可以在运行时选后端。arena 是 numpy 缓冲，原地更新：

```python
from hypha_runtime import Runtime

rt = Runtime(backend="cuda", lanes=65536)
mod = rt.load(blob)
rt.run(mod, arena)          # 一次派发推进 65 536 个环境
```

`examples/env_grid.py` 并行跑这么多网格世界。每个环境用自己的 PRNG 抽动作，所以整段 rollout
可以塞进一次派发：

```python
rt.run(mod, arena)              # 一步，一次往返
rt.run_batch(mod, arena, 100)   # 100 步，一次往返
```

先拿 64 lane × 50 步和纯 Python 参考对比（单步和批量都验），再测吞吐：

| 环境数 | 每次派发步数 | 后端 | env-steps/s |
|---|---|---|---|
| 4 096 | 1 | cuda | 8.7 M |
| 4 096 | 100 | cuda | **131.6 M** |
| 4 096 | 100 | cpu | 6.8 M |
| 65 536 | 1 | cuda | 29.4 M |
| 65 536 | 100 | cuda | **1.48 B** |

批量就是全部：一次上传、N 次派发、一次回读。65 536 环境下一次派发跑 100 步，比一步一派发快 50 倍。


### 多内核流水线

RL 的一步很少只有一个内核：通常是「策略 → 环境」。流水线一次提交一个 (函数, 重复次数) 计划，
多个内核、多步共用一次往返：

```python
plan = [(policy_index, 1), (env_index, 1)]
rt.run_pipeline(mod, arena, steps=100, plan=plan)
```

`examples/env_pipeline.py`：4096 个环境，每步两个内核，两种模式都和纯 Python 参考对比过：

| 模式 | steps/s | env-steps/s |
|---|---|---|
| 顺序执行，每步两次往返 | 1 886 | 7.7 M |
| 每次派发 100 步 | 53 785 | **220 M** |


### 由 DeepSeek 驱动的神经网络翻译 + 编译门禁

下面的转译器由 [DeepSeek](https://www.deepseek.com)（`deepseek-chat`）驱动。

**哪些是模型驱动的，哪些不是。** 转译器是模型驱动的；运行时、指令集、三个后端和测试都不是。
这个分界正是重点：字节码契约足够严格，模型可以照着它写内核，而验证器、CPU 参考实现和差分门禁
会把模型写错的地方全部抓出来。**模型生成的代码之所以能安全接入，是因为目标本身可验证。**

`python/translate.py` 让 DeepSeek 把内核改写成 Hypha，然后**拒绝任何编译不过或跑不起来的输出**：

```bash
python python/translate.py examples/to_translate.py              # 单个文件
python python/translate.py --dir kernels --glob '*.cu' --from cuda  # 批量
```

闭环是：翻译 → 编译（验证器）→ 运行 → 失败就把错误回灌重试。**模型可替换，门禁才是重点。**

```
translating to_translate (python) with deepseek-chat
  round 1: compiled -> 904 bytes, ['integrate', 'spring_force']
  round 1: ran on the CPU backend without traps
```

CUDA C 也能翻得很干净：

```python
@kernel
def saxpy(y: buf(f32), x: buf(f32), a: f32, n: i32):
    i = lane_id()
    if i >= n:
        return
    y[i] = a * x[i] + y[i]
```

API key 不进仓库：从 `DEEPSEEK_API_KEY` 或未跟踪的 `.deepseek_key` 读取。也可以换成任何 OpenAI 兼容接口，
但 DeepSeek 是默认值，也是本项目开发和实测所用的配置。


门禁验证的是**数学**，不只是语法。`python/difftest.py` 生成随机输入，跑原函数和翻译后的内核，
比较结果：

```
round 1: compile error: unsupported call Particle
round 2: compiled -> 664 bytes, ['integrate', 'spring_force']
    differential harness error: unknown element type Particle
round 3: compiled -> 256 bytes, ['integrate', 'spring_force']
    integrate: max abs diff 0.000e+00, rel 0.000e+00 -> match
    spring_force: max abs diff 0.000e+00, rel 0.000e+00 -> match
  round 3: differential test passed
```

上面这两次失败都是**自动修好的**：模型先编了个 `Particle()`，又用了门禁比不了的结构体。
门禁强制的契约：

* 每个源数组参数对应一个同名、同序的 buffer 参数
* 再多一个名为 `out` 的 buffer，承接返回值
* 然后 `n: i32`，然后是标量参数

CUDA C 没有可执行的参考实现，所以那类文件只过编译门禁。


#### 配置

默认指向 DeepSeek；任何 OpenAI 兼容的接口都能用：

```bash
# key：--key，或 DEEPSEEK_API_KEY / HYPHA_API_KEY / OPENAI_API_KEY，或 .deepseek_key
python python/translate.py examples/to_translate.py --key sk-...

# 接口：默认 DeepSeek，可换成 OpenAI / Ollama / vLLM
python python/translate.py examples/to_translate.py \
    --api-url https://api.openai.com/v1 --model gpt-4o-mini
```

见 `python/translate.env.example`。key 永不进仓库：`.deepseek_key` 已被 gitignore，
脚本输出里也只显示掩码后的 key。


### 策略头放到 GPU 上

`examples/nn_kernels.py` 用 Python 子集写了 matmul / relu / argmax-row 三个内核，全部和 NumPy 对过：

```
matmul   : 64x128x32, max rel diff 3.06e-07 -> match
relu     : 256 elements, max diff 0.00e+00 -> match
argmax   : 64x32, match
forward  : 4096 envs x (128x32), 3.76 ms/pass, 8.9 GFLOP/s
```

`python/hypha_arena.py` 按名字布局 arena，内核和宿主不用各自硬编码偏移。


### 应用示例：把 RL 环境放到 GPU 上

`examples/dla_env.py` 把「两个 agent 抢资源」的环境写成 Hypha 内核，从 numpy 参考实现移植过来，
并和它逐字段对过（`max obs diff 2.98e-08`，0 个坏步）。`examples/dla_train.py` 在上面训练一个
PyTorch 策略：

```
update   1  mean return   0.22
update  30  mean return   2.64
update  60  mean return   3.26       （13 倍，端到端 181k env-steps/s）
```

训练循环只换了环境；观测/奖励/done 的形状和 numpy 原版一致，且都是 arena 的视图。

---

## 实测数字

| 项目 | 数值 | 环境 |
|---|---|---|
| 粒子 kernel 编译后 | **25 条字节码** | — |
| 计数器 kernel 模块 | **116 字节** | — |
| CUDA T0 → T1 加速 | **14–19×** | desktop |
| CUDA T0 → T1 加速 | **26.7×** | Adreno 810 |
| CUDA 批处理 | **10.4 µs/launch**（25.5×） | RTX 5060 |
| Vulkan 批处理 | **17 µs/launch** | RTX 5060 |
| 10 000 粒子 | **96 000 fps** | CUDA 批处理 |
| 热更新最坏帧 | **0.399 ms**（CUDA）/ 2.02 ms（Vulkan） | 编译在后台线程 |
| 窗口模式 | **80 fps，10.6 ms/帧** | 4000 粒子，含 CPU 光栅化 |

---

## 已验证的硬件

| 平台 | 实现 | 结果 |
|---|---|---|
| CPU | 顺序解释器 + 锁步 SIMT oracle | 语义基准 |
| NVIDIA RTX 5060 | CUDA + Vulkan | 全部通过 |
| Intel UHD 770 | Vulkan | 全部通过（子组 8/16/32） |
| WSL / lavapipe | Vulkan（纯 CPU，无 GPU） | 测试通过 |
| Android 模拟器 | Vulkan（gfxstream） | 基准通过 |
| **vivo V2456A / Adreno 810** | Vulkan 1.3.284 | T1 26.7×，跨 lane 全过（**硬件子组 64**） |

跨 lane 的单元固定为 32 条 lane，**与硬件子组宽度无关**——在 Adreno 810（子组 64）上验证过，
这一条是设计时最担心的假设，现在有真机证据。

---

## 现在能做什么 / 不能做什么

**能：**

* 写 kernel 处理缓冲区，在 CPU / CUDA / Vulkan 上跑出逐位一致的结果
* 改一行代码热更新，正在跑的程序立刻换行为（窗口里也生效）
* 数据从文件进、结果写文件；`print` 打印到终端
* 用 Python（或其他任何语言）直接生成字节码，不经过 Hypha 源码

**不能：**

* 没有 `for`、没有数组、没有字符串、没有模块、没有标准库、没有包管理
* `print` 只支持整数；Vulkan 后端还没实现 `print`
* 函数不能提前 `return`、不能递归
* Vulkan T1 不支持跨 lane（会明确报错）；CUDA T1 不做发散检测
* Android 只能 `adb push` 部署，没有 APK

---

## 项目结构

```
crates/
  runtime/            运行时：只吃字节码，完全不知道语言的存在
    hypha-core/         ISA、验证器、CPU 解释器、锁步 oracle、代码槽、后端接口
    hypha-cuda/         CUDA 后端：T0 解释器（两个 kernel）+ T1 代码生成 + NVRTC
    hypha-vk/           Vulkan 后端：T0 解释器（两个变体）+ T1 WGSL 代码生成 + naga
    hypha-capi/         C ABI（给其他语言嵌入用）
    hypha-cli/          hypha 命令行：check / build / run / watch / window
  language/           一个面向运行时的前端
    hypha-lang/        lexer / parser / 类型 / 代码生成（函数内联、结构体降糖）
python/               另一个前端：不经过 Hypha 源码，直接发字节码
docs/                 协议、IR、跨 lane、特化、可移植性……
examples/             可运行的 .hy 程序
```

---

## 文档

| 文档 | 内容 |
|---|---|
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | 运行时协议：代码槽、派发、回退、验证（含 R1.8） |
| [docs/LANGUAGE.md](docs/LANGUAGE.md) | 语言语义：lane / group / grid、效果、热更新 epoch |
| [docs/IR.md](docs/IR.md) | 32 位指令格式、64 条指令、验证器不变量 |
| [docs/OPTIMIZER.md](docs/OPTIMIZER.md) | 分层（T0/T0.5/T1/T2）、阈值、负结果记录 |
| [docs/CROSSLANE.md](docs/CROSSLANE.md) | 跨 lane 语义：单元定义、发散陷阱、三后端实现 |
| [docs/SPECIALIZATION.md](docs/SPECIALIZATION.md) | 通用 vs 特异化：什么情况下允许分平台实现 |
| [docs/PORTABILITY.md](docs/PORTABILITY.md) | 平台矩阵、能力表 |
| [docs/VULKAN.md](docs/VULKAN.md) | Vulkan 后端实现记录（含真机数据） |
| [docs/EMBEDDING.md](docs/EMBEDDING.md) | C ABI 与 Python 嵌入示例 |
| [docs/WM_ARENA.md](docs/WM_ARENA.md) | 一次真实移植：相对 NumPy 220×，以及两个关键杠杆 |
| [web/README.md](web/README.md) | WebGPU 演示：T0 解释器跑进浏览器，渲染读同一个 arena，内核热替换 |
| [hypha-model](https://github.com/jxb01/hypha-model) | 独立仓库：HTML 风格的模型写法（`<h-model>` → 烘焙 → 自动优化 → WebGPU） |

---

## 安全边界

内核只能碰宿主交给它的 arena：没有内存分配、没有文件/网络、没有指针算术、没有自修改代码、
没有递归（`CALL` 已不存在）、也没有持久化（模块只在被 load 期间存在于显存）。三个后端都强制边界检查与看门狗。

14 个对抗用例（越界读写、野生寄存器、死循环、绕过前端手搓字节码、跨 lane 滥用）在 CPU / CUDA / Vulkan 上全部止步：
`N cases, 0 did NOT stop the attack`。详见 [docs/SECURITY.md](docs/SECURITY.md)。

沙箱防的是内存不安全与失控执行，不防宿主自己的资源滥用——这条边界在文档里明说。

## 状态

**84 项测试**，三个后端、六种硬件实现（CPU / NVIDIA CUDA / NVIDIA Vulkan / Intel Vulkan / llvmpipe / Adreno）。

三个前端共用一套运行时：Hypha 语言（`crates/language`）、Python 子集（`python/hypha_py.py`）、
以及模型驱动的转译器（`python/translate.py`）——它拒绝任何编译不过、或和原实现数值不一致的内核。

实际用它做过的东西：

* 实时粒子窗口（热更新，80 fps）
* 并行环境 RL 循环（多内核流水线，220M env-steps/s）
* 从 numpy 移植过来的双 agent 抢资源环境，逐字段一致（`max obs diff 2.98e-08`），
  端到端训练完成（平均回报 0.22 → 3.26）

已知缺口，按会先咬人的顺序：

1. `EXP` 是唯一允许跨后端有差异（±2 ulp）的指令，其余全部逐位一致
2. 还没有 softmax 内核，采样仍在宿主侧
3. Vulkan 没实现 `print`，且 T1-Vulkan 不支持跨 lane
4. 没有和 CUDA 张量的零拷贝（每次派发 arena 都要来回拷）
5. Android 只能 `adb push`，没有 APK

```bash
cargo test                       # 84 项
python examples/dla_env.py --check   # 和 numpy 参考实现做差分测试
python examples/dla_train.py         # RL 展示
```