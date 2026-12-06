# Vulkan 后端

## M1：hello compute（已完成）

管线：**WGSL → naga → SPIR-V → ash → Vulkan**。

```
WGSL 源码（add_one）
  ↓ naga (wgsl-in → spv-out)
SPIR-V
  ↓ ash::Entry::load()   // 运行时加载 vulkan-1.dll，不需要 SDK 导入库
instance → physical device → device → queue
  ↓
buffer(HOST_VISIBLE|COHERENT) → descriptor set → pipeline layout
  ↓
command buffer: bind → dispatch → submit → fence
  ↓
读回，逐元素校验
```

验收：**同一份二进制在本机两个厂商的 GPU 上都通过**。

| device | api | 结果 |
|---|---|---|
| NVIDIA GeForce RTX 5060 Laptop | 1.4.357 | PASS |
| Intel(R) UHD Graphics 770 | 1.4.309 | PASS |

这一条比看上去重要：**子组宽度在 NVIDIA 是 32、在 Intel 是 8/16/32**。
M1 没有用到子组原语，所以两边都能过；等 M2（解释器）和后面的 `compact/scan/ballot`
落地时，这个双厂商环境就是第一个会炸的地方——现在它已经在测试回路里了。

## 为什么用 WGSL 而不是 GLSL

`naga` 是纯 Rust，能把 WGSL 编到 SPIR-V，**不需要 Vulkan SDK、不需要 glslang、不需要网络**。

而且它正好是 Tier-1 代码生成的目标形态：`codegen.rs` 现在输出 CUDA C 文本，
给 Vulkan 加一个 `codegen_wgsl.rs` 输出 WGSL 文本即可——**同一份字节码，换一个文本发射器**。

## 下一步

| 步骤 | 内容 | 验收 |
|---|---|---|
| M2 | 把 `vm.cu` 的解释器翻成 WGSL compute | 与 CUDA/CPU 参考逐位一致 |
| M3 | `codegen_wgsl.rs`：字节码 → WGSL | 与 CUDA T1 结果一致 |
| M4 | WSL/lavapipe + AVD | 两个新平台跑同一套差分测试 |
## M2：把解释器搬上 compute shader（已完成）

`crates/runtime/hypha-vk/src/interp.wgsl`（156 行）是 `vm.cu`（约 200 行）的 WGSL 移植：每 invocation 一个 lane，同样的 opcode、同样的陷阱码、同样的寄存器零初始化。

差分测试 5 项 × 2 个设备 = **10 次真机运行，全部逐位一致**（返回值 / 陷阱 / 整个 arena）：

| 用例 | NVIDIA | Intel |
|---|---|---|
| 算术 | PASS | PASS |
| 循环 55 | PASS | PASS |
| 256 lane | PASS | PASS |
| 浮点 + 访存 | PASS | PASS |
| OOB / 除零陷阱 | PASS | PASS |

### 移植时撞到的三个坑（都不是语义问题，是平台细节）

1. **`meta` 是 WGSL 保留字** —— 改叫 `hdr`。naga 的报错很直接，五秒修好。
2. **描述符池的 builder 会覆盖而不是追加** —— 连着调两次 `pool_sizes()`，第二次把第一次覆盖掉，于是 5 个 storage buffer 没有配额，`ERROR_OUT_OF_POOL_MEMORY`。
3. **陷阱之后的返回值**：CPU 参考实现里陷阱 lane 的 ret 是 0，WGSL 版却写回了 `r1`（陷阱前已经赋过值）。改成 `select(r[1], 0u, trap != 0u)` 对齐。

第 3 条是差分测试抓的——它不报错、不崩，只是两边对不上。**这正是差分测试存在的理由。**

### 还没验证的

- **跨 lane 原语**（`compact/scan/ballot`）：WGSL 里要自己实现，而且子组宽度在 Intel 是 8/16/32、NVIDIA 是 32。这是下一个会炸的地方，也是当初矩阵里那一格的意义。
- 性能：目前每次 `run_module` 都重建全部 buffer 和 pipeline，没有缓存。M3 之前不值得优化。
## M3：T1 编译到 WGSL（已完成）

`crates/runtime/hypha-vk/src/codegen_wgsl.rs`：字节码 → WGSL 文本，和 CUDA 的 `codegen.rs` 同一个骨架——**同一份字节码，换一个文本发射器**。

差分测试 5 项 × 2 设备全过。

### 性能（256 lane × 20 000 次循环）

| 设备 | T0 解释 | T1 编译 | 加速 |
|---|---|---|---|
| NVIDIA 5060 | 17.411 ms | 2.423 ms | 7.2× |
| **Intel UHD 770** | **517.417 ms** | 5.383 ms | **96.1×** |

（两个数字都包含每次调用重建 pipeline/buffer 的 host 开销，绝对值偏悲观；比值才是有意义的。）

### 这张表说明了一件比性能更重要的事

**T1 在非 NVIDIA 硬件上不是优化，是可用性。**

```
NVIDIA：解释器还能跑（17 ms），编译后 2.4 ms，7 倍
Intel ：解释器基本不可用（517 ms），编译后 5.4 ms，96 倍
```

原因很直接：解释器把寄存器文件放在动态下标数组里，NVIDIA 的 local memory 处理得还行，Intel 的 iGPU 在这条路径上慢一个数量级；而**编译后的代码对两者是一样的**。

换句话说：**如果只有解释器，这门语言只能在 NVIDIA 上演示。** 这正好印证了当初「多厂商测试矩阵」那个决定的必要性——它不是走形式，它决定了产品能不能上别的卡。
## M3.5：批处理 + 后端接口

### 批处理（L1）

`run_batch(v, func, cfg, arena, reps)`：一次上传、N 次 dispatch、一次 fence、一次回读。

| 设备 | 单次 launch | 批量 60 次 | 每次摊薄 | 提升 |
|---|---|---|---|---|
| NVIDIA 5060 | 2.115 ms | 2.927 ms | **49 µs** | **43×** |
| Intel UHD 770 | 5.294 ms | 13.899 ms | **232 µs** | **23×** |

（仍包含每次批量调用重建 pipeline 的开销；把这块也缓存下来还能再降一个档。）

### 后端接口

`hypha-core::backend::{Backend, Prepared, Caps}`——加一个新后端只要实现两个方法：

```
trait Backend {
    fn caps(&self) -> Caps;                        // 能力表，不是注释
    fn prepare(&self, spec: &RunSpec) -> Result<Box<dyn Prepared>, String>;
}
trait Prepared {
    fn run(&mut self, arena: &mut [u8]) -> Result<RunResult, String>;
    fn run_batch(&mut self, arena: &mut [u8], reps: u32) -> Result<RunResult, String>;
}
```

已经挂上的实现（同一个测试用例同时跑通）：

| 后端 | api | oob_trap | device_dispatch | sg32 |
|---|---|---|---|---|
| cpu | reference | yes | no | false |
| cuda | driver API | no | yes | true |
| vulkan | 1.4.357 / 1.4.309 | partial | partial | false |

**能力表是接口的一部分**：调用方在承诺某个语言特性之前要先查它，而不是去读文档。

新增后端的成本现在被量化了：Vulkan 那个（instance/device/descriptor/pipeline/WGSL 代码生成）是这轮最大的一块；
再加一个 Metal 或 D3D12，形状完全一样——**换掉的是 memcpy+dispatch，留下的语义层一行不动**。
## M4：Linux 与 Android（已完成）

### Linux：WSL + lavapipe（纯 CPU 的 Vulkan）

```
WSL Ubuntu 22.04 · mesa-vulkan-drivers 23.2.1 · llvmpipe (LLVM 15.0.7)
具体做法：apt 装 mesa-vulkan-drivers + vulkan-tools，rustup 装 1.100.1，
把源码拷进 ext4（不跨 /mnt/d 编译），cargo test -p hypha-vk
```

**11 项测试全过**（1 个 hello compute + 5 个解释器差分 + 5 个 JIT 差分）。

这条的意义：**不需要 GPU 就能在 CI 里验证 Linux 路径**。Vulkan 的 loader、ICD、SPIR-V 校验、
descriptor 绑定全部走通，只是执行在 CPU 上。

### Android：AVD + 交叉编译

| 项 | 值 |
|---|---|
| 设备 | `Goldfish GFXStream (NVIDIA RTX 5060)` |
| SDK | 37 |
| 构建 | `cargo build --target x86_64-linux-android`（NDK 27 clang） |
| 部署 | `adb push` → `adb shell` 直接跑 |

| | T0 解释 | T1 编译 | 加速 | 批量 60 次 |
|---|---|---|---|---|
| Android (gfxstream) | 20.042 ms | 5.077 ms | 3.9× | 95 µs/launch |

### 两个必须说清楚的限制

1. **lavapipe 是 CPU 实现**，gfxstream 是把 Vulkan 转发到宿主 GPU。两者都证明了**平台路径**
   （构建、加载器、SPIR-V、绑定、提交），但**都没有验证真实移动 GPU**（Mali/Adreno 的子组宽度、
   驱动怪癖）。真机验证仍然是独立的一步。
2. Android 上 `libvulkan.so` 没有 `.so.1`，`Entry::load()` 会失败——加了 `load_entry()` 按平台选名字。
   这是这一轮唯一的代码改动（3 行）。
## 真机：vivo V2456A（iQOO）· Adreno 810

`adb` 无线调试配对后直接 `push` 到 `/data/local/tmp` 运行，**不需要 root**。

| 项 | 值 |
|---|---|
| 系统 | Android 16, arm64-v8a, qcom |
| GPU | Adreno (TM) 810 |
| Vulkan | 1.3.284，有 compute 队列 |
| **子组宽度** | **64（min=max=64，不可调）** |

### 基准（256 lane × 20 000 次循环）

| | 耗时 |
|---|---|
| T0 解释器 | 57.026 ms |
| T1 编译 | 2.139 ms |
| **加速** | **26.7×** |
| 批处理 60 次 | 994 µs/launch |

同一份代码在桌面 NVIDIA 上是 11.3×，在手机上 **26.7×**——手机的 CPU/GPU 差距比桌面大得多，
Tier-1 的存在理由在真机上比在桌面上更硬。

### 跨 lane：硬件子组 64 vs 我们的单元 32

这台机器的子组宽度是 **64**，而我们的语义单元固定 32——这是设计时最担心的一种情况。

    ballot  64 lanes: PASS
    compact 64 lanes: PASS
    scan    64 lanes: PASS
    ballot  32 lanes: PASS
    divergence traps: PASS
    ALL PASS

**五项全部与锁步 oracle 逐位一致**，包括发散陷阱。也就是说「单元固定 32、与硬件子组无关」
这条设计在硬件明确不同意的时候依然成立。

顺带得到一个结论：这台机器的 `minSubgroupSize = maxSubgroupSize = 64`，
**「子组恰好 32 时走硬件快路径」的特化在 Adreno 上不适用**——它根本给不出 32 宽的子组。
可移植路径在高端 Adreno 上不是退路，是唯一选择。