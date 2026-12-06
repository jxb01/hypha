# Hypha 跨平台方案 v0

> 跨平台的**契约是字节码**，不是源码，也不是某个后端的行为。

## 1. 平台矩阵

| 平台 | 主后端 | 备选 | 说明 |
|---|---|---|---|
| Windows 10+ | CUDA | CPU | 开发/验证机 |
| Linux | CUDA | Vulkan | 服务器、CI |
| macOS 13+ | ~~Metal~~ 暂不做 | CPU | 目标收敛为 Linux + Android |
| Android | Vulkan | CPU | |
| 嵌入式（EwokOS 等） | Vulkan / OpenCL | CPU | GPU 常驻脚本唯一没有在位者的地方 |
| 浏览器（远期） | WebGPU | — | 能力子集最小 |

**规则**
- **P1.1** 每个平台**必须**有 CPU 后端可用。没有 CPU 后端 = 没有语义基准 = 不可接受。
- **P1.2** 首发只做两个：Windows/CUDA（验证） + Linux/CPU（CI）。第三个后端等语义冻结再上。

## 2. 后端能力表（机器可读，运行时与文档同源）

```
# capabilities.yaml
backends:
  cpu:
    oob_trap: true          # 边界检查由解释器做
    device_dispatch: false
    subgroup_ops: native    # 直接实现
    float_strict: true
    max_workgroup: 1
  cuda:
    oob_trap: false         # 越界 = UB，必须靠 sanitizer
    device_dispatch: true   # device graph launch / dynamic parallelism
    subgroup_ops: native
    float_strict: true
    max_workgroup: 1024
  vulkan:
    oob_trap: partial       # robustBufferAccess 可选
    device_dispatch: partial
    subgroup_ops: emulated  # 子组大小不固定，用共享内存模拟
    float_strict: true
    max_workgroup: 1024
  metal:
    oob_trap: partial
    device_dispatch: false
    subgroup_ops: emulated
    float_strict: true
    max_workgroup: 1024
```

- **P2.1** 语言承诺的能力 = 所有目标后端能力的**交集**。并集里的东西只能作为可选优化。
- **P2.2** 能力表和文档必须从同一个 YAML 生成，禁止手写第二份。

## 3. 语义钉死（跨后端必须一致的部分）

| 项 | 规定 | 为什么 |
|---|---|---|
| 浮点 | 严格 IEEE 754，不合并 FMA，不重排 | 否则同一份代码在不同卡上结果不同，确定性没了 |
| 归约 | 固定二叉树顺序 | 同上 |
| 子组 | 语言不暴露宽度；`compact/scan/ballot` 由后端实现 | Intel 8/16/32、AMD wave32/64、NV 32、Qualcomm 64/128 |
| 原子 | 只有 acquire/release，没有 relaxed 默认 | 默认 relaxed 是 bug 温床 |
| 越界 | checked 模式必须 trap；release 模式行为由能力表声明 | CUDA 上是 UB，Vulkan 上是钳制 |
| 除零 | TRAP，不是 UB | GPU 上 UB = 整机挂 |

**P3.1** 任何「为了快而放松语义」的东西，必须是显式标注（`@fast`），且该函数的结果不参与确定性校验。

## 4. 部署形态

| 形态 | 宿主 | 说明 |
|---|---|---|
| Python 包 | CPython 3.12+ | 主推。编译/上传/配置在 Python，热路径在 C ABI shim |
| 引擎插件 | C ABI（`extern "C"`） | Unreal/Unity/自研引擎直接嵌，不经过 Python |
| 独立运行时 | 静态库 | 嵌入式（EwokOS 这类没有 Python 的目标） |

- **P4.1** 对外只暴露 C ABI。Rust 的 `String`/`Vec`/trait object 一律不许过边界。
- **P4.2** Python 绑定层用 pyo3，但**每帧路径不允许进 Python**（见 LANGUAGE §2 与之前的判据）。

## 5. 构建与 CI

```
每台机器：cargo build（核心）+ 平台后端
CI：
  - CPU 后端：所有 OS 都跑（这是语义基准）
  - CUDA 后端：带 gpu 标签的 runner
  - Vulkan 后端：带 gpu 标签的 runner
  - 差分 oracle：CPU-only runner 上跑，不需要 GPU
```

- **P5.1** 差分 oracle 必须在 CPU-only runner 上可跑——这是唯一能在 PR 里拦住语义回归的手段。
- **P5.2** GPU 后端的测试是「端到端对齐 CPU 基准」，不是「自己跟自己一致」。

## 6. 哪些不能从 EwokOS 照搬

| EwokOS 的做法 | 为什么你不能用 |
|---|---|
| 物理地址直通、无 GPU MMU | Windows/WDDM 给你虚拟地址，页面驻留由驱动决定 |
| 自己刷 cache（`SYS_CACHE_SYNC`） | 用户态没有这个权限，也没有这个 API |
| 静态链接 + 自建 ABI 表 | 你要和 Python/引擎共存，ABI 必须标准 |
| 单进程拥有整卡 | 桌面要和浏览器、壁纸引擎抢显存 |

**能搬的是纪律，不是机制**：单向 latch、不重放、提交前 finish、显式降级事件、CPU 参考实现。