# 跨 lane 语义（v0 定义）

> 这是先写定义、后写实现的文件。跨 lane 是唯一一条**语义依赖执行模型**的指令族，
> 不先把定义钉死，三个后端一定会给出三个不同答案。

## 1. 单元（unit）

**单元 = 32 条连续的 lane，按 lane_id / 32 划分。**

    unit 0: lane 0..31
    unit 1: lane 32..63

**单元尺寸固定为 32，与硬件的子组宽度无关。**

这是整个设计里最重要的一个决定。硬件子组是：NVIDIA 32、Intel 8/16/32、Qualcomm 64/128。
如果语义跟着硬件走，同一份字节码在 Intel 上就会给出不同的 ballot 结果——那就不叫语言了。

代价：在 64 宽度的硬件上，一个单元只用得上一半的横向通路，ballot/scan 的实现是软件循环，
比硬件原语慢。**换的是可移植和可预测**，这在 v0 里是对的取舍。

## 2. 活跃条件（uniform flow）

跨 lane 指令执行时，**单元内所有尚未退出的 lane 必须停在同一条指令上**。

- 已 `return` 的 lane **自动豁免**（它们不再参与），ballot 里对应的位保持 0
- 仍有存活的 lane 停在别的 pc → **trap 6（TRAP_DIVERGE）**

这正好对应硬件的行为：退出的线程不阻塞 barrier，但一个还活着却跳过 barrier 的线程会让整个单元失效。
我们把它显式化成陷阱，而不是未定义行为。

写程序时：

    // 合法：整块 lane 一起退出，剩下的一起做跨 lane
    if lane_id() >= n { return; }
    var m = ballot();

    // 非法：同一个单元里的 lane 分散到两个 ballot（pc 不同）-> trap 6
## 3. 三条指令

| 指令 | 输入 | 输出 | 语义 |
|---|---|---|---|
| BALLOT dst | aux | dst = 32 位掩码 | 单元内第 i 条 lane 的 aux 置位第 i 位 |
| COMPACT dst, a | aux, r[a] | dst | 单元内 id 比自己小且 aux 为真的 lane 数（exclusive 前缀计数）|
| SCAN dst, a | r[a] | dst | 单元内按 id 升序的 inclusive 前缀和（u32 回绕）|

COMPACT 的典型用法——流压缩：

    var idx = compact(active);       // 自己在压缩后数组里的位置
    if active { out[base + idx] = value; }
    var total = popcount(ballot());  // 这一单元贡献了多少个

## 4. 确定性

- 顺序 = lane id 升序（与硬件调度无关）
- 整数加法是精确的（u32 回绕）
- SCAN 只对整数定义；浮点前缀和**不提供**（结合律不成立，换硬件会对不上）

## 5. 三个后端怎么实现（都不碰硬件子组）

| 层 | 手段 | 状态 |
|---|---|---|
| CPU 参考 | 锁步解释器 vm_simt.rs | 完成（7 项测试） |
| CUDA T0 | 全掩码 shuffle，死 lane 空转 | 完成，与 oracle 逐位一致 |
| CUDA T1 | `__activemask()` + shuffle | 完成，**仅支持 uniform 程序** |
| Vulkan T0 | workgroup=32，共享内存 + barrier | 完成，双厂商一致 |
| Vulkan T1 | — | **不支持**，明确报错 |

### 两个必须写下来的限制

**① CUDA T1 不做发散检测。** 直线代码里没有「谁还活着」的信息，`__activemask()` 只知道谁恰好在这里。
发散的程序在 T0 上会 trap 6，在 T1 上会按子集算出一个结果。实践中这不构成风险：协议规定 T1 只在 T0 验证通过的输入上运行。

**② Vulkan T1 直接拒绝。** 可移植的 WGSL 没有 warp 内建；而 barrier 要求全员到达，
直线代码里提前 return 的 lane 已经走了，补不上。所以 `run_jit` 遇到跨 lane 会返回明确的错误，
让调用方退回解释器，而不是算错。
CUDA 这边有个便宜可占：**NVIDIA 的 warp 正好是 32 条 lane，等于我们的单元**。
所以不需要共享内存，也不需要用 `__syncwarp`（死 lane 参与不了），
而是让**所有 32 条 lane 一直留在循环里**，死 lane 只是不推进 pc；
每一步都用 `__ballot_sync(0xFFFFFFFF, ...)` 判断有没有 lane 在做跨 lane，
然后 32 次 `__shfl_sync` 读出各 lane 的 aux/值。全掩码 = 永远合法，因为没人真的退出。

代价（同一台机器实测）：

| lane 数 | 改造前 | 改造后 | 变化 |
|---|---|---|---|
| 1 | 179.7 ns/instr | 258.6 ns/instr | +44% |
| 1024 | 0.200 ns/instr | 0.209 ns/instr | +5% |

每条指令多两次 warp ballot。窄并发时明显，宽并发时被吞吐摊掉。
WGSL 那边不能照抄：workgroup 是 64 条 lane，跨 lane 需要真正的共享内存 + barrier，
而且 barrier 要求全员到达，所以解释器要改写成「死 lane 也继续空转」的形状。

顺序实现在 32 个元素上是 32 次操作，慢但**结果唯一**。等语义稳定了再换并行扫描，
届时用同一套测试保证等价。

## 6. 与语言的关系

语言层暴露三个内建：ballot()、compact(pred)、scan(x)，编译成这三条指令。
跨 lane 指令要求函数声明 atomic 效果（它们跨越 lane 的私有状态）。