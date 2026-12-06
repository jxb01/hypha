# Hypha 运行时协议 v0

> 这份文档是**硬约束**，不是建议。每条规则都写明违反时的症状和检查方式。
> 出处标注 `[EwokOS 25.3]` 指本地克隆 `D:\编程语言\_lab\ewokos\docs\wiki\25-dlopen.md` 的 25.3 节。
> 状态：草案 v0，所有数字都是待实测替换的初始值。

## 0. 八条不变量

| # | 不变量 | 违反症状 | 检查方式 |
|---|---|---|---|
| I1 | 已发布的代码槽**不可原地修改** | 撕裂执行、跑一半新一半旧 | 写入前检查 slot.state == FREE |
| I2 | 已提交的派发**绝不重放** | 双重写入、状态错乱 | 派发器只有 `submit` 没有 `retry` |
| I3 | host 触碰设备内存前，队列必须 **finish** | 读到半成品、随机数据 | 所有 memcpy/free/sync 前强制 flush |
| I4 | 回退是**单向 latch**，且必须上报 | 性能幽灵、静默降级 | 降级事件计数器 |
| I5 | 每 workgroup 的指令数有**硬上界** | TDR、整机 wedge | 派发前预估 + 运行时看门狗 |
| I6 | 任何降级/拒绝都产生**事件** | 无日志的慢 | 事件环形缓冲 |
| I7 | CPU 后端是**语义基准**，逐位一致 | 只有真卡才发现的 bug | 差分 oracle |
| I8 | 能力**按后端声明**，不承诺统一安全级 | 承诺了却做不到 | 能力表 + 文档生成 |

## 1. CodeSlot：代码槽

### 1.0 先分清两种代码

这是整份协议最容易搞错的地方：

| | Tier-0 解释 | Tier-1 编译 |
|---|---|---|
| 代码是什么 | **数据**（字节码数组） | **可执行模块**（cubin / SPIR-V） |
| 谁取指 | 你的 VM kernel | GPU 硬件 |
| W^X 问题 | **没有**（它只是 buffer） | 有，但由驱动处理 |
| I-cache 问题 | **没有** | 有，但由驱动处理 |
| 你的责任 | 版本一致 + 不撕裂 | 版本一致 + 模块生命周期 + 不重放 |

> 所以：**只要还是解释执行，就没有 cache-sync 的问题**——这是解释器相对 JIT 的一个被低估的优点。
> 一旦你走到 Tier-1，缓存与 W^X 全部交给驱动的 module/shader 加载路径，你只需要保证「同一 epoch 内的模块版本一致」。

### 1.1 槽布局

```
code_arena:  N 个槽，每槽 SLOT_SIZE（默认 64 KiB）
  slot[i] = { version: u32, state: u32, hash: u32, entry: u32, len: u32, payload: [u8; SLOT_SIZE-20] }
desc_table:  N 条只读描述符（GPU 侧按索引查）
```

- `state`：FREE=0 / WRITING=1 / PUBLISHED=2 / RETIRED=3
- `version`：单调递增，**每发布一次 +1**
- `hash`：payload 的 FNV-1a，执行侧可选校验（checked 模式必校验）

### 1.2 写入与发布

必须严格按这个顺序，任何一步都不能省：

```
1. 取一个 state==FREE 的槽（CAS 抢锁），置 WRITING
2. 写入 payload（此时 state 仍是 WRITING，执行侧看不见它）
3. clean 到 PoC（独显：memcpy 到设备；统一内存：system-scope fence）
4. 写 hash / len / entry
5. __threadfence_system() 或等价屏障
6. state = PUBLISHED, version = v+1   ← 唯一的提交点
```

**规则**：
- **R1.1** 提交点是第 6 步单次原子写。之前任何时刻崩溃，执行侧都看到旧版本，不会看到半成品。
- **R1.2** 不允许「先改 payload 再改 version」以外的任何发布顺序。
- **R1.3** 旧版本在被 `RETIRED` 之前，**正在跑的实例仍然读旧槽**（epoch 隔离，见 1.4）。

### 1.3 执行侧读取

```
r1: v1 = read_volatile(desc.version)
    ptr = desc.payload; len = desc.len
    execute(ptr, len)
r2: v2 = read_volatile(desc.version)
    if (v2 != v1) -> 本次执行标记 STALE，不计入结果 / 或重跑（幂等时）
```

- **R1.4** 执行侧只能用 `read_volatile` / acquire 语义读 version，不能让编译器把它提到 payload 读取之后。
- **R1.5** 是否重跑由调用方声明：`idempotent` 可以重跑，否则只报 STALE。

### 1.4 回收与 epoch

```
epoch 定义：一次「代码版本切换」之后，所有新实例用新槽；旧槽等所有在跑实例退出（或到达安全点）后回收。
```

- **R1.6** 回收条件 = 引用计数归零 **且** 所有 in-flight 派发完成（fence）。
- **R1.8（实测新增）** 发布必须拆成两步：**prepare**（验证 + 编译 / 预热 JIT）与 **commit**（换指针）。commit 必须在单帧预算内完成；把编译放进 commit 会产生 15–533 ms 的停顿（实测，见 GPU_BASELINE §11）。
- **R1.7** 不允许 `free` 正在被读的槽——这和 EwokOS 踩过的「瘦身 flush_tlb 却丢了 I-cache invalidate」是同一类错误：**假设某个同步动作会顺带帮你做另一件事**。

> [EwokOS 23.10 #2]：exec 路径曾经依赖 `flush_tlb()` 顺带做的 I-cache invalidate，瘦身后新进程直接崩。教训：**每个同步动作只做一件事，需要什么就显式写什么。**

### 1.5 后端映射

| 步骤 | CUDA | Vulkan | CPU |
|---|---|---|---|
| 写入 payload | host 直接写 staged buffer | `vkMapMemory` + memcpy | memcpy |
| 发布可见 | `cudaMemcpyAsync` + event | `vkFlushMappedMemoryRanges` + 传输屏障 | `__sync_synchronize` |
| 提交点 | `desc.version = v+1`（device 或 host 可见内存） | device local 则再 copy 一次 | 原子写 |
| 回收 | `cudaFree` 前 `cudaStreamSynchronize` | 销毁 buffer 前 `vkDeviceWaitIdle` | `free` |

> [EwokOS 25.3]：用户态连 `dc civac` 都被禁（`SCTLR_EL1.UCI=0`），必须走 `SYS_CACHE_SYNC`——**发布代码这件事要做成一个系统调用级别的原子操作，不是随手 memcpy + 一个 flag。**

## 2. Dispatch：派发

### 2.1 三档

| 档 | 形态 | 何时用 | 代价 |
|---|---|---|---|
| L0 | 一次 host launch | 单帧单次、调试 | ~3–5 µs |
| L1 | host 批量（N 次 launch 合并提交） | 默认 | 摊薄到 ~1 µs/次 |
| L2 | persistent kernel + 门铃 | 每帧 >100 次派发 | 常驻占 SM，TDR 风险 |

**先做 L0，再 L1，L2 只在 profiler 说需要时做。**

### 2.2 工作量上界（I5 的落地）

```
INSTR_BUDGET_PER_GROUP = 65536   // 初始值，需实测标定
TILE_TARGET            = 1024    // 每 tile 的 lane 数
```

- **R2.1** 派发前用字节码静态信息预估（循环上界 × 迭代次数）；估不出来就按 TILE 切块。
- **R2.2** 预估超过预算时**拒绝派发并上报**，不允许「试试看」。

> [EwokOS 27.3]：Adreno 上「一个 workgroup 处理一个全屏带纹理三角形」直接 wedge；改成网格切块后像素级一致。**形状错误 = 整机挂，不是变慢。**

### 2.3 看门狗

```
每 K 条指令检查一次 clock/globaltimer，K = 256..1024（实测标定）
超时 -> 置 fail 标志 + 立即 return（不是 break，是整组退出）
```

- **R2.3** K 不能是 1。实测过：每迭代读一次 `%globaltimer` 让一个 1M 元素的 kernel 从 ~1 ms 涨到 12–15 ms。
- **R2.4** host 侧永远 `cudaStreamQuery` 轮询 + 墙钟截止，**绝不 `cudaDeviceSynchronize` 死等**。

### 2.4 提交纪律

- **R2.5** 批处理引入「排队中仍可能在跑」的语义 → 所有 host 触碰设备内存的路径（memcpy / free / sync / 回读）**前置 flush**。
- **R2.6** 给每个批次一个序号，回读时校验；乱序回读视为 bug。

> [EwokOS 28.5]：`memcpy` / `free` / `ctx_sync` 全都先调 `q8b_finish`，因为「排队的 launch 可能还在跑」。

## 3. Fallback：回退

### 3.1 状态机

```
GPU_ACTIVE --decline--> LATCHED_CPU   （单向，不自动回退）
GPU_ACTIVE --runtime fault--> LATCHED_CPU + 事件
LATCHED_CPU --显式 reset--> GPU_ACTIVE  （仅测试/重启可用）
```

- **R3.1** decline 必须带原因码（unsupported op / resource / 驱动错误）。
- **R3.2** 已提交的派发绝不重放（I2）。回退只影响**之后的**派发。
- **R3.3** 每次降级产生事件 + 计数，UI/日志必须可见。

> [EwokOS 27.1]：`A GPU path that declines reports failure; the API layer latches to the CPU back end. A submitted dispatch is never replayed — it may already have written the destination.`
> [EwokOS README]：显存池耗尽会**静默**把 app 锁回 CPU，用户只觉得「变慢了」。所以 R3.3 是硬要求。

## 4. Verify：验证

### 4.1 差分 oracle（I7 的落地）

```
字节码 + 输入
   ├── CPU 参考实现   -> 期望输出（golden）
   ├── GPU 解释器     -> 实际输出
   └── GPU 编译产物   -> 实际输出
三者逐位比较；参数布局用 layout hash 交叉校验
```

> [EwokOS 28.4]：CPU 后端用 `sim_abi_matches` 校验真 cubin 的参数布局与 C twin 的 `param_size[]` 一致，不一致直接拒 launch。
> [EwokOS 27.5]：手写的 NIR→SASS 编译器**从没先上板**——host 上有 warp 模拟器 + NIR 参考解释器 + nvdisasm 三方逐位对比。

### 4.2 能力表

```
capability        cuda  vulkan  d3d12  metal  cpu
oob_trap           no    yes     yes    yes    yes
device_dispatch    yes   partial no*    no     n/a
subgroup_fixed32   yes   no      no     no     n/a
float_strict       yes   yes     yes    yes    yes
(* d3d12 有 Work Graphs，需单独一列真实值)
```
- **R4.1** 能力表是**机器可读**的（YAML），文档与运行时都从它生成。
- **R4.2** 语言不承诺能力表之外的东西。

### 4.3 测试语料

每个测试 = `{ 字节码, 输入, 期望输出, 期望事件 }`，必须能在所有后端跑同一份。

## 附录 A：PR 前检查清单

- [ ] 新代码路径有没有引入「隐式依赖别人的同步动作」？
- [ ] 新增的设备内存访问，前面有没有 finish？
- [ ] 新派发有没有工作量上界和看门狗？
- [ ] 新的降级路径有没有产生事件？
- [ ] 能力表更新了吗？文档是从表生成的吗？
- [ ] CPU 后端跑过差分了吗？