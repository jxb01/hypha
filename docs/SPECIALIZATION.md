# 通用 vs 特异化

原则：**通用路径是语义基准；通用实现代价过高或不可行时，允许特异化。**

特异化必须同时满足三条，否则不做：

1. **语义不变**——同一份字节码、同一个输入，结果逐位一致（差分测试保证）
2. **在能力表里声明**——Caps 里写清楚，调用方能查到，不靠文档口口相传
3. **有回退路径**——特化不可用时能退回通用实现，而不是报错

## 现在有哪些特化

| 组件 | 通用做法 | 特异做法 | 什么时候用 |
|---|---|---|---|
| 跨 lane 单元 | 逻辑上固定 32 条 lane，与硬件子组无关 | CUDA：warp 恰好 32，用全掩码 __shfl_sync | 恒用（NVIDIA 上等价） |
| Vulkan 解释器 | 带 barrier 的锁步版本（支持跨 lane） | 无 barrier 版本（快 7.5x） | 模块**不含**跨 lane 时 |
| CUDA T0 解释器 | 统一锁步循环 | 无 warp sync 的快速 kernel | 模块**不含**跨 lane 时 |
| CUDA T1 | 无 | __activemask() 取活跃集合 | 恒用；**不做发散检测** |
| Vulkan T1 | 无 | 无 | **拒绝跨 lane**，明确报错 |

## 已经量到的收益

CUDA 解释器双 kernel（按模块自动选）：

| lane 数 | 只有锁步 kernel | 双 kernel | 跨 lane 之前的基线 |
|---|---|---|---|
| 1 | 258.6 ns/instr | **152.7 ns/instr** | 179.7 ns/instr |
| 1024 | 0.209 ns/instr | **0.200 ns/instr** | 0.200 ns/instr |

小并发下比锁步快 1.7 倍，**甚至比加跨 lane 之前的基线还快 15%**（提取出来的 switch 更干净）。
代价是 vm.cu 里有两份 100 行的 switch——差分测试是保证它们不漂移的唯一手段。

Vulkan 解释器双变体（按模块自动选）：

| 设备 | 单变体（全用锁步） | 双变体 | |
|---|---|---|---|
| NVIDIA 5060 | 130.9 ms | **17.5 ms** | **7.5x** |
| Intel UHD 770 | 653.7 ms | **505.1 ms** | 1.3x |

普通程序（绝大多数）现在完全不用付 barrier 的代价；只有真的写了 ballot/compact/scan 的模块才走锁步版本。

切换点是编译期已知的：扫描一遍字节码，看有没有 0x36/0x37/0x38 三条指令。

## 已知的「不通用」和它们的代价

- **CUDA T1 不做发散检测**：直线代码里没有「谁还活着」的信息。发散程序在 T0 上 trap 6，T1 会按子集算。协议上 T1 只跑 T0 验证过的输入，所以不构成风险。
- **Vulkan T1 不支持跨 lane**：可移植 WGSL 没有 warp 内建，barrier 又要求全员到达，直线代码里提前 return 的 lane 补不上。run_jit 会返回明确错误，不会静默算错。

## 热更新：编译与当前帧重叠

R1.8 说发布要拆成 prepare + commit 两步。现在 CUDA 后端把它落成了**两个不同线程上的阶段**：

| 阶段 | 在哪跑 | 做什么 | 耗时 |
|---|---|---|---|
| compile | 后台线程 | codegen + NVRTC（纯 CPU，不需要 CUDA context） | 14.5 ms |
| install | 帧线程 | cuModuleLoadData + 取函数句柄 | 0.82 ms |
| swap | 帧线程 | 代码槽换指针 | 微秒级 |

实测（examples/overlap.rs，400 帧）：

    reload at frame 203: compiled 14.5 ms off-thread, installed 0.82 ms on-thread
    worst frame overall : 0.506 ms
    worst during compile: 0.399 ms

**编译期间最长的一帧是 0.399 ms**，如果同步做就是 14.5 ms——差 36 倍。

### Vulkan 侧：先推翻假设，再修对地方

第一版只把 naga（WGSL→SPIR-V）挪到后台，结果发现假设错了：

    reload at frame 40: naga 0.5 ms off-thread, cache 0.00 ms on-thread
    worst frame overall : 22.99 ms

naga 只花 0.5 ms，23 ms 花在**新 shader 第一次执行**时的 vkCreateComputePipelines。

第二版按这个结论改：

- Vk 的 RefCell 换成 Mutex，加 unsafe impl Send/Sync（真正能跨线程）
- 建一个共享的 VkPipelineCache，pipeline 创建时传它（之前用 null，驱动不复用）
- 新增 vk.warm(src)：后台线程上把 pipeline 建好再销毁，帧线程之后只付一次缓存命中

    reload at frame 41: pipeline built off-thread in 1.7 ms
    worst frame overall : 2.02 ms
    worst after reload  : 1.99 ms   (之前 22.99 ms)

最坏帧从 22.99 ms 降到 2.02 ms。而且这次是**真的把 GPU 侧的工作挪出去了**，不是只挪了免费的那半。
### 接进 CLI

hypha watch 现在走同一套流程：文件一变，先在前台解析+验证（微秒级），再把编译丢进后台线程，
帧循环继续跑旧版本；编译完只做一次安装（1 ms 级）再换指针。

    v1  624.0 fps  0.288 ms/frame  | s[0]=2456.00
    changed: compiling in the background (frames keep running)
    reload -> v2: committed in 1.07 ms (ptx installed)
    v2  612.3 fps  0.285 ms/frame  | s[0]=3339.00

fps 没有掉，增长速率从 ~610/秒 变成 ~1850/秒（正好 3 倍）。

关键前提：NVRTC 不需要 CUDA context，所以整个编译可以离开 GPU 线程。凡是做不到这一点
的后端（比如 Vulkan 的 naga 编译目前混在首次 exec 里），就只能先把编译拆出来，再谈重叠。

## 下一步可以特化的地方

1. Vulkan 跨 lane 用 subgroupBallot
2. 热更新的 prepare 并行化已经完成（CUDA 0.399 ms / Vulkan 2.02 ms 最坏帧）（当子组宽度恰好 32 时）——但那就把「单元=32」的承诺绑到硬件上，要谨慎
3. 热更新时的 prepare 并行化（编译和当前帧重叠）
## 5. 已声明的偏差：超越函数

`EXP`（0x35）直接映射到各平台的指数实现：Rust `f32::exp`、CUDA `expf`、WGSL `exp`。
三者的结果**允许相差最多 ±2 ulp**。

理由：写一个三后端逐位一致的 exp 需要一个受控多项式，而 WGSL 不保证（也不禁止）FMA 收缩，
多项式本身在三个后端上仍可能差 1 ulp。既然无法低成本地做到严格一致，就明确声明它，
而不是假装一致。

**影响范围**：只有 `EXP` 这一条指令。整数指令、四则运算、比较、转换（`I2F` / `F2I`）仍然逐位一致，
差分测试里对 `EXP` 使用 1e-6 的相对容差，对其它所有指令使用精确相等。