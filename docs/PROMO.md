# 我把 GPU 变成了一台可以热更新的字节码机器

> 一次真实移植：同一个模拟器，NumPy 5.06 M lane-steps/s，Hypha 1113 M —— **220 倍**。
> 但更有意思的是中间那版：它比 NumPy **慢 10 倍**。

---

## 一、起因

做仿真和强化学习的人大概都遇到过这三个别扭：

1. **改一行逻辑要重编译**，管线重建，游戏里通常停一整帧。
2. **跨平台要各写一遍**：CUDA / Vulkan / Metal，语义还悄悄不一样。
3. **GPU 上的解释器是玩具**，宽并发下性能没法看。

我把这三件事合成一件：**让 GPU 直接执行一段自己定义的字节码**。

---

## 二、它是什么

```
源码（Hypha 语言 / Python 子集 / 模型生成）
   │  编译 + 验证器：结构化控制流、寄存器边界、效果检查、无递归
   ▼
32 位定长字节码（64 条指令）
   │
   ▼
CPU 参考解释器 · CUDA（解释 / JIT）· Vulkan（解释 / JIT）
   │
   ▼
arena（显存）
```

三条不变量：

- **同一份字节码，三个后端逐位一致**（返回值、陷阱码、整个 arena）
- **热更新 = 换指针**，旧版本在最后一个 in-flight 派发结束后才回收
- **能力表是接口的一部分**，后端能做什么写在 Caps 里，不靠文档嘴说

已验证的硬件包括 NVIDIA RTX 5060、Intel UHD 770、纯 CPU 的 lavapipe，以及 **Android 真机（vivo / Adreno 810）**。

最危险的设计假设是「跨 lane 单元固定 32 条 lane，与硬件子组宽度无关」。Adreno 810 的硬件子组是 64 —— 在它上面 ballot / scan / compact / 发散陷阱全部通过，这个赌注赢了。

---

## 三、这次的真实数据

一个连续状态的模拟器（双体追踪-躲避，每条 lane 一个 episode，7 个数状态），从 NumPy 移植成内核。8192 lanes × 400 步：

| 方案 | 吞吐 | 相对 NumPy |
|---|---|---|
| **NumPy 原实现** | 5.06 M lane-steps/s | 1× |
| Hypha，拷贝 + 单步派发 | 0.5 M | **0.1×（更慢）** |
| Hypha，零拷贝 + 单步 | 15.1 M | 3× |
| Hypha，零拷贝 + 50 步/派发 | 609 M | 120× |
| **Hypha，零拷贝 + 400 步/派发** | **1113 M** | **220×** |

### 那两个杠杆

```
0.5 M   --零拷贝-->   15.1 M    (30×)   省掉 32 GB 的往返传输
15.1 M  --多步派发--> 1113 M    (74×)   把 90 µs 的启动开销摊薄 400 倍
```

### 我必须说的负结果

**第一版比 NumPy 慢 10 倍。**

arena 里装着预生成的噪声/动作表（约 40 MB），每步都要连同状态一起上传再回读 → 400 步搬了 **32 GB**。那时候 GPU 只是一台更慢的 NumPy。

> 在 GPU 上，派发开销和搬运开销不是噪声，是主要成本。

这句话比 220 倍那个数字更值得记住。

---

## 四、为什么我强调「可验证」

因为它决定了另一个问题的答案：**AI 写的 GPU 代码，你敢不敢直接跑？**

字节码有验证器（越界、未定义寄存器、非结构化跳转全部拒绝），有 CPU 参考实现（语义基准），还有一个差分门禁：随机输入，跑原实现和翻译版，比对结果。

所以我可以让模型把一段 CUDA C 或 NumPy 改写成内核，然后**拒绝任何编译不过、或数值对不上的输出**：

```
round 1: compile error: unsupported call Particle
round 2: differential harness error
round 3: max abs diff 0.000e+00 -> match
  round 3: differential test passed
```

上面这三轮是真实日志：模型先编了个不存在的构造函数，又用了门禁比不了的结构，第三次才对齐。

**模型能不能写出能用的代码，不取决于模型多强，取决于目标检查得了吗。**

---

## 五、也不是什么都成了

- 指令集是 64 个 opcode 的硬上限，加一条新指令就要挤掉一条（这次挤掉了从未被发出的 CALL）
- EXP 和 sin/cos/atan2 允许跨后端有 1–2 ulp 差异，其余全部逐位一致
- Vulkan 后端还没实现 print，T1 不支持跨 lane
- Android 只能 adb push，没有 APK
- 没有和 PyTorch 张量的自动零拷贝（现在要手动绑一个张量当 arena）

全部写在 README 的「不能做什么」里，没有藏。

---

## 六、项目在这

**https://github.com/jxb01/hypha**　MIT · 82 项测试 · CI 双平台绿

- docs/WM_ARENA.md —— 这次移植的完整记录（含负结果）
- examples/wm_arena_port.py —— 复现全部数据
- python/translate.py —— 模型转译 + 门禁

如果你也在写并行仿真、或者在给 LLM 找安全的 GPU 执行沙箱，欢迎看看。

---

# English blurb (for X / Hacker News)

**I turned the GPU into a hot-swappable bytecode machine.**

One bytecode, three backends (CPU / CUDA / Vulkan), bit-identical results, worst
hot-reload frame 0.4 ms.

Real number from a real port: a continuous-state simulator moved from NumPy to a
kernel went from **5.06 M to 1113 M lane-steps/s (220x)** — after two fixes worth
an order of magnitude each: zero-copy arena, and many steps per dispatch.

The first version was **10x slower than NumPy**, because it moved 32 GB across
the bus. GPU dispatch overhead and memory traffic are not noise; they are the cost.

MIT, 82 tests, CI green: github.com/jxb01/hypha