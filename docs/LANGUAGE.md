# Hypha 语言设计 v0

> 目标不是「通用语言跑在 GPU 上」，而是「**让同 warp 同指令成为常态**的语言」。
> 所有设计取舍都服从这一条：控制流是例外，数据并行是默认。

## 1. 设计目标与非目标

**目标**

| # | 目标 | 为什么 |
|---|---|---|
| G1 | 确定性执行 | 游戏要可重放、ML 要可复现 |
| G2 | 静态可验证 | GPU 上无沙箱，验证器就是安全边界 |
| G3 | 热更新是一等公民 | 这是相对编译型方案唯一的结构性优势 |
| G4 | 跨后端语义一致 | 同一字节码在 CUDA/Vulkan/CPU 上同结果 |
| G5 | 可解释可编译 | 冷代码解释、热代码编译，同一份 IR |

**非目标**

- 不做通用系统编程语言（无指针算术、无 goto、无 inline asm 暴露给用户）
- 不做宿主语言（宿主用 Python，见 PORTABILITY）
- v0 不做递归、不做动态派发、不做异常

## 2. 执行模型

三级作用域，显式写在类型里：

```
lane   —— 每线程私有（寄存器）
group  —— workgroup 内共享（shared memory）
grid   —— 全局（VRAM）
```

```
kernel simulate(p: Field<Particle, grid>, n: u32) {   // 每个 lane 跑一次
  let i = lane_id()
  if i >= n { return }
  ...
}

// 派发
simulate<<<groups: ceil_div(n, 256), lanes: 256>>>(particles, n)
```

**规则**
- **L2.1** 没有隐式并行：要么在 `kernel` 里，要么在 host `fn` 里，没有第三种。
- **L2.2** `group` 大小是运行时常量，**语言不假设它是 32**。注：GPU 实测（docs/GPU_BASELINE.md §7）显示当前解释器是**延迟受限**，warp 分化代价≈0；但 T1 之后会变成吞吐受限，分化很可能显形——所以「数据并行优先」的取舍保留，只是现在不必为它付出额外复杂度。需要 warp 内操作的，只能用内建 `compact` / `scan` / `ballot_mask`，由后端实现。
- **L2.3** 跨 group 的依赖必须拆成两次派发（或显式 `grid.sync()`，v0 不支持）。

## 3. 类型

```
标量     i32 u32 f32 f64 bool
向量     vec2<T> vec3<T> vec4<T>
数组     Field<T, scope>        // GPU 常驻，按下标访问
结构     struct / type          // 纯数据，无方法
句柄     Handle<T, region>      // 线性，不可复制
区域     arena R { ... }        // 生命周期 = 作用域
```

**规则**
- **L3.1** `Field` 只能按下标访问，**没有指针**。句柄只是 arena 的索引，不是地址。
- **L3.2** `Handle` 是线性的：`alloc` 返回它，`release` 消费它。复制句柄 = 编译错误（防 double-free，GPU 上 double-free 是致命的）。
- **L3.3** 跨作用域传递只能通过 `Field` 或显式 `transfer`（带所有权移动）。

## 4. 效果与能力

```
pure     默认。只能读自己的参数和 Field
atomic   可以原子写 grid 作用域
io       可以写日志环形缓冲、触发事件（host 侧可见）
input    可以读输入（仅 host fn）
draw     可以提交绘制/派发（仅 host fn）
```

**规则**
- **L4.1** `kernel` 的函数签名列出它需要的能力；调用方必须持有这些能力。没有能力就不能调。
- **L4.2** 能力是**静态检查**的，运行时不查（解释器里省掉这条判断）。
- **L4.3** 后端能力（如 `device_dispatch`）不进语言类型系统，进运行时能力表（见 PROTOCOL §4.2）。语言只承诺语义，不承诺硬件特性。

## 5. 控制流

```
if / else / loop / while / break / continue / return
match（编译成跳转表，禁止落入动态派发）
```

**规则**
- **L5.1** 结构化控制流**只有**这些。没有 `goto`，没有计算跳转。理由：Tier-1 编译要能把 CFG 映射回结构化形式（SPIR-V 的选择/循环、SASS 的 BRA），任意 CFG 会让 codegen 和验证都变复杂一个量级。
- **L5.2** v0 **禁止递归**（含互递归）。需要递归语义的，用显式 `Stack<T>` + 循环改写。v1 再考虑「声明栈预算」的受限递归。
- **L5.3** 循环必须有静态可判定的上界，或带 `@unbounded` 标记；带标记的循环在派发时按 TILE 切块（PROTOCOL §2.2）。

> 这条是硬取舍：**放弃 goto 换来的是「每段代码的指令数可静态估计」**，那正是工作量上界和看门狗的前提。

## 6. 内存与确定性

**写入规则（静态拒绝 race）**

| 作用域 | 谁能写 |
|---|---|
| `lane` | 只有本 lane，无同步 |
| `group` | 需要 `group` 独占句柄，或 `barrier()` 之后 |
| `grid` | **只能**通过 `atomic` 或 `reduce` |

- **L6.1** 写 `grid` 作用域**必须声明 `write` 效果**（验证器强制）。"每 lane 只写自己那段"由**前端**静态检查（下标必须由 `lane_id` 派生），验证器不做别名分析——这是 v0 的已知简化，见 IR.md §5 V6。
- **L6.2** `reduce` 的归约树形状是规范的一部分（按 2 的幂成对归约），**不允许后端自行选择顺序**。
- **L6.3** 浮点默认严格 IEEE：不合并 FMA、不重排、`-0.0 != 0.0` 按 IEEE 处理。要快就用 `@fast` 显式标注，且该函数的结果不参与确定性校验。

> L6.1 同时解决两个市场的问题：ML 训练可复现，游戏可确定性重放。这是语言能给的最硬的承诺。

## 7. 热更新语义

```
type Particle v3 { pos: vec2<f32>, vel: vec2<f32>, life: f32 }
```

- **L7.1** 每个 `type` 有**布局哈希**（字段名 + 类型 + 顺序）。
- **L7.2** 热替换的判定：新版本布局哈希相同 → 原地复用数据；不同 → 必须提供 `migrate` 函数，或走 epoch 隔离（旧实例用旧版本跑完）。
- **L7.3** 运行中的实例绑在它启动时的 **epoch**；epoch 切换只影响新实例。
- **L7.4** `migrate` 是普通函数，在 host 侧执行，可被验证器检查（必须覆盖所有字段）。

> 这是 Rust 没有答案的地方（生命周期跨代码版本），必须自己定规则。选 1 + 3：布局哈希匹配就原地换，不匹配就等自然换代。

## 8. 错误模型

- 设备侧**没有异常**。所有可失败操作返回 `Result<T, E>` 或写状态字。
- 断言失败 / 越界 / 看门狗超时 → 写设备侧环形日志 + 置 fail 字，然后 `return`。
- host 侧轮询日志环，转成结构化事件（对应 PROTOCOL §3）。

## 9. 一个完整例子

```
// 粒子系统：每帧一次派发，结果直接被渲染消费，零回读

type Particle = { pos: vec2<f32>, vel: vec2<f32>, life: f32 }

arena Scene {
  particles: Field<Particle, grid>,
  alive:     Field<u32, grid>,
}

kernel step(s: Scene, dt: f32, n: u32) atomic io {
  let i = lane_id()
  if i >= n { return }

  var p = s.particles[i]
  p.vel += vec2(0.0, -9.8) * dt
  p.pos += p.vel * dt
  p.life -= dt
  s.particles[i] = p

  if p.life <= 0.0 {
    atomic_add(&s.alive, 1)
    log.write(EV_DIED, i)
  }
}

fn frame(scene: Scene, n: u32) draw {
  loop {
    step<<<ceil_div(n, 256), 256>>>(scene, 1.0/60.0, n)
    draw_indirect(scene.particles, scene.alive)   // 不回读
  }
}
```

## 10. 和已有语言的关系

| 语言 | 我们借了什么 | 我们不做什么 |
|---|---|---|
| Taichi | Python 前端 + Field 抽象 + 多后端 | 它不是解释执行，热更新靠重编译 |
| Triton | 数据并行 kernel 的表达方式 | 只面向 kernel，不是完整语言 |
| ISPC | task/gang 概念 | 编译型，无 VM |
| Bend/HVM2 | 「语义跑在 GPU 上」的先例 | 它是交互网求值，不是命令式语言 |
| Rust | 线性类型、所有权 | 不做跨函数的借用检查（SPMD 下会打架） |

## 11. 开放问题（需要你拍板）

1. **语法风格**：`fn`/`kernel` 双关键字（本稿），还是统一 `fn` + `par` 块？
2. **宿主嵌入**：Python 是唯一宿主的？还是也出 C ABI，让引擎直接嵌？
3. **递归**：v0 彻底禁掉，还是允许「声明栈预算」的受限递归？
4. **浮点**：默认严格 IEEE 会损失多少性能？需要在第一版实测（这决定 L6.3 的默认值）。
5. **命名**：`Hypha` 是代号。
## v0.2 语言表面（已实现）

### 具名类型与结构体缓冲

```
type Particle = { pos: f32, vel: f32 }

kernel step(p: buf<Particle>, n: i32, dt: f32) {
  var i = lane_id();
  if i >= n { return; }
  var pos = p[i].pos;
  var vel = p[i].vel;
  p[i].pos = pos + vel * dt;
  p[i].vel = vel * 0.5;
}
```

编译器算出 stride（字段数 × 4 字节）和字段偏移，生成 `i*stride + off` 的地址；
结构体字段在缓冲里是**连续布局**，所以一个 `buf<Particle>` 就是 AoS（array of structs）。

### 一个文件多个 kernel

每个 `kernel` 编译成模块里的一个函数（独立 entry），宿主按名字或下标调：

```
let c = build(src)?;
let v = verify_module(c.module.clone(), 0)?;
run(&v, c.kernel("step").unwrap(), &cfg, &mut arena);
```

常量池在多 kernel 之间共享并自动重编号（MOVC 的 21 位索引）。

### 已验证

| 用例 | CPU | CUDA |
|---|---|---|
| 标量缓冲 | PASS | PASS |
| 结构体字段读写 | PASS | PASS（逐字节一致） |
| 多 kernel 顺序执行 | PASS | —（同一模块，后端无关） |
| 错误程序拒绝 | PASS | — |

粒子的旗舰示例现在还是标量缓冲（`buf<f32>`），因为它的 25 条字节码已经足够；
结构体能力由上面那组测试覆盖。