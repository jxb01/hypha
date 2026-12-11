# Hypha 字节码规格 v0

> 字节码是**规范**，源码只是前端。所有后端、验证器、调试器都只认字节码。

## 1. 模块格式

```
magic   "HYPH"  (4B)
version u16     (2B)   0x0001
flags   u16     (2B)   bit0 = 含调试信息
entry   u32     (4B)   code 段内偏移
n_func  u32
n_const u32
hash    u32            全文件 FNV-1a
--- 函数表 n_func 条 ---
{ name_hash u32, entry u32, n_regs u8, n_params u8, effects u16, layout_hash u32 }
--- 常量池 n_const 条 ---
{ kind u8, pad u8, value u32 }
--- code 段 ---
32-bit 指令序列
```

**规则**
- **IR1.1** 所有字段小端。
- **IR1.2** 指令必须 4 字节对齐；验证器拒绝任何落在指令中间的 entry。
- **IR1.3** `layout_hash` 是模块依赖的 struct 布局指纹；加载时与运行时布局不符 → 拒绝加载（不尝试迁移）。

## 2. 寄存器

```
r0..r31   每 lane 32 个 32-bit 通用寄存器
          r0 恒为 0（写被丢弃）
标志位    aux（比较结果、进位），不直接暴露给语言

每次 kernel 启动时全部清零（不允许依赖未初始化值）
```

**规则**
- **IR2.1** 寄存器零初始化是**规范**，不是优化。这让验证器不必做 def-use 分析。
- **IR2.2** 类型不进寄存器编码：同一个寄存器可以放 i32/u32/f32 的位模式，类型检查在验证器按指令做。

## 3. 指令编码

```
格式 A（寄存器-寄存器）
 31..26 op(6) | 25..21 dst(5) | 20..16 a(5) | 15..11 b(5) | 10..0 保留=0

格式 B（寄存器-立即数）
 31..26 op(6) | 25..21 dst(5) | 20..16 a(5) | 15..0 imm16（有符号）

格式 C（块结构）
 31..26 op(6) | 25..0 目标块偏移 / 常量池索引

格式 D（访存）
 31..26 op(6) | 25..21 dst/src(5) | 20..16 base(5) | 15..12 scope(4) | 11..0 立即偏移(12，按元素)
```

## 4. 指令集 v0（约 45 条）

| 组 | 指令 | 说明 |
|---|---|---|
| 常量 | `MOVI dst, imm16` | 加载立即数 |
| | `MOV dst, a` | 寄存器传送 |
| 算术 | `ADD SUB MUL` `reg,reg` / `reg,imm` | i32/u32 |
| | `DIV MOD` | 除以零 → 置 trap 字并 return |
| | `NEG` | |
| 位 | `AND OR XOR SHL SHR SAR NOT` | |
| 浮点 | `FADD FSUB FMUL FDIV` | f32，严格 IEEE |
| | `FSQRT FABS FNEG` | |
| | `FMIN FMAX` | 遵循 IEEE 754-2019 minimumNumber |
| 比较 | `IEQ INE ILT ILE IGT IGE` / `FEQ FNE FLT FLE FGT FGE` | 写 aux |
| 分支 | `IF aux` / `ELSE` / `ENDIF` | 块结构 |
| | `LOOP` / `ENDLOOP` / `BREAK` / `CONTINUE` | 块结构 |
| | `RET` | |
| 超越函数 | `FUN f dst, src, x` | f=0 sin, 1 cos, 2 atan2(src, x)。选择子存在低 11 位 |
| 访存 | `LOAD.B dst, [base + off]` | base 是句柄寄存器 |
| | `STORE.B [base + off], src` | |
| | `LOAD.C / STORE.C` | 带边界检查（checked 模式） |
| 转换 | `I2F dst, src` | i32 → f32，精确 |
| | `F2I dst, src` | f32 → i32，向零截断；越界饱和 |
| | `EXP dst, src` | e^x（f32）。**跨后端允许 ±2 ulp 差异**，见 SPECIALIZATION.md |
| 并行原语 | `COMPACT` `SCAN` `BALLOT` | 后端实现，保证子组无关 |
| 系统 | `LANE_ID` `GROUP_ID` `LANE_COUNT` `GROUP_COUNT` | |
| | `CLOCK` | 纳秒 |
| | `TRAP code` | 写 trap 字 + return |
| | `LOG evt, val` | 写环形日志 |

**规则**
- **IR4.1** 没有任意跳转。`IF/LOOP` 成对出现，验证器维护控制栈。
- **IR4.2** `CALL` 只能指向函数表里 `flags.nonrecursive=1` 的函数；递归调用在加载时被拒。
- **IR4.3** `DIV/MOD` 除零不是 UB，是 `TRAP`。GPU 上 UB 会变成整机挂。
- **IR4.4** 所有 `LOAD/STORE` 必须在加载期就知道作用域（编码在格式 D 的 scope 字段），不允许运行时算出来的作用域。

## 5. 验证器规则（加载期，一遍扫描）

| # | 检查 | 失败结果 |
|---|---|---|
| V1 | magic / version / hash | 拒绝加载 |
| V2 | 指令对齐、opcode 合法、保留位为 0 | 拒绝加载 |
| V3 | 控制栈平衡（IF 有 ENDIF、LOOP 有 ENDLOOP、BREAK 在循环内） | 拒绝加载 |
| V4 | 寄存器索引 < n_regs | 拒绝加载 |
| V5 | `CALL` 目标非递归且参数个数匹配 | 拒绝加载 |
| V6 | 效果声明覆盖所有指令（用了 `LOG` 但没声明 `io`） | 拒绝加载 |
| V7 | `layout_hash` 与宿主运行时的布局表一致 | 拒绝加载 |
| V8 | 代码段大小 ≤ SLOT_SIZE | 拒绝加载 |

**验证器必须是单遍、线性时间、无分配**——它是**不可信输入的入口**（Mod/热更新），不能有 DoS 面。

## 6. 版本演进

- 新增指令 → 提升 `version` 的次版本号；旧运行时遇到不认识的 opcode **拒绝加载**，不猜测。
- 不允许「保留位将来用」以外的语义变更。