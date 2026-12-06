# 嵌入指南 v0

> 任何语言只需要会**发字节码**，不需要学 Hypha 语法。

## 1. 五条规则

1. 每个结构体首字段是 `size`（= 该结构体大小）。运行时按 size 判断版本，旧绑定不会因新字段崩。
2. 每个函数返回 `int32` 错误码，`0 == HY_OK`。**没有异常过边界。**
3. 不允许 Rust 类型过边界（`String` / `Vec` / trait object / `Result` 一律禁止）。
4. 同一个 `HyRuntime*` 不是线程安全的；一线程一句柄，或外部串行化。
5. 数据只能是**平坦缓冲区**。GC 语言必须 pin 或拷贝——GPU 上没有对象图。

## 2. 生命周期

```
hy_create ──► hy_load(bytes) ──► hy_launch(arena) ──► hy_result_free
    │              │                   │
    │              └── hy_unload       └── 陷阱/步数上限都在 result 里
    └── hy_last_error 取最近一次错误文本
    └── hy_destroy
```

`hy_load` 内部做**全部**验证（V1–V8）。**加载失败 = 拒绝执行**，不存在「先跑跑看」。

## 3. 错误码

| 值 | 宏 | 含义 |
|---|---|---|
| 0 | `HY_OK` | 成功 |
| -1 | `HY_E_ARG` | 参数非法 |
| -2 | `HY_E_VERIFY` | 模块验证失败（`hy_last_error` 有明细） |
| -3 | `HY_E_TRAP` | 执行中陷阱 |
| -4 | `HY_E_PANIC` | 内部 panic（**是 bug，要报**） |

验证器的细分类码见 `Error::code()`（1=magic、3=hash、10=控制流不平衡、12=递归、13=缺效果…）。

## 4. Python 接入（ctypes，可直接跑）

```
import ctypes, pathlib

lib = ctypes.CDLL(str(pathlib.Path('target/release/hypha.dll')))

class Config(ctypes.Structure):
    _fields_ = [('size', ctypes.c_uint32), ('arena_bytes', ctypes.c_uint32),
                ('lanes', ctypes.c_uint32), ('groups', ctypes.c_uint32),
                ('group_size', ctypes.c_uint32), ('step_limit', ctypes.c_uint64)]

class Result(ctypes.Structure):
    _fields_ = [('size', ctypes.c_uint32), ('total_instrs', ctypes.c_uint64),
                ('traps', ctypes.c_uint32), ('ret0', ctypes.c_uint32),
                ('log_len', ctypes.c_uint32)]

lib.hy_create.restype  = ctypes.c_void_p
lib.hy_create.argtypes = [ctypes.POINTER(Config)]
lib.hy_load.restype    = ctypes.c_void_p
lib.hy_load.argtypes   = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
lib.hy_launch.restype  = ctypes.POINTER(Result)
lib.hy_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                          ctypes.c_char_p, ctypes.c_size_t]

cfg = Config(ctypes.sizeof(Config), 4096, 64, 1, 256, 1_000_000)
rt = lib.hy_create(ctypes.byref(cfg))
mod = lib.hy_load(rt, blob, len(blob))
arena = ctypes.create_string_buffer(4096)
res = lib.hy_launch(rt, mod, 0, arena, 4096)
print(res.contents.ret0, res.contents.total_instrs)
```

## 5. 其他语言的形状

| 语言 | 桥 | 注意 |
|---|---|---|
| Node.js | Node-API | 事件循环 vs GPU fence：`hy_launch` 同步返回，异步化靠线程池 |
| C# | P/Invoke + `LibraryImport` | `StructLayout.Sequential`，`size` 显式填 |
| Go | cgo | 回调进 Go 要 `runtime.cgocall`；别在 launch 里回调 |
| C++ | 直接 include | 用 `include/hypha.h`，不开异常 |

## 6. 还没有的东西（明确列出）

- 能力查询（`hy_capabilities`）——等 Vulkan/CUDA 后端落地
- 事件轮询（`hy_poll_event`）——CPU 后端是同步的，先不需要
- 异步 launch / 流——同上
- 代码槽热更新——CPU 后端已能 `hy_load` 新模块，但**槽协议**要等 GPU 后端
## 7. 用 Python 直接发字节码（已验证）

`python/hypha_bc.py` 是一个**不依赖 Rust 的字节码编码器**：模块头、函数记录、常量池、指令编码、FNV 校验，全部用 Python 写。

```
python/demo.py     → 组装 116 字节模块 → 写 particles.hyb
                   → ctypes 调 hypha.dll：验证 + 解释执行（544 条指令，0 陷阱）
                   → 调 gpu_run.exe：同一份字节 → 验证 + T1 编译 + GPU 执行
                   → 两边 arena 的 FNV-64 哈希必须相同
```

实测输出：

```
interpreter : 116 B module, 544 instrs, traps=0, fnv=0x7ba5c8df3611feef
gpu         : checksum=0x7ba5c8df3611feef
PASS: python-authored bytecode ran identically on CPU and GPU
```

**这就是「任何语言都能嵌」的实证**：Python 不需要懂 Hypha 语法，也不需要链接 Rust 代码，只要能拼出字节，就能用整套验证器 + 两个后端。

### 途中抓到的一个真 bug

第一次跑出来 CPU 与 GPU 的 arena **逐字节相同**，但哈希不同——因为 `gpu_run` 里的 FNV-1a 64 常量写成了 `0x1000_0000_01b3`（多了一个零），正确是 `0x0100_0000_01b3`。
两个独立实现（Python 与 Rust）对同一个缓冲区算哈希，这种错跑不掉。