# 参与 Hypha

## 本地构建

```bash
cargo build --release
cargo test --workspace
```

没有 CUDA / Vulkan 也能构建和测试：GPU 相关的测试会自己跳过。
没有 CUDA 时 `hypha-cuda` 的构建脚本会写一个空产物，CUDA 后端在运行时报「no GPU」。

## 最重要的约束：语义一致

三个后端必须对同一份字节码给出**逐位一致**的结果（返回值、陷阱码、整个 arena）。
任何改动都要先问：CPU 参考实现和 GPU 实现还给出同一个答案吗？

新增后端或新增指令时，请同时补差分测试：同一段程序在 CPU 与目标后端上的结果必须完全相等。

## 允许的差异

有些东西天生不能统一（子组宽度、barrier 语义、驱动编译时机）。这类差异必须：

1. 在 `Caps` 能力表里声明
2. 有回退路径
3. 不改变结果（只允许改变性能或是否支持某个特性）

具体规则见 `docs/SPECIALIZATION.md`。

## 提交

* 一个提交只做一件事
* 涉及后端/指令的改动请附带测试
* 跑过 `cargo test --workspace` 再提交