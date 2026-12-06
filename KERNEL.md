# Hypha as a supervisor: what this branch is, and what it is not

**TL;DR** - this branch is `main` plus one layer: a **GPU process supervisor**.
A process is a bytecode module with its own arena window; the supervisor dispatches it
round-robin, handles a mailbox syscall, kills it on a trap, and can **swap its code while
its state keeps running**. It is **not an operating system**: no preemption, no privilege
levels, no interrupts, no drivers.

The question it explores: what does a scheduler look like when every program is a few
hundred bytes, can be replaced at any step boundary, and is verified before it runs?

Quick start:

```bash
git merge main                 # always start from the mainline
cargo build --release -p hypha-capi
python examples/process_demo.py
```

The rest of this document maps OS responsibilities to what actually exists, so the idea
can be evaluated before it becomes a claim.
---

## 1. What a kernel must provide, and what we actually have

| Kernel responsibility | Hypha primitive | Honest status |
|---|---|---|
| Process = a program with its own address space | module (code slots) + an arena window | **partial**: windows are enforced by software bounds checks, not an MMU |
| Memory isolation between processes | `arena_ptr` + `arena_len` per dispatch; the verifier and the kernel check every access | **real, but software-level**: a compiler bug breaks it |
| Scheduling | dispatch batching; `step_limit` as a quantum | **partial**: cooperative, no preemption mid-dispatch |
| System calls | `TRAP n` / `LOG` into a mailbox region | **primitive**: no blocking, no return value convention yet |
| Loading / replacing a program at runtime | code slots with epochs; hot reload | **this is the strongest part**, and the reason to try |
| Isolation between kernel and user | verifier + capability table (`Caps`) | **partial**: nothing runs in a lower privilege level |
| Interrupts | none | **missing** |
| Devices / drivers | none | **missing** |
| Filesystem | none | **missing** |
| SMP / multi-device | one device, one context | **missing** |

So: no privileged mode, no interrupts, no drivers. What we have is a **verifiable
bytecode supervisor with hot-swappable programs and software-enforced memory windows.**
Calling that an OS kernel would invite exactly the kind of criticism this project has
so far avoided.

---

## 2. The part that is genuinely kernel-like

Three properties are unusual enough to be worth building on:

1. **A program is data.** A module is a few hundred bytes; loading it is a memcpy.
   Replacing a running program is a pointer swap, and the old one is reclaimed when
   its last in-flight dispatch finishes. That is `execve` without stopping the system.
2. **The verifier is a memory-safety guarantee, not a warning.** Every access is
   bounds-checked against the dispatch's arena window, every jump is structurally
   checked, no recursion. A malicious or broken program traps; it does not corrupt
   anything else.
3. **The same program runs on three backends with bit-identical results.** A program
   written once is portable across vendors, which no shader language gives you.

Together that suggests a narrow but real system: **a supervisor for many small,
continuously-updated programs sharing one device.** Think of a scheduler for a fleet of
tiny dataflow programs that are rewritten while they run — not a general-purpose OS.

---

## 3. What a v0 would have to contain

| Component | What it does here | Effort |
|---|---|---|
| Process table | name, module bytes, arena window, epoch | small |
| Scheduler | round-robin dispatch, quantum = `step_limit` | small |
| Syscall convention | mailbox region: `SYS_WRITE`, `SYS_EXIT`, `SYS_SPAWN` | medium |
| Memory windows | one arena, one contiguous window per process | small (already possible) |
| Hot swap | load module → prepare → swap the slot at a step boundary | already implemented |
| Supervisor loop | one host loop that dispatches and reacts to traps | small |
| **Preemption** | interrupt a dispatch mid-flight | **missing, and hard** |

Without preemption, a process that loops forever is stopped only by `step_limit`, which
is a timeout, not a scheduler quantum. That is acceptable for a supervisor of cooperative
programs; it is not acceptable for an OS.

---

## 4. What we are deliberately not claiming

* Not an OS kernel: no privilege levels, no page tables, no interrupts, no drivers.
* Not multi-tenant safe against a **compiler** bug: the boundary between processes is
  software, so a miscompiled bounds check is a real (if narrow) hole.
* Not general purpose: programs are SPMD kernels over flat buffers, not arbitrary
  processes with blocking I/O.

If the idea survives those limits, the interesting research question is:

> **What does a scheduler look like when every program is a few hundred bytes,
> can be replaced at any step boundary, and is verified before it runs?

That is a real question, and this runtime is a plausible substrate for it.

---

## 5. Status

* the runtime is complete and tested (84 tests, three backends)
* the copy in this folder is the starting point for kernel experiments
* run it with `cargo build --release -p hypha-capi` first (the demo loads the C ABI),
  then `python examples/process_demo.py`
* the first experiment built is in `examples/process_demo.py`: a process table,
  one arena window per process, a round-robin supervisor, a mailbox syscall, and a
  live code swap while the others keep running

---

## 6. Linux: the host only needs a driver

The first thing needed for "a tiny Linux boots, then everything runs on the GPU" is that
the GPU side works on Linux with nothing but the driver installed. That is now true:

* the CUDA driver is opened by soname (libcuda.so.1) on Unix, nvcuda.dll on Windows
* the interpreter is compiled once to PTX and checked in (src/vm.ptx), so a machine
  without nvcc can still load it; the driver JITs it for the actual device
* if NVRTC is missing (a driver-only box), prepare falls back from T1 (JIT) to T0
  (interpreter) instead of failing: the capability is decided once and declared
* the device compute capability is queried at runtime, so the arch string is not hardcoded

Verified inside WSL2 (Linux 6.6, RTX 5060, driver only, no CUDA toolkit):

```
backend  : cuda (driver API)
kernel   : step (func 0)
lanes    : 64
instrs   : 4992
traps    : 0
buffers  : p[0]=0.50
```

On the same program, Windows with the toolkit JITs in **0.178 ms**; Linux without NVRTC
runs the interpreter in **4.98 ms**. Same results, one tier lower.

So the minimal stack is: **Linux kernel + NVIDIA driver + one shared library.**
No toolkit, no Python, no CUDA SDK on the target.

---

## Branch policy: one layer, always on top of mainline

This branch owns **exactly one layer**: the coordination and running of processes
(the supervisor). It does not own the runtime - the ISA, the backends, the front ends
and the tests live on `main`.

Every version starts by merging the current mainline, and only afterwards does the
supervisor work happen:

```bash
git -C D:/hypha-kernel-wt merge main
# ... work on the supervisor only ...
git -C D:/hypha-kernel-wt push
```

So a kernel version is never a fork that drifts: it is `main` plus a thin coordination
layer. If a change to the runtime is genuinely needed, it is made **on main first**, and
this branch picks it up on the next merge.

Practical rules:

* touch only the supervisor files here (`KERNEL.md`, `examples/process_demo.py`, and any
  new supervisor module); everything else should arrive from `main`
* no cherry-picking runtime work into this branch - merge, do not copy
* keep the merge clean: if a conflict appears outside the supervisor files, it means the
  boundary was crossed
If the experiment ever produces something the runtime should own, port it as a
small, tested change on `main` under its own name - do not merge this branch.