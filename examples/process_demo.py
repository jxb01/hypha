"""process_demo.py - the v0 supervisor: processes, memory windows, traps, hot swap.

Each "process" is a bytecode module with its own window inside one device buffer.
The supervisor dispatches them round-robin. Because every dispatch is given
(arena_ptr, arena_len) for that process only, the kernel's bounds checks confine
it to its own window - software isolation, but real.

Three things are demonstrated:
  1. a process that writes out of bounds is trapped and killed; the others keep running
  2. a running process is hot-swapped to a new version with its state preserved
  3. the supervisor never restarts anything

    python examples/process_demo.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import torch

import hypha_py
from hypha_runtime import Runtime

WINDOW = 16 + 16 * 4      # header (4 words) + 16 state words
LANES = 1

V1 = """
@kernel
def task(st: buf(i32), n: i32):
    i = lane_id()
    if i >= n:
        return
    st[i * 4 + 0] = st[i * 4 + 0] + 1
    st[i * 4 + 1] = st[i * 4 + 1] + 1
"""

V2 = """
@kernel
def task(st: buf(i32), n: i32):
    i = lane_id()
    if i >= n:
        return
    st[i * 4 + 0] = st[i * 4 + 0] + 10
    st[i * 4 + 1] = st[i * 4 + 1] + 1
    if st[i * 4 + 0] > 30:
        st[i * 4 + 2] = 2
        st[i * 4 + 3] = st[i * 4 + 0]
"""

BAD = """
@kernel
def task(st: buf(i32), n: i32):
    i = lane_id()
    if i >= n:
        return
    st[i * 4 + 200] = 1
"""


class Kernel:
    def __init__(self, n_procs=3):
        self.rt = Runtime(backend="cuda", lanes=LANES, shared=True)
        self.arena = torch.zeros(n_procs * WINDOW, dtype=torch.uint8, device="cuda")
        self.base = self.arena.data_ptr()
        self.procs = []
        self.dead = set()
        self.syscalls = []
        self.round = 0

    def spawn(self, name, src, slot):
        blob, names = hypha_py.compile_source(src)
        mod = self.rt.load(blob)
        off = slot * WINDOW
        # header: st offset (16) and lane count (1)
        host = np.zeros(WINDOW, dtype=np.uint8)
        np.frombuffer(host, dtype=np.uint32, count=2)[:] = [16, LANES]
        self.arena[off:off + WINDOW].copy_(torch.from_numpy(host))
        self.procs.append({"name": name, "slot": slot, "mod": mod, "src": src})
        return len(self.procs) - 1

    def swap(self, idx, src, label):
        blob, _ = hypha_py.compile_source(src)
        mod = self.rt.load(blob)
        self.procs[idx]["mod"] = mod
        self.procs[idx]["src"] = src
        print("  swap: process '%s' -> %s (state kept)" % (self.procs[idx]["name"], label))

    def state(self, idx):
        off = self.procs[idx]["slot"] * WINDOW + 16
        back = self.arena[off:off + 16].cpu().numpy().view(np.int32)
        return [int(v) for v in back]

    def tick(self, quiet=False):
        self.round += 1
        for idx, p in enumerate(self.procs):
            if idx in self.dead:
                continue
            off = self.base + p["slot"] * WINDOW
            try:
                traps, instrs, _ = self.rt.run_resident(p["mod"], off, WINDOW, 1, [(0, 1)])
            except RuntimeError as e:
                print("  process '%s' faulted: %s" % (p["name"], e))
                self.dead.add(idx)
                continue
            if traps:
                print("  process '%s' trapped at round %d -> killed, others unaffected"
                      % (p["name"], self.round))
                self.dead.add(idx)
                continue
            st = self.state(idx)
            if st[2] == 2:
                self.syscalls.append((p["name"], "WRITE", st[3]))
                self.clear_syscall(idx)

    def clear_syscall(self, idx):
        off = self.procs[idx]["slot"] * WINDOW + 16 + 8
        self.arena[off:off + 8].zero_()


def main():
    k = Kernel(3)
    k.spawn("counter", V1, 0)
    k.spawn("victim", V1, 1)
    k.spawn("wild", BAD, 2)

    print("supervisor: 3 processes, round-robin, one device buffer")
    print("windows    : %d bytes each, enforced by arena_ptr/arena_len per dispatch" % WINDOW)
    print()
    for _ in range(5):
        k.tick()
    print("round 5    : counter=%d victim=%d wild=%s"
          % (k.state(0)[0], k.state(1)[0], "dead" if 2 in k.dead else k.state(2)[0]))
    print()
    for _ in range(5):
        k.tick()
    print("round 10   : counter=%d victim=%d wild=%s"
          % (k.state(0)[0], k.state(1)[0], "dead" if 2 in k.dead else k.state(2)[0]))
    print()
    k.swap(1, V2, "v2: adds 10 and emits a syscall")
    for _ in range(5):
        k.tick()
    st = k.state(1)
    print()
    print("round 15   : counter=%d victim=%d (steps=%d) wild=%s"
          % (k.state(0)[0], st[0], st[1], "dead" if 2 in k.dead else k.state(2)[0]))
    print("syscalls   :", k.syscalls[-3:])
    print()
    print("live processes:", [p["name"] for i, p in enumerate(k.procs) if i not in k.dead])
    return 0


if __name__ == "__main__":
    sys.exit(main())