import sys, pathlib
sys.path.insert(0, "python")
import numpy as np
import torch
import hypha_py
from hypha_runtime import Runtime
from hypha_arena import Arena

src = """
@kernel
def scale(a: buf(f32), out: buf(f32), n: i32):
    i = lane_id()
    if i >= n:
        return
    out[i] = a[i] * 2.0
"""
blob, names = hypha_py.compile_source(src)
N = 1024
a = Arena(3)
a.buf("a", "f32", N)
a.buf("out", "f32", N)
a.scalar("n", "i32", N)
host = a.build(["a", "out", "n"])
a.view("a", host)[:] = np.linspace(0, 1, N, dtype=np.float32)

# ---- path 1: normal cuda (copies), as the correctness baseline ----
rt0 = Runtime(backend="cuda", lanes=N)
mod0 = rt0.load(blob)
traps, _, _ = rt0.run(mod0, host, 0)
ref = a.view("out", host).copy()
print("copy path    : traps", traps, "out[0]", float(ref[0]), "out[-1]", float(ref[-1]))

# ---- path 2: shared context + resident arena on a torch tensor ----
dev = torch.zeros(len(host), dtype=torch.uint8, device="cuda")
dev.copy_(torch.from_numpy(np.frombuffer(bytes(host), dtype=np.uint8)))
rt = Runtime(backend="cuda", lanes=N, shared=True)
mod = rt.load(blob)
ptrs = rt.run_resident(mod, dev.data_ptr(), dev.numel(), steps=1, plan=[(0, 1)])
print("resident path: traps", ptrs[0])

back = dev.cpu().numpy().tobytes()
out_off = a.offsets["out"]
got = np.frombuffer(back, dtype=np.float32, count=N, offset=out_off)
print("match        :", bool(np.allclose(got, ref)), "max diff", float(np.abs(got - ref).max()))

# ---- how many copies? measure the resident path against the copy path ----
import time
for label, fn in (("copy  ", lambda: rt0.run(mod0, host, 0)),
                  ("resident", lambda: rt.run_resident(mod, dev.data_ptr(), dev.numel(), 1, [(0, 1)]))):
    fn()
    t0 = time.perf_counter()
    for _ in range(200):
        fn()
    dt = time.perf_counter() - t0
    print("%s : %.3f ms/launch (arena %d B)" % (label, dt / 200 * 1e3, len(host)))
