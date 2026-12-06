import sys, pathlib
sys.path.insert(0, "python")
import numpy as np
import hypha_py
from hypha_runtime import Runtime
from hypha_arena import Arena

src = """
@kernel
def conv(a: buf(f32), b: buf(i32), out: buf(f32), n: i32):
    i = lane_id()
    if i >= n:
        return
    out[i] = exp(a[i]) + f32(b[i]) * 0.5
"""
blob, names = hypha_py.compile_source(src)
N = 64
ar = Arena(4)
ar.buf("a", "f32", N)
ar.buf("b", "i32", N)
ar.buf("out", "f32", N)
ar.scalar("n", "i32", N)
arena = ar.build(["a", "b", "out", "n"])
a = np.linspace(-1.0, 1.0, N).astype(np.float32)
b = np.arange(N, dtype=np.int32) % 7
ar.view("a", arena)[:] = a
ar.view("b", arena)[:] = b
want = np.exp(a) + b.astype(np.float32) * 0.5

results = {}
for backend in ("cpu", "cuda", "vulkan"):
    try:
        rt = Runtime(backend=backend, lanes=N)
        mod = rt.load(blob)
        run = bytearray(arena)
        traps, _, _ = rt.run(mod, run, 0)
        got = ar.view("out", run).copy()
        results[backend] = got
        print("%-7s traps=%d max diff vs numpy %.3e" % (backend, traps, float(np.abs(got - want).max())))
    except Exception as e:
        print("%-7s skipped: %s" % (backend, str(e)[:80]))

keys = list(results)
if len(keys) > 1:
    for k in keys[1:]:
        print("bit-identical %s vs %s: %s" % (keys[0], k, bool(np.array_equal(results[keys[0]].view(np.uint32), results[k].view(np.uint32)))))
