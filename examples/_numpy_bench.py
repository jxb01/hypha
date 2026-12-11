import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path("D:/编程语言/hypha/python")))
sys.path.insert(0, str(pathlib.Path("D:/编程语言/hypha/examples")))
import numpy as np
import wm_arena_port as W

def time_numpy(n, T):
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((T, n, 2)).astype(np.float32)
    acts = rng.integers(-1, 2, (T, n)).astype(np.int32)
    t0 = time.perf_counter()
    W.reference(n, T, noise, acts, seed=0)
    return time.perf_counter() - t0

print("%-8s %-6s %10s %14s" % ("lanes", "steps", "numpy s", "M lane-steps/s"))
for n, T in ((64, 400), (512, 400), (8192, 400), (32768, 200)):
    dt = time_numpy(n, T)
    print("%-8d %-6d %10.3f %14.2f" % (n, T, dt, n * T / dt / 1e6), flush=True)