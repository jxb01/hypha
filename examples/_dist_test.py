import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path("D:/编程语言/hypha/python")))
sys.path.insert(0, str(pathlib.Path("D:/编程语言/hypha/examples")))
import hypha_py
from hypha_runtime import Runtime
import wm_arena_multi as W
from _chaos_test import ref_full

blob, names = hypha_py.compile_source(open("D:/编程语言/hypha/examples/wm_arena_multi.py", encoding="utf-8").read())
idx = names.index("arena_step")

def run_hypha(n, T, seed, thetas, batch=50):
    a, arena = W.make_arena(n, T, seed)
    W.init_state(a, arena, n, thetas, seed)
    rt = Runtime(backend="cpu", lanes=n)
    mod = rt.load(blob)
    at = W._fields(arena)
    done = 0
    while done < T:
        at("t0")[:] = done
        at("k")[:] = min(batch, T - done)
        rt.run(mod, arena, idx)
        done += batch
    env = a.view("env", arena).reshape(n, W.NF).copy()
    return env, a.view("noise", arena).reshape(T, n, 2).copy(), a.view("act", arena).reshape(T, n).copy()

n, T = 512, 800
thetas = np.random.default_rng(7).uniform(-np.pi, np.pi, n).astype(np.float32)
env, noise, acts = run_hypha(n, T, 0, thetas)
pA, pB, hits = ref_full(n, T, noise, acts, thetas, 0)
kA, kB = env[:, 0:2], env[:, 2:4]
dh = np.linalg.norm(kB - kA, axis=1); dr = np.linalg.norm(pB - pA, axis=1)
print("%-22s %12s %12s %8s" % ("stat", "hypha", "numpy", "rel.err"))
for name, a_, b_ in (("mean |pB-pA|", dh.mean(), dr.mean()),
                     ("std  |pB-pA|", dh.std(), dr.std()),
                     ("p10", np.percentile(dh, 10), np.percentile(dr, 10)),
                     ("p50", np.percentile(dh, 50), np.percentile(dr, 50)),
                     ("p90", np.percentile(dh, 90), np.percentile(dr, 90)),
                     ("mean pax", kA[:, 0].mean(), pA[:, 0].mean()),
                     ("mean pay", kA[:, 1].mean(), pA[:, 1].mean())):
    print("%-22s %12.5f %12.5f %8.3f%%" % (name, a_, b_, 100 * abs(a_ - b_) / max(abs(b_), 1e-9)))
print()
print("dodge triggers over all lane-steps: hypha=?, numpy=%d  (rate %.4f)" % (hits, hits / (n * T)))