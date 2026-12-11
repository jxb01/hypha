import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path("D:/编程语言/hypha/python")))
sys.path.insert(0, str(pathlib.Path("D:/编程语言/hypha/examples")))
import hypha_py
from hypha_runtime import Runtime
import wm_arena_multi as W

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
    noise = a.view("noise", arena).reshape(T, n, 2).copy()
    acts = a.view("act", arena).reshape(T, n).copy()
    return env, noise, acts

def ref_full(n, T, noise, acts, thetas, seed):
    def wr(x): return (x + np.pi) % (2 * np.pi) - np.pi
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(-np.pi, np.pi, n)
    pA = np.zeros((n, 2), np.float32)
    pB = (0.25 * np.stack([np.cos(a0), np.sin(a0)], 1)).astype(np.float32)
    phi = (a0 + np.pi).astype(np.float32)
    psi = np.arctan2(pB[:, 1], pB[:, 0]).astype(np.float32)
    cd = np.zeros(n, int)
    hits = 0
    for t in range(T):
        a = acts[t]
        psi = (psi + np.float32(0.30) * a).astype(np.float32)
        pA = (pA + np.float32(0.035) * np.stack([np.cos(psi), np.sin(psi)], 1)).astype(np.float32)
        d = np.sqrt(((pB - pA) ** 2).sum(1))
        trig = (d < 0.30) & (cd <= 0)
        hits += int(trig.sum())
        bias = np.where(trig, thetas, 0.0).astype(np.float32)
        ang = np.arctan2(pB[:, 1] - pA[:, 1], pB[:, 0] - pA[:, 0]).astype(np.float32)
        phi = (phi + np.float32(0.35) * wr(ang + bias - phi)).astype(np.float32)
        cd = np.where(trig, 10, np.maximum(cd - 1, 0))
        pB = (pB + np.float32(0.028) * np.stack([np.cos(phi), np.sin(phi)], 1)).astype(np.float32)
        for ax in range(2):
            o = np.abs(pA[:, ax]) > 1.0
            pA[:, ax] = np.where(o, np.sign(pA[:, ax]) * (2.0 - np.abs(pA[:, ax])), pA[:, ax])
        for ax in range(2):
            o = np.abs(pB[:, ax]) > 1.0
            pB[:, ax] = np.where(o, np.sign(pB[:, ax]) * (2.0 - np.abs(pB[:, ax])), pB[:, ax])
            phi = np.where(o, np.pi - phi if ax == 0 else -phi, phi)
    return pA, pB, hits

n = 256
thetas = np.random.default_rng(1234).uniform(-np.pi, np.pi, n).astype(np.float32)
print("%-6s %12s %14s %14s" % ("T", "max|dpB|", "mean d", "mean d (ref)"))
for T in (50, 100, 200, 400, 800):
    env, noise, acts = run_hypha(n, T, 0, thetas)
    pA, pB, hits = ref_full(n, T, noise, acts, thetas, 0)
    kA = env[:, 0:2]; kB = env[:, 2:4]
    dk = np.abs(kB - pB).max()
    print("%-6d %12.3e %14.4f %14.4f" % (T, dk, np.linalg.norm(kB - kA, axis=1).mean(), np.linalg.norm(pB - pA, axis=1).mean()))