"""wm_arena_port.py - a 2-body pursuit/evasion simulator as a Hypha kernel.

Generic continuous arena: one agent, one opponent, a hidden rule theta that only
fires inside the dodge radius. The per-lane state is seven numbers, so one lane
is one episode.

Noise and actions are generated on the host and uploaded once, so the kernel is
fully deterministic and can be diffed against the numpy implementation step by
step.

    python examples/wm_arena_port.py --check
    python examples/wm_arena_port.py --bench --envs 8192 --steps 400
"""
import argparse
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))

import numpy as np

import hypha_py
from hypha_runtime import Runtime
from hypha_arena import Arena

LIM, VA, VB, TM, NOISE, RTRIG = 1.0, 0.035, 0.028, 0.30, 0.02, 0.30
TURN, COOL = 0.35, 10
PI = 3.141592653589793


class Env(hypha_py.Struct):
    pax: hypha_py.f32
    pay: hypha_py.f32
    pbx: hypha_py.f32
    pby: hypha_py.f32
    phi: hypha_py.f32
    psi: hypha_py.f32
    rx: hypha_py.f32
    ry: hypha_py.f32
    cd: hypha_py.i32


@hypha_py.kernel
def arena_step(env: hypha_py.buf(Env), obs: hypha_py.buf(hypha_py.f32),
               dlt: hypha_py.buf(hypha_py.f32), noise: hypha_py.buf(hypha_py.f32),
               act: hypha_py.buf(hypha_py.i32), n: hypha_py.i32,
               t0: hypha_py.i32, k: hypha_py.i32, theta: hypha_py.f32):
    i = lane_id()
    if i >= n:
        return
    s = 0
    while s < k:
        t = t0 + s
        rx = env[i].pbx - env[i].pax
        ry = env[i].pby - env[i].pay
        env[i].rx = rx
        env[i].ry = ry
        a = act[t * n + i]

        ni = (t * n + i) * 2
        obs[i * 7 + 0] = rx * 2.0 + noise[ni] * 0.04
        obs[i * 7 + 1] = ry * 2.0 + noise[ni + 1] * 0.04
        obs[i * 7 + 2] = sin(env[i].psi)
        obs[i * 7 + 3] = cos(env[i].psi)
        obs[i * 7 + 4] = 0.0
        obs[i * 7 + 5] = 0.0
        obs[i * 7 + 6] = 0.0
        if a == -1:
            obs[i * 7 + 4] = 1.0
        if a == 0:
            obs[i * 7 + 5] = 1.0
        if a == 1:
            obs[i * 7 + 6] = 1.0

        env[i].psi = env[i].psi + 0.30 * f32(a)
        env[i].pax = env[i].pax + 0.035 * cos(env[i].psi)
        env[i].pay = env[i].pay + 0.035 * sin(env[i].psi)

        dx = env[i].pbx - env[i].pax
        dy = env[i].pby - env[i].pay
        d = sqrt(dx * dx + dy * dy)
        trig = 0
        if d < 0.30:
            if env[i].cd <= 0:
                trig = 1
        bias = 0.0
        if trig == 1:
            bias = theta
        w = atan2(dy, dx) + bias - env[i].phi
        while w >= 3.14159265:
            w = w - 6.28318531
        while w < -3.14159265:
            w = w + 6.28318531
        env[i].phi = env[i].phi + 0.35 * w
        if trig == 1:
            env[i].cd = 10
        else:
            env[i].cd = env[i].cd - 1
            if env[i].cd < 0:
                env[i].cd = 0

        env[i].pbx = env[i].pbx + 0.028 * cos(env[i].phi)
        env[i].pby = env[i].pby + 0.028 * sin(env[i].phi)

        if env[i].pax > 1.0:
            env[i].pax = 2.0 - env[i].pax
        if env[i].pax < -1.0:
            env[i].pax = -2.0 - env[i].pax
        if env[i].pay > 1.0:
            env[i].pay = 2.0 - env[i].pay
        if env[i].pay < -1.0:
            env[i].pay = -2.0 - env[i].pay
        if env[i].pbx > 1.0:
            env[i].pbx = 2.0 - env[i].pbx
            env[i].phi = 3.14159265 - env[i].phi
        if env[i].pbx < -1.0:
            env[i].pbx = -2.0 - env[i].pbx
            env[i].phi = 3.14159265 - env[i].phi
        if env[i].pby > 1.0:
            env[i].pby = 2.0 - env[i].pby
            env[i].phi = 0.0 - env[i].phi
        if env[i].pby < -1.0:
            env[i].pby = -2.0 - env[i].pby
            env[i].phi = 0.0 - env[i].phi

        dlt[i * 2 + 0] = (env[i].pbx - env[i].pax) - env[i].rx
        dlt[i * 2 + 1] = (env[i].pby - env[i].pay) - env[i].ry
        s = s + 1


PARAMS = ["env", "obs", "dlt", "noise", "act", "n", "t0", "k", "theta"]


def make_arena(n, T, seed=0):
    a = Arena(len(PARAMS))
    a.buf("env", "f32", n * 9)
    a.buf("obs", "f32", n * 7)
    a.buf("dlt", "f32", n * 2)
    a.buf("noise", "f32", T * n * 2)
    a.buf("act", "i32", T * n)
    a.scalar("n", "i32", n)
    a.scalar("t0", "i32", 0)
    a.scalar("k", "i32", 1)
    a.scalar("theta", "f32", 0.7)
    arena = a.build(PARAMS)
    rng = np.random.default_rng(seed)
    a.view("noise", arena)[:] = rng.standard_normal(T * n * 2).astype(np.float32)
    a.view("act", arena)[:] = rng.integers(-1, 2, T * n).astype(np.int32)
    return a, arena


def init_state(a, arena, n, seed=0):
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(-np.pi, np.pi, n)
    env = a.view("env", arena).reshape(n, 9)
    env[:] = 0.0
    env[:, 2] = 0.25 * np.cos(a0)
    env[:, 3] = 0.25 * np.sin(a0)
    env[:, 4] = a0 + np.pi
    env[:, 5] = np.arctan2(env[:, 3], env[:, 2])
    env[:, 8] = 0
    return a0


def reference(n, T, noise, acts, theta=0.7, seed=0):
    """Step-by-step numpy implementation, same math, same inputs."""

    def wr(x):
        return (x + np.pi) % (2 * np.pi) - np.pi

    rng = np.random.default_rng(seed)
    a0 = rng.uniform(-np.pi, np.pi, n)
    pA = np.zeros((n, 2), dtype=np.float32)
    pB = (0.25 * np.stack([np.cos(a0), np.sin(a0)], 1)).astype(np.float32)
    phi = (a0 + np.pi).astype(np.float32)
    psi = np.arctan2(pB[:, 1], pB[:, 0]).astype(np.float32)
    cd = np.zeros(n, int)
    obs_all, dlt_all = [], []
    for t in range(T):
        rel = pB - pA
        o = np.concatenate([rel * np.float32(2) + np.float32(NOISE) * noise[t] * np.float32(2),
                            np.stack([np.sin(psi), np.cos(psi)], 1)], 1).astype(np.float32)
        a = acts[t]
        onehot = np.eye(3)[a + 1]
        obs_all.append(np.concatenate([o, onehot], 1).astype(np.float32))
        psi = (psi + np.float32(TM) * a).astype(np.float32)
        pA = (pA + np.float32(VA) * np.stack([np.cos(psi), np.sin(psi)], 1)).astype(np.float32)
        d = np.sqrt(((pB - pA) ** 2).sum(1))
        trig = (d < RTRIG) & (cd <= 0)
        bias = np.where(trig, theta, 0.0)
        phi = (phi + np.float32(0.35) * wr(np.arctan2(pB[:, 1] - pA[:, 1], pB[:, 0] - pA[:, 0]).astype(np.float32) + bias.astype(np.float32) - phi)).astype(np.float32)
        cd = np.where(trig, COOL, np.maximum(cd - 1, 0))
        pB = (pB + np.float32(VB) * np.stack([np.cos(phi), np.sin(phi)], 1)).astype(np.float32)
        for ax in range(2):
            over = np.abs(pA[:, ax]) > LIM
            pA[:, ax] = np.where(over, np.sign(pA[:, ax]) * (2 * LIM - np.abs(pA[:, ax])), pA[:, ax])
        for ax in range(2):
            over = np.abs(pB[:, ax]) > LIM
            pB[:, ax] = np.where(over, np.sign(pB[:, ax]) * (2 * LIM - np.abs(pB[:, ax])), pB[:, ax])
            phi = np.where(over, np.pi - phi if ax == 0 else -phi, phi)
        dlt_all.append(((pB - pA) - rel).astype(np.float32))
    return np.stack(obs_all, 1), np.stack(dlt_all, 1), pA, pB, phi, psi, cd


def _fields(arena):
    def at(name):
        return np.frombuffer(arena, dtype=np.int32, count=1, offset=PARAMS.index(name) * 4)
    def atf(name):
        return np.frombuffer(arena, dtype=np.float32, count=1, offset=PARAMS.index(name) * 4)
    return at, atf


def check(n=64, T=50, seed=0, backend="cpu", batch=None):
    batch = batch or T
    a, arena = make_arena(n, T, seed)
    init_state(a, arena, n, seed)
    blob, names = hypha_py.compile_source(open(__file__, encoding="utf-8").read())
    rt = Runtime(backend=backend, lanes=n)
    mod = rt.load(blob)
    idx = names.index("arena_step")
    at, atf = _fields(arena)
    at("t0")[:] = 0
    at("k")[:] = batch

    noise = a.view("noise", arena).reshape(T, n, 2).copy()
    acts = a.view("act", arena).reshape(T, n).copy()

    traps_total = 0
    done = 0
    while done < T:
        at("t0")[:] = done
        traps, _, _ = rt.run(mod, arena, idx)
        traps_total += traps
        done += batch
    obs_k = a.view("obs", arena).reshape(n, 7).copy()
    dlt_k = a.view("dlt", arena).reshape(n, 2).copy()

    obs_r, dlt_r, pA, pB, phi, psi, cd = reference(n, T, noise, acts, seed=seed)
    obs_r_last, dlt_r_last = obs_r[:, -1], dlt_r[:, -1]
    d_obs = float(np.abs(obs_k - obs_r_last).max())
    d_dlt = float(np.abs(dlt_k - dlt_r_last).max())
    print("check    : %s batch=%d, traps %d, obs max diff %.3e, delta max diff %.3e"
          % (backend, batch, traps_total, d_obs, d_dlt))
    return d_obs < 1e-6


def bench(n=8192, steps=400, backend="cuda", batch=1):
    a, arena = make_arena(n, steps + 1)
    init_state(a, arena, n)
    blob, names = hypha_py.compile_source(open(__file__, encoding="utf-8").read())
    rt = Runtime(backend=backend, lanes=n)
    mod = rt.load(blob)
    idx = names.index("arena_step")
    at, atf = _fields(arena)
    t0 = time.perf_counter()
    done = 0
    while done < steps:
        at("t0")[:] = done
        at("k")[:] = batch
        rt.run(mod, arena, idx)
        done += batch
    dt = time.perf_counter() - t0
    print("bench    : %s batch=%d, %d lanes x %d steps in %.2f s -> %.1f M lane-steps/s"
          % (backend, batch, n, steps, dt, n * steps / dt / 1e6))


def bench_resident(n=8192, steps=400, batch=1):
    import torch
    a, arena = make_arena(n, steps + 1)
    init_state(a, arena, n)
    blob, names = hypha_py.compile_source(open(__file__, encoding="utf-8").read())
    rt = Runtime(backend="cuda", lanes=n, shared=True)
    mod = rt.load(blob)
    idx = names.index("arena_step")
    dev = torch.zeros(len(arena), dtype=torch.uint8, device="cuda")
    dev.copy_(torch.from_numpy(np.frombuffer(bytes(arena), dtype=np.uint8)))
    t_off = PARAMS.index("t0") * 4
    k_off = PARAMS.index("k") * 4
    scal = torch.zeros(2, dtype=torch.int32, device="cuda")
    rt.run_resident(mod, dev.data_ptr(), dev.numel(), 1, [(idx, 1)])
    t0 = time.perf_counter()
    done = 0
    while done < steps:
        scal[0] = done
        scal[1] = batch
        dev[t_off:t_off + 4] = scal[0:1].view(torch.uint8)
        dev[k_off:k_off + 4] = scal[1:2].view(torch.uint8)
        rt.run_resident(mod, dev.data_ptr(), dev.numel(), 1, [(idx, 1)])
        done += batch
    dt = time.perf_counter() - t0
    print("resident : cuda batch=%d, %d lanes x %d steps in %.2f s -> %.1f M lane-steps/s"
          % (batch, n, steps, dt, n * steps / dt / 1e6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--envs", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--resident", action="store_true")
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()
    ok = True
    if args.check or not args.bench:
        ok = check(backend=args.backend, batch=args.batch) and ok
    if args.bench:
        bench(args.envs, args.steps, "cuda", args.batch)
    if args.resident:
        bench_resident(args.envs, args.steps, args.batch)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())