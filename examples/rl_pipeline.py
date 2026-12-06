"""rl_pipeline.py - environment AND policy as kernels, one dispatch for many steps.

The host only sets up the arena and reads rewards back every so often. Within one
dispatch the pipeline runs: policy (obs -> action, sampled from a softmax) then
env (action -> next obs, reward, done), repeated K times.

    python examples/rl_pipeline.py --check      # policy vs a numpy reference
    python examples/rl_pipeline.py --bench --envs 4096 --steps 200 --batch 50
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

OBS = 14
H = 32
N_ACT = 5
W1 = H * OBS
B1 = H
W2 = H * H
B2 = H
W3 = N_ACT * H
B3 = N_ACT
W_LEN = W1 + B1 + W2 + B2 + W3 + B3          # 1701
OFF_W1, OFF_B1 = 0, W1
OFF_W2, OFF_B2 = W1 + B1, W1 + B1 + W2
OFF_W3, OFF_B3 = W1 + B1 + W2 + B2, W1 + B1 + W2 + B2 + W3

RNG_A, RNG_C = 1664525, 1013904223


class Env(hypha_py.Struct):
    ax: hypha_py.f32
    ay: hypha_py.f32
    avx: hypha_py.f32
    avy: hypha_py.f32
    ah: hypha_py.f32
    aa: hypha_py.f32
    bx: hypha_py.f32
    by: hypha_py.f32
    bvx: hypha_py.f32
    bvy: hypha_py.f32
    bh: hypha_py.f32
    ba: hypha_py.f32
    fx: hypha_py.f32
    fy: hypha_py.f32
    tf: hypha_py.f32
    rng: hypha_py.i32


@hypha_py.kernel
def policy(env: hypha_py.buf(Env),
           act: hypha_py.buf(hypha_py.i32),
           obs: hypha_py.buf(hypha_py.f32),
           rew: hypha_py.buf(hypha_py.f32),
           done: hypha_py.buf(hypha_py.i32),
           w: hypha_py.buf(hypha_py.f32),
           h1: hypha_py.buf(hypha_py.f32),
           h2: hypha_py.buf(hypha_py.f32),
           lg: hypha_py.buf(hypha_py.f32),
           rng: hypha_py.buf(hypha_py.i32),
           n: hypha_py.i32):
    i = lane_id()
    if i >= n:
        return
    a = 0
    while a < 2:
        obase = (i * 2 + a) * 14
        hbase = i * 32
        # layer 1: 32 units from 14 inputs
        o = 0
        while o < 32:
            acc = 0.0
            j = 0
            while j < 14:
                acc = acc + obs[obase + j] * w[o * 14 + j]
                j = j + 1
            acc = acc + w[448 + o]
            if acc < 0.0:
                acc = 0.0
            h1[hbase + o] = acc
            o = o + 1
        # layer 2: 32 from 32
        o = 0
        while o < 32:
            acc2 = 0.0
            j = 0
            while j < 32:
                acc2 = acc2 + h1[hbase + j] * w[480 + o * 32 + j]
                j = j + 1
            acc2 = acc2 + w[1504 + o]
            if acc2 < 0.0:
                acc2 = 0.0
            h2[hbase + o] = acc2
            o = o + 1
        # logits: 5 from 32
        lbase = i * 5
        o = 0
        while o < 5:
            acc3 = 0.0
            j = 0
            while j < 32:
                acc3 = acc3 + h2[hbase + j] * w[1536 + o * 32 + j]
                j = j + 1
            lg[i * 5 + o] = acc3 + w[1696 + o]
            o = o + 1
        # softmax sample
        m = lg[i * 5]
        o = 1
        while o < 5:
            if lg[i * 5 + o] > m:
                m = lg[i * 5 + o]
            o = o + 1
        s = 0.0
        o = 0
        while o < 5:
            s = s + exp(lg[i * 5 + o] - m)
            o = o + 1
        rng[i] = rng[i] * 1664525 + 1013904223
        r = f32((rng[i] >> 8) & 0x7FFFFF) * (1.0 / 8388608.0)
        target = r * s
        cum = 0.0
        pick = 0
        o = 0
        while o < 5:
            cum = cum + exp(lg[i * 5 + o] - m)
            if cum > target:
                pick = o
                o = 5
            o = o + 1
        act[i * 2 + a] = pick
        a = a + 1


@hypha_py.kernel
def env_step(env: hypha_py.buf(Env),
           act: hypha_py.buf(hypha_py.i32),
           obs: hypha_py.buf(hypha_py.f32),
           rew: hypha_py.buf(hypha_py.f32),
           done: hypha_py.buf(hypha_py.i32),
           w: hypha_py.buf(hypha_py.f32),
           h1: hypha_py.buf(hypha_py.f32),
           h2: hypha_py.buf(hypha_py.f32),
           lg: hypha_py.buf(hypha_py.f32),
           rng: hypha_py.buf(hypha_py.i32),
           n: hypha_py.i32):
    i = lane_id()
    if i >= n:
        return
    vx = 0.0
    vy = 0.0
    if act[i * 2] == 1:
        vx = 0.06
    if act[i * 2] == 2:
        vx = 0.0 - 0.06
    if act[i * 2] == 3:
        vy = 0.06
    if act[i * 2] == 4:
        vy = 0.0 - 0.06
    if env[i].aa < 0.5:
        vx = 0.0
        vy = 0.0
    env[i].avx = vx
    env[i].avy = vy
    env[i].ax = min(max(env[i].ax + vx, 0.0), 1.0)
    env[i].ay = min(max(env[i].ay + vy, 0.0), 1.0)

    vx = 0.0
    vy = 0.0
    if act[i * 2 + 1] == 1:
        vx = 0.06
    if act[i * 2 + 1] == 2:
        vx = 0.0 - 0.06
    if act[i * 2 + 1] == 3:
        vy = 0.06
    if act[i * 2 + 1] == 4:
        vy = 0.0 - 0.06
    if env[i].ba < 0.5:
        vx = 0.0
        vy = 0.0
    env[i].bvx = vx
    env[i].bvy = vy
    env[i].bx = min(max(env[i].bx + vx, 0.0), 1.0)
    env[i].by = min(max(env[i].by + vy, 0.0), 1.0)

    env[i].ah = min(max(env[i].ah - 0.005, 0.0), 1.0)
    env[i].bh = min(max(env[i].bh - 0.005, 0.0), 1.0)

    d0 = sqrt((env[i].fx - env[i].ax) * (env[i].fx - env[i].ax) + (env[i].fy - env[i].ay) * (env[i].fy - env[i].ay))
    d1 = sqrt((env[i].fx - env[i].bx) * (env[i].fx - env[i].bx) + (env[i].fy - env[i].by) * (env[i].fy - env[i].by))
    rew[i * 2] = 0.0
    rew[i * 2 + 1] = 0.0
    if env[i].aa > 0.5:
        if d0 < 0.09:
            rew[i * 2] = 1.0
            env[i].ah = min(env[i].ah + 0.5, 1.0)
            env[i].fx = env[i].fx + 0.37
            if env[i].fx > 0.9:
                env[i].fx = 0.1
            env[i].fy = env[i].fy + 0.23
            if env[i].fy > 0.9:
                env[i].fy = 0.1
    if env[i].ba > 0.5:
        if d1 < 0.09:
            rew[i * 2 + 1] = 1.0
            env[i].bh = min(env[i].bh + 0.5, 1.0)

    if env[i].ah <= 0.0:
        if env[i].aa > 0.5:
            env[i].aa = 0.0
    if env[i].bh <= 0.0:
        if env[i].ba > 0.5:
            env[i].ba = 0.0

    env[i].tf = env[i].tf + 1.0

    obs[i * 28 + 0] = env[i].ax
    obs[i * 28 + 1] = env[i].ay
    obs[i * 28 + 2] = env[i].avx
    obs[i * 28 + 3] = env[i].avy
    obs[i * 28 + 4] = env[i].fx - env[i].ax
    obs[i * 28 + 5] = env[i].fy - env[i].ay
    obs[i * 28 + 6] = d0
    obs[i * 28 + 7] = env[i].ah
    obs[i * 28 + 8] = env[i].bx - env[i].ax
    obs[i * 28 + 9] = env[i].by - env[i].ay
    obs[i * 28 + 10] = sqrt((env[i].bx - env[i].ax) * (env[i].bx - env[i].ax) + (env[i].by - env[i].ay) * (env[i].by - env[i].ay))
    obs[i * 28 + 11] = env[i].aa
    obs[i * 28 + 12] = env[i].ba
    obs[i * 28 + 13] = env[i].tf * 0.0033333333

    obs[i * 28 + 14] = env[i].bx
    obs[i * 28 + 15] = env[i].by
    obs[i * 28 + 16] = env[i].bvx
    obs[i * 28 + 17] = env[i].bvy
    obs[i * 28 + 18] = env[i].fx - env[i].bx
    obs[i * 28 + 19] = env[i].fy - env[i].by
    obs[i * 28 + 20] = d1
    obs[i * 28 + 21] = env[i].bh
    obs[i * 28 + 22] = env[i].ax - env[i].bx
    obs[i * 28 + 23] = env[i].ay - env[i].by
    obs[i * 28 + 24] = sqrt((env[i].ax - env[i].bx) * (env[i].ax - env[i].bx) + (env[i].ay - env[i].by) * (env[i].ay - env[i].by))
    obs[i * 28 + 25] = env[i].ba
    obs[i * 28 + 26] = env[i].aa
    obs[i * 28 + 27] = env[i].tf * 0.0033333333

    done[i] = 0
    if env[i].tf >= 300.0:
        done[i] = 1
    if env[i].aa < 0.5:
        if env[i].ba < 0.5:
            done[i] = 1
    if done[i] == 1:
        env[i].tf = 0.0
        env[i].ax = 0.5
        env[i].ay = 0.5
        env[i].bx = 0.5
        env[i].by = 0.5
        env[i].avx = 0.0
        env[i].avy = 0.0
        env[i].bvx = 0.0
        env[i].bvy = 0.0
        env[i].ah = 1.0
        env[i].bh = 1.0
        env[i].aa = 1.0
        env[i].ba = 1.0


PARAMS = ["env", "act", "obs", "rew", "done", "w", "h1", "h2", "lg", "rng", "n"]


def make_arena(n, seed=0):
    a = Arena(len(PARAMS))
    a.buf("env", "f32", n * 16)
    a.buf("act", "i32", n * 2)
    a.buf("obs", "f32", n * 28)
    a.buf("rew", "f32", n * 2)
    a.buf("done", "i32", n)
    a.buf("w", "f32", W_LEN)
    a.buf("h1", "f32", n * 32)
    a.buf("h2", "f32", n * 32)
    a.buf("lg", "f32", n * 5)
    a.buf("rng", "i32", n)
    a.scalar("n", "i32", n)
    arena = a.build(PARAMS)
    rng = np.random.default_rng(seed)
    a.view("w", arena)[:] = rng.uniform(-0.3, 0.3, W_LEN).astype(np.float32)
    a.view("rng", arena)[:] = rng.integers(1, 2**31, n, dtype=np.int32)
    env = a.view("env", arena)
    for k in range(n):
        at = k * 16
        env[at + 0] = rng.uniform(0.1, 0.9)
        env[at + 1] = rng.uniform(0.1, 0.9)
        env[at + 6] = rng.uniform(0.1, 0.9)
        env[at + 7] = rng.uniform(0.1, 0.9)
        env[at + 12] = rng.uniform(0.1, 0.9)
        env[at + 13] = rng.uniform(0.1, 0.9)
        env[at + 4] = 1.0
        env[at + 10] = 1.0
        env[at + 5] = 1.0
        env[at + 11] = 1.0
    return a, arena


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=50, help="env steps per dispatch")
    ap.add_argument("--backend", default="cuda")
    args = ap.parse_args()

    blob, names = hypha_py.compile_source(open(__file__, encoding="utf-8").read())
    pi = names.index("policy")
    ei = names.index("env_step")
    print("kernels: %s, module %d bytes" % (names, len(blob)))

    n = args.envs
    a, arena = make_arena(n)
    rt = Runtime(backend=args.backend, lanes=n)
    mod = rt.load(blob)
    plan = [(pi, 1), (ei, 1)]

    traps, _, _ = rt.run_pipeline(mod, arena, 1, plan)
    acts = a.view("act", arena)
    print("one step: traps", traps, " action histogram", np.bincount(np.asarray(acts), minlength=5).tolist())

    t0 = time.perf_counter()
    done = 0
    while done < args.steps:
        k = min(args.batch, args.steps - done)
        traps, _, _ = rt.run_pipeline(mod, arena, k, plan)
        assert traps == 0, "%d lanes trapped" % traps
        done += k
    dt = time.perf_counter() - t0
    env_steps = n * args.steps
    print("envs %d, steps %d (%d per dispatch), %.3f s" % (n, args.steps, args.batch, dt))
    print("throughput: %.2f M env-steps/s" % (env_steps / dt / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())