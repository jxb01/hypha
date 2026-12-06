"""dla_env.py - the 2-agent resource-arena environment as a Hypha kernel.

Ported from dla/multi_agent_env.py (the numpy reference stays untouched and is
used as the oracle). One lane per environment, state in one struct per lane.

    python examples/dla_env.py --check          # differential test vs the numpy env
    python examples/dla_env.py --bench --envs 1024
"""
import argparse
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, "D:/cp_dan")   # the reference implementation

import numpy as np

import hypha_py
from hypha_runtime import Runtime
from hypha_arena import Arena

N_ACT = 5
OBS_DIM = 14
STEP = 0.06
MAX_STEPS = 300
HUNGER_DECAY = 0.005
EAT_GAIN = 0.5
EAT_R = 0.09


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
def env_step(env: hypha_py.buf(Env), act: hypha_py.buf(hypha_py.i32),
             obs: hypha_py.buf(hypha_py.f32), rew: hypha_py.buf(hypha_py.f32),
             done: hypha_py.buf(hypha_py.i32), n: hypha_py.i32):
    i = lane_id()
    if i >= n:
        return

    # ---- agent 0 movement ----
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

    # ---- agent 1 movement ----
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

    # ---- hunger decay ----
    env[i].ah = min(max(env[i].ah - 0.005, 0.0), 1.0)
    env[i].bh = min(max(env[i].bh - 0.005, 0.0), 1.0)

    # ---- eating: both agents see the same (old) food position ----
    d0 = sqrt((env[i].fx - env[i].ax) * (env[i].fx - env[i].ax) + (env[i].fy - env[i].ay) * (env[i].fy - env[i].ay))
    d1 = sqrt((env[i].fx - env[i].bx) * (env[i].fx - env[i].bx) + (env[i].fy - env[i].by) * (env[i].fy - env[i].by))
    rew[i * 2] = 0.0
    rew[i * 2 + 1] = 0.0
    if env[i].aa > 0.5:
        if d0 < 0.09:
            rew[i * 2] = 1.0
            env[i].ah = min(env[i].ah + 0.5, 1.0)
    if env[i].ba > 0.5:
        if d1 < 0.09:
            rew[i * 2 + 1] = 1.0
            env[i].bh = min(env[i].bh + 0.5, 1.0)

    # ---- food respawn: deterministic walk inside [0.1, 0.9] ----
    if rew[i * 2] > 0.5:
        env[i].fx = env[i].fx + 0.37
        if env[i].fx > 0.9:
            env[i].fx = 0.1
        env[i].fy = env[i].fy + 0.23
        if env[i].fy > 0.9:
            env[i].fy = 0.1
    if rew[i * 2 + 1] > 0.5:
        env[i].fx = env[i].fx + 0.37
        if env[i].fx > 0.9:
            env[i].fx = 0.1
        env[i].fy = env[i].fy + 0.23
        if env[i].fy > 0.9:
            env[i].fy = 0.1

    # ---- deaths ----
    if env[i].ah <= 0.0:
        if env[i].aa > 0.5:
            env[i].aa = 0.0
    if env[i].bh <= 0.0:
        if env[i].ba > 0.5:
            env[i].ba = 0.0

    # ---- time ----
    env[i].tf = env[i].tf + 1.0

    # ---- observation, agent 0 ----
    obs[i * 28 + 0] = env[i].ax
    obs[i * 28 + 1] = env[i].ay
    obs[i * 28 + 2] = env[i].avx
    obs[i * 28 + 3] = env[i].avy
    obs[i * 28 + 4] = env[i].fx - env[i].ax
    obs[i * 28 + 5] = env[i].fy - env[i].ay
    obs[i * 28 + 6] = sqrt((env[i].fx - env[i].ax) * (env[i].fx - env[i].ax) + (env[i].fy - env[i].ay) * (env[i].fy - env[i].ay))
    obs[i * 28 + 7] = env[i].ah
    obs[i * 28 + 8] = env[i].bx - env[i].ax
    obs[i * 28 + 9] = env[i].by - env[i].ay
    obs[i * 28 + 10] = sqrt((env[i].bx - env[i].ax) * (env[i].bx - env[i].ax) + (env[i].by - env[i].ay) * (env[i].by - env[i].ay))
    obs[i * 28 + 11] = env[i].aa
    obs[i * 28 + 12] = env[i].ba
    obs[i * 28 + 13] = env[i].tf * 0.0033333333

    # ---- observation, agent 1 ----
    obs[i * 28 + 14] = env[i].bx
    obs[i * 28 + 15] = env[i].by
    obs[i * 28 + 16] = env[i].bvx
    obs[i * 28 + 17] = env[i].bvy
    obs[i * 28 + 18] = env[i].fx - env[i].bx
    obs[i * 28 + 19] = env[i].fy - env[i].by
    obs[i * 28 + 20] = sqrt((env[i].fx - env[i].bx) * (env[i].fx - env[i].bx) + (env[i].fy - env[i].by) * (env[i].fy - env[i].by))
    obs[i * 28 + 21] = env[i].bh
    obs[i * 28 + 22] = env[i].ax - env[i].bx
    obs[i * 28 + 23] = env[i].ay - env[i].by
    obs[i * 28 + 24] = sqrt((env[i].ax - env[i].bx) * (env[i].ax - env[i].bx) + (env[i].ay - env[i].by) * (env[i].ay - env[i].by))
    obs[i * 28 + 25] = env[i].ba
    obs[i * 28 + 26] = env[i].aa
    obs[i * 28 + 27] = env[i].tf * 0.0033333333

    # ---- done + auto reset ----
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


def make_arena(n):
    a = Arena(6)
    a.buf("env", "f32", n * 16)
    a.buf("act", "i32", n * 2)
    a.buf("obs", "f32", n * 28)
    a.buf("rew", "f32", n * 2)
    a.buf("done", "i32", n)
    a.scalar("n", "i32", n)
    arena = a.build(["env", "act", "obs", "rew", "done", "n"])
    return a, arena


def write_state(a, arena, ref):
    """Copy the reference env's numpy state into the arena."""
    env = a.view("env", arena)
    for k in range(ref.n):
        at = k * 16
        env[at + 0] = ref.pos[k, 0, 0]
        env[at + 1] = ref.pos[k, 0, 1]
        env[at + 2] = ref.vel[k, 0, 0]
        env[at + 3] = ref.vel[k, 0, 1]
        env[at + 4] = ref.hunger[k, 0]
        env[at + 5] = ref.alive[k, 0]
        env[at + 6] = ref.pos[k, 1, 0]
        env[at + 7] = ref.pos[k, 1, 1]
        env[at + 8] = ref.vel[k, 1, 0]
        env[at + 9] = ref.vel[k, 1, 1]
        env[at + 10] = ref.hunger[k, 1]
        env[at + 11] = ref.alive[k, 1]
        env[at + 12] = ref.food[k, 0]
        env[at + 13] = ref.food[k, 1]
        env[at + 14] = ref.t[k] * 1.0
    return env


def pin_food(a, arena, ref, value):
    ref.food[:, 0] = value
    ref.food[:, 1] = value
    env = a.view("env", arena)
    for k in range(ref.n):
        env[k * 16 + 12] = value
        env[k * 16 + 13] = value


def check(envs=16, steps=120, seed=3):
    """Differential test against the numpy reference.

    Food is pinned to the same spot on both sides before every step, so the
    comparison isolates the simulation logic (movement, hunger, eating, death,
    observation) from the food respawn stream, which cannot match: the reference
    draws from numpy's generator, the kernel walks a deterministic path.
    Steps where anyone eats change the food position mid-step, so for those we
    compare reward and skip the observation fields.
    """
    from dla.multi_agent_env import ResourceArena

    ref = ResourceArena(n_envs=envs, seed=seed)
    ref.reset(seed=seed)
    a, arena = make_arena(envs)
    blob, names = hypha_py.compile_source(open(__file__, encoding="utf-8").read())
    rt = Runtime(backend="cpu", lanes=envs)
    mod = rt.load(blob)
    idx = names.index("env_step")

    write_state(a, arena, ref)
    rng = np.random.default_rng(seed + 1)
    worst = 0.0
    bad = 0
    eaten_steps = 0
    for t in range(steps):
        acts = rng.integers(0, N_ACT, (envs, 2)).astype(np.int32)
        pin_food(a, arena, ref, 0.55)
        a.view("act", arena)[:] = acts.reshape(-1)
        traps, _, _ = rt.run(mod, arena, idx)
        assert traps == 0, "%d lanes trapped at step %d" % (traps, t)
        obs_k = a.view("obs", arena).reshape(envs, 2, OBS_DIM).copy()
        rew_k = a.view("rew", arena).reshape(envs, 2).copy()
        done_k = a.view("done", arena).copy()

        obs_r, rew_r, done_r, _ = ref.step(acts)
        d_rew = np.abs(rew_k - rew_r).max()
        d_done = np.abs(done_k.astype(np.int32) - done_r.astype(np.int32)).max()
        ate = (rew_r > 0.5).any()
        if ate:
            eaten_steps += 1
            if d_rew > 1e-5:
                bad += 1
                print("  step %d: reward mismatch %.2e" % (t, d_rew))
            continue
        d = np.abs(obs_k - obs_r).max()
        worst = max(worst, float(d))
        if d > 1e-4 or d_rew > 1e-5 or d_done > 0:
            bad += 1
            if bad <= 3:
                w = np.unravel_index(np.argmax(np.abs(obs_k - obs_r)), obs_k.shape)
                print("  step %d mismatch: max %.2e rew %.2e done %d at %s kernel=%.6f ref=%.6f"
                      % (t, d, d_rew, d_done, w, obs_k[w], obs_r[w]))
    print("check    : %d steps x %d envs, max obs diff %.2e, bad steps %d, steps with eating %d"
          % (steps, envs, worst, bad, eaten_steps))
    return bad == 0


def bench(envs=1024, steps=300, backend="cuda"):
    a, arena = make_arena(envs)
    blob, names = hypha_py.compile_source(open(__file__, encoding="utf-8").read())
    rt = Runtime(backend=backend, lanes=envs)
    mod = rt.load(blob)
    idx = names.index("env_step")
    rng = np.random.default_rng(0)
    acts = rng.integers(0, N_ACT, (envs, 2)).astype(np.int32).reshape(-1)
    a.view("act", arena)[:] = acts
    rt.run(mod, arena, idx)
    t0 = time.perf_counter()
    for _ in range(steps):
        rt.run(mod, arena, idx)
    dt = time.perf_counter() - t0
    print("bench    : %s, %d envs, %d steps in %.3f s -> %.0f steps/s (%.2f M env-steps/s)"
          % (backend, envs, steps, dt, steps / dt, envs * steps / dt / 1e6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    ok = True
    if args.check or not args.bench:
        ok = check()
    if args.bench:
        bench(envs=args.envs, steps=args.steps)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())