"""env_grid.py - 4096 grid-world environments stepped in parallel on the GPU.

This is the shape of a reinforcement-learning workload: many independent
environments live in one GPU buffer, one bytecode kernel advances all of them,
and the host only writes actions / reads state.

    python examples/env_grid.py            # benchmark on the best backend
    python examples/env_grid.py --backend cpu
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "python"))

import numpy as np

import hypha_py
from hypha_runtime import Runtime

SIZE = 64          # grid is SIZE x SIZE, goal at the far corner
STRIDE = 16        # x, y, reward, done


class Env(hypha_py.Struct):
    x: hypha_py.i32
    y: hypha_py.i32
    reward: hypha_py.f32
    done: hypha_py.i32


@hypha_py.kernel
def env_step(e: hypha_py.buf(Env), act: hypha_py.buf(hypha_py.i32), n: hypha_py.i32):
    i = lane_id()
    if i >= n:
        return

    s = e[i]
    a = act[i]

    if a == 0:
        s.y = s.y + 1
    if a == 1:
        s.y = s.y - 1
    if a == 2:
        s.x = s.x + 1
    if a == 3:
        s.x = s.x - 1

    if s.x < 0:
        s.x = 0
    if s.y < 0:
        s.y = 0
    if s.x > 63:
        s.x = 63
    if s.y > 63:
        s.y = 63

    if s.x == 63:
        if s.y == 63:
            s.reward = s.reward + 1.0
            s.x = 0
            s.y = 0
            s.done = 1

    e[i] = s


def build_arena(n, seed=7):
    e_off = 16
    act_off = e_off + n * STRIDE
    total = act_off + n * 4
    arena = bytearray(total)
    np.frombuffer(arena, dtype=np.uint32, count=3, offset=0)[:] = [e_off, act_off, n]
    rng = np.random.default_rng(seed)
    envs = np.frombuffer(arena, dtype=np.int32, count=n * 4, offset=e_off).reshape(n, 4)
    envs[:, 0] = rng.integers(0, 12, n)
    envs[:, 1] = rng.integers(0, 12, n)
    envs[:, 2] = 0
    envs[:, 3] = 0
    return arena, e_off, act_off


def random_actions(arena, act_off, n, rng):
    acts = np.frombuffer(arena, dtype=np.uint32, count=n, offset=act_off)
    acts[:] = rng.integers(0, 4, n, dtype=np.uint32)


def reference_steps(envs, act_sets):
    """Plain Python version of the same kernel, for a small number of lanes."""
    state = [list(row) for row in envs]
    for acts in act_sets:
        for k, a in enumerate(acts):
            x, y, reward, done = state[k]
            if a == 0:
                y += 1
            elif a == 1:
                y -= 1
            elif a == 2:
                x += 1
            elif a == 3:
                x -= 1
            x = max(0, min(63, x))
            y = max(0, min(63, y))
            done = 0
            if x == 63 and y == 63:
                reward = reward + 1.0
                x = 0
                y = 0
                done = 1
            state[k] = [x, y, reward, done]
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()

    n = args.envs
    blob, names = hypha_py.compile_file(pathlib.Path(__file__))
    print(f"kernel   : {names[0]}, module {len(blob)} bytes")

    rt = Runtime(backend=args.backend, lanes=n)
    mod = rt.load(blob)

    # ---- correctness: 64 lanes, 50 steps, against the Python reference ----
    small = 64
    arena, e_off, act_off = build_arena(small, seed=11)
    rng = np.random.default_rng(3)
    act_sets = []
    for _ in range(50):
        acts = rng.integers(0, 4, small)
        act_sets.append(list(acts))
        np.frombuffer(arena, dtype=np.uint32, count=small, offset=act_off)[:] = acts
        traps, _, _ = rt.run(mod, arena)
        assert traps == 0, f"{traps} lanes trapped"

    got = np.frombuffer(bytes(arena), dtype=np.int32, count=small * 4, offset=e_off).reshape(small, 4)
    want = reference_steps(np.frombuffer(build_arena(small, seed=11)[0], dtype=np.int32,
                                         count=small * 4, offset=16).reshape(small, 4), act_sets)
    ok = all(list(got[k]) == want[k] for k in range(small))
    print(f"correct  : {'yes' if ok else 'NO'} ({small} lanes x 50 steps vs a Python reference)")
    if not ok:
        for k in range(small):
            if list(got[k]) != want[k]:
                print("  lane", k, "got", list(got[k]), "want", want[k])
                break
        return 1

    # ---- throughput ------------------------------------------------------
    arena, e_off, act_off = build_arena(n)
    rng = np.random.default_rng(5)
    t0 = time.perf_counter()
    for _ in range(args.steps):
        random_actions(arena, act_off, n, rng)
        rt.run(mod, arena)
    dt = time.perf_counter() - t0

    envs = np.frombuffer(arena, dtype=np.int32, count=n * 4, offset=e_off).reshape(n, 4)
    rewards = np.frombuffer(arena, dtype=np.float32, count=n * 4, offset=e_off).reshape(n, 4)[:, 2]
    print(f"backend  : {args.backend}")
    print(f"envs     : {n}")
    print(f"steps    : {args.steps}")
    print(f"wall     : {dt:.2f} s")
    print(f"throughput: {args.steps / dt:,.0f} steps/s  ({n * args.steps / dt:,.0f} env-steps/s)")
    print(f"rewards  : total {float(rewards.sum()):.0f}, mean {float(rewards.mean()):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
