"""env_pipeline.py - two kernels per RL step, run as one pipeline.

Step = policy kernel (draw an action per env) then env kernel (apply it).
Both live in one module; the host asks for N steps and pays one round trip.

    python examples/env_pipeline.py --envs 4096 --steps 1000
    python examples/env_pipeline.py --envs 4096 --steps 1000 --pipeline 100
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "python"))

import numpy as np

import hypha_py
from hypha_runtime import Runtime

STRIDE = 20


class Env(hypha_py.Struct):
    x: hypha_py.i32
    y: hypha_py.i32
    reward: hypha_py.f32
    done: hypha_py.i32
    rng: hypha_py.i32


@hypha_py.kernel
def policy(e: hypha_py.buf(Env), act: hypha_py.buf(hypha_py.i32), n: hypha_py.i32):
    i = lane_id()
    if i >= n:
        return
    s = e[i]
    s.rng = s.rng * 1664525 + 1013904223
    e[i] = s
    act[i] = (s.rng >> 16) & 3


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
            s.done = s.done + 1

    e[i] = s


def i32(v):
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


def build_arena(n, seed=7):
    e_off = 16
    act_off = e_off + n * STRIDE
    arena = bytearray(act_off + n * 4)
    np.frombuffer(arena, dtype=np.uint32, count=3, offset=0)[:] = [e_off, act_off, n]
    rng = np.random.default_rng(seed)
    view = np.frombuffer(arena, dtype=np.uint32, count=n * 5, offset=e_off).reshape(n, 5)
    view[:, 0] = rng.integers(0, 12, n)
    view[:, 1] = rng.integers(0, 12, n)
    view[:, 2] = 0
    view[:, 3] = 0
    view[:, 4] = rng.integers(1, 2**31, n, dtype=np.uint32)
    return arena, e_off


def reference(rows, steps):
    state = [list(map(int, r)) for r in rows]
    for _ in range(steps):
        acts = []
        for s in state:
            s[4] = i32(s[4] * 1664525 + 1013904223)
            acts.append((s[4] >> 16) & 3)
        for k, s in enumerate(state):
            x, y, reward, done, rng = s
            a = acts[k]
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
            if x == 63 and y == 63:
                reward = float(np.float32(reward + 1.0))
                x, y = 0, 0
                done += 1
            state[k] = [x, y, reward, done, rng]
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--pipeline", type=int, default=1, help="steps per dispatch")
    args = ap.parse_args()

    blob, names = hypha_py.compile_file(pathlib.Path(__file__))
    print(f"kernels  : {names}, module {len(blob)} bytes")
    plan = [(names.index("policy"), 1), (names.index("env_step"), 1)]

    rt = Runtime(backend=args.backend, lanes=args.envs)
    mod = rt.load(blob)

    # ---- correctness: 64 lanes, 50 steps, three ways ---------------------
    small = 64
    init, off = build_arena(small, seed=11)
    ref = reference(np.frombuffer(bytes(init), dtype=np.int32, count=small * 5, offset=off).reshape(small, 5), 50)

    seq = bytearray(init)
    for _ in range(50):
        rt.run(mod, seq, plan[0][0])
        rt.run(mod, seq, plan[1][0])

    pip = bytearray(init)
    rt.run_pipeline(mod, pip, 50, plan)

    def rows(a):
        return np.frombuffer(bytes(a), dtype=np.int32, count=small * 5, offset=off).reshape(small, 5)

    ok_seq = all(list(rows(seq)[k]) == ref[k] for k in range(small))
    ok_pip = all(list(rows(pip)[k]) == ref[k] for k in range(small))
    print(f"correct  : sequential {'yes' if ok_seq else 'NO'}, pipeline(50) {'yes' if ok_pip else 'NO'}")

    # ---- throughput ------------------------------------------------------
    n = args.envs
    arena, _ = build_arena(n)

    def sequential(steps):
        for _ in range(steps):
            rt.run(mod, arena, plan[0][0])
            rt.run(mod, arena, plan[1][0])

    def pipelined(steps):
        done = 0
        while done < steps:
            k = min(args.pipeline, steps - done)
            rt.run_pipeline(mod, arena, k, plan)
            done += k

    t0 = time.perf_counter()
    (pipelined if args.pipeline > 1 else sequential)(args.steps)
    dt = time.perf_counter() - t0

    view = np.frombuffer(arena, dtype=np.float32, count=n * 5, offset=off).reshape(n, 5)
    mode = "sequential (2 round trips/step)" if args.pipeline <= 1 else f"{args.pipeline} steps/dispatch"
    print(f"backend  : {args.backend}")
    print(f"envs     : {n}")
    print(f"mode     : {mode}")
    print(f"wall     : {dt:.3f} s")
    print(f"throughput: {args.steps / dt:,.0f} steps/s  ({n * args.steps / dt:,.0f} env-steps/s)")
    print(f"reward   : total {float(view[:, 2].sum()):.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
