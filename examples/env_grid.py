"""env_grid.py - many grid-world environments stepped in parallel on the GPU.

Each environment draws its own action from a per-lane PRNG, so a whole rollout
can run inside one dispatch: the host uploads state once, asks for K steps, and
reads state back once.

    python examples/env_grid.py --backend cuda --envs 4096 --steps 2000
    python examples/env_grid.py --backend cuda --envs 4096 --steps 2000 --batch 100
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "python"))

import numpy as np

import hypha_py
from hypha_runtime import Runtime

STRIDE = 20   # x, y, reward, done, rng  (i32, i32, f32, i32, i32)


class Env(hypha_py.Struct):
    x: hypha_py.i32
    y: hypha_py.i32
    reward: hypha_py.f32
    done: hypha_py.i32
    rng: hypha_py.i32


@hypha_py.kernel
def env_step(e: hypha_py.buf(Env), n: hypha_py.i32):
    i = lane_id()
    if i >= n:
        return

    s = e[i]

    # per-lane LCG, so every step is different even when the dispatch repeats
    s.rng = s.rng * 1664525 + 1013904223
    a = (s.rng >> 16) & 3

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
    off = 16
    arena = bytearray(off + n * STRIDE)
    np.frombuffer(arena, dtype=np.uint32, count=2, offset=0)[:] = [off, n]
    rng = np.random.default_rng(seed)
    view = np.frombuffer(arena, dtype=np.uint32, count=n * 5, offset=off).reshape(n, 5)
    view[:, 0] = rng.integers(0, 12, n)
    view[:, 1] = rng.integers(0, 12, n)
    view[:, 2] = 0
    view[:, 3] = 0
    view[:, 4] = rng.integers(1, 2**31, n, dtype=np.uint32)
    return arena, off


def reference(envs, steps):
    """Plain Python version of the same kernel."""
    state = [list(map(int, row)) for row in envs]
    for _ in range(steps):
        for k, s in enumerate(state):
            x, y, reward, done, rng = s
            rng = i32(rng * 1664525 + 1013904223)
            a = (rng >> 16) & 3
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
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=1, help="steps per dispatch")
    args = ap.parse_args()

    blob, names = hypha_py.compile_file(pathlib.Path(__file__))
    print(f"kernel   : {names[0]}, module {len(blob)} bytes")
    rt = Runtime(backend=args.backend, lanes=args.envs)
    mod = rt.load(blob)

    # ---- correctness: 64 lanes, 50 steps, batched and single --------------
    small = 64
    init, off = build_arena(small, seed=11)
    ref = reference(np.frombuffer(bytes(init), dtype=np.int32, count=small * 5, offset=off).reshape(small, 5), 50)

    a_single = bytearray(init)
    for _ in range(50):
        traps, _, _ = rt.run(mod, a_single)
        assert traps == 0

    a_batch = bytearray(init)
    traps, _, _ = rt.run_batch(mod, a_batch, 50)
    assert traps == 0

    ok_single = all(list(np.frombuffer(bytes(a_single), dtype=np.int32, count=small * 5, offset=off).reshape(small, 5)[k]) == ref[k] for k in range(small))
    ok_batch = all(list(np.frombuffer(bytes(a_batch), dtype=np.int32, count=small * 5, offset=off).reshape(small, 5)[k]) == ref[k] for k in range(small))
    print(f"correct  : single {'yes' if ok_single else 'NO'}, batch(50) {'yes' if ok_batch else 'NO'}")

    # ---- throughput ------------------------------------------------------
    n = args.envs
    arena, _ = build_arena(n)
    t0 = time.perf_counter()
    if args.batch <= 1:
        for _ in range(args.steps):
            rt.run(mod, arena)
    else:
        done = 0
        while done < args.steps:
            k = min(args.batch, args.steps - done)
            rt.run_batch(mod, arena, k)
            done += k
    dt = time.perf_counter() - t0

    view = np.frombuffer(arena, dtype=np.float32, count=n * 5, offset=off).reshape(n, 5)
    print(f"backend  : {args.backend}")
    print(f"envs     : {n}")
    print(f"steps    : {args.steps}  ({'1 per dispatch' if args.batch <= 1 else str(args.batch) + ' per dispatch'})")
    print(f"wall     : {dt:.3f} s")
    print(f"throughput: {args.steps / dt:,.0f} steps/s  ({n * args.steps / dt:,.0f} env-steps/s)")
    print(f"reward   : total {float(view[:, 2].sum()):.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
