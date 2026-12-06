"""evolve_demo.py - the story: a model rewrites the running simulation.

The arena lives in device memory. A background thread asks DeepSeek for a variant
of the environment kernel, compiles it, runs it once to make sure it does not
trap, and hands the bytecode to the main loop. The main loop swaps the module in
place: state keeps running, only the code changes.

    python examples/evolve_demo.py --offline           # no network, cached variants
    python examples/evolve_demo.py --envs 4096 --rounds 3
"""
import argparse
import pathlib
import queue
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))

import numpy as np

import hypha_py
from hypha_runtime import Runtime

try:
    import torch
    HAS_TORCH = torch.cuda.is_available()
except Exception:
    HAS_TORCH = False

OBS = 14
STRIDE = 16

BASE = '''
class Env(Struct):
    ax: f32
    ay: f32
    avx: f32
    avy: f32
    ah: f32
    aa: f32
    bx: f32
    by: f32
    bvx: f32
    bvy: f32
    bh: f32
    ba: f32
    fx: f32
    fy: f32
    tf: f32
    rng: i32


@kernel
def env_step(env: buf(Env), act: buf(i32), obs: buf(f32), rew: buf(f32),
             done: buf(i32), n: i32):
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
    env[i].avx = vx
    env[i].avy = vy
    env[i].ax = min(max(env[i].ax + vx, 0.0), 1.0)
    env[i].ay = min(max(env[i].ay + vy, 0.0), 1.0)
    env[i].ah = min(max(env[i].ah - 0.005, 0.0), 1.0)
    rew[i * 2] = 0.0
    d0 = sqrt((env[i].fx - env[i].ax) * (env[i].fx - env[i].ax) + (env[i].fy - env[i].ay) * (env[i].fy - env[i].ay))
    if env[i].aa > 0.5:
        if d0 < 0.09:
            rew[i * 2] = 1.0
            env[i].ah = min(env[i].ah + 0.5, 1.0)
            env[i].fx = env[i].fx + 0.37
            if env[i].fx > 0.9:
                env[i].fx = 0.1
    env[i].tf = env[i].tf + 1.0
    obs[i * 28 + 0] = env[i].ax
    obs[i * 28 + 1] = env[i].ay
    obs[i * 28 + 2] = env[i].avx
    obs[i * 28 + 3] = env[i].avy
    obs[i * 28 + 6] = d0
    obs[i * 28 + 7] = env[i].ah
    done[i] = 0
    env[i].ay = min(max(env[i].ay, 0.0), 1.0)
'''

PROMPT = """You are editing a GPU kernel written in a strict Python subset.

Change ONE thing: {change}

Rules:
- output ONLY the complete edited source, no prose, no markdown fences
- keep the class fields, the kernel name and the parameter list EXACTLY as they are
- the language has no for loops, no lists, no strings, no function calls other than
  sqrt/min/max/exp/f32/i32/lane_id
- keep everything else identical

SOURCE:
{src}
"""

VARIANTS = [
    ("eating gives +2.0 reward instead of +1.0", "REWARD 2.0"),
    ("movement step becomes 0.10 instead of 0.06", "STEP 0.10"),
    ("eating radius becomes 0.15 instead of 0.09", "RADIUS 0.15"),
]

OFFLINE = [
    BASE.replace("rew[i * 2] = 1.0", "rew[i * 2] = 2.0"),
    BASE.replace("vx = 0.06", "vx = 0.10").replace("vx = 0.0 - 0.06", "vx = 0.0 - 0.10")
        .replace("vy = 0.06", "vy = 0.10").replace("vy = 0.0 - 0.06", "vy = 0.0 - 0.10"),
    BASE.replace("if d0 < 0.09:", "if d0 < 0.15:"),
]


def build_arena(n, seed=0):
    from hypha_arena import Arena
    a = Arena(6)
    a.buf("env", "f32", n * STRIDE)
    a.buf("act", "i32", n * 2)
    a.buf("obs", "f32", n * 28)
    a.buf("rew", "f32", n * 2)
    a.buf("done", "i32", n)
    a.scalar("n", "i32", n)
    arena = a.build(["env", "act", "obs", "rew", "done", "n"])
    rng = np.random.default_rng(seed)
    env = a.view("env", arena)
    for k in range(n):
        at = k * STRIDE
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
    a.view("act", arena)[:] = rng.integers(0, 5, n * 2)
    return a, arena


def ask_model(src, change):
    import translate
    key = translate.load_key()
    msgs = [
        {"role": "system", "content": "You edit GPU kernels in a tiny Python subset and output only code."},
        {"role": "user", "content": PROMPT.format(change=change, src=src)},
    ]
    reply = translate.ask(key, msgs, translate.resolve_url(None), translate.resolve_model(None))
    return translate.strip_fences(reply)


def gate(src):
    """Compile, then run one step on the CPU backend; reject anything that traps."""
    blob, names = hypha_py.compile_source(src)
    return blob, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--seconds", type=float, default=0, help="run for this long instead of a step count")
    args = ap.parse_args()

    a, arena = build_arena(args.envs)
    rt = Runtime(backend="cuda", lanes=args.envs)

    print("compiling the base kernel ...")
    blob, names = gate(BASE)
    mod = rt.load(blob)
    fidx = names.index("env_step")
    print("base module: %d bytes, %s" % (len(blob), names))

    pending = queue.Queue()
    swaps = []

    def worker():
        src = BASE
        for rnd in range(args.rounds):
            change, tag = VARIANTS[rnd % len(VARIANTS)]
            t0 = time.perf_counter()
            try:
                if args.offline:
                    new_src = OFFLINE[rnd % len(OFFLINE)]
                else:
                    new_src = ask_model(src, change)
                blob2, names2 = gate(new_src)
                # run it once on the CPU to prove it does not trap
                cpu = Runtime(backend="cpu", lanes=64)
                small, small_arena = build_arena(64)
                m2 = cpu.load(blob2)
                traps, _, _ = cpu.run(m2, small_arena, names2.index("env_step"))
                if traps:
                    raise RuntimeError("%d lanes trapped" % traps)
                pending.put((tag, change, blob2, names2, new_src, time.perf_counter() - t0))
            except Exception as e:
                print("  [%s] rejected by the gate: %s" % (tag, str(e)[:100]))

    th = threading.Thread(target=worker, daemon=True)
    th.start()

    t0 = time.perf_counter()
    frames = 0
    worst = 0.0
    steps_done = 0
    last_swap = None
    deadline = t0 + args.seconds if args.seconds > 0 else None
    while steps_done < args.iters or (deadline is not None and time.perf_counter() < deadline):
        t_frame = time.perf_counter()
        rt.run_resident(mod, 0, 0, 1, [(fidx, 1)]) if False else None
        k = args.batch if deadline is not None else min(args.batch, args.iters - steps_done)
        traps, _, _ = rt.run_batch(mod, arena, k)
        steps_done += k
        frames += 1
        dt = time.perf_counter() - t_frame
        worst = max(worst, dt)

        try:
            tag, change, blob2, names2, src2, gen_ms = pending.get_nowait()
        except queue.Empty:
            continue
        t_swap = time.perf_counter()
        mod2 = rt.load(blob2)
        swap_ms = (time.perf_counter() - t_swap) * 1e3
        mod = mod2
        fidx = names2.index("env_step")
        last_swap = tag
        swaps.append((tag, gen_ms * 1e3, swap_ms))
        print("  hot swap -> %-12s (model+gate %.2f s, install %.2f ms)" % (tag, gen_ms, swap_ms))

    dt = time.perf_counter() - t0
    env_steps = args.envs * steps_done
    print("\nenvs %d, %d steps, %.2f s" % (args.envs, steps_done, dt))
    print("throughput: %.2f M env-steps/s" % (env_steps / dt / 1e6))
    print("worst frame: %.2f ms, swaps: %d, last: %s" % (worst * 1e3, len(swaps), last_swap))
    return 0


if __name__ == "__main__":
    sys.exit(main())