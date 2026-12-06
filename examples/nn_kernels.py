"""nn_kernels.py - matmul / relu / argmax row kernels, checked against NumPy.

A policy head on a GPU: logits = W @ x, then relu, then argmax. All three run as
Hypha kernels over the arena, so a rollout and a forward pass can share a
pipeline.

    python examples/nn_kernels.py
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "python"))

import numpy as np

import hypha_py
from hypha_runtime import Runtime
from hypha_arena import Arena


@hypha_py.kernel
def matmul(a: hypha_py.buf(hypha_py.f32), b: hypha_py.buf(hypha_py.f32), out: hypha_py.buf(hypha_py.f32),
           m: hypha_py.i32, k: hypha_py.i32, n: hypha_py.i32):
    idx = lane_id()
    if idx >= m * n:
        return
    row = idx // n
    col = idx % n
    acc = 0.0
    j = 0
    while j < k:
        acc = acc + a[row * k + j] * b[j * n + col]
        j = j + 1
    out[idx] = acc


@hypha_py.kernel
def relu(x: hypha_py.buf(hypha_py.f32), out: hypha_py.buf(hypha_py.f32), n: hypha_py.i32):
    i = lane_id()
    if i >= n:
        return
    v = x[i]
    if v < 0.0:
        v = 0.0
    out[i] = v


@hypha_py.kernel
def argmax_row(x: hypha_py.buf(hypha_py.f32), out: hypha_py.buf(hypha_py.i32),
               rows: hypha_py.i32, cols: hypha_py.i32):
    r = lane_id()
    if r >= rows:
        return
    base = r * cols
    best = x[base]
    bi = 0
    j = 1
    while j < cols:
        v = x[base + j]
        if v > best:
            best = v
            bi = j
        j = j + 1
    out[r] = bi


def run_kernel(rt, mod, arena, params_arena, idx):
    traps, _, _ = rt.run(mod, arena, idx)
    assert traps == 0, "%d lanes trapped" % traps


def main():
    blob, names = hypha_py.compile_file(pathlib.Path(__file__))
    print("kernels  : %s, module %d bytes" % (names, len(blob)))
    rt = Runtime(backend="cuda")
    mod = rt.load(blob)
    ki = names.index

    # ---- matmul: (64,128) @ (128,32) ----
    M, K, N = 64, 128, 32
    a = Arena(6)
    a.buf("a", "f32", M * K)
    a.buf("b", "f32", K * N)
    a.buf("out", "f32", M * N)
    a.scalar("m", "i32", M)
    a.scalar("k", "i32", K)
    a.scalar("n", "i32", N)
    arena = a.build(["a", "b", "out", "m", "k", "n"])

    rng = np.random.default_rng(0)
    A = rng.uniform(-1, 1, M * K).astype(np.float32)
    B = rng.uniform(-1, 1, K * N).astype(np.float32)
    a.view("a", arena)[:] = A
    a.view("b", arena)[:] = B
    rt.args = (rt.lanes,)
    # lanes must cover M*N outputs
    if rt.lanes < M * N:
        rt = Runtime(backend="cuda", lanes=M * N)
        mod = rt.load(blob)
    run_kernel(rt, mod, arena, a, ki("matmul"))
    got = a.view("out", arena).reshape(M, N)
    want = (A.reshape(M, K) @ B.reshape(K, N))
    rel = float(np.abs(got - want).max() / np.abs(want).max())
    print("matmul   : %dx%dx%d, max rel diff %.2e -> %s" % (M, K, N, rel, "match" if rel < 1e-4 else "MISMATCH"))

    # ---- relu ----
    b = Arena(3)
    b.buf("x", "f32", 256)
    b.buf("out", "f32", 256)
    b.scalar("n", "i32", 256)
    ar2 = b.build(["x", "out", "n"])
    X = rng.uniform(-2, 2, 256).astype(np.float32)
    b.view("x", ar2)[:] = X
    rt2 = Runtime(backend="cuda", lanes=256)
    mod2 = rt2.load(blob)
    run_kernel(rt2, mod2, ar2, b, ki("relu"))
    got2 = b.view("out", ar2)
    rel2 = float(np.abs(got2 - np.maximum(X, 0)).max())
    print("relu     : 256 elements, max diff %.2e -> %s" % (rel2, "match" if rel2 < 1e-6 else "MISMATCH"))

    # ---- argmax ----
    R, C = 64, 32
    c = Arena(4)
    c.buf("x", "f32", R * C)
    c.buf("out", "i32", R)
    c.scalar("rows", "i32", R)
    c.scalar("cols", "i32", C)
    ar3 = c.build(["x", "out", "rows", "cols"])
    L = rng.uniform(-1, 1, R * C).astype(np.float32)
    c.view("x", ar3)[:] = L
    rt3 = Runtime(backend="cuda", lanes=R)
    mod3 = rt3.load(blob)
    run_kernel(rt3, mod3, ar3, c, ki("argmax_row"))
    got3 = c.view("out", ar3)
    want3 = L.reshape(R, C).argmax(axis=1).astype(np.int32)
    ok3 = bool((got3 == want3).all())
    print("argmax   : %dx%d, %s" % (R, C, "match" if ok3 else "MISMATCH"))

    # ---- throughput: one forward pass of a 128x64 policy head, 4096 envs ----
    E, D = 4096, 128
    p = Arena(6)
    p.buf("a", "f32", E * D)
    p.buf("b", "f32", D * C)
    p.buf("out", "f32", E * C)
    p.scalar("m", "i32", E)
    p.scalar("k", "i32", D)
    p.scalar("n", "i32", C)
    ar4 = p.build(["a", "b", "out", "m", "k", "n"])
    p.view("a", ar4)[:] = rng.uniform(-1, 1, E * D).astype(np.float32)
    p.view("b", ar4)[:] = rng.uniform(-1, 1, D * C).astype(np.float32)
    rt4 = Runtime(backend="cuda", lanes=E * C)
    mod4 = rt4.load(blob)
    iters = 200
    t0 = time.perf_counter()
    for _ in range(iters):
        rt4.run(mod4, ar4, ki("matmul"))
    dt = time.perf_counter() - t0
    flops = 2 * E * D * C
    print("forward  : %d envs x (%dx%d), %.2f ms/pass, %.1f GFLOP/s" % (E, D, C, dt / iters * 1e3, flops * iters / dt / 1e9))
    return 0


if __name__ == "__main__":
    sys.exit(main())