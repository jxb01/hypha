"""particles_py.py - the particle kernel, written in Python syntax.

Run this file directly: it compiles itself to Hypha bytecode and reports the size.
    python examples/particles_py.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "python"))

from hypha_py import Struct, buf, compile_file, f32, i32, kernel  # noqa: E402


class Particle(Struct):
    px: f32
    py: f32
    vx: f32
    vy: f32


@kernel
def step(p: buf(Particle), n: i32, dt: f32, g: f32):
    i = lane_id()
    if i >= n:
        return

    q = p[i]
    assert(q.py >= 0.0)

    q.vy = q.vy + g * dt
    q.px = q.px + q.vx * dt
    q.py = q.py + q.vy * dt

    if q.px < 0.0:
        q.px = 0.0 - q.px
        q.vx = 0.0 - q.vx
    if q.px > 1.0:
        q.px = 2.0 - q.px
        q.vx = 0.0 - q.vx
    if q.py > 1.0:
        q.py = 2.0 - q.py
        q.vy = 0.0 - q.vy

    p[i] = q


if __name__ == "__main__":
    blob, names = compile_file(pathlib.Path(__file__))
    out = pathlib.Path(__file__).with_suffix(".hyb")
    out.write_bytes(blob)
    print(f"kernels : {names}")
    print(f"module  : {len(blob)} bytes -> {out.name}")
