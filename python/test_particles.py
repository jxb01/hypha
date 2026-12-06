"""Compile a Python-syntax kernel to Hypha bytecode and run it on the runtime.

Three implementations must agree:
  1. a plain Python loop (the reference)
  2. the Hypha CPU interpreter, through the C ABI
  3. the Hypha CUDA backend, through gpu_run.exe
"""
import ctypes
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import hypha_py  # noqa: E402

N = 256
DT = 0.016
G = 0.6
STRIDE = 16


def build_arena(seed=0x1234):
    arena = bytearray(16 + N * STRIDE)
    struct.pack_into("<I", arena, 0, 16)          # buffer offset
    struct.pack_into("<I", arena, 4, N)           # n
    struct.pack_into("<f", arena, 8, DT)
    struct.pack_into("<f", arena, 12, G)
    x = seed
    for k in range(N):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        px = 0.2 + 0.6 * ((x >> 8) / 16777216.0)
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        py = 0.3 + 0.5 * ((x >> 8) / 16777216.0)
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        vx = -0.15 + 0.3 * ((x >> 8) / 16777216.0)
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        vy = -0.05 + 0.1 * ((x >> 8) / 16777216.0)
        at = 16 + k * STRIDE
        struct.pack_into("<ffff", arena, at, px, py, vx, vy)
    return arena


def reference_step(arena):
    """The same kernel, in plain Python."""
    out = bytearray(arena)
    for k in range(N):
        at = 16 + k * STRIDE
        px, py, vx, vy = struct.unpack_from("<ffff", arena, at)
        assert py >= 0.0
        vy = vy + G * DT
        px = px + vx * DT
        py = py + vy * DT
        if px < 0.0:
            px = 0.0 - px
            vx = 0.0 - vx
        if px > 1.0:
            px = 2.0 - px
            vx = 0.0 - vx
        if py > 1.0:
            py = 2.0 - py
            vy = 0.0 - vy
        struct.pack_into("<ffff", out, at, px, py, vx, vy)
    return out


class HyConfig(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("arena_bytes", ctypes.c_uint32),
                ("lanes", ctypes.c_uint32), ("groups", ctypes.c_uint32),
                ("group_size", ctypes.c_uint32), ("step_limit", ctypes.c_uint64)]


class HyResult(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("total_instrs", ctypes.c_uint64),
                ("traps", ctypes.c_uint32), ("ret0", ctypes.c_uint32),
                ("log_len", ctypes.c_uint32)]


def run_cpu(blob, arena):
    lib = ctypes.CDLL(str(ROOT / "target" / "release" / "hypha.dll"))
    lib.hy_create.argtypes = [ctypes.POINTER(HyConfig)]
    lib.hy_create.restype = ctypes.c_void_p
    lib.hy_destroy.argtypes = [ctypes.c_void_p]
    lib.hy_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.hy_load.restype = ctypes.c_void_p
    lib.hy_unload.argtypes = [ctypes.c_void_p]
    lib.hy_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
    lib.hy_launch.restype = ctypes.POINTER(HyResult)
    lib.hy_result_free.argtypes = [ctypes.POINTER(HyResult)]
    lib.hy_last_error.argtypes = [ctypes.c_void_p]
    lib.hy_last_error.restype = ctypes.c_char_p

    cfg = HyConfig(ctypes.sizeof(HyConfig), len(arena), N, 1, 256, 1_000_000)
    rt = lib.hy_create(ctypes.byref(cfg))
    mod = lib.hy_load(rt, blob, len(blob))
    if not mod:
        raise RuntimeError("verify: " + (lib.hy_last_error(rt) or b"?").decode())
    buf = ctypes.create_string_buffer(bytes(arena), len(arena))
    res = lib.hy_launch(rt, mod, 0, ctypes.cast(buf, ctypes.c_void_p), len(arena))
    if not res:
        raise RuntimeError("launch: " + (lib.hy_last_error(rt) or b"?").decode())
    traps = res.contents.traps
    lib.hy_result_free(res)
    lib.hy_unload(mod)
    lib.hy_destroy(rt)
    if traps:
        raise RuntimeError(f"{traps} lanes trapped")
    return bytearray(buf.raw)


def run_gpu(blob, arena):
    hyb = HERE / "_particles_py.hyb"
    ar = HERE / "_particles_py.bin"
    hyb.write_bytes(blob)
    ar.write_bytes(arena)
    exe = ROOT / "target" / "release" / "gpu_run.exe"
    out = subprocess.run([str(exe), str(hyb), str(ar), str(N)], capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError("gpu_run failed: " + out.stdout + out.stderr)
    result = bytearray((HERE / "_particles_py.bin.out").read_bytes())
    traps = int(out.stdout.split("traps ")[1].split()[0])
    if traps:
        raise RuntimeError(f"{traps} lanes trapped on GPU")
    return result


def diff(a, b):
    worst = 0.0
    where = -1
    for k in range(N):
        at = 16 + k * STRIDE
        for f in range(4):
            x = struct.unpack_from("<f", a, at + f * 4)[0]
            y = struct.unpack_from("<f", b, at + f * 4)[0]
            d = abs(x - y)
            if d > worst:
                worst = d
                where = k
    return worst, where


def main():
    blob, names = hypha_py.compile_file(ROOT / "examples" / "particles_py.py")
    print(f"python source -> {len(blob)} byte module, kernels {names}")

    arena = build_arena()
    ref = reference_step(arena)
    cpu = run_cpu(blob, arena)
    gpu = run_gpu(blob, arena)

    d_cpu, k1 = diff(ref, cpu)
    d_gpu, k2 = diff(ref, gpu)
    print(f"python vs cpu interpreter : max diff {d_cpu:.3e} (lane {k1})")
    print(f"python vs cuda backend    : max diff {d_gpu:.3e} (lane {k2})")
    assert d_cpu < 1e-5 and d_gpu < 1e-5, "results diverged"
    print("PASS: the same Python source ran correctly on the CPU and GPU backends")


if __name__ == "__main__":
    main()
