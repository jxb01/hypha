"""Python emits bytecode -> Rust verifies -> GPU runs it.

Step 1: Python assembles the module and the initial arena, writes both to disk.
Step 2: the interpreter (via the C ABI) runs it here.
Step 3: a Rust binary loads the same bytes, JITs them, runs on the GPU.
Step 4: both arenas must hash identically.
"""
import ctypes
import pathlib
import struct
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import hypha_bc as hb  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
DLL = ROOT / "target" / "release" / "hypha.dll"
GPU_RUN = ROOT / "target" / "release" / "gpu_run.exe"
OUT = pathlib.Path(__file__).parent


class HyConfig(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("arena_bytes", ctypes.c_uint32),
        ("lanes", ctypes.c_uint32),
        ("groups", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("step_limit", ctypes.c_uint64),
    ]


class HyResult(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("total_instrs", ctypes.c_uint64),
        ("traps", ctypes.c_uint32),
        ("ret0", ctypes.c_uint32),
        ("log_len", ctypes.c_uint32),
    ]


def load_lib():
    lib = ctypes.CDLL(str(DLL))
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
    return lib


def particle_module():
    a = hb.Assembler(n_regs=32, n_params=4, effects=hb.EF_WRITE)
    for i in range(4):
        a.load(i + 1, 0, i, hb.SCOPE_LANE)
    a.lane_id(5)
    a.alu(hb.IGE, 0, 5, 3)
    a.if_("done")
    a.ret()
    a.mark("done").endif()
    a.movi(6, 4)
    a.alu(hb.MUL, 7, 5, 6)
    a.alu(hb.ADD, 8, 1, 7)
    a.load(9, 8, 0)
    a.alu(hb.ADD, 10, 2, 7)
    a.load(11, 10, 0)
    a.alu(hb.FMUL, 12, 11, 4)
    a.alu(hb.FADD, 13, 9, 12)
    a.store(13, 8, 0)
    a.ret()
    return hb.build_module(a)


def fnv64(b):
    h = 0xCBF29CE484222325
    for x in b:
        h ^= x
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def main():
    n = 32
    pos_off, vel_off = 16, 16 + n * 4
    size = vel_off + n * 4

    blob = particle_module()
    init = bytearray(size)
    struct.pack_into("<I", init, 0, pos_off)
    struct.pack_into("<I", init, 4, vel_off)
    struct.pack_into("<I", init, 8, n)
    struct.pack_into("<f", init, 12, 0.5)
    for i in range(n):
        struct.pack_into("<f", init, pos_off + i * 4, float(i))
        struct.pack_into("<f", init, vel_off + i * 4, 2.0)

    (OUT / "particles.hyb").write_bytes(blob)
    (OUT / "particles_arena.bin").write_bytes(init)

    # --- step 2: interpreter through the C ABI -----------------------------
    lib = load_lib()
    cfg = HyConfig(ctypes.sizeof(HyConfig), size, n, 1, 256, 1_000_000)
    rt = lib.hy_create(ctypes.byref(cfg))
    mod = lib.hy_load(rt, blob, len(blob))
    if not mod:
        err = lib.hy_last_error(rt)
        raise SystemExit("verifier rejected: " + (err.decode() if err else "?"))
    arena = ctypes.create_string_buffer(bytes(init), size)
    res = lib.hy_launch(rt, mod, 0, ctypes.cast(arena, ctypes.c_void_p), size)
    if not res:
        err = lib.hy_last_error(rt)
        raise SystemExit("launch failed: " + (err.decode() if err else "?"))
    cpu_instrs = res.contents.total_instrs
    cpu_traps = res.contents.traps
    lib.hy_result_free(res)
    lib.hy_unload(mod)
    lib.hy_destroy(rt)
    cpu_bytes = arena.raw
    print(f"interpreter : {len(blob)} B module, {cpu_instrs} instrs, traps={cpu_traps}, fnv={fnv64(cpu_bytes):#x}")

    # --- step 3: same bytes on the GPU ------------------------------------
    if not GPU_RUN.exists():
        print("gpu_run.exe missing; run: cargo build -p hypha-cuda --release --bin gpu_run")
        return
    out = subprocess.run(
        [str(GPU_RUN), str(OUT / "particles.hyb"), str(OUT / "particles_arena.bin"), str(n)],
        capture_output=True, text=True, timeout=300,
    )
    if out.returncode != 0:
        raise SystemExit("gpu_run failed:\n" + out.stdout + out.stderr)
    gpu_ck = int(out.stdout.split("checksum ")[1].split()[0])
    print(f"gpu         : checksum={gpu_ck:#x}")


    if gpu_ck != fnv64(cpu_bytes):
        raise SystemExit(f"MISMATCH: gpu {gpu_ck:#x} != cpu {fnv64(cpu_bytes):#x}")
    print("PASS: python-authored bytecode ran identically on CPU and GPU")


if __name__ == "__main__":
    main()