"""Tiny Python binding for the Hypha runtime (via the C ABI).

The runtime is backend-selectable: cpu (reference), cuda, or vulkan. The same
bytecode runs on all of them, so a Python host can develop against the CPU and
then flip one argument to run on the GPU.

    from hypha_runtime import Runtime
    rt = Runtime(backend="cuda", lanes=4096)
    mod = rt.load(blob)
    rt.run(mod, arena)          # arena is a bytearray or a writable buffer
"""
import ctypes
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DLL_CANDIDATES = [
    ROOT / "target" / "release" / "hypha.dll",
    ROOT / "target" / "release" / "libhypha.so",
    ROOT / "target" / "debug" / "hypha.dll",
    ROOT / "target" / "debug" / "libhypha.so",
]

UNTRUSTED_STEP_LIMIT = 1_000_000

BACKENDS = {"cpu": 0, "cuda": 1, "vulkan": 2, "cuda-shared": 3}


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


_lib = None


def _load_lib():
    global _lib
    if _lib is not None:
        return _lib
    path = next((p for p in DLL_CANDIDATES if p.exists()), None)
    if path is None:
        raise RuntimeError("build the C ABI first: cargo build --release -p hypha-capi")
    lib = ctypes.CDLL(str(path))
    lib.hy_create_backend.argtypes = [ctypes.POINTER(HyConfig), ctypes.c_uint32]
    lib.hy_create_backend.restype = ctypes.c_void_p
    lib.hy_destroy.argtypes = [ctypes.c_void_p]
    lib.hy_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.hy_load.restype = ctypes.c_void_p
    lib.hy_unload.argtypes = [ctypes.c_void_p]
    lib.hy_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
    lib.hy_launch.restype = ctypes.POINTER(HyResult)
    lib.hy_launch_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    lib.hy_launch_batch.restype = ctypes.POINTER(HyResult)
    lib.hy_launch_resident.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_uint32]
    lib.hy_launch_resident.restype = ctypes.POINTER(HyResult)
    lib.hy_launch_pipeline.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    lib.hy_launch_pipeline.restype = ctypes.POINTER(HyResult)
    lib.hy_result_free.argtypes = [ctypes.POINTER(HyResult)]
    lib.hy_last_error.argtypes = [ctypes.c_void_p]
    lib.hy_last_error.restype = ctypes.c_char_p
    _lib = lib
    return lib


class Runtime:
    def __init__(self, backend="cpu", lanes=1, group_size=256, step_limit=10_000_000, arena_bytes=0, shared=False, untrusted=False):
        if shared and backend == "cuda":
            backend = "cuda-shared"
        if untrusted:
            # Untrusted profile: a much smaller watchdog budget. The sandbox
            # still bounds memory, this bounds how long one dispatch may run.
            step_limit = min(step_limit, UNTRUSTED_STEP_LIMIT)
            self.untrusted = True
        else:
            self.untrusted = False
        self.lib = _load_lib()
        self.lanes = lanes
        self.cfg = HyConfig(
            ctypes.sizeof(HyConfig), arena_bytes, lanes, 1, group_size, step_limit
        )
        self.handle = self.lib.hy_create_backend(ctypes.byref(self.cfg), BACKENDS.get(backend, 0))
        if not self.handle:
            raise RuntimeError("hy_create_backend failed")

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.hy_destroy(self.handle)
            self.handle = None

    def load(self, blob):
        mod = self.lib.hy_load(self.handle, bytes(blob), len(blob))
        if not mod:
            raise RuntimeError("verifier rejected the module: " + self._error())
        return mod

    def _error(self):
        e = self.lib.hy_last_error(self.handle)
        return e.decode() if e else "?"

    def run(self, mod, arena, func=0):
        """Run one launch. arena is a bytearray, memoryview or numpy array (in place)."""
        if isinstance(arena, np.ndarray):
            if not arena.flags.c_contiguous:
                raise RuntimeError("arena must be C-contiguous")
            ptr = arena.ctypes.data_as(ctypes.c_void_p)
            n = arena.nbytes
        else:
            buf = (ctypes.c_char * len(arena)).from_buffer(arena)
            ptr = ctypes.cast(buf, ctypes.c_void_p)
            n = len(arena)
        res = self.lib.hy_launch(self.handle, mod, func, ptr, n)
        if not res:
            raise RuntimeError("launch failed: " + self._error())
        out = (res.contents.traps, res.contents.total_instrs, res.contents.log_len)
        self.lib.hy_result_free(res)
        return out

    def run_batch(self, mod, arena, reps, func=0):
        """Run the kernel reps times in one submit: one upload, one readback."""
        if isinstance(arena, np.ndarray):
            ptr = arena.ctypes.data_as(ctypes.c_void_p)
            n = arena.nbytes
        else:
            buf = (ctypes.c_char * len(arena)).from_buffer(arena)
            ptr = ctypes.cast(buf, ctypes.c_void_p)
            n = len(arena)
        res = self.lib.hy_launch_batch(self.handle, mod, func, ptr, n, reps)
        if not res:
            raise RuntimeError("batch launch failed: " + self._error())
        out = (res.contents.traps, res.contents.total_instrs, res.contents.log_len)
        self.lib.hy_result_free(res)
        return out

    def run_pipeline(self, mod, arena, steps, plan):
        """Run a plan of kernels: plan is [(func, repeats), ...], for `steps` steps."""
        flat = (ctypes.c_uint32 * (len(plan) * 2))()
        for i, (f, reps) in enumerate(plan):
            flat[i * 2] = f
            flat[i * 2 + 1] = reps
        if isinstance(arena, np.ndarray):
            ptr = arena.ctypes.data_as(ctypes.c_void_p)
            n = arena.nbytes
        else:
            buf = (ctypes.c_char * len(arena)).from_buffer(arena)
            ptr = ctypes.cast(buf, ctypes.c_void_p)
            n = len(arena)
        res = self.lib.hy_launch_pipeline(self.handle, mod, flat, len(plan), ptr, n, steps)
        if not res:
            raise RuntimeError("pipeline launch failed: " + self._error())
        out = (res.contents.traps, res.contents.total_instrs, res.contents.log_len)
        self.lib.hy_result_free(res)
        return out

    def run_resident(self, mod, dev_ptr, arena_len, steps=1, plan=None):
        """Run a plan against an arena that already lives in device memory.

        dev_ptr is a raw device address (torch tensor .data_ptr()). Nothing is
        copied for the arena; only the per-lane results come back."""
        plan = plan or [(0, 1)]
        flat = (ctypes.c_uint32 * (len(plan) * 2))()
        for i, (f, reps) in enumerate(plan):
            flat[i * 2] = f
            flat[i * 2 + 1] = reps
        res = self.lib.hy_launch_resident(self.handle, mod, flat, len(plan), ctypes.c_uint64(dev_ptr), arena_len, steps)
        if not res:
            raise RuntimeError("resident launch failed: " + self._error())
        out = (res.contents.traps, res.contents.total_instrs, res.contents.log_len)
        self.lib.hy_result_free(res)
        return out

    def clear_arena(self, arena):
        """Wipe the arena. Do this before running a new module over state that
        an untrusted module may have written."""
        if isinstance(arena, np.ndarray):
            arena[...] = 0
        else:
            arena[:] = bytes(len(arena))

    def unload(self, mod):
        self.lib.hy_unload(mod)


def arena_f32(values):
    return (np.asarray(values, dtype=np.float32)).view(np.uint8)