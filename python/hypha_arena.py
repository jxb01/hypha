"""Arena layout helper: named buffers and scalars, no copy views.

The runtime only sees one contiguous arena. This class lets you lay it out by
name and grab numpy views into it, so kernels and host code agree on offsets
without either side hard-coding numbers.

    a = Arena()
    a.buf("obs", "f32", n * 4)
    a.buf("act", "i32", n)
    a.scalar("n", "i32", n)
    arena = a.build()
    obs = a.view("obs")          # numpy view, updated in place by the kernel
"""
import numpy as np

TYPES = {"f32": np.float32, "i32": np.int32}


class Arena:
    def __init__(self, n_params=0, header_bytes=None):
        if header_bytes is None:
            header_bytes = max(16, ((n_params * 4) + 15) // 16 * 16)
        self.header = header_bytes
        self.entries = []      # (name, kind, dtype, count)
        self.offsets = {}
        self.values = {}
        self.size = header_bytes

    def buf(self, name, dtype="f32", count=0):
        assert dtype in TYPES, dtype
        off = (self.size + 15) // 16 * 16
        self.offsets[name] = off
        self.entries.append((name, "buf", dtype, count))
        self.size = off + count * 4
        return off

    def scalar(self, name, dtype="i32", value=0):
        self.values[name] = (dtype, value)
        self.entries.append((name, "scalar", dtype, 0))
        return name

    def build(self, params):
        """params: the kernel parameter names in order. Returns a bytearray."""
        arena = bytearray(self.size)
        for idx, pname in enumerate(params):
            if pname in self.offsets:
                np.frombuffer(arena, dtype=np.uint32, count=1, offset=idx * 4)[:] = self.offsets[pname]
            elif pname in self.values:
                dtype, value = self.values[pname]
                np.frombuffer(arena, dtype=TYPES[dtype], count=1, offset=idx * 4)[:] = value
            else:
                raise KeyError("kernel parameter %s is not in the arena" % pname)
        return arena

    def view(self, name, arena=None):
        """numpy view into the arena buffer (no copy)."""
        dtype, count = next((d, c) for n, k, d, c in self.entries if n == name and k == "buf")
        off = self.offsets[name]
        if arena is None:
            raise ValueError("pass the arena")
        return np.frombuffer(arena, dtype=TYPES[dtype], count=count, offset=off)