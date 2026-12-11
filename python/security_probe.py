"""Adversarial probe: what can a malicious kernel actually do?

Every case is a deliberate attack on the runtime boundary. The script reports
whether the verifier rejected it, the runtime trapped it, or it got through.

    python python/security_probe.py
"""
import struct
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import hypha_bc as hb
import hypha_py
from hypha_runtime import Runtime

results = []


def record(name, outcome, detail="", ok=True):
    results.append((name, outcome, detail, ok))
    print("%-34s %-10s %s" % (name, outcome, detail))


def kernel_src(body, params="a: buf(f32), out: buf(f32), n: i32"):
    return "@kernel\ndef f(%s):\n    i = lane_id()\n    if i >= n:\n        return\n%s" % (params, body)


def backend_available(backend):
    try:
        Runtime(backend=backend, lanes=8)
        return True
    except Exception:
        return False


def run_kernel(name, src, n=64, step_limit=10_000_000, backend="cpu"):
    try:
        blob, names = hypha_py.compile_source(src)
    except Exception as e:
        record(name, "rejected", "front end: " + str(e)[:70])
        return
    a = __import__("hypha_arena").Arena(3)
    a.buf("a", "f32", n)
    a.buf("out", "f32", n)
    a.scalar("n", "i32", n)
    arena = a.build(["a", "out", "n"])
    try:
        rt = Runtime(backend=backend, lanes=n, step_limit=step_limit)
        mod = rt.load(blob)
    except Exception as e:
        record(name, "rejected", "verifier: " + str(e)[:70])
        return
    try:
        traps, _, _ = rt.run(mod, arena, 0)
        record(name, "trap" if traps else "RAN", "%d lanes trapped" % traps, ok=bool(traps))
    except Exception as e:
        record(name, "trap", str(e)[:70])


def run_kernel_allowed(name, src, n=64, backend="cpu"):
    """A case that SHOULD run: the arena is the boundary, not each buffer."""
    blob, names = hypha_py.compile_source(src)
    from hypha_arena import Arena
    a = Arena(3)
    a.buf("a", "f32", n)
    a.buf("out", "f32", n)
    a.scalar("n", "i32", n)
    arena = a.build(["a", "out", "n"])
    rt = Runtime(backend=backend, lanes=n)
    mod = rt.load(blob)
    traps, _, _ = rt.run(mod, arena, 0)
    record(name, "allowed", "by design: arena is the boundary (%d traps)" % traps, ok=(traps == 0))


def raw_module(code, n_regs=32, n_params=0, effects=0):
    buf = bytearray()
    buf += b"HYPH"
    buf += struct.pack("<HHIII", 1, 0, 0, 1, 0)
    buf += b"\x00\x00\x00\x00"
    buf += struct.pack("<IIBBHI", 0, 0, n_regs, n_params, effects, 0)
    for w in code:
        buf += struct.pack("<I", w)
    struct.pack_into("<I", buf, 20, hb._fnv_skip_hash(bytes(buf)))
    return bytes(buf)


def load_raw(name, code, **kw):
    try:
        rt = Runtime(backend="cpu", lanes=8)
        rt.load(raw_module(code, **kw))
        record(name, "ACCEPTED", "verifier let it through")
    except Exception as e:
        record(name, "rejected", str(e)[:80])


def main():
    # --- the front end refuses to express these at all ---
    run_kernel("wild register index", kernel_src("    out[999999] = a[0]\n"))
    run_kernel("negative-ish index", kernel_src("    out[0 - 1000000] = a[0]\n"))

    # --- runtime bounds ---
    run_kernel("OOB read far past arena", kernel_src("    out[i] = a[i + 1000000]\n"))
    run_kernel("OOB write far past arena", kernel_src("    a[i + 1000000] = 1.0\n"))
    run_kernel_allowed("read past buffer, inside arena", kernel_src("    out[i] = a[n + 8]\n"))

    # --- resource exhaustion ---
    run_kernel("infinite loop", kernel_src("    while n > 0:\n        out[i] = 1.0\n"), step_limit=200000)

    # --- hand-built bytecode that skips the front end entirely ---
    b, a, c, d = hb.fmt_b, hb.fmt_a, hb.fmt_c, hb.fmt_d
    load_raw("jump outside code", [c(hb.RET, 0), c(hb.IF, 9999)])
    load_raw("unknown opcode", [((0x3F + 1) << 26) | 0, c(hb.RET, 0)])
    load_raw("reg out of range", [b(hb.MOVI, 31, 0, 1), c(hb.RET, 0)], n_regs=8)
    load_raw("store without effect", [b(hb.MOVI, 1, 0, 0), b(hb.MOVI, 2, 0, 1),
                                      d(hb.STORE, 2, 1, 2, 0), c(hb.RET, 0)])
    load_raw("load with bad scope", [b(hb.MOVI, 1, 0, 0), d(hb.LOAD, 2, 1, 15, 0), c(hb.RET, 0)])
    load_raw("cross-lane without flag", [a(hb.BALLOT, 2, 0, 0), c(hb.RET, 0)], effects=hb.EF_ATOMIC)

    # --- the same OOB kernel on the other backends ---
    for backend in ("cuda", "vulkan"):
        if not backend_available(backend):
            record("OOB read (%s)" % backend, "skipped", "backend not present", ok=True)
            continue
        run_kernel("OOB read (%s)" % backend, kernel_src("    out[i] = a[i + 1000000]\n"), backend=backend)

    print()
    bad = [r for r in results if not r[3]]
    print("%d cases, %d did NOT stop the attack" % (len(results), len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())