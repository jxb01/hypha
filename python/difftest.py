"""Differential gate for translated kernels.

Compiling proves the shape is legal. This proves the math is right: generate
random inputs, run the ORIGINAL function, run the translated kernel, compare.

Contract the translator must follow (checked here, not trusted):
  * every source array parameter becomes a buffer parameter with the same name,
    in the same order
  * one extra buffer parameter named out receives the return value
  * then n: i32 (element count), then the scalar parameters by name
  * all arrays are flat float32
"""
import ast
import inspect
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import hypha_py  # noqa: E402


def kernels_of(src):
    """List of {name, params: [(name, kind, elem)]} from Hypha source."""
    import hypha_py as hp

    tree = ast.parse(src)
    out = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if not any(hp._name_of(d) == "kernel" for d in node.decorator_list):
            continue
        params = []
        for arg in node.args.args:
            ty = hp._type_from_annotation(arg.annotation, {})
            if ty[0] == "buf":
                params.append((arg.arg, "buf", ty[1]))
            else:
                params.append((arg.arg, "scalar", ty[0]))
        out.append({"name": node.name, "params": params})
    return out


def run_translation(hy_src, kernel, arrays, scalars, lanes):
    from hypha_runtime import Runtime

    blob, _ = hypha_py.compile_source(hy_src)
    rt = Runtime(backend="cpu", lanes=lanes)
    mod = rt.load(blob)
    funcs = [k["name"] for k in kernels_of(hy_src)]
    fidx = funcs.index(kernel["name"])

    header = ((len(kernel["params"]) * 4 + 15) // 16) * 16
    offsets = {}
    cursor = header
    for name, kind, _elem in kernel["params"]:
        if kind == "buf":
            offsets[name] = cursor
            cursor += lanes * 4
    arena = bytearray(cursor)

    for i, (name, kind, elem) in enumerate(kernel["params"]):
        if kind == "buf":
            data = arrays[name] if name in arrays else np.zeros(lanes, dtype=np.float32)
            np.frombuffer(arena, dtype=np.float32, count=lanes, offset=offsets[name])[:] = data
            np.frombuffer(arena, dtype=np.uint32, count=1, offset=i * 4)[:] = offsets[name]
        else:
            if name == "n":
                val = lanes
            elif name in scalars:
                val = scalars[name]
            else:
                val = 0.0
            if elem == "i32":
                np.frombuffer(arena, dtype=np.int32, count=1, offset=i * 4)[:] = int(val)
            else:
                np.frombuffer(arena, dtype=np.float32, count=1, offset=i * 4)[:] = float(val)

    traps, _, _ = rt.run(mod, arena, fidx)
    rt.unload(mod)
    if traps:
        raise RuntimeError("%d lanes trapped" % traps)

    got = {}
    for name, kind, _elem in kernel["params"]:
        if kind == "buf":
            got[name] = np.frombuffer(arena, dtype=np.float32, count=lanes, offset=offsets[name]).copy()
    return got


def verify(orig_src, hy_src, seed=0, lanes=128, tol=1e-4):
    """Returns (ok, list of report lines)."""
    report = []
    ns = {}
    exec(compile(orig_src, "<orig>", "exec"), ns)
    rng = np.random.default_rng(seed)
    kernels = kernels_of(hy_src)
    ok_all = True

    for k in kernels:
        fn = ns.get(k["name"])
        if not callable(fn):
            report.append("%s: no matching source function, skipped" % k["name"])
            continue
        if not any(p[0] == "out" for p in k["params"]):
            report.append("%s: no out buffer -> cannot compare" % k["name"])
            ok_all = False
            continue
        buf_names = [p[0] for p in k["params"] if p[1] == "buf" and p[0] != "out"]
        scalar_types = {p[0]: p[2] for p in k["params"] if p[1] == "scalar"}

        sig = inspect.signature(fn)
        args = []
        arrays, scalars = {}, {}
        for pname in sig.parameters:
            if pname in buf_names:
                a = rng.uniform(-1.0, 1.0, lanes).astype(np.float32)
                arrays[pname] = a
                args.append(a)
            else:
                if scalar_types.get(pname) == "i32":
                    v = int(rng.integers(1, 4))
                else:
                    v = np.float32(rng.uniform(0.5, 1.5))
                scalars[pname] = v
                args.append(v)

        missing = [n for n in buf_names if n not in arrays]
        if missing:
            report.append("%s: source has no parameter(s) %s" % (k["name"], missing))
            ok_all = False
            continue

        want = fn(*args)
        if isinstance(want, tuple):
            want = want[0]
        want = np.asarray(want, dtype=np.float32).reshape(-1)

        got = run_translation(hy_src, k, arrays, scalars, lanes)["out"]
        if want.shape != got.shape:
            report.append("%s: shape %s vs %s" % (k["name"], want.shape, got.shape))
            ok_all = False
            continue
        diff = np.abs(want - got)
        worst = float(diff.max()) if diff.size else 0.0
        scale = np.maximum(np.abs(want), 1.0)
        rel = float((diff / scale).max()) if diff.size else 0.0
        good = rel <= tol
        report.append("%s: max abs diff %.3e, rel %.3e -> %s" % (k["name"], worst, rel, "match" if good else "MISMATCH"))
        if not good:
            ok_all = False
            i = int(np.argmax(diff))
            report.append("  worst at lane %d: want %.6f got %.6f" % (i, want[i], got[i]))

    return ok_all, report


if __name__ == "__main__":
    orig = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
    hy = pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")
    ok, lines = verify(orig, hy)
    for line in lines:
        print(line)
    sys.exit(0 if ok else 1)
