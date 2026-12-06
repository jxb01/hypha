"""Neural translator: source code -> Hypha kernels, with a compile/run gate.

Powered by DeepSeek (https://www.deepseek.com). The default endpoint and model are
DeepSeek's; any OpenAI-compatible service can be substituted.

The model is the replaceable part. What matters is the loop:

    source --(model)--> hypha --(compile)--> bytecode --(run)--> ok?
                            ^                                  |
                            +---------- error fed back --------+

No API key is stored in this file. It is read from DEEPSEEK_API_KEY, or from a
.deepseek_key file next to the repo root (gitignored).

    python python/translate.py examples/to_translate.py
    python python/translate.py --from cuda path/to/kernel.cu --rounds 4
"""
import argparse
import json
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import hypha_py  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Defaults: DeepSeek. Anything OpenAI-compatible works (OpenAI, Ollama, vLLM,
# LM Studio, ...) by setting --api-url / HYPHA_API_URL.
DEFAULT_API = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
TICK = "`"

SYSTEM = """You translate code into Hypha, a tiny SPMD GPU kernel language.

The language is exactly this subset of Python. Nothing else parses.

STRUCTS
    class Name(Struct):
        field_a: f32
        field_b: i32

KERNELS
    @kernel
    def kernel_name(buf0: buf(SomeStruct), count: i32, dt: f32):
        ...

PARAM TYPES: f32, i32, buf(StructName), buf(f32), buf(i32)

STATEMENTS
    x = expr                 (x may be a new local, a struct field, or buf[i].field)
    s.field = expr
    buf[i] = expr            (only for buf(f32) / buf(i32))
    buf[i] = s               (store a whole struct value)
    s = buf[i]               (load a whole struct value)
    if cmp: / elif / else:   (compare f32 with f32, i32 with i32)
    while cmp: ...
    return                   (no value)
    assert(expr < 0.0)       (a comparison; failure traps)
    print(expr)

EXPRESSIONS
    numbers, local names, struct locals, buf[i], s.field
    + - * /  on f32 or i32, % on i32
    < <= > >= == !=
    lane_id()                -> i32, the lane's index
    ballot(cmp), compact(cmp), scan(x)

PARAMETER CONTRACT (mandatory, the differential test relies on it)
    For a source function f(a, b, s):
        @kernel
        def f(a: buf(f32), b: buf(f32), out: buf(f32), n: i32, s: f32):
    * one buffer per array parameter, SAME name and SAME order
    * then exactly one extra buffer named out, which receives the return value
    * then n: i32  (the element count)
    * then the scalar parameters, same names and order
    * arrays are flat 1-D float32: index them with the lane id

RULES
    * Every kernel starts by computing i = lane_id() and returning when i >= n,
      unless the caller explicitly does not need a bounds check.
    * Arrays in the source become buf(T) parameters indexed by i.
    * There are no function calls, no for loops, no lists, no strings.
      Use while loops for iteration.
    * Struct fields are addressed as s.field after loading s = buf[i].
    * Output ONLY the Python code. No prose, no markdown fences.
"""

USER = """Translate this {lang} code into Hypha.

Rules of thumb:
* element-wise array math becomes one kernel indexed by lane_id()
* a struct groups per-element fields; a scalar array uses buf(f32) or buf(i32)
* keep every numeric constant as a float literal when the destination is f32
* if the source has a loop over elements, that loop becomes the lane index

SOURCE:
{src}
"""


def resolve_url(flag):
    """Base URL -> full chat-completions endpoint."""
    url = flag or os.environ.get("HYPHA_API_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_API
    url = url.strip().rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    return url


def resolve_model(flag):
    return flag or os.environ.get("HYPHA_MODEL") or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL


def load_key(flag=None):
    if flag:
        return flag.strip()
    for var in ("DEEPSEEK_API_KEY", "HYPHA_API_KEY", "OPENAI_API_KEY"):
        v = os.environ.get(var)
        if v:
            return v.strip()
    for p in (ROOT / ".deepseek_key", pathlib.Path.home() / ".deepseek_key"):
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    if sys.stdin.isatty():
        try:
            import getpass
            v = getpass.getpass("API key (DeepSeek or any OpenAI-compatible endpoint): ").strip()
            if v:
                return v
        except (KeyboardInterrupt, EOFError):
            pass
    raise SystemExit(
        "no API key: pass --key, set DEEPSEEK_API_KEY (or HYPHA_API_KEY / OPENAI_API_KEY), "
        "or create .deepseek_key"
    )

    key = os.environ.get("DEEPSEEK_API_KEY")
    if key:
        return key.strip()
    for p in (ROOT / ".deepseek_key", pathlib.Path.home() / ".deepseek_key"):
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    raise SystemExit("no API key: set DEEPSEEK_API_KEY or create .deepseek_key")


def ask(key, messages, url, model, temperature=0.2):
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 2000,
    }).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit("HTTP %d from %s: %s" % (e.code, url, e.read().decode(errors="replace")[:300]))
    except urllib.error.URLError as e:
        raise SystemExit("cannot reach %s: %s" % (url, e.reason))
    return data["choices"][0]["message"]["content"]


def strip_fences(text):
    text = text.strip()
    fence = TICK * 3
    m = re.search(fence + r"(?:python)?\s*\n(.*?)" + fence, text, re.S)
    if m:
        text = m.group(1)
    return text.strip() + "\n"


def compile_or_error(src):
    try:
        blob, names = hypha_py.compile_source(src)
        return blob, names, None
    except Exception as e:
        return None, None, "%s: %s" % (type(e).__name__, e)


def run_once(blob, lanes=64):
    from hypha_runtime import Runtime

    rt = Runtime(backend="cpu", lanes=lanes)
    mod = rt.load(blob)
    arena = bytearray(512 + lanes * 64)
    rt.run(mod, arena)
    rt.unload(mod)
    return True


def translate(src, lang, key, rounds, check_math=True, url=None, model=None):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(lang=lang, src=src)},
    ]
    history = []
    for attempt in range(1, rounds + 1):
        reply = ask(key, messages, url, model)
        code = strip_fences(reply)
        blob, names, err = compile_or_error(code)
        if blob:
            print("  round %d: compiled -> %d bytes, %s" % (attempt, len(blob), names))
            try:
                run_once(blob)
                print("  round %d: ran on the CPU backend without traps" % attempt)
            except Exception as e:
                err = "runtime: %s" % e
                print("  round %d: %s" % (attempt, err))
            else:
                if check_math and lang == "python":
                    import difftest
                    try:
                        ok, report = difftest.verify(src, code)
                    except Exception as e:
                        ok, report = False, ["differential harness error: %s" % e]
                    for line in report:
                        print("    " + line)
                    if ok:
                        print("  round %d: differential test passed" % attempt)
                        return code, history
                    err = "wrong results:\n" + "\n".join(report)
                else:
                    return code, history
        else:
            print("  round %d: compile error: %s" % (attempt, err))
        history.append(code)
        messages.append({"role": "assistant", "content": reply})
        messages.append({
            "role": "user",
            "content": "That failed:\n" + err + "\nFix it and output only the corrected code.",
        })
    return None, history


def batch(folder, pattern, lang, rounds, check_math=True, key=None, url=None, model=None):
    key = load_key(key)
    files = [f for f in sorted(folder.glob(pattern)) if not f.stem.endswith("_hy")]
    ok, failed, rounds_total = 0, [], 0
    for p in files:
        src = p.read_text(encoding="utf-8")
        print("\n== %s ==" % p.name)
        code, history = translate(src, lang, key, rounds, check_math, url, model)
        rounds_total += max(1, len(history) + (1 if code else 0))
        if code is None:
            failed.append(p.name)
            print("  FAILED")
            continue
        out = folder / (p.stem + "_hy.py")
        out.write_text(code, encoding="utf-8")
        print("  wrote %s" % out.name)
        ok += 1
    print("\n%d/%d translated, %d attempts total" % (ok, len(files), rounds_total))
    if failed:
        print("failed: " + ", ".join(failed))
    return 0 if not failed else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", help="file to translate")
    ap.add_argument("--stdin", action="store_true")
    ap.add_argument("--from", dest="lang", default="python")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--no-verify", action="store_true", help="skip the differential gate")
    ap.add_argument("--api-url", help="base URL (default: DeepSeek)")
    ap.add_argument("--model", help="model id (default: deepseek-chat)")
    ap.add_argument("--key", help="API key (or use an environment variable / .deepseek_key)")
    ap.add_argument("-o", "--out", help="write the Hypha source here")
    ap.add_argument("--dir", help="translate every matching file in this directory")
    ap.add_argument("--glob", default="*.py")
    args = ap.parse_args()

    if args.dir:
        key = load_key(args.key)
        return batch(pathlib.Path(args.dir), args.glob, args.lang, args.rounds, not args.no_verify, key, resolve_url(args.api_url), resolve_model(args.model))

    if args.stdin:
        src = sys.stdin.read()
        name = "stdin"
    else:
        if not args.source:
            raise SystemExit("give a source file or --stdin")
        p = pathlib.Path(args.source)
        src = p.read_text(encoding="utf-8")
        name = p.stem

    key = load_key(args.key)
    url = resolve_url(args.api_url)
    model = resolve_model(args.model)
    print("translating %s (%s)" % (name, args.lang))
    print("endpoint : %s" % url)
    print("model    : %s" % model)
    print("key      : %s...%s" % (key[:4], key[-4:]))
    code, history = translate(src, args.lang, key, args.rounds, not args.no_verify, url, model)
    if code is None:
        print("FAILED: no attempt compiled")
        return 1

    out = pathlib.Path(args.out) if args.out else pathlib.Path("examples") / (name + "_hy.py")
    out.write_text(code, encoding="utf-8")
    print("wrote %s" % out)
    print("---")
    print(code)
    return 0


if __name__ == "__main__":
    sys.exit(main())