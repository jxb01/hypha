"""Compile the demo kernels and export them for the WebGPU page.

    python web/build_kernels.py

Writes web/kernels.json with code/consts/jumps per kernel, and a copy of the
WGSL interpreter next to it (web/interp.wgsl).
"""
import json
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'python'))

import hypha_py  # noqa: E402


GRAVITY = '''
class P(Struct):
    px: f32
    py: f32
    vx: f32
    vy: f32

@kernel
def step(p: buf(P), n: i32, dt: f32, g: f32):
    i = lane_id()
    if i >= n:
        return
    x = p[i].px
    y = p[i].py
    vx = p[i].vx
    vy = p[i].vy
    vy = vy + g * dt
    x = x + vx * dt
    y = y + vy * dt
    if x < 0.0:
        x = 0.0 - x
        vx = 0.0 - vx
    if x > 1.0:
        x = 2.0 - x
        vx = 0.0 - vx
    if y < 0.0:
        y = 0.0 - y
        vy = 0.0 - vy
    if y > 1.0:
        y = 2.0 - y
        vy = 0.0 - vy
    p[i].px = x
    p[i].py = y
    p[i].vx = vx
    p[i].vy = vy
'''

SWIRL = '''
class P(Struct):
    px: f32
    py: f32
    vx: f32
    vy: f32

@kernel
def step(p: buf(P), n: i32, dt: f32, g: f32):
    i = lane_id()
    if i >= n:
        return
    x = p[i].px
    y = p[i].py
    vx = p[i].vx
    vy = p[i].vy
    vx = vx - (y - 0.5) * 3.0 * dt
    vy = vy + (x - 0.5) * 3.0 * dt
    vx = vx * 0.998
    vy = vy * 0.998
    x = x + vx * dt
    y = y + vy * dt
    if x < 0.0:
        x = 0.0 - x
        vx = 0.0 - vx
    if x > 1.0:
        x = 2.0 - x
        vx = 0.0 - vx
    if y < 0.0:
        y = 0.0 - y
        vy = 0.0 - vy
    if y > 1.0:
        y = 2.0 - y
        vy = 0.0 - vy
    p[i].px = x
    p[i].py = y
    p[i].vx = vx
    p[i].vy = vy
'''

REPEL = '''
class P(Struct):
    px: f32
    py: f32
    vx: f32
    vy: f32

@kernel
def step(p: buf(P), n: i32, dt: f32, g: f32):
    i = lane_id()
    if i >= n:
        return
    x = p[i].px
    y = p[i].py
    vx = p[i].vx
    vy = p[i].vy
    dx = x - 0.5
    dy = y - 0.5
    d2 = dx * dx + dy * dy + 0.002
    vx = vx + dx / d2 * 0.0006 * dt
    vy = vy + dy / d2 * 0.0006 * dt
    vx = vx * 0.995
    vy = vy * 0.995
    x = x + vx * dt
    y = y + vy * dt
    if x < 0.0:
        x = 0.0 - x
        vx = 0.0 - vx
    if x > 1.0:
        x = 2.0 - x
        vx = 0.0 - vx
    if y < 0.0:
        y = 0.0 - y
        vy = 0.0 - vy
    if y > 1.0:
        y = 2.0 - y
        vy = 0.0 - vy
    p[i].px = x
    p[i].py = y
    p[i].vx = vx
    p[i].vy = vy
'''


def build_jumps(code):
    """Same structured-control-flow pass as crates/runtime/hypha-core/src/verify.rs."""
    n = len(code)
    jump = [0] * n
    open_ = []
    loops = []
    for i, w in enumerate(code):
        o = w >> 26
        if o == 0x26:
            open_.append((0, i))
        elif o == 0x27:
            k, at = open_.pop()
            jump[at] = i
            open_.append((1, i))
        elif o == 0x28:
            k, at = open_.pop()
            jump[at] = i
        elif o == 0x29:
            open_.append((2, i))
            loops.append({'start': i, 'breaks': [], 'conts': []})
        elif o == 0x2B:
            loops[-1]['breaks'].append(i)
        elif o == 0x2C:
            loops[-1]['conts'].append(i)
        elif o == 0x2A:
            k, at = open_.pop()
            jump[at] = i
            ctx = loops.pop()
            for b in ctx['breaks']:
                jump[b] = i
            for c in ctx['conts']:
                jump[c] = ctx['start']
            jump[i] = ctx['start']
    return jump


def parse_module(blob):
    magic, ver, flags, entry, n_funcs, n_consts, _h = struct.unpack_from('<4sHHIIII', blob, 0)
    assert magic == b'HYPH', magic
    off = 24
    funcs = []
    for _ in range(n_funcs):
        name_hash, f_entry, n_regs, n_params, effects, layout = struct.unpack_from('<IIBBHI', blob, off)
        off += 16
        funcs.append({'entry': f_entry, 'n_regs': n_regs, 'n_params': n_params})
    consts = []
    for _ in range(n_consts):
        _k, _a, _b, _c, val = struct.unpack_from('<BBBBI', blob, off)
        off += 8
        consts.append(val)
    code = list(struct.unpack_from('<%dI' % ((len(blob) - off) // 4), blob, off))
    return funcs[0] | {'code': code, 'consts': consts, 'jumps': build_jumps(code)}


def compile_one(src):
    blob, names = hypha_py.compile_source(src)
    m = parse_module(blob)
    return m, names


def main():
    out = {'kernels': {}, 'particle_words': 4, 'header_words': 4}
    for name, src in (('gravity', GRAVITY), ('swirl', SWIRL), ('repel', REPEL)):
        m, names = compile_one(src)
        out['kernels'][name] = {'code': m['code'], 'consts': m['consts'], 'jumps': m['jumps'],
                                'entry': m['entry'], 'n_params': m['n_params'], 'n_regs': m['n_regs']}
        print('%-8s code=%d words consts=%d jumps=%d entry=%d n_params=%d'
              % (name, len(m['code']), len(m['consts']), len(m['jumps']), m['entry'], m['n_params']))
    out_dir = HERE / 'app'
    (out_dir / 'kernels.json').write_text(json.dumps(out), encoding='utf-8')
    print('wrote app/kernels.json', len(out['kernels']), 'kernels')
    # app/interp.wgsl is the WebGPU-uniform variant that is checked in; it is not
    # regenerated, because the uniform-flow rewrite is hand-maintained.


if __name__ == '__main__':
    main()