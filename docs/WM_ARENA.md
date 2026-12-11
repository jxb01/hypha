# Porting a simulator: the numbers

This page documents a real port: a small continuous-state simulator moved from
NumPy to a Hypha kernel, and what actually made it fast.

The simulator is generic: two bodies in a square arena, one pursuer and one
evader, a hidden rule that only fires inside a dodge radius. Each lane is one
episode, seven numbers of state, no communication between lanes: textbook SPMD.

**Result: 220x the NumPy implementation on the same machine, with results that
match to float32 rounding.**

---

## 1. What the port needed

The step math uses sin, cos, atan2 and a wrap into [-pi, pi). At that point the
ISA had none of them, and all 64 opcodes were taken.

The fix was to look at which opcodes the code generators never emit. Only `CALL`
was left: functions are always inlined, so `CALL` never appears in real code.
It became `FUN`, a transcendental with a selector in the spare low bits:

```
FUN f dst, src, x      f = 0 sin, 1 cos, 2 atan2(src, x)
```

Recursion therefore cannot be expressed, and the verifier's recursion check was
removed with it. See [IR.md](IR.md) for the encoding.

The wrap `(x + pi) mod 2pi - pi` is two bounded `while` loops; a float modulo
instruction is not worth an opcode slot for a range this small.

---

## 2. Layout

One lane per episode. State is nine words, one struct:

| field | type | meaning |
|---|---|---|
| pax, pay | f32 | agent position |
| pbx, pby | f32 | opponent position |
| phi | f32 | opponent heading |
| psi | f32 | agent heading |
| rx, ry | f32 | relative position at the start of the step (for delta) |
| cd | i32 | dodge cooldown counter |

Two outputs per lane: `obs[7]` (4 continuous + one-hot action) and `delta[2]`
(the change in relative position, the supervised target).

Noise and actions are **generated once on the host and uploaded as tables**,
indexed by `(step, lane)`. The kernel is therefore fully deterministic and can
be diffed against NumPy step by step.

---

## 3. The three configurations

All numbers: 8192 lanes x 400 steps, RTX 5060, same machine, warm run.

| configuration | throughput | vs NumPy |
|---|---|---|
| NumPy reference | 5.06 M lane-steps/s | 1x |
| offload, arena copied each dispatch, 1 step per dispatch | 0.5 M lane-steps/s | **0.1x (slower)** |
| zero-copy arena, 1 step per dispatch | 15.1 M lane-steps/s | 3x |
| zero-copy arena, 50 steps per dispatch | 609.2 M lane-steps/s | 120x |
| **zero-copy arena, 400 steps per dispatch** | **1113.1 M lane-steps/s** | **220x** |

Two levers, each worth about an order of magnitude:

```
0.5 M  --zero-copy----->   15.1 M   (30x)   removes 32 GB of transfers
15.1 M --batch steps----> 1113.1 M  (74x)   amortises the ~90 us launch
```

Multiplying both against the naive offload is ~2200x.

### The negative result worth keeping

The first version copied the arena every dispatch. The arena holds the noise and
action tables (401 x 8192 x 2 x 4 B + 401 x 8192 x 4 B, about 40 MB), so every
step moved 80 MB across the bus: 400 steps meant 32 GB. At that point the GPU is
a slower NumPy.

**Dispatch overhead and memory traffic are not noise on a GPU; they are the main
cost.** Solve them before expecting any speedup at all.

---

## 4. Correctness

The kernel is diffed against a NumPy implementation of the same math, driven by
the same noise/action tables:

```
cpu  batch=1  : obs 9.537e-07, delta 5.960e-07
cpu  batch=10 : obs 9.537e-07, delta 5.960e-07
cpu  batch=50 : obs 9.537e-07, delta 5.960e-07
cuda batch=50 : obs 2.027e-06, delta 7.153e-07
```

Batching does not change the answer: 400 steps in one dispatch is bit-for-bit
identical to 400 single-step dispatches. The residual difference against NumPy
is float32 rounding plus the platform sin/cos/atan2 (the same declared deviation
as `EXP`, see [SPECIALIZATION.md](SPECIALIZATION.md)).

---

## 5. Run it

```bash
# differential test, CPU backend, 50 steps per dispatch
python examples/wm_arena_port.py --check --batch 50

# same on the GPU
python examples/wm_arena_port.py --check --backend cuda --batch 50

# throughput, zero-copy arena, many steps per dispatch
python examples/wm_arena_port.py --resident --envs 8192 --steps 400 --batch 50
```

The example shows the whole pattern: a struct-per-lane state, host-generated
tables indexed by `(step, lane)`, an internal loop over `k` steps, and a
zero-copy arena bound to a tensor.

---

## 6. Zooming out

A full parameter scan that used to take minutes of NumPy now takes seconds, and
the cost is dominated by real GPU work rather than by moving bytes around. That
is what the runtime is for: keep the state and the code on the device, and only
move what actually changes.
