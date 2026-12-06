class Particle(Struct):
    px: f32
    py: f32
    pz: f32
    vx: f32
    vy: f32
    vz: f32

@kernel
def integrate(buf0: buf(Particle), n: i32, dt: f32):
    i = lane_id()
    if i >= n:
        return
    p = buf0[i]
    p.px = p.px + p.vx * dt
    p.py = p.py + p.vy * dt
    p.pz = p.pz + p.vz * dt
    buf0[i] = p

@kernel
def spring_force(buf0: buf(Particle), buf1: buf(Particle), buf2: buf(Particle), n: i32, k: f32):
    i = lane_id()
    if i >= n:
        return
    p = buf0[i]
    a = buf1[i]
    f = buf2[i]
    f.px = (a.px - p.px) * k
    f.py = (a.py - p.py) * k
    f.pz = (a.pz - p.pz) * k
    buf2[i] = f
