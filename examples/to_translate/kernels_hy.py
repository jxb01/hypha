class Particle(Struct):
    px: f32
    py: f32
    pz: f32

@kernel
def integrate(pos: buf(f32), vel: buf(f32), out: buf(f32), n: i32, dt: f32):
    i = lane_id()
    if i >= n:
        return
    out[i] = pos[i] + vel[i] * dt

@kernel
def spring_force(pos: buf(f32), anchor: buf(f32), out: buf(f32), n: i32, k: f32):
    i = lane_id()
    if i >= n:
        return
    out[i] = (anchor[i] - pos[i]) * k
