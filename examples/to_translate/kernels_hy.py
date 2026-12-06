class Particle(Struct):
    px: f32
    py: f32
    pz: f32

class Vec3(Struct):
    x: f32
    y: f32
    z: f32

@kernel
def integrate(pos: buf(Particle), vel: buf(Vec3), n: i32, dt: f32):
    i = lane_id()
    if i >= n:
        return
    p = pos[i]
    v = vel[i]
    p.px = p.px + v.x * dt
    p.py = p.py + v.y * dt
    p.pz = p.pz + v.z * dt
    pos[i] = p

@kernel
def spring_force(pos: buf(Particle), anchor: buf(Vec3), force: buf(Vec3), n: i32, k: f32):
    i = lane_id()
    if i >= n:
        return
    p = pos[i]
    a = anchor[i]
    f = force[i]
    f.x = (a.x - p.px) * k
    f.y = (a.y - p.py) * k
    f.z = (a.z - p.pz) * k
    force[i] = f
