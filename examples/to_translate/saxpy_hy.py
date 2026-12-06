@kernel
def saxpy(y: buf(f32), x: buf(f32), out: buf(f32), n: i32, a: f32):
    i = lane_id()
    if i >= n:
        return
    out[i] = a * x[i] + y[i]

@kernel
def relu_inplace(y: buf(f32), out: buf(f32), n: i32):
    i = lane_id()
    if i >= n:
        return
    out[i] = y[i]
    if y[i] < 0.0:
        out[i] = 0.0
