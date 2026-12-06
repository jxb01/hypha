@kernel
def saxpy(y: buf(f32), x: buf(f32), a: f32, n: i32):
    i = lane_id()
    if i >= n:
        return
    y[i] = a * x[i] + y[i]

@kernel
def relu_inplace(y: buf(f32), n: i32):
    i = lane_id()
    if i >= n:
        return
    if y[i] < 0.0:
        y[i] = 0.0
