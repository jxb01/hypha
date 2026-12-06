// scale.hy - doubles the input buffer. Data in via --in, out via --save.
type S = { v: f32 }

kernel scale(a: buf<S>, n: i32, k: f32) {
  var i = lane_id();
  if i >= n { return; }
  a[i].v = a[i].v * 2.0;
}