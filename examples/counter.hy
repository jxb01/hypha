// counter.hy - now three units of time per frame (hot reloaded).
type S = { v: f32 }

kernel tick(s: buf<S>, n: i32, dt: f32, k: f32) {
  var i = lane_id();
  if i >= n { return; }
  s[i].v = s[i].v + dt * 3.0;
}