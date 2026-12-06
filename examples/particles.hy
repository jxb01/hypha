// particles.hy - REPULSION + horizontal swirl (live-reloaded while running).
type Particle = { px: f32, py: f32, vx: f32, vy: f32 }

kernel step(p: buf<Particle>, n: i32, dt: f32, g: f32) {
  var i = lane_id();
  var x = p[i].px;
  var y = p[i].py;
  var vx = p[i].vx;
  var vy = p[i].vy;
  vy = vy - g * dt;
  vx = vx + (0.5 - y) * dt * g;
  x = x + vx * dt;
  y = y + vy * dt;
  if x < 0.0 { x = 0.0 - x; vx = 0.0 - vx; }
  if x > 1.0 { x = 2.0 - x; vx = 0.0 - vx; }
  if y < 0.0 { y = 0.0 - y; vy = 0.0 - vy; }
  if y > 1.0 { y = 2.0 - y; vy = 0.0 - vy; }
  p[i].px = x;
  p[i].py = y;
  p[i].vx = vx;
  p[i].vy = vy;
}