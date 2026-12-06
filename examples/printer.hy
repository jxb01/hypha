// printer.hy - each lane reports its id through the LOG opcode.
type S = { v: f32 }

kernel report(a: buf<S>, n: i32, dt: f32) {
  var i = lane_id();
  if i >= n { return; }
  print(i);
  a[i].v = a[i].v + 1.0;
}