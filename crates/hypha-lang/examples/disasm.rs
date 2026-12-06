use hypha_core::ir;
use hypha_lang::build;

fn main() {
    let src = "
kernel step(pos: buf<f32>, vel: buf<f32>, n: i32, dt: f32) {
  var i = lane_id();
  if i >= n { return; }
  var p = pos[i];
  var v = vel[i];
  p = p + v * dt;
  pos[i] = p;
}
";
    let c = build(src).expect("compile");
    for (idx, w) in c.module.code.iter().enumerate() {
        let o = ir::op_of(*w);
        println!("{:3}  {:6}  dst={:<2} a={:<2} b={:<2} imm={:<5} off={:<5} tgt={}",
            idx, ir::op::name(o), ir::dst_of(*w), ir::a_of(*w), ir::b_of(*w),
            ir::imm_of(*w), ir::off_of(*w), ir::target_of(*w));
    }
}
