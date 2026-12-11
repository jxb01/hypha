//! T1 codegen for Vulkan: bytecode -> WGSL compute.
//!
//! Same shape as the CUDA emitter (crates/hypha-cuda/src/codegen.rs): one pass,
//! no analysis. Register numbers become WGSL variables, control flow becomes
//! structured WGSL, traps become early returns.

use std::fmt::Write;

use hypha_core::ir::{self, op};
use hypha_core::Verified;

fn rd(i: u8) -> String {
    if i == 0 { "0u".to_string() } else { format!("r{i}") }
}

fn wr(dst: u8, expr: &str) -> String {
    if dst == 0 { format!("_ = {expr};") } else { format!("r{dst} = {expr};") }
}

fn f32_of(r: &str) -> String { format!("bitcast<f32>({r})") }
fn u32_of(e: &str) -> String { format!("bitcast<u32>({e})") }

pub fn emit(v: &Verified, func: usize) -> Result<String, String> {
    let m = &v.module;
    let mut s = String::new();

    s.push_str("struct Hdr { lanes: u32, n_params: u32, entry: u32, step_limit: u32 };\n");
    s.push_str("@group(0) @binding(3) var<storage, read_write> arena: array<u32>;\n");
    s.push_str("@group(0) @binding(4) var<storage, read_write> outs: array<u32>;\n");
    s.push_str("@group(0) @binding(5) var<uniform> hdr: Hdr;\n\n");
    s.push_str("fn finish(lane: u32, tr: u32, rv: u32, n: u32) {\n");
    s.push_str("  outs[lane * 3u + 0u] = tr;\n");
    s.push_str("  outs[lane * 3u + 1u] = select(rv, 0u, tr != 0u);\n");
    s.push_str("  outs[lane * 3u + 2u] = n;\n");
    s.push_str("}\n\n");

    s.push_str("@compute @workgroup_size(64)\n");
    s.push_str("fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n");
    s.push_str("  let lane = gid.x;\n");
    s.push_str("  if (lane >= hdr.lanes) { return; }\n");
    for i in 1..32 {
        let _ = writeln!(s, "  var r{i}: u32 = 0u;");
    }
    s.push_str("  var aux: bool = false;\n\n");

    // parameters: arena[0..n_params] -> r1..rN (static, so no dynamic indexing)
    for i in 0..m.funcs[func].n_params {
        let _ = writeln!(s, "  r{} = arena[{i}u];", i + 1);
    }

    let code = &m.code;
    let start = m.funcs[func].entry as usize;
    for idx in start..code.len() {
        let w = code[idx];
        let o = ir::op_of(w);
        let d = ir::dst_of(w);
        let a = ir::a_of(w);
        let b = ir::b_of(w);
        let imm = ir::imm_of(w) as i32;
        let off = ir::off_of(w) as i32;
        match o {
            op::MOVC => {
                let c = m.consts[ir::idx_of(w) as usize];
                let _ = writeln!(s, "  {}", wr(d, &format!("0x{c:08x}u")));
            }
            op::MOVI => { let _ = writeln!(s, "  {}", wr(d, &format!("0x{:08x}u", imm as u32))); }
            op::MOV => { let _ = writeln!(s, "  {}", wr(d, &rd(a))); }
            op::ADDI => { let _ = writeln!(s, "  {}", wr(d, &format!("({} + 0x{:08x}u)", rd(a), imm as u32))); }
            op::ADD => { let _ = writeln!(s, "  {}", wr(d, &format!("({} + {})", rd(a), rd(b)))); }
            op::SUB => { let _ = writeln!(s, "  {}", wr(d, &format!("({} - {})", rd(a), rd(b)))); }
            op::MUL => { let _ = writeln!(s, "  {}", wr(d, &format!("({} * {})", rd(a), rd(b)))); }
            op::AND => { let _ = writeln!(s, "  {}", wr(d, &format!("({} & {})", rd(a), rd(b)))); }
            op::OR => { let _ = writeln!(s, "  {}", wr(d, &format!("({} | {})", rd(a), rd(b)))); }
            op::XOR => { let _ = writeln!(s, "  {}", wr(d, &format!("({} ^ {})", rd(a), rd(b)))); }
            op::SHL => { let _ = writeln!(s, "  {}", wr(d, &format!("({} << ({} & 31u))", rd(a), rd(b)))); }
            op::SHR => { let _ = writeln!(s, "  {}", wr(d, &format!("({} >> ({} & 31u))", rd(a), rd(b)))); }
            op::SAR => { let _ = writeln!(s, "  {}", wr(d, &format!("bitcast<u32>(bitcast<i32>({}) >> ({} & 31u))", rd(a), rd(b)))); }
            op::NOT => { let _ = writeln!(s, "  {}", wr(d, &format!("(~{})", rd(a)))); }
            op::NEG => { let _ = writeln!(s, "  {}", wr(d, &format!("bitcast<u32>(-bitcast<i32>({}))", rd(a)))); }
            op::DIV | op::MOD => {
                let _ = writeln!(s, "  if ({} == 0u) {{ finish(lane, 1u, 0u, 0u); return; }}", rd(b));
                let e = if o == op::DIV {
                    format!("bitcast<u32>(bitcast<i32>({}) / bitcast<i32>({}))", rd(a), rd(b))
                } else {
                    format!("bitcast<u32>(bitcast<i32>({}) % bitcast<i32>({}))", rd(a), rd(b))
                };
                let _ = writeln!(s, "  {}", wr(d, &e));
            }
            op::FADD => { let _ = writeln!(s, "  {}", wr(d, &u32_of(&format!("{} + {}", f32_of(&rd(a)), f32_of(&rd(b)))))); }
            op::FSUB => { let _ = writeln!(s, "  {}", wr(d, &u32_of(&format!("{} - {}", f32_of(&rd(a)), f32_of(&rd(b)))))); }
            op::FMUL => { let _ = writeln!(s, "  {}", wr(d, &u32_of(&format!("{} * {}", f32_of(&rd(a)), f32_of(&rd(b)))))); }
            op::FDIV => { let _ = writeln!(s, "  {}", wr(d, &u32_of(&format!("{} / {}", f32_of(&rd(a)), f32_of(&rd(b)))))); }
            op::FSQRT => { let _ = writeln!(s, "  {}", wr(d, &u32_of(&format!("sqrt({})", f32_of(&rd(a)))))); }
            op::FABS => { let _ = writeln!(s, "  {}", wr(d, &format!("({} & 0x7fffffffu)", rd(a)))); }
            op::I2F => { let _ = writeln!(s, "  {}", wr(d, &u32_of(&format!("f32(bitcast<i32>({}))", rd(a))))); }
            op::F2I => { let _ = writeln!(s, "  {}", wr(d, &format!("u32(i32({}))", f32_of(&rd(a))))); }
            op::FUN => {
                let f = ir::fun_of(w);
                let expr = match f {
                    0 => u32_of(&format!("sin({})", f32_of(&rd(a)))),
                    1 => u32_of(&format!("cos({})", f32_of(&rd(a)))),
                    2 => u32_of(&format!("atan2({}, {})", f32_of(&rd(a)), f32_of(&rd(b)))),
                    _ => rd(a).to_string(),
                };
                let _ = writeln!(s, "  {}", wr(d, &expr));
            }
            op::EXP => { let _ = writeln!(s, "  {}", wr(d, &u32_of(&format!("exp({})", f32_of(&rd(a)))))); }
            op::FNEG => { let _ = writeln!(s, "  {}", wr(d, &format!("({} ^ 0x80000000u)", rd(a)))); }
            op::FMIN => { let _ = writeln!(s, "  {}", wr(d, &u32_of(&format!("min({}, {})", f32_of(&rd(a)), f32_of(&rd(b)))))); }
            op::FMAX => { let _ = writeln!(s, "  {}", wr(d, &u32_of(&format!("max({}, {})", f32_of(&rd(a)), f32_of(&rd(b)))))); }
            op::IEQ => { let _ = writeln!(s, "  aux = ({} == {});", rd(a), rd(b)); }
            op::INE => { let _ = writeln!(s, "  aux = ({} != {});", rd(a), rd(b)); }
            op::ILT => { let _ = writeln!(s, "  aux = (bitcast<i32>({}) < bitcast<i32>({}));", rd(a), rd(b)); }
            op::ILE => { let _ = writeln!(s, "  aux = (bitcast<i32>({}) <= bitcast<i32>({}));", rd(a), rd(b)); }
            op::IGT => { let _ = writeln!(s, "  aux = (bitcast<i32>({}) > bitcast<i32>({}));", rd(a), rd(b)); }
            op::IGE => { let _ = writeln!(s, "  aux = (bitcast<i32>({}) >= bitcast<i32>({}));", rd(a), rd(b)); }
            op::FEQ => { let _ = writeln!(s, "  aux = ({} == {});", f32_of(&rd(a)), f32_of(&rd(b))); }
            op::FNE => { let _ = writeln!(s, "  aux = ({} != {});", f32_of(&rd(a)), f32_of(&rd(b))); }
            op::FLT => { let _ = writeln!(s, "  aux = ({} < {});", f32_of(&rd(a)), f32_of(&rd(b))); }
            op::FLE => { let _ = writeln!(s, "  aux = ({} <= {});", f32_of(&rd(a)), f32_of(&rd(b))); }
            op::FGT => { let _ = writeln!(s, "  aux = ({} > {});", f32_of(&rd(a)), f32_of(&rd(b))); }
            op::FGE => { let _ = writeln!(s, "  aux = ({} >= {});", f32_of(&rd(a)), f32_of(&rd(b))); }
            op::IF => s.push_str("  if (aux) {\n"),
            op::ELSE => s.push_str("  } else {\n"),
            op::ENDIF => s.push_str("  }\n"),
            op::LOOP => s.push_str("  loop {\n"),
            op::ENDLOOP => s.push_str("  }\n"),
            op::BREAK => s.push_str("    break;\n"),
            op::CONTINUE => s.push_str("    continue;\n"),
            op::RET => { s.push_str("  finish(lane, 0u, r1, 0u);\n  return;\n"); }
            op::LOAD | op::LOADC => {
                let _ = writeln!(s, "  {{ let ad: i32 = i32({}) + ({} * 4);", rd(a), off);
                s.push_str("    if (ad < 0 || u32(ad) + 4u > arrayLength(&arena) * 4u) { finish(lane, 2u, 0u, 0u); return; }\n");
                let _ = writeln!(s, "    {} }}", wr(d, "arena[u32(ad) / 4u]"));
            }
            op::STORE | op::STOREC => {
                let _ = writeln!(s, "  {{ let ad: i32 = i32({}) + ({} * 4);", rd(a), off);
                s.push_str("    if (ad < 0 || u32(ad) + 4u > arrayLength(&arena) * 4u) { finish(lane, 2u, 0u, 0u); return; }\n");
                let _ = writeln!(s, "    arena[u32(ad) / 4u] = {}; }}", rd(d));
            }
            op::LANEID => { let _ = writeln!(s, "  {}", wr(d, "lane")); }
            op::LANECOUNT => { let _ = writeln!(s, "  {}", wr(d, "hdr.lanes")); }
            op::CLOCK => { let _ = writeln!(s, "  {}", wr(d, "0u")); }
            op::TRAP => { let _ = writeln!(s, "  finish(lane, {}u, 0u, 0u); return;", imm as u32); }
            other => return Err(format!("T1-WGSL does not support {} yet", ir::op::name(other))),
        }
    }

    s.push_str("  finish(lane, 0u, r1, 0u);\n");
    s.push_str("}\n");
    Ok(s)
}