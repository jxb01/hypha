//! T1 codegen: bytecode -> CUDA C, Liftoff style.
//!
//! One pass, no analysis, no optimization. The only goal is that a register
//! number from the bytecode becomes a C variable, so ptxas can allocate it to a
//! real register instead of a slot in local memory.

use std::fmt::Write;

use hypha_core::ir::{self, op};
use hypha_core::Verified;

fn rd(i: u8) -> String {
    if i == 0 { "0u".to_string() } else { format!("r{i}") }
}

fn wr(dst: u8, expr: &str) -> String {
    if dst == 0 { format!("(void)({expr});") } else { format!("r{dst} = {expr};") }
}

pub fn emit(v: &Verified, func: usize) -> Result<String, String> {
    let m = &v.module;
    let mut s = String::new();

    s.push_str("typedef unsigned int u32;\n");
    s.push_str("__device__ __forceinline__ unsigned long long hy_gtimer() {\n");
    s.push_str("  unsigned long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t;\n");
    s.push_str("}\n\n");

    s.push_str("extern \"C\" __global__ void hy_vm_run(\n");
    s.push_str("  const unsigned* code, unsigned code_len, const unsigned* consts,\n");
    s.push_str("  const unsigned* jump, unsigned entry_pc, unsigned char* arena,\n");
    s.push_str("  unsigned arena_len, unsigned lanes, unsigned long long step_limit,\n");
    s.push_str("  unsigned long long deadline_ns, unsigned* traps, unsigned* rets,\n");
    s.push_str("  unsigned long long* instrs, unsigned* logbuf, unsigned log_cap,\n");
    s.push_str("  unsigned* log_len)\n{\n");
    s.push_str("  (void)code; (void)code_len; (void)consts; (void)jump; (void)entry_pc;\n");
    s.push_str("  (void)step_limit;\n");
    s.push_str("  const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;\n");
    s.push_str("  if (lane >= lanes) return;\n");
    for i in 1..32 {
        let _ = write!(s, "  unsigned r{i} = 0u;\n");
    }
    s.push_str("  bool aux = false;\n");
    s.push_str("  unsigned out_ret = 0u, out_trap = 0u;\n");
    s.push_str("  unsigned long long dl = hy_gtimer() + deadline_ns;\n\n");

    // ---- body ------------------------------------------------------------
    let code = &m.code;
    let start = m.funcs[func].entry as usize;
    let mut i = start;
    while i < code.len() {
        let w = code[i];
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
            op::SAR => { let _ = writeln!(s, "  {}", wr(d, &format!("(unsigned)((int){} >> ({} & 31u))", rd(a), rd(b)))); }
            op::NOT => { let _ = writeln!(s, "  {}", wr(d, &format!("(~{})", rd(a)))); }
            op::NEG => { let _ = writeln!(s, "  {}", wr(d, &format!("(unsigned)(-(int){})", rd(a)))); }
            op::DIV | op::MOD => {
                let _ = writeln!(s, "  if ({} == 0u) {{ out_trap = 1u; goto done; }}", rd(b));
                let e = if o == op::DIV {
                    format!("(unsigned)((int){} / (int){})", rd(a), rd(b))
                } else {
                    format!("(unsigned)((int){} % (int){})", rd(a), rd(b))
                };
                let _ = writeln!(s, "  {}", wr(d, &e));
            }
            op::FADD => { let _ = writeln!(s, "  {}", wr(d, &format!("__float_as_uint(__uint_as_float({}) + __uint_as_float({}))", rd(a), rd(b)))); }
            op::FSUB => { let _ = writeln!(s, "  {}", wr(d, &format!("__float_as_uint(__uint_as_float({}) - __uint_as_float({}))", rd(a), rd(b)))); }
            op::FMUL => { let _ = writeln!(s, "  {}", wr(d, &format!("__float_as_uint(__uint_as_float({}) * __uint_as_float({}))", rd(a), rd(b)))); }
            op::FDIV => { let _ = writeln!(s, "  {}", wr(d, &format!("__float_as_uint(__uint_as_float({}) / __uint_as_float({}))", rd(a), rd(b)))); }
            op::I2F => { let t = format!("__float_as_uint((float)(int){})", rd(a)); let _ = writeln!(s, "  {}", wr(d, &t)); }
            op::F2I => { let t = format!("(unsigned)(int)__uint_as_float({})", rd(a)); let _ = writeln!(s, "  {}", wr(d, &t)); }
            op::FUN => {
                let f = ir::fun_of(w);
                let t = match f {
                    0 => format!("__float_as_uint(sinf(__uint_as_float({})))", rd(a)),
                    1 => format!("__float_as_uint(cosf(__uint_as_float({})))", rd(a)),
                    2 => format!("__float_as_uint(atan2f(__uint_as_float({}), __uint_as_float({})))", rd(a), rd(b)),
                    _ => format!("{}", rd(a)),
                };
                let _ = writeln!(s, "  {}", wr(d, &t));
            }
            op::EXP => { let t = format!("__float_as_uint(expf(__uint_as_float({})))", rd(a)); let _ = writeln!(s, "  {}", wr(d, &t)); }
            op::FSQRT => { let _ = writeln!(s, "  {}", wr(d, &format!("__float_as_uint(sqrtf(__uint_as_float({})))", rd(a)))); }
            op::FABS => { let _ = writeln!(s, "  {}", wr(d, &format!("({} & 0x7fffffffu)", rd(a)))); }
            op::FNEG => { let _ = writeln!(s, "  {}", wr(d, &format!("({} ^ 0x80000000u)", rd(a)))); }
            op::FMIN => { let _ = writeln!(s, "  {}", wr(d, &format!("__float_as_uint(fminf(__uint_as_float({}), __uint_as_float({})))", rd(a), rd(b)))); }
            op::FMAX => { let _ = writeln!(s, "  {}", wr(d, &format!("__float_as_uint(fmaxf(__uint_as_float({}), __uint_as_float({})))", rd(a), rd(b)))); }
            op::IEQ => { let _ = writeln!(s, "  aux = ({} == {});", rd(a), rd(b)); }
            op::INE => { let _ = writeln!(s, "  aux = ({} != {});", rd(a), rd(b)); }
            op::ILT => { let _ = writeln!(s, "  aux = ((int){} < (int){});", rd(a), rd(b)); }
            op::ILE => { let _ = writeln!(s, "  aux = ((int){} <= (int){});", rd(a), rd(b)); }
            op::IGT => { let _ = writeln!(s, "  aux = ((int){} > (int){});", rd(a), rd(b)); }
            op::IGE => { let _ = writeln!(s, "  aux = ((int){} >= (int){});", rd(a), rd(b)); }
            op::FEQ => { let _ = writeln!(s, "  aux = (__uint_as_float({}) == __uint_as_float({}));", rd(a), rd(b)); }
            op::FNE => { let _ = writeln!(s, "  aux = (__uint_as_float({}) != __uint_as_float({}));", rd(a), rd(b)); }
            op::FLT => { let _ = writeln!(s, "  aux = (__uint_as_float({}) < __uint_as_float({}));", rd(a), rd(b)); }
            op::FLE => { let _ = writeln!(s, "  aux = (__uint_as_float({}) <= __uint_as_float({}));", rd(a), rd(b)); }
            op::FGT => { let _ = writeln!(s, "  aux = (__uint_as_float({}) > __uint_as_float({}));", rd(a), rd(b)); }
            op::FGE => { let _ = writeln!(s, "  aux = (__uint_as_float({}) >= __uint_as_float({}));", rd(a), rd(b)); }
            op::IF => s.push_str("  if (aux) {\n"),
            op::ELSE => s.push_str("  } else {\n"),
            op::ENDIF => s.push_str("  }\n"),
            op::LOOP => s.push_str("  for (;;) {\n"),
            op::ENDLOOP => {
                s.push_str("    if (hy_gtimer() > dl) { out_trap = 4u; goto done; }\n  }\n");
            }
            op::BREAK => s.push_str("    break;\n"),
            op::CONTINUE => s.push_str("    continue;\n"),
            op::RET => { s.push_str("  out_ret = r1; goto done;\n"); }
            op::LOAD | op::LOADC => {
                let _ = write!(s, "  {{ int a_ = (int){} + ({} * 4); ", rd(a), off);
                let _ = write!(s, "if (a_ < 0 || (unsigned)a_ + 4u > arena_len) {{ out_trap = 2u; goto done; }} ");
                let _ = writeln!(s, "{} }}", wr(d, "*(unsigned*)(arena + a_)"));
            }
            op::STORE | op::STOREC => {
                let _ = write!(s, "  {{ int a_ = (int){} + ({} * 4); ", rd(a), off);
                let _ = write!(s, "if (a_ < 0 || (unsigned)a_ + 4u > arena_len) {{ out_trap = 2u; goto done; }} ");
                let _ = writeln!(s, "*(unsigned*)(arena + a_) = {}; }}", rd(d));
            }
            op::LANEID => { let _ = writeln!(s, "  {}", wr(d, "lane")); }
            op::GROUPID => { let _ = writeln!(s, "  {}", wr(d, "(lane / 256u)")); }
            op::LANECOUNT => { let _ = writeln!(s, "  {}", wr(d, "lanes")); }
            op::GROUPCOUNT => { let _ = writeln!(s, "  {}", wr(d, "1u")); }
            op::CLOCK => { let _ = writeln!(s, "  {}", wr(d, "(unsigned)clock64()")); }
            op::TRAP => { let _ = writeln!(s, "  out_trap = {}u; goto done;", imm as u32); }
            op::LOG => {
                let _ = write!(s, "  {{ unsigned i_ = atomicAdd(log_len, 1u); if (i_ < log_cap) {{ ");
                let _ = write!(s, "logbuf[i_ * 3u] = {}; logbuf[i_ * 3u + 1u] = {}; logbuf[i_ * 3u + 2u] = lane; }} }}\n", rd(a), rd(b));
            }
            // Cross-lane ops. T1 runs straight-line code, so a lane that has
            // returned is simply not in __activemask(); uniform programs (the
            // only ones T1 accepts in practice) get exactly the live set.
            op::BALLOT => {
                s.push_str("  { unsigned hy_m = __activemask(); ");
                let _ = write!(s, "{} ", wr(d, "__ballot_sync(hy_m, aux)"));
                s.push_str("}\n");
            }
            op::SCAN => {
                s.push_str("  { const unsigned hy_m = __activemask();\n");
                let _ = writeln!(s, "    const unsigned hy_v = {};", rd(a));
                s.push_str("    const unsigned hy_lid = lane & 31u;\n");
                s.push_str("    unsigned hy_run = 0u;\n");
                s.push_str("    for (unsigned hy_i = 0; hy_i < 32u; hy_i++) {\n");
                s.push_str("      if ((hy_m >> hy_i) & 1u) {\n");
                s.push_str("        const unsigned hy_x = __shfl_sync(hy_m, hy_v, (int)hy_i);\n");
                s.push_str("        if (hy_i <= hy_lid) hy_run += hy_x;\n");
                s.push_str("      }\n    }\n");
                let _ = writeln!(s, "    {} }}", wr(d, "hy_run"));
            }
            op::COMPACT => {
                s.push_str("  { const unsigned hy_m = __activemask();\n");
                s.push_str("    const unsigned hy_p = aux ? 1u : 0u;\n");
                s.push_str("    const unsigned hy_lid = lane & 31u;\n");
                s.push_str("    unsigned hy_c = 0u;\n");
                s.push_str("    for (unsigned hy_i = 0; hy_i < 32u; hy_i++) {\n");
                s.push_str("      if ((hy_m >> hy_i) & 1u) {\n");
                s.push_str("        const unsigned hy_x = __shfl_sync(hy_m, hy_p, (int)hy_i);\n");
                s.push_str("        if (hy_i < hy_lid) hy_c += hy_x;\n");
                s.push_str("      }\n    }\n");
                let _ = writeln!(s, "    {} }}", wr(d, "hy_c"));
            }
            other => {
                return Err(format!("T1 does not support {} yet", ir::op::name(other)));
            }
        }
        i += 1;
    }

    s.push_str("  out_ret = r1;\n");
    s.push_str("done:\n");
    s.push_str("  traps[lane] = out_trap;\n");
    s.push_str("  rets[lane] = out_ret;\n");
    s.push_str("  instrs[lane] = 0ull;\n");
    s.push_str("}\n");
    Ok(s)
}