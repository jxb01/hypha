//! M0 corpus: every instruction group + every verifier rejection.

use hypha_core::ir::{self, a, b, c, d, op, scope, Func, Module};
use hypha_core::{run, verify, verify_module, Config, Error, RunResult};

fn func(entry: u32, n_regs: u8, n_params: u8, effects: u16) -> Func {
    Func { name_hash: 0, entry, n_regs, n_params, effects, layout_hash: 0 }
}

fn build(code: Vec<u32>, funcs: Vec<Func>, consts: Vec<u32>) -> Module {
    Module { entry: 0, funcs, consts, code }
}

fn exec(m: Module, lanes: u32) -> (RunResult, Vec<u8>) {
    let v = verify_module(m, 0).expect("verify");
    let mut arena = vec![0u8; 4096];
    let cfg = Config { lanes, ..Default::default() };
    let r = run(&v, 0, &cfg, &mut arena);
    (r, arena)
}

#[test]
fn arith_immediate() {
    let code = vec![b(op::MOVI, 1, 0, 40), b(op::ADDI, 1, 1, 2), c(op::RET, 0)];
    let (r, _) = exec(build(code, vec![func(0, 32, 0, 0)], vec![]), 1);
    assert_eq!(r.lanes[0].ret, 42);
    assert!(r.lanes[0].trap.is_none());
}

#[test]
fn int_div_mod_shift() {
    // r1 = 100; r2 = 7; r3 = r1 / r2 = 14; r4 = r1 % r2 = 2; r5 = r3 << 2 = 56; ret r3+r4+... 
    let code = vec![
        b(op::MOVI, 1, 0, 100),
        b(op::MOVI, 2, 0, 7),
        a(op::DIV, 3, 1, 2),
        a(op::MOD, 4, 1, 2),
        b(op::MOVI, 6, 0, 2),
        a(op::SHL, 5, 3, 6),
        a(op::ADD, 1, 5, 4), // 56 + 2
        c(op::RET, 0),
    ];
    let (r, _) = run_ok(code, vec![func(0, 32, 0, 0)], vec![]);
    assert_eq!(r.lanes[0].ret, 58);
}

fn run_ok(code: Vec<u32>, funcs: Vec<Func>, consts: Vec<u32>) -> (RunResult, Vec<u8>) {
    exec(build(code, funcs, consts), 1)
}

#[test]
fn float_mul() {
    let consts = vec![1.5f32.to_bits(), 2.25f32.to_bits()];
    let code = vec![
        ir::e(op::MOVC, 1, 0),
        ir::e(op::MOVC, 2, 1),
        a(op::FMUL, 1, 1, 2),
        c(op::RET, 0),
    ];
    let (r, _) = run_ok(code, vec![func(0, 32, 0, 0)], consts);
    assert_eq!(f32::from_bits(r.lanes[0].ret), 3.375);
}

#[test]
fn if_else_true_and_false() {
    for (cmp, expect) in [(op::FEQ, 1u32), (op::FNE, 0u32)] {
        let consts = vec![1.0f32.to_bits()];
        let mut code = vec![
            ir::e(op::MOVC, 1, 0),
            a(cmp, 0, 1, 1),
            c(op::IF, 4),
            b(op::MOVI, 1, 0, 1),
            c(op::ELSE, 6),
            b(op::MOVI, 1, 0, 0),
            c(op::ENDIF, 0),
            c(op::RET, 0),
        ];
        code[2] = c(op::IF, 4);
        code[4] = c(op::ELSE, 6);
        let (r, _) = run_ok(code, vec![func(0, 32, 0, 0)], consts);
        assert_eq!(r.lanes[0].ret, expect, "cmp {:#x}", cmp);
    }
}

#[test]
fn loop_sum_1_to_10() {
    // r1 = sum, r2 = i, r3 = 11
    let code = vec![
        b(op::MOVI, 1, 0, 0),   // 0 sum
        b(op::MOVI, 2, 0, 1),   // 1 i
        b(op::MOVI, 3, 0, 11),  // 2 limit
        c(op::LOOP, 10),        // 3
        a(op::IGE, 0, 2, 3),    // 4 aux = i >= 11
        c(op::IF, 7),           // 5
        c(op::BREAK, 10),       // 6
        c(op::ENDIF, 0),        // 7
        a(op::ADD, 1, 1, 2),    // 8 sum += i
        b(op::ADDI, 2, 2, 1),   // 9 i += 1
        c(op::ENDLOOP, 3),      // 10
        c(op::RET, 0),          // 11
    ];
    let (r, _) = run_ok(code, vec![func(0, 32, 0, 0)], vec![]);
    assert_eq!(r.lanes[0].ret, 55);
    assert!(r.lanes[0].trap.is_none());
}

#[test]
fn call_with_param() {
    let code = vec![
        b(op::MOVI, 1, 0, 7),   // 0
        c(op::CALL, 1),         // 1 -> func 1
        c(op::RET, 0),          // 2
        b(op::ADDI, 1, 1, 35),  // 3
        c(op::RET, 0),          // 4
    ];
    let funcs = vec![func(0, 32, 0, 0), func(3, 32, 1, 0)];
    let (r, _) = run_ok(code, funcs, vec![]);
    assert_eq!(r.lanes[0].ret, 42);
}

#[test]
fn load_store_roundtrip() {
    let code = vec![
        b(op::MOVI, 1, 0, 0),    // base = 0
        b(op::MOVI, 2, 0, 123),  // value
        d(op::STORE, 2, 1, scope::LANE, 0),
        d(op::LOAD, 3, 1, scope::LANE, 0),
        a(op::MOV, 1, 3, 0),
        c(op::RET, 0),
    ];
    let (r, arena) = run_ok(code, vec![func(0, 32, 0, 0)], vec![]);
    assert_eq!(r.lanes[0].ret, 123);
    assert_eq!(&arena[0..4], &123u32.to_le_bytes());
}

#[test]
fn oob_traps() {
    let code = vec![
        b(op::MOVI, 1, 0, 0),
        b(op::MOVI, 2, 0, 7),
        d(op::STORE, 2, 1, scope::LANE, 2000),
        c(op::RET, 0),
    ];
    let (r, _) = run_ok(code, vec![func(0, 32, 0, 0)], vec![]);
    assert_eq!(r.lanes[0].trap, Some(Error::Trap(hypha_core::TRAP_OOB)));
}

#[test]
fn div_by_zero_traps() {
    let code = vec![
        b(op::MOVI, 1, 0, 10),
        b(op::MOVI, 2, 0, 0),
        a(op::DIV, 3, 1, 2),
        c(op::RET, 0),
    ];
    let (r, _) = run_ok(code, vec![func(0, 32, 0, 0)], vec![]);
    assert_eq!(r.lanes[0].trap, Some(Error::Trap(hypha_core::TRAP_DIV0)));
}

#[test]
fn explicit_trap() {
    let code = vec![b(op::TRAP, 0, 0, 7), c(op::RET, 0)];
    let (r, _) = run_ok(code, vec![func(0, 32, 0, 0)], vec![]);
    assert_eq!(r.lanes[0].trap, Some(Error::Trap(7)));
}

#[test]
fn log_requires_io_and_records() {
    let code = vec![
        b(op::MOVI, 1, 0, 5),
        b(op::MOVI, 2, 0, 9),
        a(op::LOG, 0, 1, 2),
        c(op::RET, 0),
    ];
    let (r, _) = run_ok(code, vec![func(0, 32, 0, ir::effects::IO)], vec![]);
    assert_eq!(r.log.len(), 1);
    assert_eq!((r.log[0].evt, r.log[0].val), (5, 9));
}

#[test]
fn atomic_add() {
    let code = vec![
        b(op::MOVI, 1, 0, 0),  // addr
        b(op::MOVI, 2, 0, 5),  // delta
        a(op::ATOMADD, 3, 1, 2),
        a(op::MOV, 1, 3, 0),
        c(op::RET, 0),
    ];
    let (r, arena) = run_ok(code, vec![func(0, 32, 0, ir::effects::ATOMIC)], vec![]);
    assert_eq!(r.lanes[0].ret, 0, "returns the old value");
    assert_eq!(&arena[0..4], &5u32.to_le_bytes());
}

#[test]
fn lanes_get_their_id() {
    let code = vec![a(op::LANEID, 1, 0, 0), c(op::RET, 0)];
    let v = verify_module(build(code, vec![func(0, 32, 0, 0)], vec![]), 0).unwrap();
    let mut arena = vec![0u8; 64];
    let mut cfg = Config::default();
    cfg.lanes = 8;
    let r = run(&v, 0, &cfg, &mut arena);
    for (i, l) in r.lanes.iter().enumerate() {
        assert_eq!(l.ret, i as u32);
    }
}

#[test]
fn deterministic_across_runs() {
    let code = vec![
        b(op::MOVI, 1, 0, 0),
        c(op::LOOP, 0),
        b(op::ADDI, 1, 1, 1),
        a(op::IGT, 0, 1, 0), // never taken; just loop until step limit is avoided
        c(op::ENDLOOP, 0),
        c(op::RET, 0),
    ];
    let _ = build(code, vec![func(0, 32, 0, 0)], vec![]);
    // (loop would not terminate; covered by step_limit test below)
    let code2 = vec![
        b(op::MOVI, 1, 0, 3),
        b(op::MOVI, 2, 0, 4),
        a(op::MUL, 1, 1, 2),
        c(op::RET, 0),
    ];
    let (a1, _) = run_ok(code2.clone(), vec![func(0, 32, 0, 0)], vec![]);
    let (a2, _) = run_ok(code2, vec![func(0, 32, 0, 0)], vec![]);
    assert_eq!(a1.lanes[0].ret, a2.lanes[0].ret);
    assert_eq!(a1.total_instrs, a2.total_instrs);
}

#[test]
fn step_limit_stops_infinite_loop() {
    let code = vec![
        c(op::LOOP, 0),
        c(op::ENDLOOP, 0),
        c(op::RET, 0),
    ];
    let v = verify_module(build(code, vec![func(0, 32, 0, 0)], vec![]), 0).unwrap();
    let mut arena = vec![0u8; 16];
    let mut cfg = Config::default();
    cfg.step_limit = 1000;
    let r = run(&v, 0, &cfg, &mut arena);
    assert_eq!(r.lanes[0].trap, Some(Error::StepLimit));
    assert!(r.lanes[0].instrs <= 1001);
}

// ---- verifier rejections ---------------------------------------------------

#[test]
fn rejects_bad_magic() {
    let m = build(vec![c(op::RET, 0)], vec![func(0, 32, 0, 0)], vec![]);
    let mut bytes = m.serialize();
    bytes[0] = b'X';
    assert_eq!(verify(&bytes, 0).err(), Some(Error::BadMagic));
}

#[test]
fn rejects_tampered_hash() {
    let m = build(vec![c(op::RET, 0)], vec![func(0, 32, 0, 0)], vec![]);
    let mut bytes = m.serialize();
    let n = bytes.len();
    bytes[n - 1] ^= 0xFF;
    assert_eq!(verify(&bytes, 0).err(), Some(Error::BadHash));
}

#[test]
fn rejects_unbalanced_if() {
    let code = vec![c(op::IF, 1), c(op::RET, 0)];
    let e = verify_module(build(code, vec![func(0, 32, 0, 0)], vec![]), 0).err();
    assert_eq!(e, Some(Error::UnbalancedControl { at: 2 }));
}

#[test]
fn rejects_register_out_of_range() {
    let code = vec![b(op::MOVI, 5, 0, 1), c(op::RET, 0)];
    let e = verify_module(build(code, vec![func(0, 2, 0, 0)], vec![]), 0).err();
    assert!(matches!(e, Some(Error::BadRegister { reg: 5, .. })));
}

#[test]
fn rejects_recursion() {
    let code = vec![
        c(op::CALL, 1),
        c(op::RET, 0),
        c(op::CALL, 0),
        c(op::RET, 0),
    ];
    let funcs = vec![func(0, 32, 0, 0), func(2, 32, 0, 0)];
    let e = verify_module(build(code, funcs, vec![]), 0).err();
    assert!(matches!(e, Some(Error::RecursiveCall { .. })));
}

#[test]
fn rejects_global_store_without_effect() {
    let code = vec![
        b(op::MOVI, 1, 0, 0),
        b(op::MOVI, 2, 0, 1),
        d(op::STORE, 2, 1, scope::GLOBAL, 0),
        c(op::RET, 0),
    ];
    let e = verify_module(build(code, vec![func(0, 32, 0, 0)], vec![]), 0).err();
    assert_eq!(e, Some(Error::MissingEffect { at: 2, need: ir::effects::WRITE }));
}

#[test]
fn cross_lane_needs_effect_and_flag() {
    let code = vec![a(op::COMPACT, 0, 1, 2), c(op::RET, 0)];

    // without the atomic effect it is a missing-effect error
    let e = verify_module(build(code.clone(), vec![func(0, 32, 0, 0)], vec![]), 0).err();
    assert_eq!(e, Some(Error::MissingEffect { at: 0, need: ir::effects::ATOMIC }));

    // with the effect but without the opt-in flag it is still unsupported
    let e = verify_module(build(code.clone(), vec![func(0, 32, 0, ir::effects::ATOMIC)], vec![]), 0).err();
    assert!(matches!(e, Some(Error::Unsupported { .. })));

    // flag + effect: accepted
    let ok = hypha_core::verify_module_flags(
        build(code, vec![func(0, 32, 0, ir::effects::ATOMIC)], vec![]),
        0,
        hypha_core::FLAG_CROSS_LANE,
    );
    assert!(ok.is_ok());
}

#[test]
fn serialize_parse_roundtrip() {
    let m = build(
        vec![b(op::MOVI, 1, 0, 7), c(op::RET, 0)],
        vec![func(0, 32, 0, 0)],
        vec![1.0f32.to_bits()],
    );
    let bytes = m.serialize();
    let v = verify(&bytes, 0).expect("roundtrip verify");
    assert_eq!(v.module.code, m.code);
    assert_eq!(v.module.consts, m.consts);
}
