//! Cross-lane semantics (docs/CROSSLANE.md) against the lockstep oracle.

use hypha_core::ir::{a, b, c, d, op, scope, Func, Module};
use hypha_core::vm_simt::run_simt;
use hypha_core::{run, verify_module_flags, Config, FLAG_CROSS_LANE};

const EF_ATOMIC: u16 = 4;

fn module(code: Vec<u32>, effects: u16) -> Module {
    Module {
        entry: 0,
        funcs: vec![Func { n_regs: 32, n_params: 0, effects, ..Default::default() }],
        consts: vec![],
        code,
    }
}

fn verified(code: Vec<u32>, effects: u16) -> hypha_core::Verified {
    verify_module_flags(module(code, effects), 0, FLAG_CROSS_LANE).expect("verify")
}

fn cfg(lanes: u32) -> Config {
    Config { lanes, groups: 1, group_size: 32, step_limit: 10_000_000 }
}

fn word(arena: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([arena[at], arena[at + 1], arena[at + 2], arena[at + 3]])
}

/// store rSRC at byte address lane*4 (base 0)
fn store_lane4(code: &mut Vec<u32>, src: u8, lane_reg: u8) {
    code.push(b(op::MOVI, 6, 0, 4));
    code.push(a(op::MUL, 7, lane_reg, 6));
    code.push(d(op::STORE, src, 7, scope::LANE, 0));
}

#[test]
fn ballot_masks_the_unit() {
    // aux = (lane % 3 == 0); ballot -> store mask
    let mut code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 3),
        a(op::MOD, 3, 1, 2),
        a(op::IEQ, 0, 3, 0),
        a(op::BALLOT, 4, 0, 0),
    ];
    store_lane4(&mut code, 4, 1);
    code.push(c(op::RET, 0));

    let v = verified(code, EF_ATOMIC);
    let n = 64u32;
    let mut arena = vec![0u8; 1024];
    let r = run_simt(&v, 0, &cfg(n), &mut arena);
    assert!(r.lanes.iter().all(|l| l.trap.is_none()), "no traps");

    for lane in 0..n {
        let unit_start = (lane / 32) * 32;
        let unit_len = 32.min(n - unit_start);
        let mut want = 0u32;
        for i in 0..unit_len {
            let id = unit_start + i;
            if id % 3 == 0 {
                want |= 1 << i;
            }
        }
        assert_eq!(word(&arena, lane as usize * 4), want, "lane {lane}");
    }
}

#[test]
fn compact_gives_dense_indices() {
    // aux = (lane % 2 == 0); compact -> store index
    let mut code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 2),
        a(op::MOD, 3, 1, 2),
        a(op::IEQ, 0, 3, 0),
        a(op::COMPACT, 4, 1, 0),
    ];
    store_lane4(&mut code, 4, 1);
    code.push(c(op::RET, 0));

    let v = verified(code, EF_ATOMIC);
    let n = 64u32;
    let mut arena = vec![0u8; 1024];
    let r = run_simt(&v, 0, &cfg(n), &mut arena);
    assert!(r.lanes.iter().all(|l| l.trap.is_none()));

    for lane in 0..n {
        let unit_start = (lane / 32) * 32;
        let want = (unit_start..lane).filter(|x| x % 2 == 0).count() as u32;
        assert_eq!(word(&arena, lane as usize * 4), want, "lane {lane}");
    }
}

#[test]
fn scan_is_inclusive_prefix_sum() {
    let mut code = vec![
        a(op::LANEID, 1, 0, 0),
        a(op::SCAN, 2, 1, 0),
    ];
    store_lane4(&mut code, 2, 1);
    code.push(c(op::RET, 0));

    let v = verified(code, EF_ATOMIC);
    let n = 64u32;
    let mut arena = vec![0u8; 1024];
    let r = run_simt(&v, 0, &cfg(n), &mut arena);
    assert!(r.lanes.iter().all(|l| l.trap.is_none()));

    for lane in 0..n {
        let unit_start = (lane / 32) * 32;
        let want: u32 = (unit_start..=lane).sum();
        assert_eq!(word(&arena, lane as usize * 4), want, "lane {lane}");
    }
}

#[test]
fn retired_lanes_are_exempt_from_the_barrier() {
    // if lane < 10 { return; } then aux = (lane % 2 == 0); ballot
    let mut code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 10),
        a(op::ILT, 0, 1, 2),
        c(op::IF, 6),
        c(op::RET, 0),
        c(op::ENDIF, 0),
        b(op::MOVI, 8, 0, 2),
        a(op::MOD, 9, 1, 8),
        a(op::IEQ, 0, 9, 0),
        a(op::BALLOT, 4, 0, 0),
    ];
    store_lane4(&mut code, 4, 1);
    code.push(c(op::RET, 0));

    let v = verified(code, EF_ATOMIC);
    let mut arena = vec![0u8; 1024];
    let r = run_simt(&v, 0, &cfg(32), &mut arena);
    assert!(r.lanes.iter().all(|l| l.trap.is_none()), "retiring early is legal");

    // only lanes >= 10 are alive; they are all even, so every live slot is set
    let mut want = 0u32;
    for i in 10..32usize {
        if i % 2 == 0 {
            want |= 1 << i;
        }
    }
    for lane in 10..32usize {
        assert_eq!(word(&arena, lane * 4), want, "lane {lane}");
    }
}

#[test]
fn divergent_branches_that_both_hit_the_barrier_trap() {
    // if lane < 10 { ballot } else { ballot }  -  two different pc, same op
    let code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 10),
        a(op::ILT, 0, 1, 2),
        c(op::IF, 5),
        a(op::BALLOT, 4, 0, 0),
        c(op::ELSE, 0),
        a(op::BALLOT, 4, 0, 0),
        c(op::ENDIF, 0),
        c(op::RET, 0),
    ];
    let v = verified(code, EF_ATOMIC);
    let mut arena = vec![0u8; 1024];
    let r = run_simt(&v, 0, &cfg(32), &mut arena);
    for (i, l) in r.lanes.iter().enumerate() {
        assert_eq!(l.trap, Some(hypha_core::Error::Trap(hypha_core::TRAP_DIVERGE)), "lane {i}");
    }
}

#[test]
fn several_cross_lane_ops_per_run() {
    // two ballots with different predicates
    let mut code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 4),
        a(op::MOD, 3, 1, 2),
        a(op::IEQ, 0, 3, 0),
        a(op::BALLOT, 4, 0, 0),
        a(op::SCAN, 5, 4, 0),
    ];
    store_lane4(&mut code, 5, 1);
    code.push(c(op::RET, 0));
    let v = verified(code, EF_ATOMIC);
    let mut arena = vec![0u8; 1024];
    let r = run_simt(&v, 0, &cfg(32), &mut arena);
    assert!(r.lanes.iter().all(|l| l.trap.is_none()));

    // prefix sums of the ballot mask itself
    let mut run_sum: u32 = 0;
    for lane in 0..32usize {
        let mut want = 0u32;
        for i in 0..32usize {
            if i % 4 == 0 {
                want |= 1 << i;
            }
        }
        run_sum = run_sum.wrapping_add(want);
        assert_eq!(word(&arena, lane * 4), run_sum, "lane {lane}");
    }
}

#[test]
fn simt_matches_sequential_when_no_cross_lane() {
    let code = vec![
        b(op::MOVI, 1, 0, 0),
        b(op::MOVI, 2, 0, 1),
        b(op::MOVI, 3, 0, 11),
        c(op::LOOP, 10),
        a(op::IGE, 0, 2, 3),
        c(op::IF, 8),
        c(op::BREAK, 10),
        c(op::ENDIF, 0),
        a(op::ADD, 1, 1, 2),
        b(op::ADDI, 2, 2, 1),
        c(op::ENDLOOP, 3),
        c(op::RET, 0),
    ];
    let v = verify_module_flags(module(code, 0), 0, 0).expect("verify");
    let mut a1 = vec![0u8; 1024];
    let mut a2 = vec![0u8; 1024];
    let seq = run(&v, 0, &cfg(8), &mut a1);
    let simt = run_simt(&v, 0, &cfg(8), &mut a2);
    assert_eq!(a1, a2);
    for (x, y) in seq.lanes.iter().zip(simt.lanes.iter()) {
        assert_eq!(x.ret, y.ret);
        assert_eq!(x.trap, y.trap);
    }
}