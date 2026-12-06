//! Hot swap semantics: coherent versions, no tearing, deterministic retirement.

use hypha_core::ir::{a, b, c, op, Func, Module};
use hypha_core::{run, verify_module, Config, Slot};

fn prog(add: i16) -> Module {
    Module {
        entry: 0,
        funcs: vec![Func { n_regs: 32, ..Default::default() }],
        consts: vec![],
        code: vec![
            b(op::MOVI, 1, 0, 10),
            b(op::ADDI, 1, 1, add),
            c(op::RET, 0),
        ],
    }
}

fn ret_of(m: &hypha_core::Verified) -> u32 {
    let mut arena = vec![0u8; 64];
    run(m, 0, &Config::default(), &mut arena).lanes[0].ret
}

#[test]
fn publish_swaps_atomically() {
    let slot = Slot::new();
    assert_eq!(slot.version(), 0);

    let v1 = slot.publish(verify_module(prog(1), 0).unwrap());
    assert_eq!(v1, 1);
    assert_eq!(ret_of(slot.snapshot().unwrap().verified()), 11);

    let v2 = slot.publish(verify_module(prog(5), 0).unwrap());
    assert_eq!(v2, 2);
    assert_eq!(ret_of(slot.snapshot().unwrap().verified()), 15);
}

#[test]
fn inflight_snapshot_finishes_on_its_own_version() {
    let slot = Slot::new();
    slot.publish(verify_module(prog(1), 0).unwrap());

    // A launch that started on v1...
    let inflight = slot.snapshot().unwrap();
    assert_eq!(inflight.version, 1);

    // ...while a new version is published underneath it.
    slot.publish(verify_module(prog(5), 0).unwrap());

    // The in-flight launch still sees a coherent v1, and it is still alive.
    assert_eq!(ret_of(inflight.verified()), 11);
    let live = slot.live();
    assert!(live.iter().any(|(v, _)| *v == 1), "v1 must stay alive while referenced");
    assert!(live.iter().any(|(v, _)| *v == 2));

    // New launches get v2.
    assert_eq!(ret_of(slot.snapshot().unwrap().verified()), 15);
}

#[test]
fn retired_versions_are_reclaimed_after_last_reference() {
    let slot = Slot::new();
    slot.publish(verify_module(prog(1), 0).unwrap());
    let inflight = slot.snapshot().unwrap();
    slot.publish(verify_module(prog(5), 0).unwrap());

    assert!(slot.live().iter().any(|(v, _)| *v == 1));
    drop(inflight);
    slot.gc();
    assert!(!slot.live().iter().any(|(v, _)| *v == 1), "v1 must be gone");
    assert!(slot.live().iter().any(|(v, _)| *v == 2));

    let (publishes, _, retired) = slot.stats();
    assert_eq!(publishes, 2);
    assert_eq!(retired, 0);
}

#[test]
fn many_publishes_do_not_accumulate_when_unreferenced() {
    let slot = Slot::new();
    for i in 0..100 {
        slot.publish(verify_module(prog(i % 7), 0).unwrap());
    }
    assert_eq!(slot.version(), 100);
    let (_, _, retired) = slot.stats();
    assert!(retired <= 1, "unreferenced versions must be reclaimed, got {retired}");
}
