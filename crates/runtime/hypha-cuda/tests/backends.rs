//! One interface, every backend: the same module must give the same answer
//! whether it runs on the CPU, CUDA or Vulkan.

use hypha_core::backend::{Backend, Cpu, RunSpec};
use hypha_core::ir::{a, b, c, op, Func, Module};
use hypha_core::{run, verify_module, Config};

fn program() -> Module {
    // 1 + 2 + ... + 10 = 55, recomputed from scratch on every launch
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
    Module { entry: 0, funcs: vec![Func { n_regs: 32, ..Default::default() }], consts: vec![], code }
}

#[test]
fn every_backend_agrees() {
    let v = verify_module(program(), 0).expect("verify");
    let cfg = Config { lanes: 64, ..Default::default() };

    let mut ref_arena = vec![0u8; 4096];
    let reference = run(&v, 0, &cfg, &mut ref_arena).lanes[0].ret;
    assert_eq!(reference, 55);

    let mut backends: Vec<Box<dyn Backend>> = vec![Box::new(Cpu::new())];
    if let Ok(c) = hypha_cuda::Cuda::open() {
        backends.push(Box::new(c));
    }
    if let Ok(gpus) = hypha_vk::enumerate() {
        for g in gpus.iter().filter(|g| g.compute_queue) {
            if let Ok(vk) = hypha_vk::Vulkan::open(g.index) {
                backends.push(Box::new(vk));
            }
        }
    }

    for be in backends.iter() {
        let caps = be.caps();
        let mut prepared = be
            .prepare(&RunSpec { module: &v, func: 0, cfg })
            .unwrap_or_else(|e| panic!("prepare {}: {e}", caps.name));

        let mut a1 = vec![0u8; 4096];
        let r1 = prepared.run(&mut a1).unwrap_or_else(|e| panic!("run {}: {e}", caps.name));
        assert_eq!(r1.lanes[0].ret, reference, "backend {}", caps.name);

        // batched: the kernel is pure, so 3 launches must equal 1
        let mut a2 = vec![0u8; 4096];
        let r3 = prepared.run_batch(&mut a2, 3).unwrap_or_else(|e| panic!("batch {}: {e}", caps.name));
        assert_eq!(r3.lanes[0].ret, reference, "backend {} batch", caps.name);

        println!(
            "PASS {:8} api={:<14} oob={:<7} dispatch={:<7} sg32={}",
            caps.name,
            caps.api,
            caps.oob_trap.as_str(),
            caps.device_dispatch.as_str(),
            caps.subgroup_fixed32
        );
    }
}
