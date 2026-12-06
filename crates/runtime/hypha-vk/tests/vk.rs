//! M1 acceptance: the same binary must run the compute pipeline on every
//! Vulkan device on this machine.

#[test]
fn add_one_on_every_device() {
    let infos = match hypha_vk::enumerate() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("SKIP: {e}");
            return;
        }
    };
    assert!(!infos.is_empty(), "no vulkan devices");
    let mut ran = 0;
    for info in &infos {
        if !info.compute_queue {
            println!("skip (no compute queue): {}", info.name);
            continue;
        }
        let vk = hypha_vk::Vk::new(info.index).expect("device");
        let n = 1000usize;
        let mut data = vec![0u32; n + 1];
        data[0] = n as u32;
        for i in 0..n {
            data[1 + i] = i as u32;
        }
        vk.add_one(&mut data).expect("add_one");
        for i in 0..n {
            assert_eq!(data[1 + i], i as u32 + 1, "{}: element {i}", info.name);
        }
        println!("PASS {} ({}) vulkan {}", info.name, info.api, info.api);
        ran += 1;
    }
    assert!(ran > 0, "no device ran");
}
