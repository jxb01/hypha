// Prints what this machine's Vulkan devices support. Small enough to push to a
// phone and run over adb. Subgroup width comes from "adb shell cmd gpu vkjson".
fn main() {
    match hypha_vk::enumerate() {
        Ok(gpus) => {
            if gpus.is_empty() {
                println!("no vulkan devices");
                return;
            }
            for g in gpus {
                println!("device : {}", g.name);
                println!("  api  : {}", g.api);
                println!("  compute: {}", g.compute_queue);
            }
        }
        Err(e) => println!("vulkan unavailable: {e}"),
    }
}
