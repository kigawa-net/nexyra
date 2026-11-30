//! Vulkan Compute で `out = a + b` を実行する例。
//!
//! 実行: `cargo run -p nexyra-backend-vulkan --example add`
//!
//! Vulkan デバイスが無い場合はメッセージを出して終了する。

use nexyra_backend_vulkan::VulkanBackend;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if !VulkanBackend::is_available() {
        println!("Vulkan compute device is not available");
        return Ok(());
    }

    let a: Vec<f32> = (0..128).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..128).map(|i| (i as f32) * 0.5).collect();

    for index in 0..VulkanBackend::device_count()? {
        let backend = VulkanBackend::with_device_index(index)?;
        let info = backend.device_info();
        let out = backend.add(&a, &b)?;
        let ok = out.iter().zip(&a).zip(&b).all(|((&o, &x), &y)| o == x + y);
        println!(
            "device {index}: {} (api {}.{}.{}) -> {}",
            info.name,
            info.api_version.0,
            info.api_version.1,
            info.api_version.2,
            if ok { "ok" } else { "mismatch" }
        );
    }

    Ok(())
}
