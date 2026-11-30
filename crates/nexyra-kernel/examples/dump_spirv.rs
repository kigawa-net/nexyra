//! SPIR-V モジュールをファイルに書き出す。
//!
//! 使い方: `cargo run -p nexyra-kernel --example dump_spirv -- <add|mul|relu|scale> <出力パス>`

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [op, path] = args.as_slice() else {
        eprintln!("usage: dump_spirv <add|mul|relu|scale> <output.spv>");
        return ExitCode::from(2);
    };
    let words = match op.as_str() {
        "add" => nexyra_kernel::elementwise_add(),
        "mul" => nexyra_kernel::elementwise_mul(),
        "relu" => nexyra_kernel::relu(),
        "scale" => nexyra_kernel::scale(),
        other => {
            eprintln!("unknown op: {other}");
            return ExitCode::from(2);
        }
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    if let Err(e) = std::fs::write(path, bytes) {
        eprintln!("write failed: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
