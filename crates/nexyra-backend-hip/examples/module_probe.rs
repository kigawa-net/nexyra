//! 外部 HSACO を読み込み、カーネルが取得できるか確認する。
//!
//! `cargo run --release -p nexyra-backend-hip --example module_probe -- kernel.hsaco kernel_name`
//!
//! `hipcc --genco kernel.cpp -o kernel.hsaco` などで作ったコードオブジェクトを渡す。
//! 起動は行わない。ドライバが無い環境ではメッセージを出して終了する。

use std::process::ExitCode;

use nexyra_backend_hip::Hip;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let (Some(path), Some(kernel)) = (args.next(), args.next()) else {
        eprintln!("usage: module_probe <hsaco> <kernel>");
        return ExitCode::from(2);
    };
    let image = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) => {
            eprintln!("failed to read {path}: {e}");
            return ExitCode::from(1);
        }
    };
    let hip = match Hip::open() {
        Ok(hip) => hip,
        Err(e) => {
            eprintln!("HIP unavailable: {e}");
            return ExitCode::from(1);
        }
    };
    // SAFETY: ファイルは読み込み済みで、呼び出し中は image が生存する。
    let module = match unsafe { hip.load_module(&image) } {
        Ok(module) => module,
        Err(e) => {
            eprintln!("hipModuleLoadData failed: {e}");
            return ExitCode::from(1);
        }
    };
    match module.kernel(&kernel) {
        Ok(_) => {
            println!("loaded module and found kernel {kernel:?}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("hipModuleGetFunction failed: {e}");
            ExitCode::from(1)
        }
    }
}
