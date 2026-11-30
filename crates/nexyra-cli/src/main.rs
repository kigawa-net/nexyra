//! nexyra-cli のエントリポイント。処理は [`nexyra_cli::run`] に委譲する。

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = nexyra_cli::run(&args, &mut std::io::stdout(), &mut std::io::stderr());
    std::process::exit(code);
}
