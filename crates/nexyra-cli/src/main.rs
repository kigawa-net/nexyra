//! nexyra-cli のエントリポイント。
//!
//! 現時点ではバージョン表示のみ。サブコマンドは実装フェーズで追加する。

fn main() {
    println!("nexyra {}", env!("CARGO_PKG_VERSION"));
}
