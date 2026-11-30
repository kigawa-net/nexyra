//! CLI のエラー型と終了コード。

use std::fmt;

use nexyra_core::Error;

/// 使い方の誤り（不明なコマンド・必須引数の欠落・不正値）の終了コード。
pub const EXIT_USAGE: i32 = 2;
/// 実行時エラー（I/O・学習・生成の失敗）の終了コード。
pub const EXIT_RUNTIME: i32 = 1;

/// CLI のエラー。
#[derive(Debug)]
pub enum CliError {
    /// コマンドライン引数の誤り。終了コードは [`EXIT_USAGE`]。
    Usage(String),
    /// 実行時エラー。終了コードは [`EXIT_RUNTIME`]。
    Runtime(Error),
}

impl CliError {
    /// このエラーに対応するプロセス終了コード。
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Usage(_) => EXIT_USAGE,
            Self::Runtime(_) => EXIT_RUNTIME,
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(m) => write!(f, "usage error: {m}"),
            Self::Runtime(e) => write!(f, "error: {e}"),
        }
    }
}

impl std::error::Error for CliError {}

impl From<Error> for CliError {
    fn from(e: Error) -> Self {
        Self::Runtime(e)
    }
}

/// 使い方エラーを作る。
pub(crate) fn usage(message: impl Into<String>) -> CliError {
    CliError::Usage(message.into())
}
