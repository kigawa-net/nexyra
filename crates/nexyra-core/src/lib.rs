//! # nexyra-core
//!
//! Nexyra 全体で共有する型・エラー・バージョン情報を提供する。
//!
//! このクレートは他の Nexyra クレートに依存しない。依存関係の循環を避けるため、
//! ここにはドメイン固有の型（テンソル・デバイスなど）を置かない。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-core";

/// Nexyra 共通のエラー型。
///
/// 各クレートはこの型を `nexyra_core::Result` として利用し、
/// 独自のエラー型を増やさない。文脈が必要な場合は `message` に含める。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// 形状・要素数の不一致。
    Shape {
        /// 何がどう食い違ったかの説明。
        message: String,
    },
    /// 未対応のデータ型。
    UnsupportedDType {
        /// データ型の名前。
        dtype: &'static str,
    },
    /// 範囲外アクセス。
    IndexOutOfBounds {
        /// 要求されたインデックス。
        index: usize,
        /// 有効な要素数。
        len: usize,
    },
    /// 引数が不正（ハイパーパラメータ、アラインメント、語彙サイズなど）。
    InvalidArgument {
        /// 何が不正かの説明。
        message: String,
    },
    /// 入出力エラー。
    Io {
        /// OS から返されたメッセージ。
        message: String,
    },
    /// メモリを確保できなかった。
    OutOfMemory {
        /// 要求されたバイト数。
        requested: usize,
    },
    /// サイズ計算などのオーバーフロー。
    Overflow,
    /// バックエンド・実装が未対応の操作。
    Unsupported(&'static str),
}

impl Error {
    /// 形状エラーを生成する。
    pub fn shape(message: impl Into<String>) -> Self {
        Self::Shape {
            message: message.into(),
        }
    }

    /// 引数エラーを生成する。
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::InvalidArgument {
            message: message.into(),
        }
    }

    /// 入出力エラーを生成する。
    pub fn io(message: impl Into<String>) -> Self {
        Self::Io {
            message: message.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { message } => write!(f, "shape error: {message}"),
            Self::UnsupportedDType { dtype } => write!(f, "unsupported dtype: {dtype}"),
            Self::IndexOutOfBounds { index, len } => {
                write!(f, "index {index} out of bounds (len {len})")
            }
            Self::InvalidArgument { message } => write!(f, "invalid argument: {message}"),
            Self::Io { message } => write!(f, "io error: {message}"),
            Self::OutOfMemory { requested } => {
                write!(f, "out of memory (requested {requested} bytes)")
            }
            Self::Overflow => write!(f, "size overflow"),
            Self::Unsupported(what) => write!(f, "unsupported operation: {what}"),
        }
    }
}

impl std::error::Error for Error {}

/// Nexyra 共通の結果型。
pub type Result<T> = core::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_includes_context() {
        let err = Error::shape("expected 4 elements, got 3");
        assert_eq!(err.to_string(), "shape error: expected 4 elements, got 3");
    }
}
