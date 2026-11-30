//! モデル設定（[`LmConfig`]）の保存形式。
//!
//! 形式は 1 行 1 項目の `key=value` テキスト。先頭行は版を表す
//! ヘッダ `nexyra-config 1`。続く行は次の 7 キーをちょうど 1 回ずつ含む
//! （順序は任意、空行は無視）。
//!
//! ```text
//! nexyra-config 1
//! vocab_size=300
//! hidden_size=64
//! num_layers=2
//! num_heads=4
//! max_seq_len=32
//! rms_eps=0.00001
//! tie_embeddings=false
//! ```
//!
//! 未知のキー・重複・欠落・値の不正・ヘッダ違いはすべて
//! `Error::InvalidArgument` で拒否する。

use std::collections::HashMap;

use nexyra_core::{Error, Result};
use nexyra_lm::LmConfig;

const HEADER: &str = "nexyra-config 1";
const KEYS: [&str; 7] = [
    "vocab_size",
    "hidden_size",
    "num_layers",
    "num_heads",
    "max_seq_len",
    "rms_eps",
    "tie_embeddings",
];

fn bad(message: impl Into<String>) -> Error {
    Error::invalid_argument(format!("config: {}", message.into()))
}

/// [`LmConfig`] を config テキストにする。
pub fn config_to_text(c: &LmConfig) -> String {
    format!(
        "{HEADER}\nvocab_size={}\nhidden_size={}\nnum_layers={}\nnum_heads={}\n\
         max_seq_len={}\nrms_eps={}\ntie_embeddings={}\n",
        c.vocab_size,
        c.hidden_size,
        c.num_layers,
        c.num_heads,
        c.max_seq_len,
        c.rms_eps,
        c.tie_embeddings
    )
}

fn get<T: std::str::FromStr>(map: &HashMap<&str, &str>, key: &str) -> Result<T> {
    let raw = map
        .get(key)
        .ok_or_else(|| bad(format!("missing key {key:?}")))?;
    raw.parse()
        .map_err(|_| bad(format!("invalid value {raw:?} for {key:?}")))
}

/// config テキストを [`LmConfig`] に戻す。形式違反は `Error::InvalidArgument`。
pub fn config_from_text(text: &str) -> Result<LmConfig> {
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(bad("missing or unsupported header"));
    }
    let mut map: HashMap<&str, &str> = HashMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (k, v) = line
            .split_once('=')
            .ok_or_else(|| bad(format!("malformed line {line:?}")))?;
        if !KEYS.contains(&k) {
            return Err(bad(format!("unknown key {k:?}")));
        }
        if map.insert(k, v).is_some() {
            return Err(bad(format!("duplicate key {k:?}")));
        }
    }
    let config = LmConfig {
        vocab_size: get(&map, "vocab_size")?,
        hidden_size: get(&map, "hidden_size")?,
        num_layers: get(&map, "num_layers")?,
        num_heads: get(&map, "num_heads")?,
        max_seq_len: get(&map, "max_seq_len")?,
        rms_eps: get(&map, "rms_eps")?,
        tie_embeddings: get(&map, "tie_embeddings")?,
    };
    if !config.rms_eps.is_finite() {
        return Err(bad("rms_eps must be finite"));
    }
    config.validate()?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> LmConfig {
        LmConfig {
            vocab_size: 300,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            max_seq_len: 32,
            rms_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    #[test]
    fn roundtrip() {
        let c = sample();
        assert_eq!(config_from_text(&config_to_text(&c)).unwrap(), c);
    }

    #[test]
    fn rejects_corruption() {
        let good = config_to_text(&sample());
        let cases = [
            String::new(),
            good.replacen("nexyra-config 1", "nexyra-config 2", 1),
            good.replace("hidden_size=64\n", ""),
            format!("{good}hidden_size=64\n"),
            format!("{good}extra=1\n"),
            good.replace("num_layers=2", "num_layers=two"),
            good.replace("tie_embeddings=true", "tie_embeddings=yes"),
            good.replace("rms_eps=0.00001", "rms_eps=NaN"),
            good.replace("num_heads=4", "num_heads=5"),
            format!("{good}garbage\n"),
        ];
        for bad_text in cases {
            assert!(config_from_text(&bad_text).is_err(), "{bad_text:?}");
        }
    }
}
