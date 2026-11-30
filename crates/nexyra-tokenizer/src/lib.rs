//! # nexyra-tokenizer
//!
//! 独自のバイト単位 BPE（byte-level BPE）トークナイザ。
//!
//! # 語彙の構造
//!
//! トークン ID は `u32`。ID の割り当ては次の順で、常に連続している。
//!
//! 1. `0..=255`: 単一バイト `0x00..=0xFF`（byte fallback。どんな入力も表現できる）
//! 2. `256..256+M`: 併合で作られたトークン（`M` は併合規則数。学習順に採番）
//! 3. 以降: special token（[`BpeTokenizer::add_special_token`] で追加した順）
//!
//! special token は通常のテキストからは決して生成されない（`encode` は special
//! 文字列を解釈しない）ため、通常テキストの ID と衝突しない。
//!
//! # 事前分割（pretokenizer）の境界規則
//!
//! 文字（Unicode スカラ値）を次の 4 クラスに分類し、同一クラスの連続を 1 チャンクとする。
//! 併合はチャンク内でのみ行い、チャンクをまたがない。
//!
//! - 英数字: [`char::is_alphanumeric`] が真（日本語の仮名・漢字も含む）
//! - 空白: ASCII スペース `' '`
//! - 制御系空白: スペース以外の空白（`\n` `\r` `\t` など）
//! - 記号: 上記以外
//!
//! 例外として、スペースの連続の**最後の 1 文字**は、直後にスペース・制御系空白以外の
//! チャンクが続く場合、そのチャンクの先頭に付く（`"hello world"` → `"hello"`, `" world"`）。
//!
//! # 保存形式 `NEXYRA-BPE 1`
//!
//! [`BpeTokenizer::to_text`] / [`BpeTokenizer::save`] を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::HashMap;
use std::path::Path;

pub use nexyra_core::{Error, Result};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-tokenizer";

/// 初期語彙（256 バイト）のサイズ。語彙サイズの下限でもある。
pub const BYTE_VOCAB_SIZE: usize = 256;

/// `train` が受け付ける語彙サイズの上限（`1 << 24`）。
pub const MAX_VOCAB_SIZE: usize = 1 << 24;

const MAGIC: &str = "NEXYRA-BPE 1";

/// バイト単位 BPE トークナイザ。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpeTokenizer {
    /// 併合規則。`merges[i]` は ID `256 + i` のトークンを作る。
    merges: Vec<(u32, u32)>,
    /// ID → バイト列（byte + merge トークンのみ）。
    tokens: Vec<Vec<u8>>,
    /// (left, right) → 併合後の ID。
    merge_map: HashMap<(u32, u32), u32>,
    /// special token 名。ID は `tokens.len() + index`。
    specials: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Alnum,
    Space,
    Ctrl,
    Symbol,
}

fn classify(c: char) -> Class {
    if c == ' ' {
        Class::Space
    } else if c.is_whitespace() {
        Class::Ctrl
    } else if c.is_alphanumeric() {
        Class::Alnum
    } else {
        Class::Symbol
    }
}

/// 事前分割。境界規則はクレートの doc を参照。チャンクの連結は元の文字列に等しい。
fn pretokenize(text: &str) -> Vec<&str> {
    // 同一クラスの連続（run）に分ける。
    let mut runs: Vec<(Class, usize, usize)> = Vec::new();
    for (i, c) in text.char_indices() {
        let cl = classify(c);
        let end = i + c.len_utf8();
        match runs.last_mut() {
            Some(last) if last.0 == cl => last.2 = end,
            _ => runs.push((cl, i, end)),
        }
    }
    let mut chunks = Vec::new();
    let mut k = 0;
    while k < runs.len() {
        let (cl, s, e) = runs[k];
        let next_is_word = runs
            .get(k + 1)
            .is_some_and(|r| matches!(r.0, Class::Alnum | Class::Symbol));
        if cl == Class::Space && next_is_word {
            // 最後のスペース 1 文字を次の run に付ける。
            let split = e - 1;
            if split > s {
                chunks.push(&text[s..split]);
            }
            chunks.push(&text[split..runs[k + 1].2]);
            k += 2;
        } else {
            chunks.push(&text[s..e]);
            k += 1;
        }
    }
    chunks
}

/// `ids` 中の `pair` を左から重ならないように `new_id` へ置換する。
fn apply_merge(ids: &[u32], pair: (u32, u32), new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && (ids[i], ids[i + 1]) == pair {
            out.push(new_id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

impl BpeTokenizer {
    fn byte_base() -> Self {
        Self {
            merges: Vec::new(),
            tokens: (0..=255u8).map(|b| vec![b]).collect(),
            merge_map: HashMap::new(),
            specials: Vec::new(),
        }
    }

    fn push_merge(&mut self, pair: (u32, u32)) -> u32 {
        let id = self.tokens.len() as u32;
        let mut bytes = self.tokens[pair.0 as usize].clone();
        bytes.extend_from_slice(&self.tokens[pair.1 as usize]);
        self.tokens.push(bytes);
        self.merges.push(pair);
        self.merge_map.insert(pair, id);
        id
    }

    /// 256 バイトのみの語彙（併合なし）を持つトークナイザ。
    pub fn byte_level() -> Self {
        Self::byte_base()
    }

    /// `corpus` から BPE を学習する。
    ///
    /// 初期語彙は 256 バイト。事前分割したチャンクごとに、最も頻度の高い隣接ペアを
    /// 語彙サイズ（special token を除く）が `vocab_size` に達するまで併合する。
    ///
    /// - 同頻度のペアは `(left ID, right ID)` が辞書順で小さい方を選ぶ（決定的）。
    /// - 出現回数が 2 未満のペアしか残っていなければ、`vocab_size` に届かなくても
    ///   そこで学習を止め、到達した語彙を返す（エラーにしない）。
    ///
    /// # Errors
    ///
    /// `vocab_size` が 256 未満、または [`MAX_VOCAB_SIZE`] を超える場合。
    pub fn train(corpus: &str, vocab_size: usize) -> Result<Self> {
        if vocab_size < BYTE_VOCAB_SIZE {
            return Err(Error::invalid_argument(format!(
                "vocab_size {vocab_size} is below the minimum {BYTE_VOCAB_SIZE}"
            )));
        }
        if vocab_size > MAX_VOCAB_SIZE {
            return Err(Error::invalid_argument(format!(
                "vocab_size {vocab_size} exceeds the maximum {MAX_VOCAB_SIZE}"
            )));
        }
        let mut freq: HashMap<&str, usize> = HashMap::new();
        for chunk in pretokenize(corpus) {
            *freq.entry(chunk).or_insert(0) += 1;
        }
        // 決定性のためチャンク文字列順に並べる。
        let mut words: Vec<(Vec<u32>, usize)> = {
            let mut v: Vec<(&str, usize)> = freq.into_iter().collect();
            v.sort_unstable();
            v.into_iter()
                .map(|(s, n)| (s.bytes().map(u32::from).collect(), n))
                .collect()
        };

        let mut tok = Self::byte_base();
        while tok.tokens.len() < vocab_size {
            let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
            for (ids, n) in &words {
                for w in ids.windows(2) {
                    *counts.entry((w[0], w[1])).or_insert(0) += n;
                }
            }
            // 最大頻度、同頻度は (left, right) が小さい方。
            let best = counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            let Some((pair, count)) = best else { break };
            if count < 2 {
                break;
            }
            let new_id = tok.push_merge(pair);
            for (ids, _) in &mut words {
                if ids.len() >= 2 {
                    *ids = apply_merge(ids, pair, new_id);
                }
            }
        }
        Ok(tok)
    }

    /// 語彙サイズ（バイト + 併合 + special token）。有効な ID は `0..vocab_size()`。
    pub fn vocab_size(&self) -> usize {
        self.tokens.len() + self.specials.len()
    }

    /// 併合規則の数。
    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    /// special token を追加し、その ID を返す。
    ///
    /// ID は現在の語彙の末尾（既存の special の後）に採番される。名前は空でなく、
    /// 空白文字を含まず、既存の special と重複しないこと（保存形式が行指向のため）。
    /// 慣例名: `"<pad>"`, `"<bos>"`, `"<eos>"`, `"<unk>"`。
    ///
    /// # Errors
    ///
    /// 名前が不正または重複している場合。
    pub fn add_special_token(&mut self, name: &str) -> Result<u32> {
        check_special_name(name)?;
        if self.specials.iter().any(|s| s == name) {
            return Err(Error::invalid_argument(format!(
                "duplicate special token {name:?}"
            )));
        }
        let id = self.vocab_size();
        self.specials.push(name.to_owned());
        u32::try_from(id).map_err(|_| Error::Overflow)
    }

    /// special token 名から ID を引く。
    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.specials
            .iter()
            .position(|s| s == name)
            .map(|i| (self.tokens.len() + i) as u32)
    }

    /// `id` が special token なら、その名前を返す。
    pub fn special_name(&self, id: u32) -> Option<&str> {
        (id as usize)
            .checked_sub(self.tokens.len())
            .and_then(|i| self.specials.get(i))
            .map(String::as_str)
    }

    /// `id` が byte / merge トークンなら、そのバイト列を返す。
    ///
    /// special token と語彙外の ID は `None`（[`BpeTokenizer::decode`] が special を
    /// 読み飛ばすのと整合する）。ストリーミングで UTF-8 の文字境界を扱うために使う。
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.tokens.get(id as usize).map(Vec::as_slice)
    }

    /// テキストを ID 列へ変換する。
    ///
    /// 事前分割 → チャンクごとにバイト列へ → 併合規則を学習順（頻度順）に適用する。
    /// 全バイトが初期語彙にあるため、未知バイトでも失敗しない（byte fallback）。
    /// special token の文字列は特別扱いせず、通常のテキストとして符号化する。
    ///
    /// # Errors
    ///
    /// 現在の実装では失敗しない（将来の拡張のため `Result`）。
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        for chunk in pretokenize(text) {
            let mut ids: Vec<u32> = chunk.bytes().map(u32::from).collect();
            // 最も早く学習された（ID が最小の）併合を繰り返し適用する。
            loop {
                let best = ids
                    .windows(2)
                    .filter_map(|w| {
                        self.merge_map
                            .get(&(w[0], w[1]))
                            .map(|&id| (id, (w[0], w[1])))
                    })
                    .min_by_key(|&(id, _)| id);
                let Some((id, pair)) = best else { break };
                ids = apply_merge(&ids, pair, id);
            }
            out.extend(ids);
        }
        Ok(out)
    }

    /// ID 列を文字列へ戻す。
    ///
    /// special token は出力に含めず読み飛ばす。残りのバイト列を連結し、
    /// [`String::from_utf8_lossy`] で変換する（不正な UTF-8 は U+FFFD になる。
    /// 部分列だけを decode した場合に文字境界で切れていても失敗しない）。
    ///
    /// # Errors
    ///
    /// ID が語彙外の場合は [`Error::IndexOutOfBounds`]。
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            match self.tokens.get(id as usize) {
                Some(b) => bytes.extend_from_slice(b),
                None if (id as usize) < self.vocab_size() => {} // special
                None => {
                    return Err(Error::IndexOutOfBounds {
                        index: id as usize,
                        len: self.vocab_size(),
                    })
                }
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// 人が読めるテキスト形式へ直列化する。
    ///
    /// ```text
    /// NEXYRA-BPE 1
    /// specials <N>
    /// <name>            ← N 行
    /// merges <M>
    /// <left> <right>    ← M 行（10 進の ID。i 行目が ID 256+i を作る）
    /// ```
    ///
    /// 各行は `\n` 終端。`left`/`right` は、その行より前に定義済みの ID でなければならない。
    pub fn to_text(&self) -> String {
        let mut s = format!("{MAGIC}\nspecials {}\n", self.specials.len());
        for name in &self.specials {
            s.push_str(name);
            s.push('\n');
        }
        s.push_str(&format!("merges {}\n", self.merges.len()));
        for (l, r) in &self.merges {
            s.push_str(&format!("{l} {r}\n"));
        }
        s
    }

    /// [`to_text`](Self::to_text) の形式から復元する。
    ///
    /// # Errors
    ///
    /// ヘッダ・件数・行の形式違反、未定義 ID の参照、重複する併合規則、
    /// 不正・重複した special 名、末尾の余分な行はすべて [`Error::InvalidArgument`]。
    pub fn from_text(text: &str) -> Result<Self> {
        let bad = |m: &str| Error::invalid_argument(format!("invalid tokenizer file: {m}"));
        let body = text
            .strip_suffix('\n')
            .ok_or_else(|| bad("missing trailing newline"))?;
        let mut lines = body.split('\n');
        if lines.next() != Some(MAGIC) {
            return Err(bad("bad header"));
        }
        let count = |lines: &mut std::str::Split<'_, char>, key: &str| -> Result<usize> {
            let line = lines.next().ok_or_else(|| bad("unexpected end"))?;
            let n = line
                .strip_prefix(key)
                .and_then(|r| r.strip_prefix(' '))
                .ok_or_else(|| bad(&format!("expected `{key} <count>`")))?;
            parse_u(n).ok_or_else(|| bad("bad count"))
        };
        let n_special = count(&mut lines, "specials")?;
        let mut tok = Self::byte_base();
        let mut names = Vec::new();
        for _ in 0..n_special {
            let name = lines.next().ok_or_else(|| bad("unexpected end"))?;
            check_special_name(name)?;
            if names.iter().any(|s| s == name) {
                return Err(bad("duplicate special token"));
            }
            names.push(name.to_owned());
        }
        let n_merges = count(&mut lines, "merges")?;
        for _ in 0..n_merges {
            let line = lines.next().ok_or_else(|| bad("unexpected end"))?;
            let (l, r) = line.split_once(' ').ok_or_else(|| bad("bad merge line"))?;
            let l = parse_u(l).ok_or_else(|| bad("bad merge id"))?;
            let r = parse_u(r).ok_or_else(|| bad("bad merge id"))?;
            let defined = tok.tokens.len();
            if l >= defined || r >= defined {
                return Err(bad("merge refers to an undefined id"));
            }
            let pair = (l as u32, r as u32);
            if tok.merge_map.contains_key(&pair) {
                return Err(bad("duplicate merge"));
            }
            tok.push_merge(pair);
        }
        if lines.next().is_some() {
            return Err(bad("trailing data"));
        }
        tok.specials = names;
        Ok(tok)
    }

    /// [`to_text`](Self::to_text) をファイルへ書く。
    ///
    /// # Errors
    ///
    /// I/O 失敗時は [`Error::Io`]。
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path.as_ref(), self.to_text())
            .map_err(|e| Error::io(format!("failed to write tokenizer: {e}")))
    }

    /// ファイルから読み込む（[`from_text`](Self::from_text)）。
    ///
    /// # Errors
    ///
    /// I/O 失敗は [`Error::Io`]、形式違反は [`Error::InvalidArgument`]。
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let text = std::fs::read_to_string(path.as_ref())
            .map_err(|e| Error::io(format!("failed to read tokenizer: {e}")))?;
        Self::from_text(&text)
    }
}

/// 符号なし 10 進のみ許可（`+` や空文字を拒否）。
fn parse_u(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

fn check_special_name(name: &str) -> Result<()> {
    if name.is_empty() || name.chars().any(char::is_whitespace) {
        return Err(Error::invalid_argument(format!(
            "invalid special token name {name:?} (must be non-empty, no whitespace)"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CORPUS: &str = "the cat sat on the mat. the cat ate the rat.\nabababab ababab\n\
                          吾輩は猫である。名前はまだ無い。吾輩は猫である。";

    fn trained() -> BpeTokenizer {
        BpeTokenizer::train(CORPUS, 300).unwrap()
    }

    #[test]
    fn token_bytes_for_bytes_merges_and_specials() {
        let mut t = trained();
        assert_eq!(t.token_bytes(0x41), Some(&b"A"[..]));
        assert_eq!(t.token_bytes(0xE3), Some(&[0xE3u8][..]));
        let merged = t.token_bytes(256).unwrap();
        assert!(merged.len() >= 2);
        let sp = t.add_special_token("<eos>").unwrap();
        assert_eq!(t.token_bytes(sp), None);
        assert_eq!(t.token_bytes(sp + 1), None);
        // 連結すると decode と一致する。
        let ids = t.encode("吾輩は猫").unwrap();
        let cat: Vec<u8> = ids
            .iter()
            .flat_map(|&i| t.token_bytes(i).unwrap().to_vec())
            .collect();
        assert_eq!(String::from_utf8(cat).unwrap(), t.decode(&ids).unwrap());
    }

    #[test]
    fn roundtrip_ascii_and_japanese() {
        let t = trained();
        for s in [
            "the cat sat on the mat.",
            "吾輩は猫である。",
            "mixed 日本語 and English!  \n\t end",
            "🦀 emoji",
        ] {
            assert_eq!(t.decode(&t.encode(s).unwrap()).unwrap(), s);
        }
    }

    #[test]
    fn vocab_bounds_and_ids() {
        let t = trained();
        assert!(t.vocab_size() <= 300);
        assert!(t.vocab_size() > 256);
        let ids = t.encode(CORPUS).unwrap();
        assert!(ids.iter().all(|&i| (i as usize) < t.vocab_size()));
        assert!(BpeTokenizer::train("a", 255).is_err());
        assert!(BpeTokenizer::train("a", MAX_VOCAB_SIZE + 1).is_err());
        assert_eq!(BpeTokenizer::train("a", 256).unwrap().vocab_size(), 256);
    }

    #[test]
    fn oversized_request_returns_reached_vocab() {
        let t = BpeTokenizer::train("ab ab ab", 10_000).unwrap();
        assert!(t.vocab_size() < 10_000);
        assert!(t.vocab_size() > 256);
    }

    #[test]
    fn frequent_substring_becomes_one_token() {
        let t = BpeTokenizer::train("ababab ababab ababab", 270).unwrap();
        assert_eq!(t.encode("ababab").unwrap().len(), 1);
        assert_eq!(t.encode("abab").unwrap().len(), 1);
        let t2 = BpeTokenizer::train("abab abab abab", 258).unwrap();
        assert_eq!(t2.encode("ab").unwrap().len(), 1);
    }

    #[test]
    fn empty_unknown_and_special() {
        let mut t = trained();
        assert_eq!(t.encode("").unwrap(), Vec::<u32>::new());
        assert_eq!(t.decode(&[]).unwrap(), "");
        // 未知バイト（学習に無い文字）も往復する。
        let s = "\u{0}\u{7f}ÿ𝔘";
        assert_eq!(t.decode(&t.encode(s).unwrap()).unwrap(), s);
        // 不正 UTF-8 は lossy。
        assert_eq!(t.decode(&[0xFF]).unwrap(), "\u{FFFD}");

        let base = t.vocab_size() as u32;
        let pad = t.add_special_token("<pad>").unwrap();
        let eos = t.add_special_token("<eos>").unwrap();
        assert_eq!((pad, eos), (base, base + 1));
        assert!(t.add_special_token("<pad>").is_err());
        assert!(t.add_special_token("").is_err());
        assert!(t.add_special_token("a b").is_err());
        assert_eq!(t.special_id("<eos>"), Some(eos));
        assert_eq!(t.special_name(pad), Some("<pad>"));
        assert_eq!(t.special_name(5), None);
        // special 文字列は通常テキスト扱いで、special ID を生成しない。
        let ids = t.encode("<pad>").unwrap();
        assert!(ids.iter().all(|&i| i < base));
        // decode は special を読み飛ばす。
        assert_eq!(t.decode(&[pad, b'a'.into(), eos]).unwrap(), "a");
        assert!(matches!(
            t.decode(&[eos + 1]),
            Err(Error::IndexOutOfBounds { .. })
        ));
    }

    #[test]
    fn save_load_same_encoding() {
        let mut t = trained();
        t.add_special_token("<bos>").unwrap();
        let t2 = BpeTokenizer::from_text(&t.to_text()).unwrap();
        assert_eq!(t, t2);
        assert_eq!(t.encode(CORPUS).unwrap(), t2.encode(CORPUS).unwrap());

        let path = std::env::temp_dir().join(format!("nexyra-bpe-{}.txt", std::process::id()));
        t.save(&path).unwrap();
        let t3 = BpeTokenizer::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(t, t3);
        assert!(BpeTokenizer::load("/nonexistent/nexyra-bpe").is_err());
    }

    #[test]
    fn load_rejects_malformed() {
        let ok = "NEXYRA-BPE 1\nspecials 1\n<pad>\nmerges 1\n97 98\n";
        assert!(BpeTokenizer::from_text(ok).is_ok());
        for bad in [
            "",
            "NEXYRA-BPE 2\nspecials 0\nmerges 0\n",
            "NEXYRA-BPE 1\nspecials 0\nmerges 0", // 末尾改行なし
            "NEXYRA-BPE 1\nspecials 0\nmerges 1\n97 256\n", // 未定義 ID
            "NEXYRA-BPE 1\nspecials 0\nmerges 2\n97 98\n97 98\n", // 重複
            "NEXYRA-BPE 1\nspecials 0\nmerges 1\n97\n",
            "NEXYRA-BPE 1\nspecials 0\nmerges 1\n97 x\n",
            "NEXYRA-BPE 1\nspecials 0\nmerges 1\n+97 98\n",
            "NEXYRA-BPE 1\nspecials 2\n<a>\n<a>\nmerges 0\n",
            "NEXYRA-BPE 1\nspecials 1\n\nmerges 0\n",
            "NEXYRA-BPE 1\nspecials 3\n<a>\nmerges 0\n",
            "NEXYRA-BPE 1\nspecials 0\nmerges 0\nextra\n",
            "NEXYRA-BPE 1\nmerges 0\nspecials 0\n",
        ] {
            assert!(BpeTokenizer::from_text(bad).is_err(), "accepted: {bad:?}");
        }
    }

    #[test]
    fn deterministic() {
        let a = trained();
        let b = trained();
        assert_eq!(a.to_text(), b.to_text());
        assert_eq!(a.encode(CORPUS).unwrap(), b.encode(CORPUS).unwrap());
    }

    #[test]
    fn pretokenize_rules() {
        assert_eq!(pretokenize("hello world"), ["hello", " world"]);
        assert_eq!(pretokenize("a  b"), ["a", " ", " b"]);
        assert_eq!(pretokenize("a, b\n"), ["a", ",", " b", "\n"]);
        assert_eq!(pretokenize("abc123!!"), ["abc123", "!!"]);
        assert_eq!(pretokenize("x \ny"), ["x", " ", "\n", "y"]);
        assert!(pretokenize("").is_empty());
        let s = "吾輩は 猫  である。\r\n";
        assert_eq!(pretokenize(s).concat(), s);
    }

    #[test]
    fn byte_level_without_training() {
        let t = BpeTokenizer::byte_level();
        assert_eq!(t.encode("a").unwrap(), vec![97]);
        assert_eq!(t.num_merges(), 0);
    }
}
