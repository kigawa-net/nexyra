//! token 列のデータセットとバッチ化。

use nexyra_core::{Error, Result};
use nexyra_tokenizer::BpeTokenizer;

/// 1 サンプル: `(入力 token 列, 次トークン教師列)`。長さは同じ。
pub type Sample = (Vec<usize>, Vec<usize>);

/// 1 バッチ分のサンプル。
pub type Batch = Vec<Sample>;

/// token 列 1 本から成るデータセット。
#[derive(Debug, Clone, Default)]
pub struct TokenDataset {
    tokens: Vec<u32>,
}

impl TokenDataset {
    /// token 列から作る。
    pub fn from_tokens(tokens: Vec<u32>) -> Self {
        Self { tokens }
    }

    /// テキストを `tok` で符号化して作る。
    pub fn from_text(tok: &BpeTokenizer, text: &str) -> Result<Self> {
        Ok(Self::from_tokens(tok.encode(text)?))
    }

    /// token 数。
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// token が 1 つも無ければ `true`。
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// 重ならない窓 `(tokens[i..i+seq_len], tokens[i+1..i+seq_len+1])` を返す。
    ///
    /// 窓の先頭は `seq_len` ずつ進み、`seq_len + 1` 個に満たない末尾は捨てる。
    /// `seq_len == 0` または token 数が `seq_len + 1` 未満なら `Error::InvalidArgument`。
    pub fn windows(&self, seq_len: usize) -> Result<Vec<Sample>> {
        if seq_len == 0 {
            return Err(Error::invalid_argument("seq_len must be > 0"));
        }
        if self.tokens.len() < seq_len + 1 {
            return Err(Error::invalid_argument(format!(
                "corpus has {} tokens but seq_len + 1 = {} are required",
                self.tokens.len(),
                seq_len + 1
            )));
        }
        let mut out = Vec::new();
        let mut start = 0;
        while start + seq_len < self.tokens.len() {
            let w = &self.tokens[start..start + seq_len + 1];
            let input = w[..seq_len].iter().map(|&t| t as usize).collect();
            let target = w[1..].iter().map(|&t| t as usize).collect();
            out.push((input, target));
            start += seq_len;
        }
        Ok(out)
    }

    /// `epoch` 番目の epoch の窓をシャッフルし、`batch_size` 個ずつまとめる。
    ///
    /// シャッフルは `seed` と `epoch` だけで決まる LCG による Fisher–Yates で、同じ入力なら
    /// 同じ結果になる。`batch_size` に満たない余りは捨てる（窓が `batch_size` 未満なら
    /// 空の `Vec`）。`batch_size == 0` は `Error::InvalidArgument`。
    pub fn batches(
        &self,
        seq_len: usize,
        batch_size: usize,
        seed: u64,
        epoch: u64,
    ) -> Result<Vec<Batch>> {
        if batch_size == 0 {
            return Err(Error::invalid_argument("batch_size must be > 0"));
        }
        let mut windows = self.windows(seq_len)?;
        let mut rng = Lcg(seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03);
        for i in (1..windows.len()).rev() {
            let j = rng.below(i + 1);
            windows.swap(i, j);
        }
        let n = windows.len() / batch_size * batch_size;
        windows.truncate(n);
        let mut out = Vec::with_capacity(n / batch_size);
        let mut it = windows.into_iter();
        for _ in 0..n / batch_size {
            out.push(it.by_ref().take(batch_size).collect());
        }
        Ok(out)
    }
}

/// 64bit LCG（Knuth MMIX 定数）。上位ビットを使う。
struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// `0..n`（`n > 0`）の値。
    fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() >> 33) % n as u64) as usize
    }
}
