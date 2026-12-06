//! KV cache の保持と共有。
//!
//! 1 ヘッド分の K（または V）を [`KvColumn`] として保持する。中身は連続
//! `Vec<f32>` を `Arc` で包んだもので、**clone は浅い**（コピーしない）。
//! 追記時にだけコピーオンライトが起きる。
//!
//! これにより次が変わる。
//!
//! - prefix キャッシュからの取り出しが所有権の移動ではなく共有になり、同じ
//!   prefix を持つ同時リクエストが何本あっても prefill は 1 回で足りる
//! - 追記された側だけが列全体を複製する（1 回きり。以降は所有が 1 つになる）
//! - 読み出しは常に連続領域をなめるので、スコア計算の速度が共有の前後で変わらない
//!
//! ## なぜブロックにしないのか
//!
//! 16 トークンごとにブロックへ切り分けると、追記時の複製がブロック 1 つ分で
//! 済む代わりに、読み出しが複数の確保領域を辿るようになる。実測ではこの
//! 走査がスコア計算を **1.36〜1.65 倍**遅くし（`chunks` 3.10µs・インデックス
//! 2.56µs・`row()` 6.44µs に対し連続 `Vec` 1.88µs、系列長 100 / `head_dim` 32、
//! 同一プロセス内 31 ラウンドの最小値）、デコード 1 ステップが 7〜10% 悪化した。
//! 複製はリクエストごとに 1 回だけなので、読み出しの費用を払う方が損である。

use std::fmt;
use std::sync::Arc;

/// 1 ヘッド分の K（または V）を保持する列。
///
/// 連続 `Vec<f32>` を `Arc` で包んだもの。[`Clone`] は浅く（`Arc` の複製）、
/// 追記時に [`Arc::make_mut`] が共有された列だけを複製する。
#[derive(Clone)]
pub struct KvColumn {
    /// `[capacity_tokens, head_dim]` の連続領域。有効なのは先頭 `len` トークン分。
    data: Arc<Vec<f32>>,
    head_dim: usize,
    /// キャッシュ済みトークン数。
    len: usize,
}

impl KvColumn {
    /// `head_dim` トークン分の f32 を持つ空の列を作る。
    pub fn new(head_dim: usize) -> Self {
        Self {
            data: Arc::new(Vec::new()),
            head_dim,
            len: 0,
        }
    }

    /// 1 トークンあたりの f32 要素数。
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// キャッシュ済みトークン数。
    pub fn len(&self) -> usize {
        self.len
    }

    /// キャッシュが空か。
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 確保済みのトークン数。
    ///
    /// 切り詰めたあとも確保は残る。プールでの再利用可否を測るのに使う。
    pub fn capacity(&self) -> usize {
        self.data.len() / self.head_dim
    }

    /// 保持している f32 要素数（K/V のバイト数の算出に使う）。
    pub fn floats(&self) -> usize {
        self.len * self.head_dim
    }

    /// 有効なトークン分の連続領域 `[len, head_dim]`。
    ///
    /// スコア計算など読み出しのホットループはこれを使う。行を 1 つずつ取り出す
    /// イテレータを経由すると最適化が止まるので使わないこと。
    pub fn as_slice(&self) -> &[f32] {
        &self.data[..self.len * self.head_dim]
    }

    /// 全トークンを 1 つの連続領域に書き出す。
    ///
    /// グラフの葉（`graph.leaf`）は所有権を取るので、ここでもらう。
    pub fn gather(&self) -> Vec<f32> {
        self.as_slice().to_vec()
    }

    /// 末尾にトークンを追記する。`data` は `head_dim` の倍数であること。
    ///
    /// 列が他の cache と共有されているときは、最初の 1 回だけ列全体を複製してから
    /// 書く（コピーオンライト）。それ以降は所有が 1 つになるので複製は起きない。
    pub fn extend_from_slice(&mut self, data: &[f32]) {
        debug_assert_eq!(data.len() % self.head_dim, 0);
        let offset = self.len * self.head_dim;
        let dst = Arc::make_mut(&mut self.data);
        if dst.len() < offset + data.len() {
            dst.resize(offset + data.len(), 0.0);
        }
        dst[offset..offset + data.len()].copy_from_slice(data);
        self.len += data.len() / self.head_dim;
    }

    /// 先頭 `tokens` トークンだけを残す。
    ///
    /// 確保領域は残す（以降の追記が再確保なしで済む）。
    pub fn truncate(&mut self, tokens: usize) {
        self.len = tokens.min(self.len);
    }

    /// 空にする。確保済みの領域は残す（プールでの再利用のため）。
    ///
    /// 残った領域に古いデータが入っていても、`len` が 0 なので読まれない。
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

impl PartialEq for KvColumn {
    fn eq(&self, other: &Self) -> bool {
        self.head_dim == other.head_dim
            && self.len == other.len
            && self.as_slice() == other.as_slice()
    }
}

impl fmt::Debug for KvColumn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvColumn")
            .field("tokens", &self.len)
            .field("head_dim", &self.head_dim)
            .field("capacity", &self.capacity())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(head_dim: usize, tokens: usize) -> KvColumn {
        let mut c = KvColumn::new(head_dim);
        let data: Vec<f32> = (0..tokens * head_dim).map(|i| i as f32).collect();
        c.extend_from_slice(&data);
        c
    }

    #[test]
    fn extend_and_slice_roundtrip() {
        let c = column(4, 40);
        assert_eq!(c.len(), 40);
        assert_eq!(c.floats(), 160);
        assert_eq!(c.capacity(), 40);
        assert_eq!(c.head_dim(), 4);
        assert_eq!(c.as_slice()[..4], [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(&c.as_slice()[156..160], &[156.0, 157.0, 158.0, 159.0]);
        assert_eq!(c.gather().len(), 160);
    }

    #[test]
    fn clone_shares_and_append_copies_once() {
        let a = column(4, 20);
        let mut b = a.clone();
        assert_eq!(a, b);

        // 共有中の追記は列全体を複製する。元は変わらない。
        b.extend_from_slice(&[100.0, 101.0, 102.0, 103.0]);
        assert_eq!(a.len(), 20);
        assert_eq!(b.len(), 21);
        assert_ne!(a, b);
        assert_eq!(&a.as_slice()[76..80], &[76.0, 77.0, 78.0, 79.0]);
        assert_eq!(&b.as_slice()[80..84], &[100.0, 101.0, 102.0, 103.0]);

        // 複製後は所有が 1 つになるので、2 回目の追記は in-place。
        let shared = b.clone();
        b.extend_from_slice(&[5.0, 5.0, 5.0, 5.0]);
        assert_eq!(b.len(), 22);
        assert_eq!(shared.len(), 21);
        assert_eq!(&b.as_slice()[84..88], &[5.0, 5.0, 5.0, 5.0]);
    }

    #[test]
    fn truncate_keeps_capacity_and_does_not_touch_shared() {
        let a = column(4, 40);
        let mut b = a.clone();
        b.truncate(20);
        assert_eq!(b.len(), 20);
        assert_eq!(b.capacity(), 40);
        assert_eq!(&b.as_slice()[76..80], &[76.0, 77.0, 78.0, 79.0]);
        assert_eq!(a.len(), 40);

        // 切り詰めたあとに追記しても、共有元には漏れない。
        b.extend_from_slice(&[9.0, 9.0, 9.0, 9.0]);
        assert_eq!(b.len(), 21);
        assert_eq!(a.len(), 40);
        assert_eq!(&a.as_slice()[80..84], &[80.0, 81.0, 82.0, 83.0]);

        b.truncate(100);
        assert_eq!(b.len(), 21);
        b.clear();
        assert_eq!(b.len(), 0);
        assert!(b.is_empty());
        assert_eq!(b.capacity(), 40); // 確保は残す
        assert_eq!(b.gather(), Vec::<f32>::new());
    }

    #[test]
    fn append_after_clear_overwrites_from_the_start() {
        let mut c = column(4, 20);
        c.clear();
        c.extend_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(c.len(), 1);
        assert_eq!(&c.as_slice()[..4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(c.gather(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn clone_of_empty_column_is_cheap_and_independent() {
        let a: KvColumn = KvColumn::new(4);
        let mut b = a.clone();
        b.extend_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(a.len(), 0);
        assert_eq!(b.len(), 1);
    }
}
