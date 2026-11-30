//! # nexyra-memory
//!
//! アロケータ・メモリプール・デバイスメモリ管理。
//!
//! Phase 1 では `Vec<u8>` を土台にしたホスト側アロケータ [`HostAllocator`] と、
//! その共通インターフェース [`Allocator`] を提供する。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use nexyra_core::{Error, Result};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-memory";

static NEXT_ALLOCATOR_ID: AtomicU64 = AtomicU64::new(1);

/// アロケータが払い出したメモリ領域のハンドル。
///
/// 値そのものはアドレスではなく、確保元アロケータ内のオフセットを表す。
/// 作成できるのはアロケータのみで、`Clone` はできない（解放は 1 回だけ）。
#[derive(Debug, PartialEq, Eq)]
pub struct Block {
    allocator_id: u64,
    offset: usize,
    size: usize,
    align: usize,
}

impl Block {
    /// 確保元アロケータの領域先頭からのバイトオフセット。
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// 要求されたバイト数。
    pub fn size(&self) -> usize {
        self.size
    }

    /// 要求されたアラインメント（バイト、2 のべき乗）。`offset` はこの倍数。
    pub fn align(&self) -> usize {
        self.align
    }
}

/// アロケータの使用状況。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AllocStats {
    /// アロケータが管理する総バイト数。
    pub capacity_bytes: usize,
    /// 現在使用中のバイト数（確保時に要求されたサイズの合計）。
    pub in_use_bytes: usize,
    /// `in_use_bytes` の過去最大値。
    pub peak_bytes: usize,
    /// 成功した確保の累計回数。
    pub alloc_count: u64,
    /// 成功した解放の累計回数。
    pub free_count: u64,
}

/// メモリ確保の共通インターフェース。
pub trait Allocator {
    /// `size` バイトを `align` バイト境界で確保する。
    ///
    /// `size` は 1 以上、`align` は 2 のべき乗でなければならない。
    fn alloc(&mut self, size: usize, align: usize) -> Result<Block>;

    /// ブロックを返却する。二重解放や他アロケータのブロックはエラーになる。
    fn free(&mut self, block: Block) -> Result<()>;

    /// 現在の統計を返す。
    fn stats(&self) -> AllocStats;
}

/// `Vec<u8>` を土台にした固定容量のホストアロケータ。
///
/// free-list（オフセット順・隣接領域は結合）から first-fit で確保する。
#[derive(Debug)]
pub struct HostAllocator {
    id: u64,
    storage: Vec<u8>,
    /// 空き領域 `(offset, len)`。offset 昇順で、隣接するものは結合済み。
    free_list: Vec<(usize, usize)>,
    /// 使用中のブロック `offset -> (size, align)`。
    live: BTreeMap<usize, (usize, usize)>,
    stats: AllocStats,
}

impl HostAllocator {
    /// `capacity` バイトをゼロ初期化して管理するアロケータを作る。
    pub fn new(capacity: usize) -> Self {
        Self {
            id: NEXT_ALLOCATOR_ID.fetch_add(1, Ordering::Relaxed),
            storage: vec![0; capacity],
            free_list: if capacity > 0 {
                vec![(0, capacity)]
            } else {
                Vec::new()
            },
            live: BTreeMap::new(),
            stats: AllocStats {
                capacity_bytes: capacity,
                ..AllocStats::default()
            },
        }
    }

    fn check_owned(&self, block: &Block) -> Result<()> {
        if block.allocator_id != self.id {
            return Err(Error::invalid_argument(
                "block belongs to another allocator",
            ));
        }
        match self.live.get(&block.offset) {
            Some(&(size, align)) if size == block.size && align == block.align => Ok(()),
            _ => Err(Error::invalid_argument("block is not live (double free?)")),
        }
    }

    /// ブロックが指すバイト列を読み取る。
    ///
    /// 他アロケータのブロックや解放済みブロックはエラー。
    pub fn bytes(&self, block: &Block) -> Result<&[u8]> {
        self.check_owned(block)?;
        Ok(&self.storage[block.offset..block.offset + block.size])
    }

    /// ブロックが指すバイト列を書き込み可能な形で取得する。
    ///
    /// 他アロケータのブロックや解放済みブロックはエラー。
    pub fn bytes_mut(&mut self, block: &Block) -> Result<&mut [u8]> {
        self.check_owned(block)?;
        Ok(&mut self.storage[block.offset..block.offset + block.size])
    }
}

impl Allocator for HostAllocator {
    fn alloc(&mut self, size: usize, align: usize) -> Result<Block> {
        if size == 0 {
            return Err(Error::invalid_argument("zero-sized allocation"));
        }
        if !align.is_power_of_two() {
            return Err(Error::invalid_argument("alignment must be a power of two"));
        }
        let mut found = None;
        for (i, &(start, len)) in self.free_list.iter().enumerate() {
            let end = start + len;
            let aligned = match start.checked_next_multiple_of(align) {
                Some(a) => a,
                None => continue,
            };
            if aligned.checked_add(size).is_some_and(|e| e <= end) {
                found = Some((i, start, end, aligned));
                break;
            }
        }
        let Some((i, start, end, aligned)) = found else {
            return Err(Error::OutOfMemory { requested: size });
        };
        let tail = aligned + size;
        // 先頭の余白と末尾の余りを空き領域として残す。
        let mut replacement = Vec::with_capacity(2);
        if aligned > start {
            replacement.push((start, aligned - start));
        }
        if end > tail {
            replacement.push((tail, end - tail));
        }
        self.free_list.splice(i..=i, replacement);

        self.live.insert(aligned, (size, align));
        self.stats.in_use_bytes += size;
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.stats.in_use_bytes);
        self.stats.alloc_count += 1;
        Ok(Block {
            allocator_id: self.id,
            offset: aligned,
            size,
            align,
        })
    }

    fn free(&mut self, block: Block) -> Result<()> {
        self.check_owned(&block)?;
        self.live.remove(&block.offset);
        let pos = self
            .free_list
            .partition_point(|&(start, _)| start < block.offset);
        self.free_list.insert(pos, (block.offset, block.size));
        // 後続 → 先行の順で隣接領域を結合する。
        if pos + 1 < self.free_list.len() {
            let (s, l) = self.free_list[pos];
            if s + l == self.free_list[pos + 1].0 {
                self.free_list[pos].1 += self.free_list[pos + 1].1;
                self.free_list.remove(pos + 1);
            }
        }
        if pos > 0 {
            let (ps, pl) = self.free_list[pos - 1];
            if ps + pl == self.free_list[pos].0 {
                self.free_list[pos - 1].1 += self.free_list[pos].1;
                self.free_list.remove(pos);
            }
        }
        self.stats.in_use_bytes -= block.size;
        self.stats.free_count += 1;
        Ok(())
    }

    fn stats(&self) -> AllocStats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_free_reuses_space() {
        let mut a = HostAllocator::new(64);
        let b1 = a.alloc(32, 1).unwrap();
        let off = b1.offset();
        a.free(b1).unwrap();
        let b2 = a.alloc(32, 1).unwrap();
        assert_eq!(b2.offset(), off);
        // 全体を使い切れる（結合されている）
        let b3 = a.alloc(32, 1).unwrap();
        assert!(a.alloc(1, 1).is_err());
        a.free(b2).unwrap();
        a.free(b3).unwrap();
        let whole = a.alloc(64, 1).unwrap();
        assert_eq!(whole.offset(), 0);
    }

    #[test]
    fn coalesces_in_any_free_order() {
        let mut a = HostAllocator::new(30);
        let x = a.alloc(10, 1).unwrap();
        let y = a.alloc(10, 1).unwrap();
        let z = a.alloc(10, 1).unwrap();
        a.free(y).unwrap();
        a.free(z).unwrap();
        a.free(x).unwrap();
        assert!(a.alloc(30, 1).is_ok());
    }

    #[test]
    fn alignment_respected_and_validated() {
        let mut a = HostAllocator::new(256);
        let _p = a.alloc(3, 1).unwrap();
        let b = a.alloc(8, 64).unwrap();
        assert_eq!(b.offset() % 64, 0);
        assert_eq!(b.align(), 64);
        assert!(a.alloc(8, 0).is_err());
        assert!(a.alloc(8, 3).is_err());
        assert!(a.alloc(0, 8).is_err());
        // 余白は再利用できる
        let c = a.alloc(10, 1).unwrap();
        assert_eq!(c.offset(), 3);
    }

    #[test]
    fn double_free_rejected() {
        let mut a = HostAllocator::new(16);
        let b = a.alloc(8, 1).unwrap();
        let forged = Block {
            allocator_id: b.allocator_id,
            offset: b.offset,
            size: b.size,
            align: b.align,
        };
        a.free(b).unwrap();
        assert!(a.free(forged).is_err());
        assert_eq!(a.stats().free_count, 1);
    }

    #[test]
    fn foreign_block_rejected() {
        let mut a = HostAllocator::new(16);
        let mut other = HostAllocator::new(16);
        let b = other.alloc(8, 1).unwrap();
        let _mine = a.alloc(8, 1).unwrap(); // 同じ offset の live があっても拒否
        assert!(a.free(b).is_err());
        assert_eq!(a.stats().in_use_bytes, 8);
    }

    #[test]
    fn stats_track_in_use_and_peak() {
        let mut a = HostAllocator::new(100);
        let b1 = a.alloc(40, 1).unwrap();
        let b2 = a.alloc(30, 1).unwrap();
        assert_eq!(a.stats().in_use_bytes, 70);
        a.free(b1).unwrap();
        let s = a.stats();
        assert_eq!((s.in_use_bytes, s.peak_bytes), (30, 70));
        a.free(b2).unwrap();
        let s = a.stats();
        assert_eq!((s.in_use_bytes, s.peak_bytes), (0, 70));
        assert_eq!((s.alloc_count, s.free_count, s.capacity_bytes), (2, 2, 100));
    }

    #[test]
    fn bytes_access_is_checked() {
        let mut a = HostAllocator::new(16);
        let b = a.alloc(4, 4).unwrap();
        a.bytes_mut(&b).unwrap().copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(a.bytes(&b).unwrap(), &[1, 2, 3, 4]);
    }

    #[test]
    fn out_of_memory_is_error() {
        let mut a = HostAllocator::new(8);
        assert!(a.alloc(9, 1).is_err());
        assert!(HostAllocator::new(0).alloc(1, 1).is_err());
    }
}
