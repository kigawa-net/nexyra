//! # nexyra-checkpoint
//!
//! チェックポイントの保存と復旧。名前付き f32 テンソルの集合を
//! 独自のバイナリ形式で直列化し、[`Store`] へ保存・読み込みする。
//!
//! ## バイナリ形式（version 1、すべてリトルエンディアン）
//!
//! ```text
//! magic        8 byte   "NXYRCKPT"
//! version      u32      1
//! entry_count  u32      エントリ数
//! entry * entry_count:
//!   name_len   u32      名前のバイト数 (1..=MAX_NAME_LEN)
//!   name       bytes    UTF-8
//!   rank       u32      次元数 (0..=MAX_RANK、0 はスカラー)
//!   dims       u64 * rank
//!   elem_count u64      要素数 (= dims の積。スカラーは 1)
//!   data       f32 * elem_count  row-major
//! checksum     u32      先頭から checksum 直前までの CRC-32 (IEEE, 反転・多項式 0xEDB88320)
//! ```
//!
//! エントリは名前のバイト列順（`BTreeMap` 順）で書くため、同じ内容なら
//! 出力バイト列は常に同一。チェックサムは**破損検出用**で、暗号学的な
//! 改ざん耐性はない。
//!
//! 読み込み時は magic・version・件数・各長さ・要素数と dims の整合・
//! 残りバイト数・重複名・空名・UTF-8・チェックサム・末尾の余剰バイトを検証し、
//! 不正なら [`Error::InvalidArgument`] を返す。長さフィールドは確保の前に
//! 入力の残りバイト数と上限で検査するので、巨大な値でメモリを確保しない。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;

use nexyra_core::{Error, Result};
use nexyra_storage::Store;
use nexyra_tensor::{Shape, Tensor};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-checkpoint";

/// ファイル先頭の識別子。
pub const MAGIC: [u8; 8] = *b"NXYRCKPT";
/// 現在の形式バージョン。
pub const VERSION: u32 = 1;
/// 名前の最大バイト数。
pub const MAX_NAME_LEN: usize = 4096;
/// テンソルの最大次元数。
pub const MAX_RANK: usize = 16;

/// 1 エントリの最小バイト数（name_len + 名前 1 byte + rank + elem_count）。
const MIN_ENTRY_BYTES: usize = 4 + 1 + 4 + 8;

/// 名前付き f32 テンソルの集合。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Checkpoint {
    tensors: BTreeMap<String, Tensor>,
}

fn bad(msg: impl Into<String>) -> Error {
    Error::invalid_argument(format!("checkpoint: {}", msg.into()))
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *slot = c;
    }
    !bytes.iter().fold(!0u32, |c, &b| {
        table[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8)
    })
}

impl Checkpoint {
    /// 空のチェックポイント。
    pub fn new() -> Self {
        Self::default()
    }

    /// テンソルを追加する。同名があれば置き換えて古い値を返す。
    ///
    /// 名前が空、または [`MAX_NAME_LEN`] 超なら `Error::InvalidArgument`。
    pub fn insert(&mut self, name: impl Into<String>, tensor: Tensor) -> Result<Option<Tensor>> {
        let name = name.into();
        if name.is_empty() || name.len() > MAX_NAME_LEN {
            return Err(bad(format!("invalid tensor name length {}", name.len())));
        }
        if tensor.shape().rank() > MAX_RANK {
            return Err(bad(format!(
                "rank {} exceeds {MAX_RANK}",
                tensor.shape().rank()
            )));
        }
        Ok(self.tensors.insert(name, tensor))
    }

    /// 名前でテンソルを取得する。
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    /// テンソルを取り除いて返す。
    pub fn remove(&mut self, name: &str) -> Option<Tensor> {
        self.tensors.remove(name)
    }

    /// テンソル数。
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// テンソルが 1 つも無ければ `true`。
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// 名前を昇順で返す。
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// 上記の形式でバイト列にする。件数が `u32` を超えるなら `Error::Overflow`。
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let count = u32::try_from(self.tensors.len()).map_err(|_| Error::Overflow)?;
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        for (name, t) in &self.tensors {
            // insert で長さ・rank を検査済みなので u32 に収まる。
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            let dims = t.shape().dims();
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            let data = t.contiguous();
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            for v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        let sum = crc32(&out);
        out.extend_from_slice(&sum.to_le_bytes());
        Ok(out)
    }

    /// バイト列から復元する。不正・破損は `Error::InvalidArgument`。
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        const HEADER: usize = 8 + 4 + 4;
        if bytes.len() < HEADER + 4 {
            return Err(bad("too short"));
        }
        let (body, tail) = bytes.split_at(bytes.len() - 4);
        if bytes[..8] != MAGIC {
            return Err(bad("bad magic"));
        }
        let mut r = Reader { buf: body, pos: 8 };
        let version = r.u32()?;
        if version != VERSION {
            return Err(bad(format!("unsupported version {version}")));
        }
        let stored = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
        if crc32(body) != stored {
            return Err(bad("checksum mismatch"));
        }
        let count = r.u32()? as usize;
        if count > r.remaining() / MIN_ENTRY_BYTES {
            return Err(bad(format!("entry count {count} exceeds data size")));
        }
        let mut tensors = BTreeMap::new();
        for _ in 0..count {
            let name_len = r.u32()? as usize;
            if name_len == 0 || name_len > MAX_NAME_LEN {
                return Err(bad(format!("invalid name length {name_len}")));
            }
            let name = std::str::from_utf8(r.take(name_len)?)
                .map_err(|_| bad("name is not UTF-8"))?
                .to_string();
            let rank = r.u32()? as usize;
            if rank > MAX_RANK {
                return Err(bad(format!("rank {rank} exceeds {MAX_RANK}")));
            }
            let mut dims = Vec::with_capacity(rank);
            let mut product: u64 = 1;
            for _ in 0..rank {
                let d = r.u64()?;
                product = product
                    .checked_mul(d)
                    .ok_or_else(|| bad("element count overflow"))?;
                dims.push(usize::try_from(d).map_err(|_| bad("dimension too large"))?);
            }
            let elem_count = r.u64()?;
            if elem_count != product {
                return Err(bad(format!(
                    "elem_count {elem_count} does not match dims product {product}"
                )));
            }
            let n = usize::try_from(elem_count).map_err(|_| bad("too many elements"))?;
            let nbytes = n.checked_mul(4).ok_or_else(|| bad("data size overflow"))?;
            let raw = r.take(nbytes)?; // 残りバイト数を超えていればここで失敗
            let data: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let shape = Shape::new(dims)?;
            let tensor = Tensor::from_vec(shape, data)?;
            if tensors.insert(name.clone(), tensor).is_some() {
                return Err(bad(format!("duplicate tensor name {name:?}")));
            }
        }
        if r.remaining() != 0 {
            return Err(bad("trailing bytes after last entry"));
        }
        Ok(Self { tensors })
    }

    /// `store` の `key` に保存する。
    pub fn save<S: Store + ?Sized>(&self, store: &S, key: &str) -> Result<()> {
        store.put(key, &self.to_bytes()?)
    }

    /// `store` の `key` から読み込む。
    ///
    /// key が存在しない場合、`must_exist` が `true` なら `Error::Io`、
    /// `false` なら `Ok(None)`。内容が不正なら常にエラー。
    pub fn load<S: Store + ?Sized>(store: &S, key: &str, must_exist: bool) -> Result<Option<Self>> {
        match store.get(key)? {
            Some(bytes) => Self::from_bytes(&bytes).map(Some),
            None if must_exist => Err(Error::io(format!("checkpoint {key:?} not found"))),
            None => Ok(None),
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(bad("unexpected end of data"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexyra_storage::LocalStore;
    use std::collections::HashMap;
    use std::sync::Mutex;

    fn t(dims: &[usize], data: &[f32]) -> Tensor {
        Tensor::from_slice(Shape::new(dims.to_vec()).unwrap(), data).unwrap()
    }

    #[derive(Default)]
    struct MemStore(Mutex<HashMap<String, Vec<u8>>>);

    impl Store for MemStore {
        fn put(&self, key: &str, bytes: &[u8]) -> Result<()> {
            self.0.lock().unwrap().insert(key.into(), bytes.to_vec());
            Ok(())
        }
        fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
            Ok(self.0.lock().unwrap().get(key).cloned())
        }
        fn remove(&self, key: &str) -> Result<bool> {
            Ok(self.0.lock().unwrap().remove(key).is_some())
        }
        fn list(&self, _prefix: &str) -> Result<Vec<String>> {
            Ok(Vec::new())
        }
    }

    fn sample() -> Checkpoint {
        let mut c = Checkpoint::new();
        c.insert("w", t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .unwrap();
        c.insert("b", t(&[3], &[0.5, -0.5, f32::INFINITY])).unwrap();
        c.insert("scalar", t(&[], &[42.0])).unwrap();
        c.insert("重み/層1", t(&[1, 1], &[-0.0])).unwrap();
        c.insert("empty", t(&[0, 4], &[])).unwrap();
        c
    }

    /// 検証を通すためチェックサムを付け直す手書きエンコーダ。
    fn seal(mut body: Vec<u8>) -> Vec<u8> {
        let s = crc32(&body);
        body.extend_from_slice(&s.to_le_bytes());
        body
    }

    fn entry(name: &str, v: f32) -> Vec<u8> {
        let mut e = Vec::new();
        e.extend_from_slice(&(name.len() as u32).to_le_bytes());
        e.extend_from_slice(name.as_bytes());
        e.extend_from_slice(&0u32.to_le_bytes());
        e.extend_from_slice(&1u64.to_le_bytes());
        e.extend_from_slice(&v.to_le_bytes());
        e
    }

    fn header(version: u32, count: u32) -> Vec<u8> {
        let mut h = MAGIC.to_vec();
        h.extend_from_slice(&version.to_le_bytes());
        h.extend_from_slice(&count.to_le_bytes());
        h
    }

    #[test]
    fn crc32_known_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn empty_roundtrip() {
        let c = Checkpoint::new();
        let back = Checkpoint::from_bytes(&c.to_bytes().unwrap()).unwrap();
        assert!(back.is_empty());
        assert_eq!(back, c);
    }

    #[test]
    fn multi_tensor_roundtrip() {
        let c = sample();
        let back = Checkpoint::from_bytes(&c.to_bytes().unwrap()).unwrap();
        assert_eq!(back.len(), 5);
        assert_eq!(back.get("scalar").unwrap().shape().rank(), 0);
        assert_eq!(back.get("scalar").unwrap().to_vec(), [42.0]);
        assert_eq!(
            back.get("重み/層1").unwrap().to_vec()[0].to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(back.get("empty").unwrap().shape().dims(), &[0, 4]);
        assert_eq!(back, c);
    }

    #[test]
    fn non_contiguous_tensor_is_saved_logically() {
        let tr = t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .transpose(0, 1)
            .unwrap();
        let mut c = Checkpoint::new();
        c.insert("t", tr).unwrap();
        let back = Checkpoint::from_bytes(&c.to_bytes().unwrap()).unwrap();
        assert_eq!(back.get("t").unwrap().shape().dims(), &[3, 2]);
        assert_eq!(
            back.get("t").unwrap().to_vec(),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn bytes_are_deterministic() {
        let a = sample();
        let mut b = Checkpoint::new();
        for n in ["empty", "重み/層1", "scalar", "b", "w"] {
            b.insert(n, a.get(n).unwrap().clone()).unwrap();
        }
        assert_eq!(a.to_bytes().unwrap(), b.to_bytes().unwrap());
        assert_eq!(a.to_bytes().unwrap(), a.to_bytes().unwrap());
    }

    #[test]
    fn any_single_byte_corruption_is_rejected() {
        let bytes = sample().to_bytes().unwrap();
        for i in 0..bytes.len() {
            let mut m = bytes.clone();
            m[i] ^= 0x01;
            assert!(
                matches!(
                    Checkpoint::from_bytes(&m),
                    Err(Error::InvalidArgument { .. })
                ),
                "byte {i}"
            );
        }
    }

    #[test]
    fn truncation_is_rejected() {
        let bytes = sample().to_bytes().unwrap();
        for n in 0..bytes.len() {
            assert!(Checkpoint::from_bytes(&bytes[..n]).is_err(), "len {n}");
        }
    }

    #[test]
    fn bad_magic_and_version() {
        let mut h = header(1, 0);
        h[0] = b'X';
        assert!(Checkpoint::from_bytes(&seal(h)).is_err());
        let err = Checkpoint::from_bytes(&seal(header(2, 0))).unwrap_err();
        assert!(err.to_string().contains("version"));
        assert!(Checkpoint::from_bytes(&seal(header(1, 0))).is_ok());
    }

    #[test]
    fn duplicate_and_empty_names_rejected() {
        let mut b = header(1, 2);
        b.extend(entry("a", 1.0));
        b.extend(entry("a", 2.0));
        let err = Checkpoint::from_bytes(&seal(b)).unwrap_err();
        assert!(err.to_string().contains("duplicate"));

        let mut b = header(1, 1);
        b.extend(entry("", 1.0));
        assert!(Checkpoint::from_bytes(&seal(b)).is_err());

        assert!(Checkpoint::new().insert("", t(&[], &[1.0])).is_err());
    }

    #[test]
    fn inconsistent_lengths_rejected() {
        // 巨大な件数・巨大な elem_count でも確保せずに拒否する。
        assert!(Checkpoint::from_bytes(&seal(header(1, u32::MAX))).is_err());

        let mut b = header(1, 1);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.push(b'a');
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(Checkpoint::from_bytes(&seal(b)).is_err());

        // dims の積と elem_count の不一致。
        let mut b = header(1, 1);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.push(b'a');
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        b.extend_from_slice(&[0u8; 12]);
        assert!(Checkpoint::from_bytes(&seal(b)).is_err());

        // 末尾の余剰バイト。
        let mut b = header(1, 0);
        b.push(0);
        assert!(Checkpoint::from_bytes(&seal(b)).is_err());
    }

    #[test]
    fn save_load_via_stores() {
        let c = sample();
        let mem = MemStore::default();
        c.save(&mem, "m").unwrap();
        assert_eq!(Checkpoint::load(&mem, "m", true).unwrap().unwrap(), c);

        let dir = std::env::temp_dir().join(format!("nexyra-ckpt-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let local = LocalStore::new(&dir);
        c.save(&local, "run1/step-10.nxyr").unwrap();
        assert_eq!(
            Checkpoint::load(&local, "run1/step-10.nxyr", true)
                .unwrap()
                .unwrap(),
            c
        );
        // 破損ファイルは must_exist に関わらずエラー。
        local.put("run1/broken", b"garbage").unwrap();
        assert!(Checkpoint::load(&local, "run1/broken", false).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_key() {
        let mem = MemStore::default();
        assert_eq!(Checkpoint::load(&mem, "none", false).unwrap(), None);
        assert!(matches!(
            Checkpoint::load(&mem, "none", true),
            Err(Error::Io { .. })
        ));
    }

    #[test]
    fn insert_get_remove_names() {
        let mut c = Checkpoint::new();
        assert!(c.insert("b", t(&[1], &[1.0])).unwrap().is_none());
        c.insert("a", t(&[1], &[2.0])).unwrap();
        assert!(c.insert("a", t(&[1], &[3.0])).unwrap().is_some());
        assert_eq!(c.names().collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(c.remove("a").unwrap().to_vec(), [3.0]);
        assert!(c.get("a").is_none());
        assert_eq!(c.len(), 1);
    }
}
