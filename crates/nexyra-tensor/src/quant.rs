//! 対称量子化（INT8 / INT4）。
//!
//! 重みや活性を整数グリッドに丸め、テンソルごとの 1 本のスケールで復元する。
//! 量子化は `x / scale` を整数に丸めたもの、復元は `q * scale`。

use nexyra_core::{Error, Result};

/// INT8 に対称量子化した列。
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedI8 {
    /// 量子化値（-127..=127）。
    pub data: Vec<i8>,
    /// 復元用スケール。
    pub scale: f32,
}

impl QuantizedI8 {
    /// 量子化できる最大の絶対値。
    pub const QMAX: f32 = 127.0;

    /// `values` を対称量子化する。空ならエラー、非有限値もエラー。
    pub fn quantize(values: &[f32]) -> Result<Self> {
        let scale = symmetric_scale(values, Self::QMAX)?;
        let mut data = Vec::with_capacity(values.len());
        for &v in values {
            data.push((v / scale).round().clamp(-Self::QMAX, Self::QMAX) as i8);
        }
        Ok(Self { data, scale })
    }

    /// 要素数。
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// 空か。
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// 復元した `f32` 列。
    pub fn dequantize(&self) -> Vec<f32> {
        self.data.iter().map(|&q| q as f32 * self.scale).collect()
    }
}

/// INT4 に対称量子化した列（2 値パック）。
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedI4 {
    /// 4bit 値のパック。下位ニブルが先、上位ニブルが次の要素。
    pub data: Vec<u8>,
    /// 復元用スケール。
    pub scale: f32,
    /// 元の要素数。
    pub len: usize,
}

impl QuantizedI4 {
    /// 量子化できる最大の絶対値。
    pub const QMAX: f32 = 7.0;

    /// `values` を対称量子化してパックする。
    pub fn quantize(values: &[f32]) -> Result<Self> {
        let scale = symmetric_scale(values, Self::QMAX)?;
        let mut data = vec![0u8; values.len().div_ceil(2)];
        for (i, &v) in values.iter().enumerate() {
            let q = (v / scale).round().clamp(-Self::QMAX, Self::QMAX) as i8 as u8 & 0x0f;
            data[i / 2] |= q << ((i % 2) * 4);
        }
        Ok(Self {
            data,
            scale,
            len: values.len(),
        })
    }

    /// 要素数。
    pub fn len(&self) -> usize {
        self.len
    }

    /// 空か。
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 復元した `f32` 列。パック長が要素数と合わなければエラー。
    pub fn dequantize(&self) -> Result<Vec<f32>> {
        if self.data.len() != self.len.div_ceil(2) {
            return Err(Error::invalid_argument(format!(
                "quant: i4 data length {} does not match len {}",
                self.data.len(),
                self.len
            )));
        }
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            let nibble = (self.data[i / 2] >> ((i % 2) * 4)) & 0x0f;
            // 4bit の符号付きへ符号拡張する。
            let q = ((nibble << 4) as i8) >> 4;
            out.push(q as f32 * self.scale);
        }
        Ok(out)
    }
}

/// 対称量子化のスケール。全ゼロなら 1.0 を返す。
fn symmetric_scale(values: &[f32], qmax: f32) -> Result<f32> {
    let mut max_abs = 0.0f32;
    for &v in values {
        if !v.is_finite() {
            return Err(Error::invalid_argument("quant: value must be finite"));
        }
        max_abs = max_abs.max(v.abs());
    }
    let scale = max_abs / qmax;
    Ok(if scale == 0.0 { 1.0 } else { scale })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i8_roundtrip_within_half_scale() {
        let values = [-1.0f32, -0.3, 0.0, 0.25, 0.9, 1.0];
        let q = QuantizedI8::quantize(&values).unwrap();
        assert!((q.scale - 1.0 / 127.0).abs() < 1e-9);
        assert_eq!(q.len(), values.len());
        assert!(!q.is_empty());
        let back = q.dequantize();
        for (a, b) in values.iter().zip(back.iter()) {
            assert!((a - b).abs() <= q.scale / 2.0, "{a} vs {b}");
        }
        assert_eq!(*q.data.iter().max().unwrap(), 127);
        assert_eq!(*q.data.iter().min().unwrap(), -127);
    }

    #[test]
    fn i8_zero_tensor_uses_unit_scale() {
        let q = QuantizedI8::quantize(&[0.0; 4]).unwrap();
        assert_eq!(q.scale, 1.0);
        assert!(q.data.iter().all(|&v| v == 0));
        assert_eq!(q.dequantize(), vec![0.0; 4]);
    }

    #[test]
    fn i4_packs_and_sign_extends() {
        let values = [-1.0f32, -0.5, 0.0, 0.5, 1.0];
        let q = QuantizedI4::quantize(&values).unwrap();
        assert!((q.scale - 1.0 / 7.0).abs() < 1e-9);
        assert_eq!(q.len(), 5);
        assert_eq!(q.data.len(), 3);
        // -7 -> 0x9, -3/-4 -> 0xd/0xc
        assert_eq!(q.data[0] & 0x0f, 0x09);
        let back = q.dequantize().unwrap();
        assert_eq!(back.len(), 5);
        for (a, b) in values.iter().zip(back.iter()) {
            assert!((a - b).abs() <= q.scale / 2.0, "{a} vs {b}");
        }
        assert!((back[0] + 1.0).abs() < 1e-6);
        assert!((back[4] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn i4_zero_tensor_uses_unit_scale() {
        let q = QuantizedI4::quantize(&[0.0; 3]).unwrap();
        assert_eq!(q.scale, 1.0);
        assert!(!q.is_empty());
        assert_eq!(q.data, vec![0u8; 2]);
        assert_eq!(q.dequantize().unwrap(), vec![0.0; 3]);
    }

    #[test]
    fn rejects_non_finite_values() {
        assert!(QuantizedI8::quantize(&[1.0, f32::NAN]).is_err());
        assert!(QuantizedI8::quantize(&[f32::INFINITY]).is_err());
        assert!(QuantizedI4::quantize(&[f32::NEG_INFINITY]).is_err());
    }

    #[test]
    fn i4_rejects_bad_packed_length() {
        let q = QuantizedI4 {
            data: vec![0u8; 1],
            scale: 1.0,
            len: 4,
        };
        assert!(q.dequantize().is_err());
    }
}
