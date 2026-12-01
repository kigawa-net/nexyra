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

    /// 与えたスケールで量子化する（キャリブレーション結果を使うとき）。
    ///
    /// 値は `±QMAX` に飽和する。非有限値はエラー。
    pub fn quantize_with_scale(values: &[f32], scale: f32) -> Result<Self> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::invalid_argument(
                "quant: scale must be finite and greater than 0",
            ));
        }
        let mut data = Vec::with_capacity(values.len());
        for &v in values {
            if !v.is_finite() {
                return Err(Error::invalid_argument("quant: value must be finite"));
            }
            data.push((v / scale).round().clamp(-Self::QMAX, Self::QMAX) as i8);
        }
        Ok(Self { data, scale })
    }

    /// 重みのみ量子化した行列積。
    ///
    /// `self` は `[rows, cols]` 行優先の重み、`x` は `[tokens, cols]`、
    /// `out` は `[tokens, rows]`。積和は `f32` で行い、最後にスケールを掛ける。
    pub fn matmul(
        &self,
        x: &[f32],
        out: &mut [f32],
        tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        check_matmul(x.len(), out.len(), self.len(), tokens, rows, cols)?;
        for t in 0..tokens {
            let xrow = &x[t * cols..(t + 1) * cols];
            for r in 0..rows {
                let wrow = &self.data[r * cols..(r + 1) * cols];
                let mut acc = 0.0f32;
                for (xv, &q) in xrow.iter().zip(wrow.iter()) {
                    acc += xv * f32::from(q);
                }
                out[t * rows + r] = acc * self.scale;
            }
        }
        Ok(())
    }

    /// 整数どうしの行列積。`x` は `[tokens, cols]` の INT8 活性で、結果は i32 累積。
    ///
    /// `out` は `[tokens, rows]`。スケールは掛けない。
    pub fn matmul_i8(
        &self,
        x: &[i8],
        out: &mut [i32],
        tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        check_matmul(x.len(), out.len(), self.len(), tokens, rows, cols)?;
        for t in 0..tokens {
            let xrow = &x[t * cols..(t + 1) * cols];
            for r in 0..rows {
                let wrow = &self.data[r * cols..(r + 1) * cols];
                let mut acc = 0i32;
                for (&a, &b) in xrow.iter().zip(wrow.iter()) {
                    acc += i32::from(a) * i32::from(b);
                }
                out[t * rows + r] = acc;
            }
        }
        Ok(())
    }

    /// 量子化した活性と重みの行列積（INT8 × INT8 → i32 → f32）。
    ///
    /// `x` は `[tokens, cols]`、`out` は `[tokens, rows]`。行ごとの活性スケールと
    /// 重みスケールを掛けて復元する。
    pub fn matmul_activations(
        &self,
        x: &QuantizedRows,
        out: &mut [f32],
        tokens: usize,
        rows: usize,
    ) -> Result<()> {
        let cols = x.cols;
        if x.rows() != tokens || x.data.len() != tokens * cols {
            return Err(Error::shape(format!(
                "quant: activations have {} rows x {cols}, expected {tokens}",
                x.rows()
            )));
        }
        check_matmul(x.data.len(), out.len(), self.len(), tokens, rows, cols)?;
        let mut acc = vec![0i32; tokens * rows];
        self.matmul_i8(&x.data, &mut acc, tokens, rows, cols)?;
        for t in 0..tokens {
            let scale = x.scales[t] * self.scale;
            for r in 0..rows {
                out[t * rows + r] = acc[t * rows + r] as f32 * scale;
            }
        }
        Ok(())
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
            out.push(f32::from(unpack_i4(&self.data, i)) * self.scale);
        }
        Ok(out)
    }

    /// 重みのみ量子化した行列積（[`QuantizedI8::matmul`] と同じ形）。
    pub fn matmul(
        &self,
        x: &[f32],
        out: &mut [f32],
        tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        if self.data.len() != self.len.div_ceil(2) {
            return Err(Error::invalid_argument(format!(
                "quant: i4 data length {} does not match len {}",
                self.data.len(),
                self.len
            )));
        }
        check_matmul(x.len(), out.len(), self.len, tokens, rows, cols)?;
        for t in 0..tokens {
            let xrow = &x[t * cols..(t + 1) * cols];
            for r in 0..rows {
                let mut acc = 0.0f32;
                for (c, xv) in xrow.iter().enumerate() {
                    acc += xv * f32::from(unpack_i4(&self.data, r * cols + c));
                }
                out[t * rows + r] = acc * self.scale;
            }
        }
        Ok(())
    }

    /// 量子化した活性と INT4 重みの行列積（INT8 × INT4 → i32 → f32）。
    ///
    /// 引数と形は [`QuantizedI8::matmul_activations`] と同じ。
    pub fn matmul_activations(
        &self,
        x: &QuantizedRows,
        out: &mut [f32],
        tokens: usize,
        rows: usize,
    ) -> Result<()> {
        let cols = x.cols;
        if x.rows() != tokens || x.data.len() != tokens * cols {
            return Err(Error::shape(format!(
                "quant: activations have {} rows x {cols}, expected {tokens}",
                x.rows()
            )));
        }
        if self.data.len() != self.len.div_ceil(2) {
            return Err(Error::invalid_argument(format!(
                "quant: i4 data length {} does not match len {}",
                self.data.len(),
                self.len
            )));
        }
        check_matmul(x.data.len(), out.len(), self.len, tokens, rows, cols)?;
        for t in 0..tokens {
            let xrow = &x.data[t * cols..(t + 1) * cols];
            let scale = x.scales[t] * self.scale;
            for r in 0..rows {
                let mut acc = 0i32;
                for (c, &a) in xrow.iter().enumerate() {
                    acc += i32::from(a) * i32::from(unpack_i4(&self.data, r * cols + c));
                }
                out[t * rows + r] = acc as f32 * scale;
            }
        }
        Ok(())
    }
}

/// 行ごとのスケールを持つ INT8 活性。
///
/// 活性は行（トークン）ごとに値域が違うため、行単位でスケールを持つ。
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedRows {
    /// 量子化値（行優先）。
    pub data: Vec<i8>,
    /// 行ごとの復元スケール。
    pub scales: Vec<f32>,
    /// 行あたりの要素数。
    pub cols: usize,
}

impl QuantizedRows {
    /// `x[rows, cols]` を行ごとに対称量子化する。
    pub fn quantize(x: &[f32], rows: usize, cols: usize) -> Result<Self> {
        Self::quantize_with(x, rows, cols, |row| symmetric_scale(row, QuantizedI8::QMAX))
    }

    /// 行ごとに分位点でキャリブレーションして量子化する。
    ///
    /// `percentile` は `0.0 < p <= 100.0`。外れ値は `±127` に飽和する。
    pub fn quantize_calibrated(
        x: &[f32],
        rows: usize,
        cols: usize,
        percentile: f32,
    ) -> Result<Self> {
        Self::quantize_with(x, rows, cols, |row| {
            calibrate_scale(row, QuantizedI8::QMAX, percentile)
        })
    }

    fn quantize_with(
        x: &[f32],
        rows: usize,
        cols: usize,
        scale_of: impl Fn(&[f32]) -> Result<f32>,
    ) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(Error::invalid_argument(
                "quant: rows and cols must be greater than 0",
            ));
        }
        if x.len() != rows * cols {
            return Err(Error::shape(format!(
                "quant: input has {} values, expected {} for {rows}x{cols}",
                x.len(),
                rows * cols
            )));
        }
        let mut data = Vec::with_capacity(x.len());
        let mut scales = Vec::with_capacity(rows);
        for row in x.chunks(cols) {
            let scale = scale_of(row)?;
            scales.push(scale);
            for &v in row {
                data.push((v / scale).round().clamp(-127.0, 127.0) as i8);
            }
        }
        Ok(Self { data, scales, cols })
    }

    /// 行数。
    pub fn rows(&self) -> usize {
        self.scales.len()
    }

    /// 復元した `f32` 列（行優先）。
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.data.len());
        for (row, chunk) in self.data.chunks(self.cols).enumerate() {
            let scale = self.scales[row];
            for &q in chunk {
                out.push(f32::from(q) * scale);
            }
        }
        out
    }
}

/// 分位点で外れ値を切り捨てる量子化スケール（キャリブレーション）。
///
/// 絶対値の `percentile` 分位点を `qmax` で割った値を返す。全ゼロなら 1.0。
/// `percentile` は `0.0 < p <= 100.0`。
pub fn calibrate_scale(values: &[f32], qmax: f32, percentile: f32) -> Result<f32> {
    if !qmax.is_finite() || qmax <= 0.0 {
        return Err(Error::invalid_argument(
            "quant: qmax must be finite and greater than 0",
        ));
    }
    if !(percentile > 0.0 && percentile <= 100.0) {
        return Err(Error::invalid_argument(
            "quant: percentile must be in (0, 100]",
        ));
    }
    if values.is_empty() {
        return Err(Error::invalid_argument("quant: values must not be empty"));
    }
    let mut abs: Vec<f32> = Vec::with_capacity(values.len());
    for &v in values {
        if !v.is_finite() {
            return Err(Error::invalid_argument("quant: value must be finite"));
        }
        abs.push(v.abs());
    }
    abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = abs.len();
    let idx = ((n as f32) * percentile / 100.0).ceil() as usize;
    let cut = abs[idx.saturating_sub(1).min(n - 1)];
    let scale = cut / qmax;
    Ok(if scale == 0.0 { 1.0 } else { scale })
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

/// パック済みの `index` 番目の 4bit 値を符号付きで取り出す。
fn unpack_i4(data: &[u8], index: usize) -> i8 {
    let nibble = (data[index / 2] >> ((index % 2) * 4)) & 0x0f;
    ((nibble << 4) as i8) >> 4
}

/// 量子化行列積の形状を検証する。
fn check_matmul(
    x_len: usize,
    out_len: usize,
    w_len: usize,
    tokens: usize,
    rows: usize,
    cols: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Err(Error::invalid_argument(
            "quant: rows and cols must be greater than 0",
        ));
    }
    if w_len != rows * cols {
        return Err(Error::shape(format!(
            "quant: weights have {w_len} values, expected {}",
            rows * cols
        )));
    }
    if x_len != tokens * cols {
        return Err(Error::shape(format!(
            "quant: input has {x_len} values, expected {} for {tokens}x{cols}",
            tokens * cols
        )));
    }
    if out_len != tokens * rows {
        return Err(Error::shape(format!(
            "quant: output has {out_len} values, expected {} for {tokens}x{rows}",
            tokens * rows
        )));
    }
    Ok(())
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
    fn calibration_clips_outliers() {
        let values = [0.1f32, -0.2, 10.0, 0.05, -0.15];
        // 中央値 (50%) は 0.15。
        let scale = calibrate_scale(&values, 127.0, 50.0).unwrap();
        assert!((scale - 0.15 / 127.0).abs() < 1e-9);
        let q = QuantizedI8::quantize_with_scale(&values, scale).unwrap();
        assert_eq!(*q.data.iter().max().unwrap(), 127);
        assert_eq!(*q.data.iter().min().unwrap(), -127);
        // 100% は最大値。
        let full = calibrate_scale(&values, 127.0, 100.0).unwrap();
        assert!((full - 10.0 / 127.0).abs() < 1e-9);
    }

    #[test]
    fn calibration_handles_zero_and_rejects_bad_args() {
        assert_eq!(calibrate_scale(&[0.0, 0.0], 127.0, 90.0).unwrap(), 1.0);
        assert!(calibrate_scale(&[1.0], 127.0, 0.0).is_err());
        assert!(calibrate_scale(&[1.0], 127.0, 100.5).is_err());
        assert!(calibrate_scale(&[f32::NAN], 127.0, 90.0).is_err());
        assert!(calibrate_scale(&[], 127.0, 90.0).is_err());
        assert!(calibrate_scale(&[1.0], 0.0, 90.0).is_err());
        assert!(QuantizedI8::quantize_with_scale(&[1.0], 0.0).is_err());
        assert!(QuantizedI8::quantize_with_scale(&[f32::INFINITY], 1.0).is_err());
    }

    #[test]
    fn rows_calibrated_use_per_row_percentile() {
        let x = [0.1f32, -0.2, 0.3, 5.0, -0.1, 0.2];
        let q = QuantizedRows::quantize_calibrated(&x, 2, 3, 50.0).unwrap();
        assert_eq!(q.rows(), 2);
        // 2 行目は中央値 0.2 でスケールされる。
        assert!((q.scales[1] - 0.2 / 127.0).abs() < 1e-9);
        let back = q.dequantize();
        // 外れ値 5.0 は飽和する。
        assert!(back[3] < 1.0);
        for i in [0usize, 1, 4, 5] {
            assert!((x[i] - back[i]).abs() <= q.scales[i / 3] / 2.0 + 1e-6);
        }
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

    /// 復元重みでの素朴な行列積（比較用）。
    fn reference(x: &[f32], w: &[f32], tokens: usize, rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0.0; tokens * rows];
        for t in 0..tokens {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += x[t * cols + c] * w[r * cols + c];
                }
                out[t * rows + r] = acc;
            }
        }
        out
    }

    #[test]
    fn i8_matmul_matches_reference() {
        let weights: Vec<f32> = (0..12).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let q = QuantizedI8::quantize(&weights).unwrap();
        let x: Vec<f32> = (0..6).map(|i| (i as f32) * 0.25 - 0.75).collect();
        let mut out = vec![0.0; 8];
        q.matmul(&x, &mut out, 2, 4, 3).unwrap();
        let want = reference(&x, &q.dequantize(), 2, 4, 3);
        for (a, b) in out.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn i4_matmul_matches_reference() {
        let weights: Vec<f32> = (0..12).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let q = QuantizedI4::quantize(&weights).unwrap();
        let x: Vec<f32> = (0..6).map(|i| (i as f32) * 0.25 - 0.75).collect();
        let mut out = vec![0.0; 8];
        q.matmul(&x, &mut out, 2, 4, 3).unwrap();
        let want = reference(&x, &q.dequantize().unwrap(), 2, 4, 3);
        for (a, b) in out.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn quantized_matmul_rejects_bad_shapes() {
        let q8 = QuantizedI8::quantize(&[0.5; 12]).unwrap();
        let x = vec![0.0; 6];
        let mut out = vec![0.0; 8];
        // 重み数が rows*cols と違う。
        assert!(q8.matmul(&x, &mut out, 2, 4, 4).is_err());
        // 入力長が tokens*cols と違う。
        assert!(q8.matmul(&x, &mut out, 3, 4, 3).is_err());
        // 出力長が tokens*rows と違う。
        assert!(q8.matmul(&x, &mut [0.0; 7], 2, 4, 3).is_err());
        // 0 次元は拒否。
        assert!(q8.matmul(&x, &mut out, 2, 0, 3).is_err());

        let q4 = QuantizedI4::quantize(&[0.5; 12]).unwrap();
        assert!(q4.matmul(&x, &mut out, 2, 4, 4).is_err());
        let broken = QuantizedI4 {
            data: vec![0u8; 3],
            scale: 1.0,
            len: 12,
        };
        assert!(broken.matmul(&x, &mut out, 2, 4, 3).is_err());
    }

    #[test]
    fn rows_quantize_per_row_and_roundtrip() {
        let x = [0.0f32, 0.0, 0.0, 1.0, -2.0, 0.5];
        let q = QuantizedRows::quantize(&x, 2, 3).unwrap();
        assert_eq!(q.rows(), 2);
        assert_eq!(q.cols, 3);
        assert_eq!(q.scales[0], 1.0);
        assert!((q.scales[1] - 2.0 / 127.0).abs() < 1e-9);
        let back = q.dequantize();
        for (a, b) in x.iter().zip(back.iter()) {
            assert!((a - b).abs() <= q.scales.iter().copied().fold(0.0, f32::max) / 2.0);
        }
        assert_eq!(back.len(), 6);
    }

    #[test]
    fn rows_reject_bad_shapes_and_non_finite() {
        assert!(QuantizedRows::quantize(&[0.0; 5], 2, 3).is_err());
        assert!(QuantizedRows::quantize(&[0.0; 6], 0, 3).is_err());
        assert!(QuantizedRows::quantize(&[0.0, f32::NAN, 0.0], 1, 3).is_err());
    }

    #[test]
    fn int8_matmul_accumulates_in_i32() {
        let w = QuantizedI8 {
            data: vec![1, -2, 3, 4, 5, -6],
            scale: 0.5,
        };
        let x: [i8; 6] = [2, 3, -4, -1, 0, 2];
        let mut out = vec![0i32; 4];
        w.matmul_i8(&x, &mut out, 2, 2, 3).unwrap();
        // [2,3,-4] · [1,-2,3] = 2-6-12 = -16、[4,5,-6] 側は 8+15+24 = 47
        // [-1,0,2] · [1,-2,3] = -1+0+6 = 5、[4,5,-6] 側は -4+0-12 = -16
        assert_eq!(out, vec![-16, 47, 5, -16]);
    }

    #[test]
    fn activation_matmul_matches_dequantized_reference() {
        let weights: Vec<f32> = (0..12).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let w = QuantizedI8::quantize(&weights).unwrap();
        let x: Vec<f32> = (0..6).map(|i| (i as f32) * 0.25 - 0.75).collect();
        let a = QuantizedRows::quantize(&x, 2, 3).unwrap();
        let mut out = vec![0.0f32; 8];
        w.matmul_activations(&a, &mut out, 2, 4).unwrap();
        let want = reference(&a.dequantize(), &w.dequantize(), 2, 4, 3);
        for (got, want) in out.iter().zip(want.iter()) {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
    }

    #[test]
    fn i4_activation_matmul_matches_dequantized_reference() {
        let weights: Vec<f32> = (0..12).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let w = QuantizedI4::quantize(&weights).unwrap();
        let x: Vec<f32> = (0..6).map(|i| (i as f32) * 0.25 - 0.75).collect();
        let a = QuantizedRows::quantize(&x, 2, 3).unwrap();
        let mut out = vec![0.0f32; 8];
        w.matmul_activations(&a, &mut out, 2, 4).unwrap();
        let want = reference(&a.dequantize(), &w.dequantize().unwrap(), 2, 4, 3);
        for (got, want) in out.iter().zip(want.iter()) {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
    }

    #[test]
    fn activation_matmul_rejects_bad_shapes() {
        let w = QuantizedI8::quantize(&[0.5; 12]).unwrap();
        let a = QuantizedRows::quantize(&[0.25; 6], 2, 3).unwrap();
        let mut out = vec![0.0f32; 8];
        // 行数不一致。
        assert!(w.matmul_activations(&a, &mut out, 3, 4).is_err());
        // 出力長不一致。
        assert!(w.matmul_activations(&a, &mut [0.0f32; 7], 2, 4).is_err());
        // 重みと cols の不一致。
        let b = QuantizedRows::quantize(&[0.25; 8], 2, 4).unwrap();
        assert!(w.matmul_activations(&b, &mut out, 2, 4).is_err());
    }
}
