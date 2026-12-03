//! 推論用の量子化線形層。
//!
//! 学習済みの `f32` 重みを INT8 / INT4 に量子化し、活性も行ごとに量子化して
//! 整数で積和する。逆伝播は対象外（推論専用）。

use nexyra_compute::QuantizedMatmul;
use nexyra_core::{Error, Result};
use nexyra_tensor::{QuantizedI4, QuantizedI8, QuantizedRows, Tensor};

/// 量子化重みの精度。
#[derive(Debug, Clone)]
pub enum QuantizedWeight {
    /// INT8（-127..=127）。
    I8(QuantizedI8),
    /// INT4（-7..=7、2 値パック）。
    I4(QuantizedI4),
}

impl QuantizedWeight {
    /// 要素数。
    pub fn len(&self) -> usize {
        match self {
            Self::I8(w) => w.len(),
            Self::I4(w) => w.len(),
        }
    }

    /// 空か。
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 復元した `f32` 列。
    pub fn dequantize(&self) -> Result<Vec<f32>> {
        match self {
            Self::I8(w) => Ok(w.dequantize()),
            Self::I4(w) => w.dequantize(),
        }
    }

    /// 重みが占めるバイト数（スケールを含む）。
    pub fn bytes(&self) -> usize {
        match self {
            Self::I8(w) => w.data.len() + std::mem::size_of::<f32>(),
            Self::I4(w) => w.data.len() + std::mem::size_of::<f32>() + std::mem::size_of::<usize>(),
        }
    }

    fn matmul_activations(
        &self,
        x: &QuantizedRows,
        out: &mut [f32],
        tokens: usize,
        rows: usize,
    ) -> Result<()> {
        match self {
            Self::I8(w) => w.matmul_activations(x, out, tokens, rows),
            Self::I4(w) => w.matmul_activations(x, out, tokens, rows),
        }
    }

    fn scale(&self) -> f32 {
        match self {
            Self::I8(w) => w.scale,
            Self::I4(w) => w.scale,
        }
    }

    /// 指定したバックエンドで量子化行列積を実行する。
    fn matmul_activations_with(
        &self,
        x: &QuantizedRows,
        out: &mut [f32],
        tokens: usize,
        rows: usize,
        exec: &dyn QuantizedMatmul,
    ) -> Result<()> {
        if out.len() != tokens * rows || x.data.len() != tokens * x.cols {
            return Err(Error::shape(
                "QuantizedLinear: activations or output length mismatch",
            ));
        }
        let acc = match self {
            Self::I8(w) => exec.matmul_i8(&x.data, &w.data, tokens, x.cols, rows)?,
            Self::I4(w) => exec.matmul_i4_packed(&x.data, &w.data, tokens, x.cols, rows)?,
        };
        for t in 0..tokens {
            let scale = x.scales[t] * self.scale();
            for r in 0..rows {
                out[t * rows + r] = acc[t * rows + r] as f32 * scale;
            }
        }
        Ok(())
    }
}

/// 重みを量子化した線形層。
///
/// 重みは `[out, in]` の行優先で保持する。活性は `[tokens, in]`。
#[derive(Debug, Clone)]
pub struct QuantizedLinear {
    weight: QuantizedWeight,
    bias: Vec<f32>,
    in_features: usize,
    out_features: usize,
}

impl QuantizedLinear {
    /// `weight[in, out]`（`Linear` と同じ並び）と任意の `bias[out]` から INT8 で作る。
    pub fn from_slice(
        weight: &[f32],
        in_features: usize,
        out_features: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        Self::build(weight, in_features, out_features, bias, false)
    }

    /// [`QuantizedLinear::from_slice`] の INT4 版。
    pub fn from_slice_i4(
        weight: &[f32],
        in_features: usize,
        out_features: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        Self::build(weight, in_features, out_features, bias, true)
    }

    fn build(
        weight: &[f32],
        in_features: usize,
        out_features: usize,
        bias: Option<&[f32]>,
        int4: bool,
    ) -> Result<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(Error::invalid_argument(
                "QuantizedLinear: dimensions must be non-zero",
            ));
        }
        if weight.len() != in_features * out_features {
            return Err(Error::shape(format!(
                "QuantizedLinear: weight has {} values, expected {}",
                weight.len(),
                in_features * out_features
            )));
        }
        // [in, out] から [out, in] へ並べ替えて量子化する。
        let mut reordered = Vec::with_capacity(weight.len());
        for o in 0..out_features {
            for i in 0..in_features {
                reordered.push(weight[i * out_features + o]);
            }
        }
        let weight = if int4 {
            QuantizedWeight::I4(QuantizedI4::quantize(&reordered)?)
        } else {
            QuantizedWeight::I8(QuantizedI8::quantize(&reordered)?)
        };
        let bias = match bias {
            Some(b) if b.len() != out_features => {
                return Err(Error::shape(format!(
                    "QuantizedLinear: bias has {} values, expected {out_features}",
                    b.len()
                )));
            }
            Some(b) => b.to_vec(),
            None => vec![0.0; out_features],
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
        })
    }

    /// `weight[in, out]` と任意の `bias[out]` のテンソルから INT8 で作る。
    pub fn from_tensor(weight: &Tensor, bias: Option<&Tensor>) -> Result<Self> {
        Self::from_tensor_with(weight, bias, false)
    }

    /// [`QuantizedLinear::from_tensor`] の INT4 版。
    pub fn from_tensor_i4(weight: &Tensor, bias: Option<&Tensor>) -> Result<Self> {
        Self::from_tensor_with(weight, bias, true)
    }

    fn from_tensor_with(weight: &Tensor, bias: Option<&Tensor>, int4: bool) -> Result<Self> {
        let dims = weight.shape().dims();
        if dims.len() != 2 {
            return Err(Error::shape(format!(
                "QuantizedLinear: weight must be rank 2, got {dims:?}"
            )));
        }
        let bias = bias.map(|b| b.to_vec());
        Self::build(&weight.to_vec(), dims[0], dims[1], bias.as_deref(), int4)
    }

    /// 入力次元。
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// 出力次元。
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// 量子化済み重み `[out, in]`。
    pub fn weight(&self) -> &QuantizedWeight {
        &self.weight
    }

    /// バイアス `[out]`。
    pub fn bias(&self) -> &[f32] {
        &self.bias
    }

    /// 重みが占めるバイト数（スケールを含む）。
    pub fn weight_bytes(&self) -> usize {
        self.weight.bytes()
    }

    /// 同じ重みを `f32` で持った場合のバイト数。
    pub fn f32_weight_bytes(&self) -> usize {
        self.weight.len() * std::mem::size_of::<f32>()
    }

    /// `x[tokens, in]` → `[tokens, out]`。推論のみ。
    pub fn forward(&self, x: &[f32], tokens: usize) -> Result<Vec<f32>> {
        if x.len() != tokens * self.in_features {
            return Err(Error::shape(format!(
                "QuantizedLinear: input has {} values, expected {} for {tokens}x{}",
                x.len(),
                tokens * self.in_features,
                self.in_features
            )));
        }
        let activations = QuantizedRows::quantize(x, tokens, self.in_features)?;
        let mut out = vec![0.0; tokens * self.out_features];
        self.weight
            .matmul_activations(&activations, &mut out, tokens, self.out_features)?;
        for t in 0..tokens {
            for o in 0..self.out_features {
                out[t * self.out_features + o] += self.bias[o];
            }
        }
        Ok(out)
    }

    /// 指定したバックエンドで [`QuantizedLinear::forward`] を実行する。
    ///
    /// `exec` は [`nexyra_compute::QuantizedMatmul`] を実装した CPU / GPU バックエンド。
    pub fn forward_with(
        &self,
        x: &[f32],
        tokens: usize,
        exec: &dyn QuantizedMatmul,
    ) -> Result<Vec<f32>> {
        if x.len() != tokens * self.in_features {
            return Err(Error::shape(format!(
                "QuantizedLinear: input has {} values, expected {} for {tokens}x{}",
                x.len(),
                tokens * self.in_features,
                self.in_features
            )));
        }
        let activations = QuantizedRows::quantize(x, tokens, self.in_features)?;
        let mut out = vec![0.0; tokens * self.out_features];
        self.weight.matmul_activations_with(
            &activations,
            &mut out,
            tokens,
            self.out_features,
            exec,
        )?;
        for t in 0..tokens {
            for o in 0..self.out_features {
                out[t * self.out_features + o] += self.bias[o];
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexyra_tensor::Shape;

    fn weights(in_f: usize, out_f: usize) -> Vec<f32> {
        (0..in_f * out_f).map(|i| (i as f32) * 0.07 - 0.4).collect()
    }

    /// `weight[in, out]` と活性の素朴な行列積。
    fn reference(
        x: &[f32],
        w: &[f32],
        tokens: usize,
        in_f: usize,
        out_f: usize,
        bias: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0.0; tokens * out_f];
        for t in 0..tokens {
            for o in 0..out_f {
                let mut acc = bias[o];
                for i in 0..in_f {
                    acc += x[t * in_f + i] * w[i * out_f + o];
                }
                out[t * out_f + o] = acc;
            }
        }
        out
    }

    #[test]
    fn forward_matches_dequantized_arithmetic() {
        let w = weights(3, 4);
        let b = [0.1f32, -0.2, 0.0, 0.3];
        let q = QuantizedLinear::from_slice(&w, 3, 4, Some(&b)).unwrap();
        assert_eq!(q.in_features(), 3);
        assert_eq!(q.out_features(), 4);
        assert_eq!(q.bias(), &b);

        let x = [0.5f32, -1.0, 0.25, -0.75, 0.0, 1.0];
        let got = q.forward(&x, 2).unwrap();

        // 量子化後の活性と重みで計算した値と一致する。
        let acts = QuantizedRows::quantize(&x, 2, 3).unwrap().dequantize();
        let dq = q.weight().dequantize().unwrap();
        // dq は [out, in] なので [in, out] へ戻す。
        let mut wq = vec![0.0; 12];
        for o in 0..4 {
            for i in 0..3 {
                wq[i * 4 + o] = dq[o * 3 + i];
            }
        }
        let want = reference(&acts, &wq, 2, 3, 4, &b);
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn forward_is_close_to_f32() {
        let w = weights(4, 5);
        let q = QuantizedLinear::from_slice(&w, 4, 5, None).unwrap();
        let x: Vec<f32> = (0..8).map(|i| (i as f32) * 0.1 - 0.35).collect();
        let got = q.forward(&x, 2).unwrap();
        let want = reference(&x, &w, 2, 4, 5, &[0.0; 5]);
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 2e-2, "{a} vs {b}");
        }
        assert!(q.weight_bytes() < q.f32_weight_bytes());
    }

    #[test]
    fn from_tensor_roundtrips() {
        let w = Tensor::from_vec(Shape::new(vec![2, 3]).unwrap(), weights(2, 3)).unwrap();
        let b = Tensor::from_vec(Shape::new(vec![3]).unwrap(), vec![0.5, -0.5, 0.0]).unwrap();
        let q = QuantizedLinear::from_tensor(&w, Some(&b)).unwrap();
        assert_eq!((q.in_features(), q.out_features()), (2, 3));
        let got = q.forward(&[1.0, 2.0], 1).unwrap();
        assert_eq!(got.len(), 3);
    }

    #[test]
    fn i4_forward_matches_dequantized_and_saves_memory() {
        let w = weights(3, 4);
        let b = [0.1f32, -0.2, 0.0, 0.3];
        let q = QuantizedLinear::from_slice_i4(&w, 3, 4, Some(&b)).unwrap();
        let x = [0.5f32, -1.0, 0.25, -0.75, 0.0, 1.0];
        let got = q.forward(&x, 2).unwrap();

        let acts = QuantizedRows::quantize(&x, 2, 3).unwrap().dequantize();
        let dq = q.weight().dequantize().unwrap();
        let mut wq = vec![0.0; 12];
        for o in 0..4 {
            for i in 0..3 {
                wq[i * 4 + o] = dq[o * 3 + i];
            }
        }
        let want = reference(&acts, &wq, 2, 3, 4, &b);
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        assert!(q.weight_bytes() < q.f32_weight_bytes());

        // 要素数が小さいと len 分のオーバーヘッドが目立つため、大きい重みで比べる。
        let big = weights(8, 8);
        let q4b = QuantizedLinear::from_slice_i4(&big, 8, 8, None).unwrap();
        let q8b = QuantizedLinear::from_slice(&big, 8, 8, None).unwrap();
        assert!(q4b.weight_bytes() < q8b.weight_bytes());
    }

    #[test]
    fn rejects_bad_inputs() {
        let w = weights(3, 4);
        assert!(QuantizedLinear::from_slice(&w, 3, 3, None).is_err());
        assert!(QuantizedLinear::from_slice(&w, 0, 4, None).is_err());
        assert!(QuantizedLinear::from_slice(&w, 3, 4, Some(&[0.0; 3])).is_err());

        let q = QuantizedLinear::from_slice(&w, 3, 4, None).unwrap();
        assert!(q.forward(&[0.0; 5], 2).is_err());

        let rank1 = Tensor::from_vec(Shape::new(vec![12]).unwrap(), w).unwrap();
        assert!(QuantizedLinear::from_tensor(&rank1, None).is_err());
    }

    #[test]
    fn forward_with_cpu_backend_matches_forward() {
        let w = weights(5, 7);
        let b = [0.1f32, -0.2, 0.0, 0.3, -0.4, 0.2, 0.05];
        let x = [0.5f32, -1.0, 0.25, -0.75, 0.0, 1.0, 0.2, -0.3, 0.9, -0.1];
        let be = nexyra_backend_cpu::CpuBackend;

        let q8 = QuantizedLinear::from_slice(&w, 5, 7, Some(&b)).unwrap();
        assert_eq!(
            q8.forward(&x, 2).unwrap(),
            q8.forward_with(&x, 2, &be).unwrap()
        );

        let q4 = QuantizedLinear::from_slice_i4(&w, 5, 7, Some(&b)).unwrap();
        assert_eq!(
            q4.forward(&x, 2).unwrap(),
            q4.forward_with(&x, 2, &be).unwrap()
        );
    }
}
