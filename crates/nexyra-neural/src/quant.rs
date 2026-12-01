//! 推論用の量子化線形層。
//!
//! 学習済みの `f32` 重みを INT8 に量子化し、活性も行ごとに量子化して
//! 整数で積和する。逆伝播は対象外（推論専用）。

use nexyra_core::{Error, Result};
use nexyra_tensor::{QuantizedI8, QuantizedRows, Tensor};

/// 重みを INT8 に量子化した線形層。
///
/// 重みは `[out, in]` の行優先で保持する。活性は `[tokens, in]`。
#[derive(Debug, Clone)]
pub struct QuantizedLinear {
    weight: QuantizedI8,
    bias: Vec<f32>,
    in_features: usize,
    out_features: usize,
}

impl QuantizedLinear {
    /// `weight[in, out]`（`Linear` と同じ並び）と任意の `bias[out]` から作る。
    pub fn from_slice(
        weight: &[f32],
        in_features: usize,
        out_features: usize,
        bias: Option<&[f32]>,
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
        let weight = QuantizedI8::quantize(&reordered)?;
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

    /// `weight[in, out]` と任意の `bias[out]` のテンソルから作る。
    pub fn from_tensor(weight: &Tensor, bias: Option<&Tensor>) -> Result<Self> {
        let dims = weight.shape().dims();
        if dims.len() != 2 {
            return Err(Error::shape(format!(
                "QuantizedLinear: weight must be rank 2, got {dims:?}"
            )));
        }
        let bias = bias.map(|b| b.to_vec());
        Self::from_slice(&weight.to_vec(), dims[0], dims[1], bias.as_deref())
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
    pub fn weight(&self) -> &QuantizedI8 {
        &self.weight
    }

    /// バイアス `[out]`。
    pub fn bias(&self) -> &[f32] {
        &self.bias
    }

    /// 重みが占めるバイト数（スケールを含む）。
    pub fn weight_bytes(&self) -> usize {
        self.weight.len() + std::mem::size_of::<f32>()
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
        let dq = q.weight().dequantize();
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
}
