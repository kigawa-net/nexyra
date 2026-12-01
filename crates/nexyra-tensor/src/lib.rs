//! # nexyra-tensor
//!
//! テンソルの論理表現（shape・stride・dtype）と基本演算。
//!
//! Phase 1 では `f32` のみ実装する。他の [`DType`] は定義のみで、
//! テンソルを作ろうとすると `Error::UnsupportedDType` になる。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use nexyra_core::{Error, Result};

pub mod quant;
pub mod shard;

pub use quant::{calibrate_scale, QuantizedI4, QuantizedI8, QuantizedRows};
pub use shard::{concat, split};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-tensor";

/// 要素のデータ型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 64bit 浮動小数点。
    F64,
    /// 32bit 浮動小数点。
    F32,
    /// 16bit 浮動小数点（IEEE half）。
    F16,
    /// 16bit brain floating point。
    BF16,
    /// 8bit 符号付き整数。
    I8,
    /// 4bit 符号付き整数。
    I4,
}

impl DType {
    /// 1 要素あたりのビット数。
    pub fn element_size_bits(self) -> usize {
        match self {
            Self::F64 => 64,
            Self::F32 => 32,
            Self::F16 | Self::BF16 => 16,
            Self::I8 => 8,
            Self::I4 => 4,
        }
    }

    /// 表示用の名前。
    pub fn name(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::I8 => "i8",
            Self::I4 => "i4",
        }
    }
}

/// テンソルの形状。0 次元（スカラー）も許す。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    dims: Vec<usize>,
    numel: usize,
}

impl Shape {
    /// 形状を作る。要素数が `usize` に収まらなければ `Error::Overflow`。
    pub fn new(dims: impl Into<Vec<usize>>) -> Result<Self> {
        let dims = dims.into();
        let numel = dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or(Error::Overflow)?;
        Ok(Self { dims, numel })
    }

    /// 次元数。スカラーは 0。
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// 各次元のサイズ。
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// 総要素数。空 `dims`（スカラー）は 1。
    pub fn numel(&self) -> usize {
        self.numel
    }
}

/// 各次元の歩幅（バイトではなく要素単位）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Strides(Vec<usize>);

impl Strides {
    /// `shape` に対する row-major の連続ストライドを作る。
    pub fn contiguous(shape: &Shape) -> Self {
        let mut s = vec![0; shape.rank()];
        let mut acc = 1usize;
        for (i, &d) in shape.dims().iter().enumerate().rev() {
            s[i] = acc;
            // numel が収まっているので、積は常に収まる（0 次元を含む場合は 0 になる）。
            acc *= d;
        }
        Self(s)
    }

    /// 各次元の歩幅。
    pub fn as_slice(&self) -> &[usize] {
        &self.0
    }

    /// `shape` に対して row-major 連続か。サイズ 1 の次元の歩幅は無視する。
    pub fn is_contiguous(&self, shape: &Shape) -> bool {
        if self.0.len() != shape.rank() {
            return false;
        }
        if shape.numel() == 0 {
            return true;
        }
        let expected = Self::contiguous(shape);
        shape
            .dims()
            .iter()
            .zip(self.0.iter().zip(expected.0.iter()))
            .all(|(&d, (a, b))| d == 1 || a == b)
    }
}

/// `f32` のテンソル。所有する `Vec<f32>` に対し、offset と strides でビューを表す。
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Shape,
    strides: Strides,
    offset: usize,
}

fn require_f32(dtype: DType) -> Result<()> {
    if dtype == DType::F32 {
        Ok(())
    } else {
        Err(Error::UnsupportedDType {
            dtype: dtype.name(),
        })
    }
}

impl Tensor {
    /// 0 で埋めた F32 テンソルを作る。
    pub fn zeros(shape: Shape) -> Result<Self> {
        let n = shape.numel();
        Self::from_vec(shape, vec![0.0; n])
    }

    /// dtype を指定して 0 埋めのテンソルを作る。F32 以外は `Error::UnsupportedDType`。
    pub fn zeros_with_dtype(shape: Shape, dtype: DType) -> Result<Self> {
        require_f32(dtype)?;
        Self::zeros(shape)
    }

    /// row-major の値からテンソルを作る。長さが要素数と違えば `Error::Shape`。
    pub fn from_vec(shape: Shape, data: Vec<f32>) -> Result<Self> {
        if data.len() != shape.numel() {
            return Err(Error::shape(format!(
                "data length {} does not match numel {}",
                data.len(),
                shape.numel()
            )));
        }
        let strides = Strides::contiguous(&shape);
        Ok(Self {
            data,
            shape,
            strides,
            offset: 0,
        })
    }

    /// スライスをコピーしてテンソルを作る。
    pub fn from_slice(shape: Shape, data: &[f32]) -> Result<Self> {
        Self::from_vec(shape, data.to_vec())
    }

    /// 形状。
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// 歩幅。
    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    /// データ型（常に F32）。
    pub fn dtype(&self) -> DType {
        DType::F32
    }

    /// 総要素数。
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// row-major の連続配置か。
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_contiguous(&self.shape)
    }

    fn locate(&self, index: &[usize]) -> Result<usize> {
        if index.len() != self.shape.rank() {
            return Err(Error::shape(format!(
                "index rank {} does not match tensor rank {}",
                index.len(),
                self.shape.rank()
            )));
        }
        let mut pos = self.offset;
        for ((&i, &d), &s) in index
            .iter()
            .zip(self.shape.dims())
            .zip(self.strides.as_slice())
        {
            if i >= d {
                return Err(Error::IndexOutOfBounds { index: i, len: d });
            }
            pos = i
                .checked_mul(s)
                .and_then(|v| pos.checked_add(v))
                .ok_or(Error::Overflow)?;
        }
        Ok(pos)
    }

    /// 多次元インデックスで要素を読む。次元数の不一致は `Error::Shape`、範囲外は `IndexOutOfBounds`。
    pub fn get(&self, index: &[usize]) -> Result<f32> {
        let pos = self.locate(index)?;
        Ok(self.data[pos])
    }

    /// 多次元インデックスで要素を書く。エラーは [`Tensor::get`] と同じ。
    pub fn set(&mut self, index: &[usize], value: f32) -> Result<()> {
        let pos = self.locate(index)?;
        self.data[pos] = value;
        Ok(())
    }

    /// 形状を変える。連続テンソルで要素数が一致する場合のみ成功し、データはコピーしない。
    ///
    /// `self` を消費するため、失敗時はテンソルが失われる（必要なら事前に `clone`）。
    pub fn reshape(self, shape: Shape) -> Result<Self> {
        if !self.is_contiguous() {
            return Err(Error::shape("cannot reshape a non-contiguous tensor"));
        }
        if shape.numel() != self.numel() {
            return Err(Error::shape(format!(
                "cannot reshape {} elements into shape with {} elements",
                self.numel(),
                shape.numel()
            )));
        }
        let strides = Strides::contiguous(&shape);
        Ok(Self {
            data: self.data,
            shape,
            strides,
            offset: self.offset,
        })
    }

    /// 2 つの次元を入れ替えたビューを返す。strides を入れ替えるだけでデータはコピーしない。
    ///
    /// `self` を消費する。次元が範囲外なら `IndexOutOfBounds`。
    pub fn transpose(self, dim0: usize, dim1: usize) -> Result<Self> {
        let rank = self.shape.rank();
        for d in [dim0, dim1] {
            if d >= rank {
                return Err(Error::IndexOutOfBounds {
                    index: d,
                    len: rank,
                });
            }
        }
        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.0;
        dims.swap(dim0, dim1);
        strides.swap(dim0, dim1);
        Ok(Self {
            data: self.data,
            shape: Shape::new(dims)?,
            strides: Strides(strides),
            offset: self.offset,
        })
    }

    /// 論理的な row-major 順に詰めた値を返す（非連続でもストライドに従って並べ直す）。
    pub fn contiguous(&self) -> Vec<f32> {
        let n = self.numel();
        if self.is_contiguous() {
            return self.data[self.offset..self.offset + n].to_vec();
        }
        let dims = self.shape.dims();
        let strides = self.strides.as_slice();
        let mut out = Vec::with_capacity(n);
        let mut idx = vec![0usize; dims.len()];
        let mut pos = self.offset;
        for _ in 0..n {
            out.push(self.data[pos]);
            // 末尾次元から繰り上げ付きでインクリメントする。
            for k in (0..dims.len()).rev() {
                idx[k] += 1;
                pos += strides[k];
                if idx[k] < dims[k] {
                    break;
                }
                pos -= strides[k] * dims[k];
                idx[k] = 0;
            }
        }
        out
    }

    /// 論理順の値を `Vec` で返す。[`Tensor::contiguous`] と同じ。
    pub fn to_vec(&self) -> Vec<f32> {
        self.contiguous()
    }

    /// 連続テンソルのデータを row-major のスライスで返す。
    ///
    /// 非連続の場合は `None`。その場合は [`Tensor::contiguous`] を使うこと。
    pub fn data(&self) -> Option<&[f32]> {
        if self.is_contiguous() {
            Some(&self.data[self.offset..self.offset + self.numel()])
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(d: &[usize]) -> Shape {
        Shape::new(d).unwrap()
    }

    fn seq(d: &[usize]) -> Tensor {
        let s = shape(d);
        let v = (0..s.numel()).map(|i| i as f32).collect();
        Tensor::from_vec(s, v).unwrap()
    }

    #[test]
    fn dtype_sizes_and_names() {
        assert_eq!(DType::I4.element_size_bits(), 4);
        assert_eq!(DType::BF16.element_size_bits(), 16);
        assert_eq!(DType::F64.name(), "f64");
    }

    #[test]
    fn scalar_shape() {
        let s = shape(&[]);
        assert_eq!((s.rank(), s.numel()), (0, 1));
        let mut t = Tensor::from_vec(s, vec![3.5]).unwrap();
        assert_eq!(t.get(&[]).unwrap(), 3.5);
        t.set(&[], 1.0).unwrap();
        assert_eq!(t.to_vec(), vec![1.0]);
    }

    #[test]
    fn numel_overflow() {
        assert_eq!(Shape::new(vec![usize::MAX, 2]), Err(Error::Overflow));
    }

    #[test]
    fn contiguous_strides() {
        let s = shape(&[2, 3, 4]);
        assert_eq!(Strides::contiguous(&s).as_slice(), &[12, 4, 1]);
    }

    #[test]
    fn transpose_then_contiguous_order() {
        let t = seq(&[2, 3]).transpose(0, 1).unwrap();
        assert_eq!(t.shape().dims(), &[3, 2]);
        assert!(!t.is_contiguous());
        assert!(t.data().is_none());
        assert_eq!(t.get(&[2, 1]).unwrap(), 5.0);
        assert_eq!(t.contiguous(), vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn transpose_3d() {
        let t = seq(&[2, 3, 4]).transpose(0, 2).unwrap();
        let v = t.contiguous();
        for i in 0..4 {
            for j in 0..3 {
                for k in 0..2 {
                    assert_eq!(v[(i * 3 + j) * 2 + k], (k * 12 + j * 4 + i) as f32);
                }
            }
        }
    }

    #[test]
    fn transpose_bad_dim() {
        assert!(matches!(
            seq(&[2, 3]).transpose(0, 2),
            Err(Error::IndexOutOfBounds { index: 2, len: 2 })
        ));
    }

    #[test]
    fn reshape_rules() {
        let t = seq(&[2, 3]).reshape(shape(&[3, 2])).unwrap();
        assert_eq!(t.to_vec(), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!(matches!(
            seq(&[2, 3]).reshape(shape(&[4])),
            Err(Error::Shape { .. })
        ));
        let nc = seq(&[2, 3]).transpose(0, 1).unwrap();
        assert!(matches!(nc.reshape(shape(&[6])), Err(Error::Shape { .. })));
    }

    #[test]
    fn get_set_bounds() {
        let mut t = seq(&[2, 3]);
        t.set(&[1, 2], 9.0).unwrap();
        assert_eq!(t.get(&[1, 2]).unwrap(), 9.0);
        assert_eq!(
            t.get(&[2, 0]),
            Err(Error::IndexOutOfBounds { index: 2, len: 2 })
        );
        assert_eq!(
            t.set(&[0, 3], 1.0),
            Err(Error::IndexOutOfBounds { index: 3, len: 3 })
        );
        assert!(matches!(t.get(&[0]), Err(Error::Shape { .. })));
    }

    #[test]
    fn zeros_and_from_vec() {
        let t = Tensor::zeros(shape(&[2, 2])).unwrap();
        assert_eq!(t.data().unwrap(), &[0.0; 4]);
        assert_eq!(t.dtype(), DType::F32);
        assert!(matches!(
            Tensor::from_vec(shape(&[2, 2]), vec![1.0; 3]),
            Err(Error::Shape { .. })
        ));
        assert!(Tensor::from_slice(shape(&[2]), &[1.0, 2.0]).is_ok());
    }

    #[test]
    fn unsupported_dtype() {
        assert_eq!(
            Tensor::zeros_with_dtype(shape(&[1]), DType::F16),
            Err(Error::UnsupportedDType { dtype: "f16" })
        );
        assert!(Tensor::zeros_with_dtype(shape(&[1]), DType::F32).is_ok());
    }

    #[test]
    fn empty_tensor() {
        let t = Tensor::zeros(shape(&[0, 3])).unwrap();
        assert_eq!(t.numel(), 0);
        assert!(t.transpose(0, 1).unwrap().contiguous().is_empty());
    }
}
