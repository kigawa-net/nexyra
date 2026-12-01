//! テンソルの分割と再結合（分散テンソルの土台）。
//!
//! 連続した `f32` 列を持つテンソルを指定した軸で分割し、同じ軸で結合する。
//! 分割数が軸の長さを割り切らないときは、先頭のシャードから 1 要素ずつ多く持つ。

use crate::{Shape, Tensor};
use nexyra_core::{Error, Result};

/// `tensor` を `axis` 方向に `parts` 個へ分割する。
///
/// `1 <= parts <= dims[axis]` を要求する。端数は先頭のシャードに配る。
pub fn split(tensor: &Tensor, axis: usize, parts: usize) -> Result<Vec<Tensor>> {
    let dims = tensor.shape().dims().to_vec();
    let axis_len = *dims.get(axis).ok_or_else(|| {
        Error::invalid_argument(format!("shard: axis {axis} is out of range for {dims:?}"))
    })?;
    if parts == 0 {
        return Err(Error::invalid_argument(
            "shard: parts must be greater than 0",
        ));
    }
    if parts > axis_len {
        return Err(Error::invalid_argument(format!(
            "shard: parts {parts} exceeds axis length {axis_len}"
        )));
    }
    let outer: usize = dims[..axis].iter().product();
    let inner: usize = dims[axis + 1..].iter().product();
    let data = tensor.to_vec();
    let base = axis_len / parts;
    let rem = axis_len % parts;
    let mut shards = Vec::with_capacity(parts);
    let mut offset = 0usize;
    for p in 0..parts {
        let size = base + usize::from(p < rem);
        let mut shard_dims = dims.clone();
        shard_dims[axis] = size;
        let mut out = Vec::with_capacity(outer * size * inner);
        for o in 0..outer {
            let start = (o * axis_len + offset) * inner;
            out.extend_from_slice(&data[start..start + size * inner]);
        }
        shards.push(Tensor::from_vec(Shape::new(shard_dims)?, out)?);
        offset += size;
    }
    Ok(shards)
}

/// `tensors` を `axis` 方向に連結する。軸以外の形はすべて一致していること。
pub fn concat(tensors: &[Tensor], axis: usize) -> Result<Tensor> {
    let first = tensors
        .first()
        .ok_or_else(|| Error::invalid_argument("shard: tensors must not be empty"))?;
    let mut dims = first.shape().dims().to_vec();
    if axis >= dims.len() {
        return Err(Error::invalid_argument(format!(
            "shard: axis {axis} is out of range for {dims:?}"
        )));
    }
    let mut axis_total = 0usize;
    for (i, t) in tensors.iter().enumerate() {
        let d = t.shape().dims();
        if d.len() != dims.len() {
            return Err(Error::shape(format!(
                "shard: tensor {i} has rank {}, expected {}",
                d.len(),
                dims.len()
            )));
        }
        for (k, (&a, &b)) in d.iter().zip(dims.iter()).enumerate() {
            if k != axis && a != b {
                return Err(Error::shape(format!(
                    "shard: tensor {i} dim {k} is {a}, expected {b}"
                )));
            }
        }
        axis_total += d[axis];
    }
    dims[axis] = axis_total;
    let outer: usize = dims[..axis].iter().product();
    let inner: usize = dims[axis + 1..].iter().product();
    let mut out = Vec::with_capacity(outer * axis_total * inner);
    for o in 0..outer {
        for t in tensors {
            let d = t.shape().dims();
            let len = d[axis];
            let data = t.to_vec();
            let start = o * len * inner;
            out.extend_from_slice(&data[start..start + len * inner]);
        }
    }
    Tensor::from_vec(Shape::new(dims)?, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(dims: &[usize], data: Vec<f32>) -> Tensor {
        Tensor::from_vec(Shape::new(dims.to_vec()).unwrap(), data).unwrap()
    }

    #[test]
    fn split_axis0_and_concat() {
        let x = t(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let shards = split(&x, 0, 2).unwrap();
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].shape().dims(), &[1, 3]);
        assert_eq!(shards[0].to_vec(), vec![1.0, 2.0, 3.0]);
        assert_eq!(shards[1].to_vec(), vec![4.0, 5.0, 6.0]);
        let joined = concat(&shards, 0).unwrap();
        assert_eq!(joined.shape().dims(), &[2, 3]);
        assert_eq!(joined.to_vec(), x.to_vec());
    }

    #[test]
    fn split_axis1_with_remainder() {
        let x = t(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let shards = split(&x, 1, 2).unwrap();
        assert_eq!(shards[0].shape().dims(), &[2, 2]);
        assert_eq!(shards[0].to_vec(), vec![1.0, 2.0, 4.0, 5.0]);
        assert_eq!(shards[1].shape().dims(), &[2, 1]);
        assert_eq!(shards[1].to_vec(), vec![3.0, 6.0]);
        let joined = concat(&shards, 1).unwrap();
        assert_eq!(joined.to_vec(), x.to_vec());
    }

    #[test]
    fn split_rank3_middle_axis() {
        let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let x = t(&[2, 3, 4], data.clone());
        let shards = split(&x, 1, 3).unwrap();
        assert_eq!(shards.len(), 3);
        for (i, s) in shards.iter().enumerate() {
            assert_eq!(s.shape().dims(), &[2, 1, 4]);
            let mut want = data[i * 4..(i + 1) * 4].to_vec();
            want.extend_from_slice(&data[12 + i * 4..12 + (i + 1) * 4]);
            assert_eq!(s.to_vec(), want);
        }
        let joined = concat(&shards, 1).unwrap();
        assert_eq!(joined.to_vec(), data);
    }

    #[test]
    fn rejects_bad_split() {
        let x = t(&[2, 3], vec![0.0; 6]);
        assert!(split(&x, 2, 1).is_err());
        assert!(split(&x, 0, 0).is_err());
        assert!(split(&x, 0, 3).is_err());
    }

    #[test]
    fn rejects_bad_concat() {
        let a = t(&[2, 2], vec![0.0; 4]);
        let b = t(&[2, 3], vec![0.0; 6]);
        assert!(concat(&[], 0).is_err());
        assert!(concat(&[a.clone(), b], 0).is_err());
        let c = t(&[3], vec![0.0; 3]);
        assert!(concat(&[a.clone(), c], 0).is_err());
        assert!(concat(&[a], 2).is_err());
    }
}
