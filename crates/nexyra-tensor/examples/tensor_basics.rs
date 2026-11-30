//! テンソルの生成・ビュー・整形の例。
//!
//! 実行: `cargo run -p nexyra-tensor --example tensor_basics`

use nexyra_tensor::{Shape, Tensor};

fn main() {
    let shape = Shape::new(vec![2, 3]).expect("valid shape");
    let t = Tensor::from_vec(shape, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).expect("valid data");
    println!("shape = {:?}", t.shape().dims());
    println!("contiguous = {}", t.is_contiguous());
    println!("values = {:?}", t.to_vec());

    // 転置はデータをコピーせず、ストライドを入れ替えるだけ。
    let transposed = t.transpose(0, 1).expect("valid dims");
    println!("transposed shape = {:?}", transposed.shape().dims());
    println!("transposed contiguous = {}", transposed.is_contiguous());
    println!("transposed values = {:?}", transposed.to_vec());
}
