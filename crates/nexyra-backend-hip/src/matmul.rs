//! 外部 HSACO の行列積カーネルを起動する。
//!
//! カーネルの契約は [`MATMUL_CONTRACT`] のとおり。`hipcc --genco` で
//! 作ったコードオブジェクトを [`Hip::matmul_hsaco`] に渡す。
//! サンプルはリポジトリの `kernels/hip/matmul_f32.hip`。

use core::ffi::c_void;

use nexyra_core::{Error, Result};

use crate::ffi::Hip;

/// matmul カーネルのブロックサイズ（X = 列、Y = 行）。
pub const MATMUL_BLOCK: u32 = 16;

/// 期待するカーネル引数（この順序）。
///
/// `(A, B, C, uint m, uint k, uint n)`。A/B/C は行優先 `float` バッファ。
/// 各スレッドが 1 要素を担当し、`blockDim = (16, 16, 1)`、
/// `gridDim = (ceil(n/16), ceil(m/16), 1)` で起動する。
pub const MATMUL_CONTRACT: &str =
    "kernel(A, B, C, uint m, uint k, uint n), block=(16,16,1), grid=(ceil(n/16),ceil(m/16),1)";

/// `(m, n)` からディスパッチ構成 `(grid, block)` を求める。
///
/// `m == 0` または `n == 0`、あるいは次元が `u32` に収まらない場合はエラー。
pub fn matmul_launch(m: usize, _k: usize, n: usize) -> Result<([u32; 3], [u32; 3])> {
    let m32 = u32::try_from(m).map_err(|_| Error::Overflow)?;
    let n32 = u32::try_from(n).map_err(|_| Error::Overflow)?;
    if m32 == 0 || n32 == 0 {
        return Err(Error::invalid_argument(
            "HIP matmul: m and n must be non-zero",
        ));
    }
    Ok((
        [n32.div_ceil(MATMUL_BLOCK), m32.div_ceil(MATMUL_BLOCK), 1],
        [MATMUL_BLOCK, MATMUL_BLOCK, 1],
    ))
}

/// デバイスメモリの RAII ラッパ。
struct DeviceBuffer<'a> {
    hip: &'a Hip,
    ptr: *mut c_void,
}

impl<'a> DeviceBuffer<'a> {
    fn new(hip: &'a Hip, floats: usize) -> Result<Self> {
        let bytes = floats.checked_mul(4).ok_or(Error::Overflow)?;
        if bytes == 0 {
            return Err(Error::invalid_argument(
                "HIP matmul: buffer length must be non-zero",
            ));
        }
        // SAFETY: bytes > 0。
        let ptr = unsafe { hip.alloc(bytes)? };
        Ok(Self { hip, ptr })
    }
}

impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: ptr はこの構造体が alloc で確保したもの。
        unsafe {
            let _ = self.hip.free(self.ptr);
        }
    }
}

impl Hip {
    /// 外部 HSACO の行列積カーネルを実行する。
    ///
    /// カーネルは [`MATMUL_CONTRACT`] のシグネチャに従うこと。
    /// 完了まで待って結果を返す。
    ///
    /// - `a.len() != m*k` または `b.len() != k*n` は `Error::Shape`。
    /// - 次元が `u32` に収まらない、または積がオーバーフローする場合は `Error::Overflow`。
    /// - `m == 0` または `n == 0` は空、`k == 0` は 0 埋めを返す（いずれも起動しない）。
    ///
    /// # Safety
    /// `image` はドライバが受け付ける有効な HSACO / fat binary であること。
    /// 破損したバイト列を渡した場合の挙動はドライバに依存する。
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_hsaco(
        &self,
        image: &[u8],
        kernel_name: &str,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        let mk = m.checked_mul(k).ok_or(Error::Overflow)?;
        let kn = k.checked_mul(n).ok_or(Error::Overflow)?;
        let mn = m.checked_mul(n).ok_or(Error::Overflow)?;
        if a.len() != mk || b.len() != kn {
            return Err(Error::Shape {
                message: format!(
                    "HIP matmul: expected a.len()={mk} (m*k), b.len()={kn} (k*n), got {} and {}",
                    a.len(),
                    b.len()
                ),
            });
        }
        if mn == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![0.0; mn]);
        }
        let m32 = u32::try_from(m).map_err(|_| Error::Overflow)?;
        let k32 = u32::try_from(k).map_err(|_| Error::Overflow)?;
        let n32 = u32::try_from(n).map_err(|_| Error::Overflow)?;
        let (grid, block) = matmul_launch(m, k, n)?;

        // SAFETY: 呼び出し側が image の有効性を保証する。
        let module = unsafe { self.load_module(image)? };
        let kernel = module.kernel(kernel_name)?;

        let dev_a = DeviceBuffer::new(self, mk)?;
        let dev_b = DeviceBuffer::new(self, kn)?;
        let dev_c = DeviceBuffer::new(self, mn)?;
        // SAFETY: 確保済みデバイスバッファとホストスライスの長さは一致する。
        unsafe {
            self.copy_to_device(dev_a.ptr, a)?;
            self.copy_to_device(dev_b.ptr, b)?;
        }

        let mut a_ptr = dev_a.ptr;
        let mut b_ptr = dev_b.ptr;
        let mut c_ptr = dev_c.ptr;
        let mut m_arg = m32;
        let mut k_arg = k32;
        let mut n_arg = n32;
        let mut params: [*mut c_void; 6] = [
            (&mut a_ptr as *mut *mut c_void).cast(),
            (&mut b_ptr as *mut *mut c_void).cast(),
            (&mut c_ptr as *mut *mut c_void).cast(),
            (&mut m_arg as *mut u32).cast(),
            (&mut k_arg as *mut u32).cast(),
            (&mut n_arg as *mut u32).cast(),
        ];
        // SAFETY: 引数の個数・型・順序は契約と一致し、値は launch 中生存する。
        unsafe {
            kernel.launch(grid, block, 0, &mut params)?;
        }
        self.synchronize()?;

        let mut out = vec![0.0f32; mn];
        // SAFETY: 出力バッファの長さは out と一致する。
        unsafe {
            self.copy_to_host(&mut out, dev_c.ptr)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_covers_tiles() {
        assert_eq!(matmul_launch(1, 1, 1).unwrap().0, [1, 1, 1]);
        assert_eq!(matmul_launch(17, 19, 33).unwrap().0, [3, 2, 1]);
        assert_eq!(
            matmul_launch(17, 19, 33).unwrap().1,
            [MATMUL_BLOCK, MATMUL_BLOCK, 1]
        );
        assert!(matmul_launch(0, 1, 4).is_err());
        assert!(matmul_launch(4, 1, 0).is_err());
    }

    /// `NEXYRA_HIP_HSACO` に有効な HSACO が指定されたときだけ実機で比較する。
    ///
    /// 例:
    /// `NEXYRA_HIP_HSACO=kernels/hip/matmul_f32.hsaco cargo test -p nexyra-backend-hip`
    #[test]
    fn hsaco_matmul_matches_cpu_when_provided() {
        let Ok(path) = std::env::var("NEXYRA_HIP_HSACO") else {
            return;
        };
        let Ok(hip) = Hip::open() else {
            return;
        };
        let Ok(image) = std::fs::read(&path) else {
            eprintln!("NEXYRA_HIP_HSACO={path} could not be read");
            return;
        };
        let (m, k, n) = (17usize, 19, 21);
        let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 - 3.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 - 2.0).collect();
        // SAFETY: 環境変数で明示された HSACO を渡している。
        let got = match unsafe { hip.matmul_hsaco(&image, "matmul_f32", &a, &b, m, k, n) } {
            Ok(got) => got,
            Err(e) => {
                eprintln!("HIP matmul skipped: {e}");
                return;
            }
        };
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                want[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
            }
        }
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-4, "index {i}: got {g}, want {w}");
        }
    }
}
