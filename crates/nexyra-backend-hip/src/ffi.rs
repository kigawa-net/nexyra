//! HIP（ROCm）のローダと最小の FFI。
//!
//! `libamdhip64.so` を `dlopen` し、`hipInit` とデバイス列挙だけを解決する。
//! カーネル実行は未実装。ドライバが無い環境では `Error::Unsupported` を返す。

use core::ffi::{c_char, c_int, c_void};
use core::mem::transmute_copy;

use nexyra_core::{Error, Result};

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
const HIP_SUCCESS: i32 = 0;

macro_rules! cstr {
    ($s:literal) => {
        match ::core::ffi::CStr::from_bytes_with_nul(concat!($s, "\0").as_bytes()) {
            Ok(c) => c,
            Err(_) => unreachable!(),
        }
    };
}

type HipInit = unsafe extern "C" fn(u32) -> i32;
type HipGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> i32;

struct Fns {
    init: HipInit,
    get_device_count: HipGetDeviceCount,
}

/// `libamdhip64.so` を開いた HIP ランタイム。
pub struct Hip {
    handle: *mut c_void,
    fns: Fns,
}

impl Hip {
    /// ローダを開き、`hipInit(0)` を実行する。
    pub fn open() -> Result<Self> {
        // SAFETY: 引数は NUL 終端の静的文字列。
        let handle = unsafe { dlopen(cstr!("libamdhip64.so").as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(Error::Unsupported("libamdhip64.so could not be loaded"));
        }
        let init: HipInit = match resolve(handle, cstr!("hipInit")) {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: 上で開いたハンドルを閉じる。
                unsafe { dlclose(handle) };
                return Err(e);
            }
        };
        let get_device_count: HipGetDeviceCount = match resolve(handle, cstr!("hipGetDeviceCount"))
        {
            Ok(f) => f,
            Err(e) => {
                unsafe { dlclose(handle) };
                return Err(e);
            }
        };
        // SAFETY: 解決済みの関数ポインタ。フラグ 0 は既定。
        let r = unsafe { init(0) };
        if r != HIP_SUCCESS {
            // SAFETY: ハンドルは有効で、以後使わない。
            unsafe { dlclose(handle) };
            return Err(Error::Unsupported("hipInit failed"));
        }
        Ok(Self {
            handle,
            fns: Fns {
                init,
                get_device_count,
            },
        })
    }

    /// デバイス数。
    pub fn device_count(&self) -> Result<usize> {
        let mut count: c_int = 0;
        // SAFETY: count は有効な出力先。
        let r = unsafe { (self.fns.get_device_count)(&mut count) };
        if r != HIP_SUCCESS || count < 0 {
            return Err(Error::Unsupported("hipGetDeviceCount failed"));
        }
        Ok(count as usize)
    }

    /// `hipInit` を再度呼ぶ（テスト用）。
    pub fn reinit(&self) -> Result<()> {
        // SAFETY: 解決済みの関数ポインタ。
        let r = unsafe { (self.fns.init)(0) };
        if r == HIP_SUCCESS {
            Ok(())
        } else {
            Err(Error::Unsupported("hipInit failed"))
        }
    }
}

impl Drop for Hip {
    fn drop(&mut self) {
        // SAFETY: handle は open で得た有効なハンドルで、ここで一度だけ閉じる。
        unsafe {
            dlclose(self.handle);
        }
    }
}

fn resolve<T: Copy>(handle: *mut c_void, symbol: &core::ffi::CStr) -> Result<T> {
    // SAFETY: handle は有効、symbol は NUL 終端。
    let sym = unsafe { dlsym(handle, symbol.as_ptr()) };
    if sym.is_null() {
        return Err(Error::Unsupported("HIP symbol not found"));
    }
    // SAFETY: 呼び出し側が期待する型は HIP の関数ポインタ型。
    Ok(unsafe { transmute_copy::<*mut c_void, T>(&sym) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_reports_or_rejects_without_driver() {
        match Hip::open() {
            Ok(hip) => {
                assert!(hip.device_count().is_ok());
                hip.reinit().unwrap();
            }
            Err(e) => {
                assert!(matches!(e, Error::Unsupported(_)), "{e:?}");
            }
        }
    }
}
