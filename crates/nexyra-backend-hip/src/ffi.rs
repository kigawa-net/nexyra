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
type HipMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
type HipFree = unsafe extern "C" fn(*mut c_void) -> i32;
type HipH2D = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> i32;
type HipD2H = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> i32;

struct Fns {
    init: HipInit,
    get_device_count: HipGetDeviceCount,
    malloc: HipMalloc,
    free: HipFree,
    h2d: HipH2D,
    d2h: HipD2H,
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
        let load = |name: &'static core::ffi::CStr| -> Result<*mut c_void> {
            let sym = unsafe { dlsym(handle, name.as_ptr()) };
            if sym.is_null() {
                return Err(Error::Unsupported("HIP symbol not found"));
            }
            Ok(sym)
        };
        let malloc: HipMalloc = unsafe { transmute_copy(&load(cstr!("hipMalloc"))?) };
        let free: HipFree = unsafe { transmute_copy(&load(cstr!("hipFree"))?) };
        let h2d: HipH2D = unsafe { transmute_copy(&load(cstr!("hipMemcpyHtoD"))?) };
        let d2h: HipD2H = unsafe { transmute_copy(&load(cstr!("hipMemcpyDtoH"))?) };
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
                malloc,
                free,
                h2d,
                d2h,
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

    /// デバイスメモリを確保する。
    ///
    /// # Safety
    /// 返したポインタは [`Self::free`] で解放すること。
    pub unsafe fn alloc(&self, bytes: usize) -> Result<*mut c_void> {
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: ptr は有効な出力先。
        let r = unsafe { (self.fns.malloc)(&mut ptr, bytes) };
        if r != HIP_SUCCESS || ptr.is_null() {
            return Err(Error::Unsupported("hipMalloc failed"));
        }
        Ok(ptr)
    }

    /// デバイスメモリを解放する。
    ///
    /// # Safety
    /// `ptr` は [`Self::alloc`] が返した未解放のポインタであること。
    pub unsafe fn free(&self, ptr: *mut c_void) -> Result<()> {
        // SAFETY: 呼び出し側が有効性を保証。
        if unsafe { (self.fns.free)(ptr) } == HIP_SUCCESS {
            Ok(())
        } else {
            Err(Error::Unsupported("hipFree failed"))
        }
    }

    /// ホストの `f32` 列をデバイスへコピーする。
    ///
    /// # Safety
    /// `dst` は十分な大きさのデバイスメモリであること。
    pub unsafe fn copy_to_device(&self, dst: *mut c_void, src: &[f32]) -> Result<()> {
        // SAFETY: dst は呼び出し側が保証。src は有効。
        let r = unsafe { (self.fns.h2d)(dst, src.as_ptr().cast(), core::mem::size_of_val(src)) };
        if r == HIP_SUCCESS {
            Ok(())
        } else {
            Err(Error::Unsupported("hipMemcpyHtoD failed"))
        }
    }

    /// デバイスの `f32` 列をホストへコピーする。
    ///
    /// # Safety
    /// `src` は十分な大きさのデバイスメモリであること。
    pub unsafe fn copy_to_host(&self, dst: &mut [f32], src: *mut c_void) -> Result<()> {
        // SAFETY: src は呼び出し側が保証。dst は有効。
        let r =
            unsafe { (self.fns.d2h)(dst.as_mut_ptr().cast(), src, core::mem::size_of_val(dst)) };
        if r == HIP_SUCCESS {
            Ok(())
        } else {
            Err(Error::Unsupported("hipMemcpyDtoH failed"))
        }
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
                if hip.device_count().unwrap() > 0 {
                    let data = [1.0f32, -2.0, 3.5, 0.0];
                    // SAFETY: 確保した領域の範囲内でコピーし、最後に解放する。
                    unsafe {
                        let ptr = hip.alloc(core::mem::size_of_val(&data)).unwrap();
                        hip.copy_to_device(ptr, &data).unwrap();
                        let mut back = [0.0f32; 4];
                        hip.copy_to_host(&mut back, ptr).unwrap();
                        hip.free(ptr).unwrap();
                        assert_eq!(back, data);
                    }
                }
            }
            Err(e) => {
                assert!(matches!(e, Error::Unsupported(_)), "{e:?}");
            }
        }
    }
}
