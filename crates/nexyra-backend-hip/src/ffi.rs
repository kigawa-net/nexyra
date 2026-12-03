//! HIP（ROCm）のローダと最小の FFI。
//!
//! `libamdhip64.so` を `dlopen` し、`hipInit`・デバイス列挙・メモリ転送に加えて、
//! 外部の HSACO / fat binary を `hipModuleLoadData` で読み込み、
//! `hipModuleLaunchKernel` で起動する。ドライバが無い環境では
//! `Error::Unsupported` を返す。

use core::ffi::{c_char, c_int, c_void};
use core::mem::transmute_copy;
use std::ffi::CString;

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
type HipModuleLoadData = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type HipModuleUnload = unsafe extern "C" fn(*mut c_void) -> i32;
type HipModuleGetFunction =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
type HipModuleLaunchKernel = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;
type HipDeviceSynchronize = unsafe extern "C" fn() -> i32;
type HipMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;

struct Fns {
    init: HipInit,
    get_device_count: HipGetDeviceCount,
    malloc: HipMalloc,
    free: HipFree,
    h2d: HipH2D,
    d2h: HipD2H,
    module_load_data: HipModuleLoadData,
    module_unload: HipModuleUnload,
    module_get_function: HipModuleGetFunction,
    module_launch_kernel: HipModuleLaunchKernel,
    device_synchronize: HipDeviceSynchronize,
    mem_get_info: HipMemGetInfo,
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
        let module_load_data: HipModuleLoadData =
            unsafe { transmute_copy(&load(cstr!("hipModuleLoadData"))?) };
        let module_unload: HipModuleUnload =
            unsafe { transmute_copy(&load(cstr!("hipModuleUnload"))?) };
        let module_get_function: HipModuleGetFunction =
            unsafe { transmute_copy(&load(cstr!("hipModuleGetFunction"))?) };
        let module_launch_kernel: HipModuleLaunchKernel =
            unsafe { transmute_copy(&load(cstr!("hipModuleLaunchKernel"))?) };
        let device_synchronize: HipDeviceSynchronize =
            unsafe { transmute_copy(&load(cstr!("hipDeviceSynchronize"))?) };
        let mem_get_info: HipMemGetInfo = unsafe { transmute_copy(&load(cstr!("hipMemGetInfo"))?) };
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
                module_load_data,
                module_unload,
                module_get_function,
                module_launch_kernel,
                device_synchronize,
                mem_get_info,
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

    /// 現在のデバイスの空きメモリと総メモリ（バイト）。
    pub fn memory_info(&self) -> Result<(u64, u64)> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: free と total は有効な出力先。
        let r = unsafe { (self.fns.mem_get_info)(&mut free, &mut total) };
        if r != HIP_SUCCESS {
            return Err(Error::Unsupported("hipMemGetInfo failed"));
        }
        Ok((free as u64, total as u64))
    }

    /// 現在のデバイスの総メモリ（バイト）。
    pub fn total_memory_bytes(&self) -> Result<u64> {
        Ok(self.memory_info()?.1)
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

    /// コードオブジェクト（HSACO / fat binary）をモジュールとして読み込む。
    ///
    /// `hipcc --genco` などで作った外部バイナリを渡す。返した [`Module`] は
    /// `Hip` より先に破棄されること。
    ///
    /// # Safety
    /// `image` は `hipModuleLoadData` が受け付ける有効なコードオブジェクトで
    /// あること。壊れたバイト列を渡した場合の挙動はドライバに依存する。
    pub unsafe fn load_module(&self, image: &[u8]) -> Result<Module<'_>> {
        if image.is_empty() {
            return Err(Error::invalid_argument("HIP module image is empty"));
        }
        let mut handle: *mut c_void = core::ptr::null_mut();
        // SAFETY: image は呼び出し側が有効性を保証。handle は有効な出力先。
        let r =
            unsafe { (self.fns.module_load_data)(&mut handle, image.as_ptr().cast::<c_void>()) };
        if r != HIP_SUCCESS || handle.is_null() {
            return Err(Error::Unsupported("hipModuleLoadData failed"));
        }
        Ok(Module { hip: self, handle })
    }

    /// 既定ストリームを含む未完了の処理が終わるまで待つ。
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: 解決済みの関数ポインタ。
        if unsafe { (self.fns.device_synchronize)() } == HIP_SUCCESS {
            Ok(())
        } else {
            Err(Error::Unsupported("hipDeviceSynchronize failed"))
        }
    }
}

/// `hipModuleLoadData` で読み込んだコードオブジェクト。
///
/// [`Hip`] を借用している間だけ有効。Drop で `hipModuleUnload` する。
pub struct Module<'a> {
    hip: &'a Hip,
    handle: *mut c_void,
}

impl<'a> Module<'a> {
    /// モジュールからカーネル `name` を取り出す。
    ///
    /// `name` に NUL を含む場合は `Error::InvalidArgument`。
    pub fn kernel<'m>(&'m self, name: &str) -> Result<Kernel<'a, 'm>> {
        let name =
            CString::new(name).map_err(|_| Error::invalid_argument("HIP kernel name has NUL"))?;
        let mut handle: *mut c_void = core::ptr::null_mut();
        // SAFETY: モジュールハンドルは有効、name は NUL 終端。
        let r =
            unsafe { (self.hip.fns.module_get_function)(&mut handle, self.handle, name.as_ptr()) };
        if r != HIP_SUCCESS || handle.is_null() {
            return Err(Error::Unsupported("hipModuleGetFunction failed"));
        }
        Ok(Kernel {
            module: self,
            handle,
        })
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        // SAFETY: load_module が返したハンドルを一度だけ解放する。
        unsafe {
            (self.hip.fns.module_unload)(self.handle);
        }
    }
}

/// モジュール内のカーネル。モジュールを借用している間だけ有効。
pub struct Kernel<'a, 'm> {
    module: &'m Module<'a>,
    handle: *mut c_void,
}

impl Kernel<'_, '_> {
    /// カーネルを起動する。完了は待たない（[`Hip::synchronize`] で待つ）。
    ///
    /// `params` は各引数の値へのポインタを並べたもの。ポインタ引数なら
    /// デバイスポインタを保持する変数へのポインタを渡す。
    ///
    /// # Safety
    /// `params` の個数・型・順序がカーネルのシグネチャと一致し、指す先が
    /// 呼び出し中（非同期実行では完了まで）有効であること。
    pub unsafe fn launch(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        if grid.contains(&0) || block.contains(&0) {
            return Err(Error::invalid_argument(
                "HIP launch: grid and block must be non-zero",
            ));
        }
        let params_ptr = if params.is_empty() {
            core::ptr::null_mut()
        } else {
            params.as_mut_ptr()
        };
        // SAFETY: 呼び出し側がハンドルと引数の有効性を保証する。
        let r = unsafe {
            (self.module.hip.fns.module_launch_kernel)(
                self.handle,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared,
                core::ptr::null_mut(),
                params_ptr,
                core::ptr::null_mut(),
            )
        };
        if r == HIP_SUCCESS {
            Ok(())
        } else {
            Err(Error::Unsupported("hipModuleLaunchKernel failed"))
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
                    match hip.memory_info() {
                        Ok((free, total)) => {
                            assert!(total > 0);
                            assert!(free <= total);
                            assert_eq!(hip.total_memory_bytes().unwrap(), total);
                        }
                        Err(e) => assert!(matches!(e, Error::Unsupported(_)), "{e:?}"),
                    }
                }
            }
            Err(e) => {
                assert!(matches!(e, Error::Unsupported(_)), "{e:?}");
            }
        }
    }

    #[test]
    fn module_api_reports_or_falls_back() {
        match Hip::open() {
            Ok(hip) => {
                // 空のコードオブジェクトはドライバに渡す前に拒否する。
                // SAFETY: 空スライスは load_module が即座に拒否する。
                assert!(unsafe { hip.load_module(&[]) }.is_err());
                if hip.device_count().unwrap() > 0 {
                    assert!(hip.synchronize().is_ok());
                }
            }
            Err(e) => assert!(matches!(e, Error::Unsupported(_)), "{e:?}"),
        }
    }
}
