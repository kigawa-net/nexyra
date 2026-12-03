//! Level Zero のローダと最小の FFI。
//!
//! `libze_loader.so.1` を `dlopen` し、`zeInit` とデバイス列挙を解決する。
//! カーネル実行は [`crate::compute`] が `zeContextCreate` などを別途解決して行う。
//! ドライバが無い環境では `Error::Unsupported` を返す。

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
const ZE_RESULT_SUCCESS: i32 = 0;
const ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES: u32 = 0x7;
const ZE_MAX_DEVICE_NAME: usize = 256;

macro_rules! cstr {
    ($s:literal) => {
        match ::core::ffi::CStr::from_bytes_with_nul(concat!($s, "\0").as_bytes()) {
            Ok(c) => c,
            Err(_) => unreachable!(),
        }
    };
}

type DriverHandle = *mut c_void;
type DeviceHandle = *mut c_void;
type ZeInit = unsafe extern "C" fn(u32) -> i32;
type ZeDriverGet = unsafe extern "C" fn(*mut u32, *mut DriverHandle) -> i32;
type ZeDeviceGet = unsafe extern "C" fn(DriverHandle, *mut u32, *mut DeviceHandle) -> i32;
type ZeDeviceGetMemoryProperties =
    unsafe extern "C" fn(DeviceHandle, *mut u32, *mut DeviceMemoryProperties) -> i32;

/// `ze_device_memory_properties_t` のレイアウト。
///
/// ドライバが全フィールドを書き込むため、読まないフィールドもレイアウトに必要。
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct DeviceMemoryProperties {
    stype: u32,
    p_next: *mut c_void,
    flags: u32,
    max_clock_rate: u32,
    max_bus_width: u32,
    total_size: u64,
    name: [u8; ZE_MAX_DEVICE_NAME],
}

impl Default for DeviceMemoryProperties {
    fn default() -> Self {
        Self {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES,
            p_next: core::ptr::null_mut(),
            flags: 0,
            max_clock_rate: 0,
            max_bus_width: 0,
            total_size: 0,
            name: [0; ZE_MAX_DEVICE_NAME],
        }
    }
}

/// 検出した Level Zero デバイスのメモリ情報。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceMemory {
    /// メモリ名（取得できなければ空）。
    pub name: String,
    /// デバイスローカルメモリの合計（バイト）。
    pub memory_bytes: u64,
}

struct Fns {
    init: ZeInit,
    driver_get: ZeDriverGet,
    device_get: ZeDeviceGet,
    device_get_memory_properties: ZeDeviceGetMemoryProperties,
}

/// `libze_loader.so.1` を開いた Level Zero ランタイム。
pub struct LevelZero {
    handle: *mut c_void,
    fns: Fns,
}

impl LevelZero {
    /// ローダを開き、`zeInit(0)` を実行する。
    pub fn open() -> Result<Self> {
        // SAFETY: 引数は NUL 終端の静的文字列。
        let handle = unsafe { dlopen(cstr!("libze_loader.so.1").as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(Error::Unsupported("libze_loader.so.1 could not be loaded"));
        }
        // SAFETY: handle は dlopen が返した有効なハンドル。シンボル名は NUL 終端。
        let init: ZeInit = match resolve(handle, cstr!("zeInit")) {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: 上で開いたハンドルを閉じる。
                unsafe { dlclose(handle) };
                return Err(e);
            }
        };
        let driver_get: ZeDriverGet = match resolve(handle, cstr!("zeDriverGet")) {
            Ok(f) => f,
            Err(e) => {
                unsafe { dlclose(handle) };
                return Err(e);
            }
        };
        let device_get: ZeDeviceGet = match resolve(handle, cstr!("zeDeviceGet")) {
            Ok(f) => f,
            Err(e) => {
                unsafe { dlclose(handle) };
                return Err(e);
            }
        };
        let device_get_memory_properties: ZeDeviceGetMemoryProperties =
            match resolve(handle, cstr!("zeDeviceGetMemoryProperties")) {
                Ok(f) => f,
                Err(e) => {
                    unsafe { dlclose(handle) };
                    return Err(e);
                }
            };
        // SAFETY: 関数ポインタは Level Zero 仕様のシグネチャで解決済み。
        let r = unsafe { init(0) };
        if r != ZE_RESULT_SUCCESS {
            // SAFETY: ハンドルは有効で、以後使わない。
            unsafe { dlclose(handle) };
            return Err(Error::Unsupported("zeInit failed"));
        }
        Ok(Self {
            handle,
            fns: Fns {
                init,
                driver_get,
                device_get,
                device_get_memory_properties,
            },
        })
    }

    /// ドライバ数。
    pub fn driver_count(&self) -> Result<u32> {
        let mut count = 0u32;
        // SAFETY: count は有効な出力先で、ドライバ配列は null（問い合わせのみ）。
        let r = unsafe { (self.fns.driver_get)(&mut count, core::ptr::null_mut()) };
        if r != ZE_RESULT_SUCCESS {
            return Err(Error::Unsupported("zeDriverGet failed"));
        }
        Ok(count)
    }

    /// 全ドライバのデバイス数。
    pub fn device_count(&self) -> Result<u32> {
        let drivers = self.driver_count()? as usize;
        if drivers == 0 {
            return Ok(0);
        }
        let mut handles = vec![core::ptr::null_mut(); drivers];
        let mut count = drivers as u32;
        // SAFETY: handles は count 個の要素を持つ。
        let r = unsafe { (self.fns.driver_get)(&mut count, handles.as_mut_ptr()) };
        if r != ZE_RESULT_SUCCESS {
            return Err(Error::Unsupported("zeDriverGet failed"));
        }
        let mut total = 0u32;
        for driver in handles.into_iter().take(count as usize) {
            let mut n = 0u32;
            // SAFETY: driver は zeDriverGet が返した有効なハンドル。配列は null。
            let r = unsafe { (self.fns.device_get)(driver, &mut n, core::ptr::null_mut()) };
            if r != ZE_RESULT_SUCCESS {
                return Err(Error::Unsupported("zeDeviceGet failed"));
            }
            total = total.saturating_add(n);
        }
        Ok(total)
    }

    /// `zeInit` を再度呼ぶ（テスト用）。
    pub fn reinit(&self) -> Result<()> {
        // SAFETY: 解決済みの関数ポインタ。
        let r = unsafe { (self.fns.init)(0) };
        if r == ZE_RESULT_SUCCESS {
            Ok(())
        } else {
            Err(Error::Unsupported("zeInit failed"))
        }
    }

    /// 全ドライバのデバイスごとに、メモリ名とデバイスローカルメモリの合計を返す。
    ///
    /// メモリプロパティを持たないデバイスは `memory_bytes = 0` になる。
    pub fn memory_info(&self) -> Result<Vec<DeviceMemory>> {
        let mut out = Vec::new();
        for driver in self.drivers()? {
            for device in self.devices(driver)? {
                let mut count = 0u32;
                // SAFETY: device は有効なハンドル。count は有効な出力先で、配列は null。
                let r = unsafe {
                    (self.fns.device_get_memory_properties)(
                        device,
                        &mut count,
                        core::ptr::null_mut(),
                    )
                };
                if r != ZE_RESULT_SUCCESS {
                    return Err(Error::Unsupported("zeDeviceGetMemoryProperties failed"));
                }
                let mut properties = vec![DeviceMemoryProperties::default(); count as usize];
                let mut got = count;
                // SAFETY: properties は got 個以上の要素を持つ。
                let r = unsafe {
                    (self.fns.device_get_memory_properties)(
                        device,
                        &mut got,
                        properties.as_mut_ptr(),
                    )
                };
                if r != ZE_RESULT_SUCCESS {
                    return Err(Error::Unsupported("zeDeviceGetMemoryProperties failed"));
                }
                let properties = &properties[..(got as usize).min(properties.len())];
                let memory_bytes = properties
                    .iter()
                    .map(|p| p.total_size)
                    .fold(0u64, u64::saturating_add);
                let name = properties
                    .first()
                    .map(|p| c_string(&p.name))
                    .unwrap_or_default();
                out.push(DeviceMemory { name, memory_bytes });
            }
        }
        Ok(out)
    }

    fn drivers(&self) -> Result<Vec<DriverHandle>> {
        let count = self.driver_count()?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut handles = vec![core::ptr::null_mut(); count as usize];
        let mut got = count;
        // SAFETY: handles は got 個の要素を持つ。
        let r = unsafe { (self.fns.driver_get)(&mut got, handles.as_mut_ptr()) };
        if r != ZE_RESULT_SUCCESS {
            return Err(Error::Unsupported("zeDriverGet failed"));
        }
        handles.truncate((got as usize).min(handles.len()));
        Ok(handles)
    }

    fn devices(&self, driver: DriverHandle) -> Result<Vec<DeviceHandle>> {
        let mut count = 0u32;
        // SAFETY: driver は有効なハンドル。count は有効な出力先で、配列は null。
        let r = unsafe { (self.fns.device_get)(driver, &mut count, core::ptr::null_mut()) };
        if r != ZE_RESULT_SUCCESS {
            return Err(Error::Unsupported("zeDeviceGet failed"));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut handles = vec![core::ptr::null_mut(); count as usize];
        let mut got = count;
        // SAFETY: handles は got 個の要素を持つ。
        let r = unsafe { (self.fns.device_get)(driver, &mut got, handles.as_mut_ptr()) };
        if r != ZE_RESULT_SUCCESS {
            return Err(Error::Unsupported("zeDeviceGet failed"));
        }
        handles.truncate((got as usize).min(handles.len()));
        Ok(handles)
    }
}

fn c_string(bytes: &[u8]) -> String {
    let len = bytes.iter().position(|&c| c == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..len]).into_owned()
}

impl Drop for LevelZero {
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
        return Err(Error::Unsupported("Level Zero symbol not found"));
    }
    // SAFETY: 呼び出し側が期待する型は Level Zero の関数ポインタ型。
    Ok(unsafe { transmute_copy::<*mut c_void, T>(&sym) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_properties_layout_matches_header() {
        assert_eq!(core::mem::size_of::<DeviceMemoryProperties>(), 296);
        assert_eq!(core::mem::offset_of!(DeviceMemoryProperties, stype), 0);
        assert_eq!(core::mem::offset_of!(DeviceMemoryProperties, p_next), 8);
        assert_eq!(core::mem::offset_of!(DeviceMemoryProperties, flags), 16);
        assert_eq!(
            core::mem::offset_of!(DeviceMemoryProperties, max_clock_rate),
            20
        );
        assert_eq!(
            core::mem::offset_of!(DeviceMemoryProperties, max_bus_width),
            24
        );
        assert_eq!(
            core::mem::offset_of!(DeviceMemoryProperties, total_size),
            32
        );
        assert_eq!(core::mem::offset_of!(DeviceMemoryProperties, name), 40);
    }

    #[test]
    fn probe_reports_or_rejects_without_driver() {
        match LevelZero::open() {
            Ok(lz) => {
                assert!(lz.driver_count().unwrap() >= 1);
                // デバイスが無い環境でも 0 で成功してよい。
                let devices = lz.device_count().unwrap();
                assert!(lz.memory_info().unwrap().len() == devices as usize);
                lz.reinit().unwrap();
            }
            Err(e) => {
                assert!(matches!(e, Error::Unsupported(_)), "{e:?}");
            }
        }
    }
}
