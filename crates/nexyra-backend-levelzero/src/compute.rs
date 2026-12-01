//! Level Zero で要素加算を実行する最小実装。
//!
//! 共有メモリ（USM）にデータを置き、`nexyra-kernel` が組み立てた SPIR-V を
//! `zeModuleCreate` で読み込み、`main` を起動する。ドライバが無い環境では
//! `Error::Unsupported` を返す。オブジェクトは成功・失敗にかかわらず破棄する。

use core::ffi::{c_char, c_int, c_void};
use core::mem::transmute_copy;
use core::ptr;

use nexyra_core::{Error, Result};

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
const OK: i32 = 0;

const ST_CONTEXT: u32 = 0x0d;
const ST_QUEUE: u32 = 0x0e;
const ST_LIST: u32 = 0x0f;
const ST_DEV_ALLOC: u32 = 0x15;
const ST_HOST_ALLOC: u32 = 0x16;
const ST_MODULE: u32 = 0x1b;
const ST_KERNEL: u32 = 0x1d;
const ST_QUEUE_GROUP: u32 = 0x06;

const QUEUE_MODE_SYNC: u32 = 1;
const QUEUE_PRIORITY_NORMAL: u32 = 0;
const MODULE_FORMAT_SPIRV: u32 = 0;
const GROUP_FLAG_COMPUTE: u32 = 1;

macro_rules! cstr {
    ($s:literal) => {
        match ::core::ffi::CStr::from_bytes_with_nul(concat!($s, "\0").as_bytes()) {
            Ok(c) => c,
            Err(_) => unreachable!(),
        }
    };
}

type Handle = *mut c_void;

#[repr(C)]
struct ContextDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
struct QueueDesc {
    stype: u32,
    p_next: *const c_void,
    ordinal: u32,
    index: u32,
    flags: u32,
    mode: u32,
    priority: u32,
}

#[repr(C)]
struct ListDesc {
    stype: u32,
    p_next: *const c_void,
    ordinal: u32,
    flags: u32,
}

#[repr(C)]
struct DevAllocDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    ordinal: u32,
}

#[repr(C)]
struct HostAllocDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
struct ModuleDesc {
    stype: u32,
    p_next: *const c_void,
    format: u32,
    input_size: usize,
    input: *const u8,
    build_flags: *const c_char,
    constants: *const c_void,
}

#[repr(C)]
struct KernelDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    name: *const c_char,
}

#[repr(C)]
struct GroupCount {
    x: u32,
    y: u32,
    z: u32,
}

#[repr(C)]
struct QueueGroupProps {
    stype: u32,
    p_next: *mut c_void,
    flags: u32,
    max_pattern: usize,
    num_queues: u32,
}

struct Fns {
    init: unsafe extern "C" fn(u32) -> i32,
    driver_get: unsafe extern "C" fn(*mut u32, *mut Handle) -> i32,
    device_get: unsafe extern "C" fn(Handle, *mut u32, *mut Handle) -> i32,
    group_props: unsafe extern "C" fn(Handle, *mut u32, *mut QueueGroupProps) -> i32,
    context_create: unsafe extern "C" fn(Handle, *const ContextDesc, *mut Handle) -> i32,
    context_destroy: unsafe extern "C" fn(Handle) -> i32,
    queue_create: unsafe extern "C" fn(Handle, Handle, *const QueueDesc, *mut Handle) -> i32,
    queue_destroy: unsafe extern "C" fn(Handle) -> i32,
    list_create: unsafe extern "C" fn(Handle, Handle, *const ListDesc, *mut Handle) -> i32,
    list_destroy: unsafe extern "C" fn(Handle) -> i32,
    list_close: unsafe extern "C" fn(Handle) -> i32,
    mem_alloc: unsafe extern "C" fn(
        Handle,
        *const DevAllocDesc,
        *const HostAllocDesc,
        usize,
        usize,
        Handle,
        *mut *mut c_void,
    ) -> i32,
    mem_free: unsafe extern "C" fn(Handle, *mut c_void) -> i32,
    module_create:
        unsafe extern "C" fn(Handle, Handle, *const ModuleDesc, *mut Handle, *mut Handle) -> i32,
    module_destroy: unsafe extern "C" fn(Handle) -> i32,
    kernel_create: unsafe extern "C" fn(Handle, *const KernelDesc, *mut Handle) -> i32,
    kernel_destroy: unsafe extern "C" fn(Handle) -> i32,
    kernel_set_arg: unsafe extern "C" fn(Handle, u32, usize, *const c_void) -> i32,
    kernel_set_group: unsafe extern "C" fn(Handle, u32, u32, u32) -> i32,
    append_launch:
        unsafe extern "C" fn(Handle, Handle, *const GroupCount, Handle, u32, *mut Handle) -> i32,
    queue_execute: unsafe extern "C" fn(Handle, u32, *mut Handle, Handle) -> i32,
    queue_sync: unsafe extern "C" fn(Handle, u64) -> i32,
}

struct Loader {
    handle: *mut c_void,
    fns: Fns,
}

impl Loader {
    fn open() -> Result<Self> {
        // SAFETY: NUL 終端の静的文字列。
        let handle = unsafe { dlopen(cstr!("libze_loader.so.1").as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(Error::Unsupported("libze_loader.so.1 could not be loaded"));
        }
        // シンボル名は NUL 終端。ハンドルは有効。
        let fns = {
            Fns {
                init: resolve(handle, cstr!("zeInit"))?,
                driver_get: resolve(handle, cstr!("zeDriverGet"))?,
                device_get: resolve(handle, cstr!("zeDeviceGet"))?,
                group_props: resolve(handle, cstr!("zeDeviceGetCommandQueueGroupProperties"))?,
                context_create: resolve(handle, cstr!("zeContextCreate"))?,
                context_destroy: resolve(handle, cstr!("zeContextDestroy"))?,
                queue_create: resolve(handle, cstr!("zeCommandQueueCreate"))?,
                queue_destroy: resolve(handle, cstr!("zeCommandQueueDestroy"))?,
                list_create: resolve(handle, cstr!("zeCommandListCreate"))?,
                list_destroy: resolve(handle, cstr!("zeCommandListDestroy"))?,
                list_close: resolve(handle, cstr!("zeCommandListClose"))?,
                mem_alloc: resolve(handle, cstr!("zeMemAllocShared"))?,
                mem_free: resolve(handle, cstr!("zeMemFree"))?,
                module_create: resolve(handle, cstr!("zeModuleCreate"))?,
                module_destroy: resolve(handle, cstr!("zeModuleDestroy"))?,
                kernel_create: resolve(handle, cstr!("zeKernelCreate"))?,
                kernel_destroy: resolve(handle, cstr!("zeKernelDestroy"))?,
                kernel_set_arg: resolve(handle, cstr!("zeKernelSetArgumentValue"))?,
                kernel_set_group: resolve(handle, cstr!("zeKernelSetGroupSize"))?,
                append_launch: resolve(handle, cstr!("zeCommandListAppendLaunchKernel"))?,
                queue_execute: resolve(handle, cstr!("zeCommandQueueExecuteCommandLists"))?,
                queue_sync: resolve(handle, cstr!("zeCommandQueueSynchronize"))?,
            }
        };
        // SAFETY: 解決済みの関数ポインタ。
        if unsafe { (fns.init)(0) } != OK {
            // SAFETY: ハンドルは有効。
            unsafe { dlclose(handle) };
            return Err(Error::Unsupported("zeInit failed"));
        }
        Ok(Self { handle, fns })
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        // SAFETY: open で得たハンドルを一度だけ閉じる。
        unsafe {
            dlclose(self.handle);
        }
    }
}

fn resolve<T: Copy>(handle: *mut c_void, symbol: &core::ffi::CStr) -> Result<T> {
    // SAFETY: ハンドルは有効、シンボル名は NUL 終端。
    let sym = unsafe { dlsym(handle, symbol.as_ptr()) };
    if sym.is_null() {
        return Err(Error::Unsupported("Level Zero symbol not found"));
    }
    // SAFETY: 呼び出し側の型は Level Zero の関数ポインタ型。
    Ok(unsafe { transmute_copy::<*mut c_void, T>(&sym) })
}

struct Resources<'a> {
    loader: &'a Loader,
    context: Handle,
    queue: Handle,
    list: Handle,
    module: Handle,
    kernel: Handle,
    buffers: Vec<*mut c_void>,
}

impl Drop for Resources<'_> {
    fn drop(&mut self) {
        let f = &self.loader.fns;
        // SAFETY: 各ハンドルは作成済みか null。null は呼ばない。
        unsafe {
            if !self.kernel.is_null() {
                (f.kernel_destroy)(self.kernel);
            }
            if !self.module.is_null() {
                (f.module_destroy)(self.module);
            }
            if !self.list.is_null() {
                (f.list_destroy)(self.list);
            }
            if !self.queue.is_null() {
                (f.queue_destroy)(self.queue);
            }
            for b in &self.buffers {
                if !b.is_null() {
                    (f.mem_free)(self.context, *b);
                }
            }
            if !self.context.is_null() {
                (f.context_destroy)(self.context);
            }
        }
    }
}

/// カーネル引数の 1 つ。
enum Arg {
    /// `inputs` と出力を含めたバッファ番号。
    Buffer(usize),
    /// `u32` の値引数。
    U32(u32),
}

/// 入力を共有メモリ（USM）へ置き、1 カーネルを同期実行して出力を返す。
///
/// バッファ番号は `inputs` の順に 0 から始まり、出力が最後
/// （`inputs.len()`）になる。`args` はカーネル引数の順序。
fn dispatch(
    spirv: &[u32],
    inputs: &[&[f32]],
    out_len: usize,
    args: &[Arg],
    group: (u32, u32, u32),
    groups: (u32, u32, u32),
) -> Result<Vec<f32>> {
    if group.0 == 0 || group.1 == 0 || group.2 == 0 {
        return Err(Error::invalid_argument(
            "levelzero: group size must be non-zero",
        ));
    }
    if groups.0 == 0 || groups.1 == 0 || groups.2 == 0 {
        return Err(Error::invalid_argument(
            "levelzero: group count must be non-zero",
        ));
    }
    let loader = Loader::open()?;
    let f = &loader.fns;
    let (driver, device) = first_device(&loader)?;
    let ordinal = compute_ordinal(&loader, device)?;

    let mut r = Resources {
        loader: &loader,
        context: ptr::null_mut(),
        queue: ptr::null_mut(),
        list: ptr::null_mut(),
        module: ptr::null_mut(),
        kernel: ptr::null_mut(),
        buffers: Vec::new(),
    };

    let ctx_desc = ContextDesc {
        stype: ST_CONTEXT,
        p_next: ptr::null(),
        flags: 0,
    };
    // SAFETY: 記述子と出力先は有効。
    if unsafe { (f.context_create)(driver, &ctx_desc, &mut r.context) } != OK {
        return Err(Error::Unsupported("zeContextCreate failed"));
    }
    let q_desc = QueueDesc {
        stype: ST_QUEUE,
        p_next: ptr::null(),
        ordinal,
        index: 0,
        flags: 0,
        mode: QUEUE_MODE_SYNC,
        priority: QUEUE_PRIORITY_NORMAL,
    };
    // SAFETY: 同上。
    if unsafe { (f.queue_create)(r.context, device, &q_desc, &mut r.queue) } != OK {
        return Err(Error::Unsupported("zeCommandQueueCreate failed"));
    }
    let l_desc = ListDesc {
        stype: ST_LIST,
        p_next: ptr::null(),
        ordinal,
        flags: 0,
    };
    // SAFETY: 同上。
    if unsafe { (f.list_create)(r.context, device, &l_desc, &mut r.list) } != OK {
        return Err(Error::Unsupported("zeCommandListCreate failed"));
    }

    // 入力バッファ + 出力バッファ。
    let buffer_count = inputs.len() + 1;
    let mut sizes = Vec::with_capacity(buffer_count);
    for input in inputs {
        sizes.push(input.len().checked_mul(4).ok_or(Error::Overflow)?);
    }
    sizes.push(out_len.checked_mul(4).ok_or(Error::Overflow)?);
    let mut ptrs = vec![ptr::null_mut::<c_void>(); buffer_count];
    let dev_desc = DevAllocDesc {
        stype: ST_DEV_ALLOC,
        p_next: ptr::null(),
        flags: 0,
        ordinal: 0,
    };
    let host_desc = HostAllocDesc {
        stype: ST_HOST_ALLOC,
        p_next: ptr::null(),
        flags: 0,
    };
    for (p, &bytes) in ptrs.iter_mut().zip(&sizes) {
        // SAFETY: 記述子は有効。
        if unsafe {
            (f.mem_alloc)(
                r.context,
                &dev_desc,
                &host_desc,
                bytes,
                64,
                device,
                p as *mut *mut c_void,
            )
        } != OK
        {
            return Err(Error::Unsupported("zeMemAllocShared failed"));
        }
        r.buffers.push(*p);
    }
    // SAFETY: 確保済みの共有メモリにホストから書き込む。
    unsafe {
        for (i, input) in inputs.iter().enumerate() {
            ptr::copy_nonoverlapping(input.as_ptr(), ptrs[i].cast::<f32>(), input.len());
        }
    }

    let mut binary = Vec::with_capacity(spirv.len() * 4);
    for w in spirv {
        binary.extend_from_slice(&w.to_le_bytes());
    }
    let m_desc = ModuleDesc {
        stype: ST_MODULE,
        p_next: ptr::null(),
        format: MODULE_FORMAT_SPIRV,
        input_size: binary.len(),
        input: binary.as_ptr(),
        build_flags: ptr::null(),
        constants: ptr::null(),
    };
    let mut log: Handle = ptr::null_mut();
    // SAFETY: 記述子は有効で binary は呼び出し中生存。
    if unsafe { (f.module_create)(r.context, device, &m_desc, &mut r.module, &mut log) } != OK {
        return Err(Error::Unsupported(
            "zeModuleCreate failed (SPIR-V rejected)",
        ));
    }
    let k_desc = KernelDesc {
        stype: ST_KERNEL,
        p_next: ptr::null(),
        flags: 0,
        name: cstr!("main").as_ptr(),
    };
    // SAFETY: 同上。
    if unsafe { (f.kernel_create)(r.module, &k_desc, &mut r.kernel) } != OK {
        return Err(Error::Unsupported("zeKernelCreate failed"));
    }
    // SAFETY: ハンドルは有効。
    if unsafe { (f.kernel_set_group)(r.kernel, group.0, group.1, group.2) } != OK {
        return Err(Error::Unsupported("zeKernelSetGroupSize failed"));
    }
    for (i, arg) in args.iter().enumerate() {
        let (size, value): (usize, *const c_void) = match arg {
            Arg::Buffer(index) => {
                let Some(ptr) = ptrs.get(*index) else {
                    return Err(Error::invalid_argument(
                        "levelzero: buffer index out of range",
                    ));
                };
                (
                    core::mem::size_of::<*mut c_void>(),
                    (ptr as *const *mut c_void).cast(),
                )
            }
            Arg::U32(v) => (core::mem::size_of::<u32>(), (v as *const u32).cast()),
        };
        // SAFETY: 引数の型とサイズはカーネルの契約と一致する。
        if unsafe { (f.kernel_set_arg)(r.kernel, i as u32, size, value) } != OK {
            return Err(Error::Unsupported("zeKernelSetArgumentValue failed"));
        }
    }
    let count = GroupCount {
        x: groups.0,
        y: groups.1,
        z: groups.2,
    };
    // SAFETY: ハンドルは有効、count はローカル。
    if unsafe {
        (f.append_launch)(
            r.list,
            r.kernel,
            &count,
            ptr::null_mut(),
            0,
            ptr::null_mut(),
        )
    } != OK
    {
        return Err(Error::Unsupported("zeCommandListAppendLaunchKernel failed"));
    }
    // SAFETY: 同上。
    if unsafe { (f.list_close)(r.list) } != OK {
        return Err(Error::Unsupported("zeCommandListClose failed"));
    }
    // SAFETY: 同上。
    if unsafe { (f.queue_execute)(r.queue, 1, &mut r.list, ptr::null_mut()) } != OK {
        return Err(Error::Unsupported(
            "zeCommandQueueExecuteCommandLists failed",
        ));
    }
    // SAFETY: 同上。無期限に待つ。
    if unsafe { (f.queue_sync)(r.queue, u64::MAX) } != OK {
        return Err(Error::Unsupported("zeCommandQueueSynchronize failed"));
    }

    let mut out = vec![0.0f32; out_len];
    // SAFETY: 出力バッファから読み戻す。
    unsafe {
        ptr::copy_nonoverlapping(ptrs[inputs.len()].cast::<f32>(), out.as_mut_ptr(), out_len);
    }
    Ok(out)
}

fn group_count(elements: usize, local: u32) -> Result<u32> {
    let elements = u32::try_from(elements).map_err(|_| Error::Overflow)?;
    Ok(elements.div_ceil(local))
}

/// `out[i] = a[i] + b[i]` を Level Zero で計算する。
///
/// 長さは 3 つとも同じで 0 より大きいこと。SIMD 幅 64 で起動する。
pub fn add(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    if a.len() != b.len() || a.len() != out.len() || a.is_empty() {
        return Err(Error::invalid_argument(
            "levelzero: a, b, out must have the same non-zero length",
        ));
    }
    let count = u32::try_from(a.len()).map_err(|_| Error::Overflow)?;
    let group = nexyra_kernel::kernels::LOCAL_SIZE_X;
    let got = dispatch(
        &nexyra_kernel::kernels::elementwise_add_kernel(),
        &[a, b],
        a.len(),
        &[
            Arg::Buffer(0),
            Arg::Buffer(1),
            Arg::Buffer(2),
            Arg::U32(count),
        ],
        (group, 1, 1),
        (group_count(a.len(), group)?, 1, 1),
    )?;
    out.copy_from_slice(&got);
    Ok(())
}

/// 行優先 f32 の行列積 `C[m,n] = A[m,k] * B[k,n]` を Level Zero で計算する。
///
/// [`nexyra_kernel::kernels::matmul_f32_kernel`] を使う。32x32 タイル、
/// `LocalSize = 16, 16, 1`、ディスパッチは `(ceil(n/32), ceil(m/32), 1)`。
///
/// - `a.len() != m*k` または `b.len() != k*n` は `Error::Shape`。
/// - 次元が `u32` に収まらない、または積がオーバーフローする場合は `Error::Overflow`。
/// - `m == 0` または `n == 0` は空、`k == 0` は 0 埋めを返す（いずれも起動しない）。
pub fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
    let mk = m.checked_mul(k).ok_or(Error::Overflow)?;
    let kn = k.checked_mul(n).ok_or(Error::Overflow)?;
    let mn = m.checked_mul(n).ok_or(Error::Overflow)?;
    if a.len() != mk || b.len() != kn {
        return Err(Error::Shape {
            message: format!(
                "levelzero matmul: expected a.len()={mk} (m*k), b.len()={kn} (k*n), got {} and {}",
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
    let tile = nexyra_kernel::kernels::MATMUL32_TILE;
    let local = nexyra_kernel::kernels::MATMUL32_LOCAL;
    dispatch(
        &nexyra_kernel::kernels::matmul_f32_kernel(),
        &[a, b],
        mn,
        &[
            Arg::Buffer(0),
            Arg::Buffer(1),
            Arg::Buffer(2),
            Arg::U32(m32),
            Arg::U32(k32),
            Arg::U32(n32),
        ],
        (local, local, 1),
        (n32.div_ceil(tile), m32.div_ceil(tile), 1),
    )
}

fn first_device(loader: &Loader) -> Result<(Handle, Handle)> {
    let f = &loader.fns;
    let mut drivers = 0u32;
    // SAFETY: 出力先は有効、配列は null。
    if unsafe { (f.driver_get)(&mut drivers, ptr::null_mut()) } != OK || drivers == 0 {
        return Err(Error::Unsupported("no Level Zero driver"));
    }
    let mut handles = vec![ptr::null_mut(); drivers as usize];
    let mut count = drivers;
    // SAFETY: handles は count 個。
    if unsafe { (f.driver_get)(&mut count, handles.as_mut_ptr()) } != OK {
        return Err(Error::Unsupported("zeDriverGet failed"));
    }
    for driver in handles.into_iter().take(count as usize) {
        let mut n = 0u32;
        // SAFETY: driver は有効。
        if unsafe { (f.device_get)(driver, &mut n, ptr::null_mut()) } == OK && n > 0 {
            let mut device = ptr::null_mut();
            let mut one = 1u32;
            // SAFETY: device は 1 要素。
            if unsafe { (f.device_get)(driver, &mut one, &mut device) } == OK {
                return Ok((driver, device));
            }
        }
    }
    Err(Error::Unsupported("no Level Zero device"))
}

fn compute_ordinal(loader: &Loader, device: Handle) -> Result<u32> {
    let f = &loader.fns;
    let mut count = 0u32;
    // SAFETY: 出力先は有効、配列は null。
    if unsafe { (f.group_props)(device, &mut count, ptr::null_mut()) } != OK || count == 0 {
        return Err(Error::Unsupported("no command queue groups"));
    }
    let mut props: Vec<QueueGroupProps> = (0..count)
        .map(|_| QueueGroupProps {
            stype: ST_QUEUE_GROUP,
            p_next: ptr::null_mut(),
            flags: 0,
            max_pattern: 0,
            num_queues: 0,
        })
        .collect();
    // SAFETY: props は count 個。
    if unsafe { (f.group_props)(device, &mut count, props.as_mut_ptr()) } != OK {
        return Err(Error::Unsupported(
            "zeDeviceGetCommandQueueGroupProperties failed",
        ));
    }
    for (i, p) in props.iter().enumerate().take(count as usize) {
        if p.flags & GROUP_FLAG_COMPUTE != 0 {
            return Ok(i as u32);
        }
    }
    Err(Error::Unsupported("no compute command queue group"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_matches_cpu_or_falls_back() {
        let a = [1.0f32, -2.0, 3.5, 0.0];
        let b = [0.5f32, 2.0, -1.5, 4.0];
        let mut out = [0.0f32; 4];
        match add(&a, &b, &mut out) {
            Ok(()) => assert_eq!(out, [1.5, 0.0, 2.0, 4.0]),
            Err(e) => assert!(matches!(e, Error::Unsupported(_)), "{e:?}"),
        }
    }

    #[test]
    fn rejects_bad_lengths() {
        assert!(add(&[1.0], &[1.0, 2.0], &mut [0.0, 0.0]).is_err());
        assert!(add(&[], &[], &mut []).is_err());
    }

    #[test]
    fn matmul_matches_cpu_or_falls_back() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
        let (m, k, n) = (3, 2, 3);
        match matmul(&a, &b, m, k, n) {
            Ok(got) => {
                let mut want = vec![0.0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        want[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
                    }
                }
                assert_eq!(got, want);
            }
            Err(e) => assert!(matches!(e, Error::Unsupported(_)), "{e:?}"),
        }
    }

    #[test]
    fn matmul_handles_edge_shapes() {
        assert_eq!(matmul(&[], &[], 0, 0, 3).unwrap(), Vec::<f32>::new());
        assert_eq!(matmul(&[], &[], 2, 0, 3).unwrap(), vec![0.0; 6]);
        assert!(matmul(&[1.0], &[1.0], 2, 1, 2).is_err());
    }

    #[test]
    fn matmul_crosses_tile_boundaries() {
        // 32 の倍数でない形状（33 x 35 x 33）を小さな整数で作り、厳密に比較する。
        let (m, k, n) = (33usize, 35, 33);
        let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 - 3.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 - 2.0).collect();
        let got = match matmul(&a, &b, m, k, n) {
            Ok(got) => got,
            Err(e) => {
                assert!(matches!(e, Error::Unsupported(_)), "{e:?}");
                return;
            }
        };
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                want[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
            }
        }
        assert_eq!(got, want);
    }
}
