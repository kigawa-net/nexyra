//! # nexyra-backend-vulkan
//!
//! Vulkan Compute バックエンド（Phase 4 の最小ランタイム）。
//!
//! 外部 crate を使わず、`libvulkan.so.1` を `dlopen` して Vulkan を直接呼ぶ。
//! 実装している演算は FP32 の要素加算 [`VulkanBackend::add`] と行列積 [`VulkanBackend::matmul`] で、
//! シェーダは [`nexyra_kernel::kernels`] が SPIR-V バイナリとして組み立てる。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。
//!
//! unsafe は Vulkan への FFI 呼び出しに限定している。各ブロックの `SAFETY`
//! コメントに根拠を記す。

#![deny(unsafe_op_in_unsafe_fn)]

mod ffi;

use core::ffi::c_void;
use core::ptr;
use std::sync::Mutex;

use nexyra_core::{Error, Result};

use ffi::{check, cstr, Fns, Handle, Library};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-backend-vulkan";

/// 要素演算の dispatch で保証される X 方向ワークグループ数の下限（仕様上の最小値）。
const MAX_GROUPS: u32 = 65_535;

/// Vulkan デバイスの情報。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// デバイス名（`vkGetPhysicalDeviceProperties` の `deviceName`）。
    pub name: String,
    /// デバイスがサポートする Vulkan API バージョン `(major, minor, patch)`。
    pub api_version: (u32, u32, u32),
    /// PCI ベンダ ID。
    pub vendor_id: u32,
    /// 使用している compute キューファミリの番号。
    pub compute_queue_family: u32,
    /// そのキューファミリのキュー数。
    pub queue_count: u32,
}

/// ローダ・インスタンス・関数テーブルの組。Drop でインスタンスを破棄する。
///
/// フィールドの宣言順により、`Drop::drop`（インスタンス破棄）の後に
/// `lib`（`dlclose`）が落ちる。
struct Context {
    fns: Fns,
    instance: ffi::Instance,
    _lib: Library,
}

impl Context {
    fn new() -> Result<Self> {
        let lib = Library::open()?;
        let app = ffi::ApplicationInfo {
            s_type: ffi::ST_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: cstr!("nexyra").as_ptr(),
            application_version: 1,
            p_engine_name: cstr!("nexyra").as_ptr(),
            engine_version: 1,
            api_version: 1 << 22, // Vulkan 1.0
        };
        let info = ffi::InstanceCreateInfo {
            s_type: ffi::ST_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        // SAFETY: info は有効なスタック上の構造体で、参照先（app）も生存している。
        let instance = unsafe { lib.create_instance(&info)? };
        // SAFETY: instance は直前に作成した有効なインスタンス。
        match unsafe { lib.load_fns(instance) } {
            Ok(fns) => Ok(Self {
                fns,
                instance,
                _lib: lib,
            }),
            Err(e) => {
                // 関数テーブルが揃わなかった場合でもインスタンスは破棄する。
                type DestroyInstance = unsafe extern "C" fn(ffi::Instance, *const c_void);
                // SAFETY: vkDestroyInstance は DestroyInstance のシグネチャを持つ。
                if let Ok(d) =
                    unsafe { lib.resolve::<DestroyInstance>(instance, cstr!("vkDestroyInstance")) }
                {
                    // SAFETY: instance は有効で、以後使わない。
                    unsafe { d(instance, ptr::null()) };
                }
                Err(e)
            }
        }
    }

    fn physical_devices(&self) -> Result<Vec<ffi::PhysicalDevice>> {
        let mut count = 0u32;
        // SAFETY: instance は有効、count は有効な出力先、デバイス配列はヌル（個数の問い合わせ）。
        let r = unsafe {
            (self.fns.enumerate_physical_devices)(self.instance, &mut count, ptr::null_mut())
        };
        check(r, "vkEnumeratePhysicalDevices")?;
        let mut devices = vec![ffi::PhysicalDevice::NULL; count as usize];
        if count == 0 {
            return Ok(devices);
        }
        // SAFETY: devices は count 個分の領域を持つ。
        let r = unsafe {
            (self.fns.enumerate_physical_devices)(self.instance, &mut count, devices.as_mut_ptr())
        };
        if r != ffi::INCOMPLETE {
            check(r, "vkEnumeratePhysicalDevices")?;
        }
        devices.truncate(count as usize);
        Ok(devices)
    }

    /// compute 対応のキューファミリを探し `(index, properties)` を返す。
    fn compute_family(&self, pd: ffi::PhysicalDevice) -> Option<(u32, ffi::QueueFamilyProperties)> {
        let mut count = 0u32;
        // SAFETY: pd は列挙で得た有効なハンドル。ヌル配列は個数の問い合わせ。
        unsafe { (self.fns.get_queue_family_properties)(pd, &mut count, ptr::null_mut()) };
        let mut props = vec![ffi::QueueFamilyProperties::default(); count as usize];
        // SAFETY: props は count 個分の領域を持つ。
        unsafe { (self.fns.get_queue_family_properties)(pd, &mut count, props.as_mut_ptr()) };
        props.truncate(count as usize);
        props
            .into_iter()
            .enumerate()
            .find(|(_, p)| p.queue_flags & ffi::QUEUE_COMPUTE_BIT != 0 && p.queue_count > 0)
            .map(|(i, p)| (i as u32, p))
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: instance は new() で作成した有効なインスタンスで、
        // 子オブジェクト（デバイス）は VulkanBackend::drop で先に破棄済み。
        unsafe { (self.fns.destroy_instance)(self.instance, ptr::null()) };
    }
}

/// Vulkan Compute バックエンド。
///
/// 初期化時にデバイス・キュー・コマンドプール・要素加算パイプラインを作る。
/// 破棄時は device → instance → ローダの順に解放する。
pub struct VulkanBackend {
    device: ffi::Device,
    queue: ffi::Queue,
    queue_family: u32,
    command_pool: Handle,
    set_layout: Handle,
    pipeline_layout: Handle,
    pipeline: Handle,
    matmul_pipeline_layout: Handle,
    matmul_pipeline: Handle,
    mem_props: ffi::PhysicalDeviceMemoryProperties,
    info: DeviceInfo,
    /// キューとコマンドプールは外部同期が必要なので、呼び出しを直列化する。
    lock: Mutex<()>,
    /// 最後に宣言する（`Drop::drop` の後に解放される）。
    ctx: Context,
}

// SAFETY: Vulkan のハンドルはスレッドをまたいで渡せる。外部同期が必要な
// キュー・コマンドプールの操作は `lock` で直列化している。
unsafe impl Send for VulkanBackend {}
// SAFETY: 上と同じ。`&self` から行う可変操作はすべて `lock` 下で行う。
unsafe impl Sync for VulkanBackend {}

impl VulkanBackend {
    /// Vulkan ローダがあり、compute 対応デバイスが 1 つ以上あるか。
    ///
    /// インスタンス作成とデバイス列挙だけを試し、後始末して結果を返す。
    pub fn is_available() -> bool {
        let Ok(ctx) = Context::new() else {
            return false;
        };
        match ctx.physical_devices() {
            Ok(pds) => pds.iter().any(|&pd| ctx.compute_family(pd).is_some()),
            Err(_) => false,
        }
    }

    /// 列挙できる物理デバイスの数。
    pub fn device_count() -> Result<usize> {
        Ok(Context::new()?.physical_devices()?.len())
    }

    /// 最初に初期化できたデバイスでバックエンドを作る。
    ///
    /// 物理デバイスを列挙順に試し、compute キューを持ち初期化に成功した最初の 1 台を使う。
    pub fn new() -> Result<Self> {
        let count = Self::device_count()?;
        let mut last = Error::Unsupported("no Vulkan physical device");
        for index in 0..count {
            match Self::with_device_index(index) {
                Ok(b) => return Ok(b),
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    /// 列挙順で `index` 番目の物理デバイスでバックエンドを作る。
    pub fn with_device_index(index: usize) -> Result<Self> {
        let ctx = Context::new()?;
        let pds = ctx.physical_devices()?;
        let Some(&pd) = pds.get(index) else {
            return Err(Error::InvalidArgument {
                message: format!("Vulkan device index {index} out of range ({})", pds.len()),
            });
        };
        let Some((family, family_props)) = ctx.compute_family(pd) else {
            return Err(Error::Unsupported("device has no compute queue family"));
        };

        let mut props = ffi::PhysicalDeviceProperties {
            api_version: 0,
            driver_version: 0,
            vendor_id: 0,
            device_id: 0,
            device_type: 0,
            device_name: [0; 256],
            pipeline_cache_uuid: [0; 16],
            rest: [0; 1024],
        };
        // SAFETY: pd は有効。props はドライバの書き込み量（824 バイト）以上の領域を持つ。
        unsafe { (ctx.fns.get_physical_device_properties)(pd, &mut props) };
        let name_len = props
            .device_name
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(props.device_name.len());
        let info = DeviceInfo {
            name: String::from_utf8_lossy(&props.device_name[..name_len]).into_owned(),
            api_version: (
                props.api_version >> 22,
                (props.api_version >> 12) & 0x3ff,
                props.api_version & 0xfff,
            ),
            vendor_id: props.vendor_id,
            compute_queue_family: family,
            queue_count: family_props.queue_count,
        };

        let mut mem_props = ffi::PhysicalDeviceMemoryProperties {
            memory_type_count: 0,
            memory_types: [ffi::MemoryType::default(); 32],
            memory_heap_count: 0,
            memory_heaps: [[0; 2]; 16],
        };
        // SAFETY: pd は有効で、mem_props は VkPhysicalDeviceMemoryProperties と同レイアウト。
        unsafe { (ctx.fns.get_memory_properties)(pd, &mut mem_props) };

        // 以降の失敗は Drop が確保済みオブジェクトだけを破棄する。
        let mut backend = Self {
            device: ffi::Device::NULL,
            queue: ffi::Queue::NULL,
            queue_family: family,
            command_pool: 0,
            set_layout: 0,
            pipeline_layout: 0,
            pipeline: 0,
            matmul_pipeline_layout: 0,
            matmul_pipeline: 0,
            mem_props,
            info,
            lock: Mutex::new(()),
            ctx,
        };
        backend.init(pd)?;
        Ok(backend)
    }

    /// デバイス情報。
    pub fn device_info(&self) -> DeviceInfo {
        self.info.clone()
    }

    /// 論理デバイス・キュー・コマンドプール・パイプラインを作る。
    fn init(&mut self, pd: ffi::PhysicalDevice) -> Result<()> {
        let fns = self.ctx.fns;
        let priority = 1.0f32;
        let queue_info = ffi::DeviceQueueCreateInfo {
            s_type: ffi::ST_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: self.queue_family,
            queue_count: 1,
            p_queue_priorities: &priority,
        };
        let device_info = ffi::DeviceCreateInfo {
            s_type: ffi::ST_DEVICE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &queue_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: ptr::null(),
        };
        let mut device = ffi::Device::NULL;
        // SAFETY: pd は有効、device_info と参照先（queue_info, priority）はこの呼び出し中生存。
        let r = unsafe { (fns.create_device)(pd, &device_info, ptr::null(), &mut device) };
        check(r, "vkCreateDevice")?;
        self.device = device;

        // SAFETY: device は作成済み、キューファミリ・インデックス 0 は上で要求した。
        unsafe { (fns.get_device_queue)(device, self.queue_family, 0, &mut self.queue) };

        let pool_info = ffi::CommandPoolCreateInfo {
            s_type: ffi::ST_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: self.queue_family,
        };
        // SAFETY: device は有効、pool_info は有効なスタック上の構造体。
        let r = unsafe {
            (fns.create_command_pool)(device, &pool_info, ptr::null(), &mut self.command_pool)
        };
        check(r, "vkCreateCommandPool")?;

        // descriptor set layout: binding 0..3 は storage buffer。
        let bindings: [ffi::DescriptorSetLayoutBinding; 3] =
            core::array::from_fn(|i| ffi::DescriptorSetLayoutBinding {
                binding: i as u32,
                descriptor_type: ffi::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: ffi::SHADER_STAGE_COMPUTE,
                p_immutable_samplers: ptr::null(),
            });
        let layout_info = ffi::DescriptorSetLayoutCreateInfo {
            s_type: ffi::ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 3,
            p_bindings: bindings.as_ptr(),
        };
        // SAFETY: bindings は 3 要素で、呼び出し中生存。
        let r = unsafe {
            (fns.create_descriptor_set_layout)(
                device,
                &layout_info,
                ptr::null(),
                &mut self.set_layout,
            )
        };
        check(r, "vkCreateDescriptorSetLayout")?;

        let add_code = nexyra_kernel::kernels::elementwise_add();
        let (layout, pipeline) = self.make_pipeline(&add_code, 4)?;
        self.pipeline_layout = layout;
        self.pipeline = pipeline;
        let mm_code = nexyra_kernel::kernels::matmul_f32();
        let (layout, pipeline) = self.make_pipeline(&mm_code, 12)?;
        self.matmul_pipeline_layout = layout;
        self.matmul_pipeline = pipeline;
        Ok(())
    }

    /// `push_size` バイトの push constant を持つ pipeline layout と、
    /// `code` からのコンピュートパイプラインを作る。失敗時は作りかけを破棄する。
    fn make_pipeline(&self, code: &[u32], push_size: u32) -> Result<(Handle, Handle)> {
        let fns = self.ctx.fns;
        let device = self.device;
        let range = ffi::PushConstantRange {
            stage_flags: ffi::SHADER_STAGE_COMPUTE,
            offset: 0,
            size: push_size,
        };
        let pl_info = ffi::PipelineLayoutCreateInfo {
            s_type: ffi::ST_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &self.set_layout,
            push_constant_range_count: 1,
            p_push_constant_ranges: &range,
        };
        let mut layout: Handle = 0;
        // SAFETY: set_layout と range は呼び出し中生存。
        let r = unsafe { (fns.create_pipeline_layout)(device, &pl_info, ptr::null(), &mut layout) };
        check(r, "vkCreatePipelineLayout")?;

        let module_info = ffi::ShaderModuleCreateInfo {
            s_type: ffi::ST_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: code.len() * 4,
            p_code: code.as_ptr(),
        };
        let mut module: Handle = 0;
        // SAFETY: code は code_size バイトの有効な u32 配列で、呼び出し中生存。
        let r =
            unsafe { (fns.create_shader_module)(device, &module_info, ptr::null(), &mut module) };
        if let Err(e) = check(r, "vkCreateShaderModule") {
            // SAFETY: layout は直前に作成した有効なハンドルで未使用。
            unsafe { (fns.destroy_pipeline_layout)(device, layout, ptr::null()) };
            return Err(e);
        }
        let pipe_info = ffi::ComputePipelineCreateInfo {
            s_type: ffi::ST_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: ffi::PipelineShaderStageCreateInfo {
                s_type: ffi::ST_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: ffi::SHADER_STAGE_COMPUTE,
                module,
                p_name: cstr!("main").as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: Handle = 0;
        // SAFETY: module と layout は有効、pipe_info は呼び出し中生存。
        let r = unsafe {
            (fns.create_compute_pipelines)(device, 0, 1, &pipe_info, ptr::null(), &mut pipeline)
        };
        // SAFETY: module は有効。パイプライン作成後は不要なので成否に関わらず破棄する。
        unsafe { (fns.destroy_shader_module)(device, module, ptr::null()) };
        if let Err(e) = check(r, "vkCreateComputePipelines") {
            // SAFETY: layout は有効で、パイプラインは作られていない。
            unsafe { (fns.destroy_pipeline_layout)(device, layout, ptr::null()) };
            return Err(e);
        }
        Ok((layout, pipeline))
    }

    /// `HOST_VISIBLE | HOST_COHERENT` を満たすメモリタイプを探す。
    fn find_memory_type(&self, type_bits: u32) -> Option<u32> {
        let want = ffi::MEMORY_HOST_VISIBLE | ffi::MEMORY_HOST_COHERENT;
        (0..self.mem_props.memory_type_count).find(|&i| {
            type_bits & (1 << i) != 0
                && self.mem_props.memory_types[i as usize].property_flags & want == want
        })
    }

    /// GPU 上で `out[i] = a[i] + b[i]` を計算して返す。
    ///
    /// `a` と `b` の長さが違う場合は `Error::Shape`。長さ 0 は GPU を使わず空の結果を返す。
    /// 呼び出しごとにバッファと descriptor set を作って解放する（パイプラインは再利用）。
    pub fn add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        if a.len() != b.len() {
            return Err(Error::Shape {
                message: format!("add: length mismatch ({} vs {})", a.len(), b.len()),
            });
        }
        let n = a.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let count = u32::try_from(n).map_err(|_| Error::Overflow)?;
        let bytes = n.checked_mul(4).ok_or(Error::Overflow)?;
        let groups = count.div_ceil(nexyra_kernel::kernels::LOCAL_SIZE_X);
        if groups > MAX_GROUPS {
            return Err(Error::Unsupported(
                "add: too many elements for one dispatch",
            ));
        }

        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut call = Call::new(self);
        call.create_buffers([bytes; 3])?;
        call.write(0, a)?;
        call.write(1, b)?;
        call.record_and_submit(
            (self.pipeline, self.pipeline_layout),
            &count.to_ne_bytes(),
            [groups, 1, 1],
        )?;
        call.read(2, n)
    }

    /// GPU 上で行優先 f32 の行列積 `C[m,n] = A[m,k] * B[k,n]` を計算して返す。
    ///
    /// - `a.len() != m*k` または `b.len() != k*n` の場合は `Error::Shape`。
    /// - `m*k` / `k*n` / `m*n` や `u32` に収まらない次元は `Error::Overflow`。
    /// - `m == 0` または `n == 0` は空の結果、`k == 0` は 0 埋めの `m*n` 要素を返す
    ///   （いずれも GPU を使わない）。
    /// - ディスパッチは `(ceil(n/16), ceil(m/16), 1)`。どちらかが 65535 を超える場合は
    ///   `Error::Unsupported`。
    ///
    /// 呼び出しごとにバッファと descriptor set を作って解放する（パイプラインは再利用）。
    pub fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
        let mk = m.checked_mul(k).ok_or(Error::Overflow)?;
        let kn = k.checked_mul(n).ok_or(Error::Overflow)?;
        let mn = m.checked_mul(n).ok_or(Error::Overflow)?;
        if a.len() != mk || b.len() != kn {
            return Err(Error::Shape {
                message: format!(
                    "matmul: expected a.len()={mk} (m*k), b.len()={kn} (k*n), got {} and {}",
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
        let a_bytes = mk.checked_mul(4).ok_or(Error::Overflow)?;
        let b_bytes = kn.checked_mul(4).ok_or(Error::Overflow)?;
        let c_bytes = mn.checked_mul(4).ok_or(Error::Overflow)?;
        let groups_x = n32.div_ceil(nexyra_kernel::kernels::MATMUL_LOCAL_X);
        let groups_y = m32.div_ceil(nexyra_kernel::kernels::MATMUL_LOCAL_Y);
        if groups_x > MAX_GROUPS || groups_y > MAX_GROUPS {
            return Err(Error::Unsupported(
                "matmul: matrix too large for one dispatch",
            ));
        }
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&m32.to_ne_bytes());
        push[4..8].copy_from_slice(&k32.to_ne_bytes());
        push[8..12].copy_from_slice(&n32.to_ne_bytes());

        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut call = Call::new(self);
        call.create_buffers([a_bytes, b_bytes, c_bytes])?;
        call.write(0, a)?;
        call.write(1, b)?;
        call.record_and_submit(
            (self.matmul_pipeline, self.matmul_pipeline_layout),
            &push,
            [groups_x, groups_y, 1],
        )?;
        call.read(2, mn)
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        if self.device.is_null() {
            return;
        }
        let f = &self.ctx.fns;
        let d = self.device;
        // SAFETY: すべてのハンドルは自分の device から作成したもの（0 は未作成なので除外）。
        // 先に device を idle にしてから、依存関係の逆順に破棄し、最後に device を破棄する。
        unsafe {
            (f.device_wait_idle)(d);
            for pipeline in [self.pipeline, self.matmul_pipeline] {
                if pipeline != 0 {
                    (f.destroy_pipeline)(d, pipeline, ptr::null());
                }
            }
            for layout in [self.pipeline_layout, self.matmul_pipeline_layout] {
                if layout != 0 {
                    (f.destroy_pipeline_layout)(d, layout, ptr::null());
                }
            }
            if self.set_layout != 0 {
                (f.destroy_descriptor_set_layout)(d, self.set_layout, ptr::null());
            }
            if self.command_pool != 0 {
                (f.destroy_command_pool)(d, self.command_pool, ptr::null());
            }
            (f.destroy_device)(d, ptr::null());
        }
    }
}

/// 1 回の `add` / `matmul` 呼び出しで使う一時オブジェクト。Drop で必ず解放する。
struct Call<'a> {
    be: &'a VulkanBackend,
    /// (buffer, memory)。0 は未作成。
    bufs: [(Handle, Handle); 3],
    pool: Handle,
    fence: Handle,
    cmd: ffi::CommandBuffer,
}

impl<'a> Call<'a> {
    fn new(be: &'a VulkanBackend) -> Self {
        Self {
            be,
            bufs: [(0, 0); 3],
            pool: 0,
            fence: 0,
            cmd: ffi::CommandBuffer::NULL,
        }
    }

    /// 3 つの storage buffer（a, b, out）を、それぞれ `sizes` バイトで作ってメモリを束縛する。
    fn create_buffers(&mut self, sizes: [usize; 3]) -> Result<()> {
        let f = &self.be.ctx.fns;
        let dev = self.be.device;
        for (i, &bytes) in sizes.iter().enumerate() {
            let info = ffi::BufferCreateInfo {
                s_type: ffi::ST_BUFFER_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                size: bytes as u64,
                usage: ffi::BUFFER_USAGE_STORAGE,
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: ptr::null(),
            };
            let mut buf: Handle = 0;
            // SAFETY: dev は有効、info は有効なスタック上の構造体。
            let r = unsafe { (f.create_buffer)(dev, &info, ptr::null(), &mut buf) };
            check(r, "vkCreateBuffer")?;
            self.bufs[i].0 = buf;

            let mut req = ffi::MemoryRequirements::default();
            // SAFETY: buf は作成したばかりの有効なバッファ。
            unsafe { (f.get_buffer_memory_requirements)(dev, buf, &mut req) };
            let type_index = self
                .be
                .find_memory_type(req.memory_type_bits)
                .ok_or(Error::Unsupported("no host-visible coherent memory type"))?;
            let alloc = ffi::MemoryAllocateInfo {
                s_type: ffi::ST_MEMORY_ALLOCATE_INFO,
                p_next: ptr::null(),
                allocation_size: req.size,
                memory_type_index: type_index,
            };
            let mut mem: Handle = 0;
            // SAFETY: alloc は有効で、type_index は列挙済みのメモリタイプ。
            let r = unsafe { (f.allocate_memory)(dev, &alloc, ptr::null(), &mut mem) };
            if r != ffi::SUCCESS {
                return Err(Error::OutOfMemory {
                    requested: req.size as usize,
                });
            }
            self.bufs[i].1 = mem;
            // SAFETY: buf と mem は同じ device のもので、mem は req を満たすサイズ。未束縛。
            let r = unsafe { (f.bind_buffer_memory)(dev, buf, mem, 0) };
            check(r, "vkBindBufferMemory")?;
        }
        Ok(())
    }

    /// バッファ `slot` にデータを書き込む（HOST_COHERENT なので flush 不要）。
    fn write(&self, slot: usize, data: &[f32]) -> Result<()> {
        let f = &self.be.ctx.fns;
        let dev = self.be.device;
        let mem = self.bufs[slot].1;
        let mut p: *mut c_void = ptr::null_mut();
        // SAFETY: mem は HOST_VISIBLE で未マップ。範囲は全体。
        let r = unsafe { (f.map_memory)(dev, mem, 0, ffi::WHOLE_SIZE, 0, &mut p) };
        check(r, "vkMapMemory")?;
        // SAFETY: マップ領域は少なくとも data.len() * 4 バイトあり（バッファ作成時のサイズ）、
        // data とは別の割り当てなので重ならない。f32 は 4 バイト境界（マップは十分整列）。
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), p.cast::<f32>(), data.len());
            (f.unmap_memory)(dev, mem);
        }
        Ok(())
    }

    /// バッファ `slot` から `n` 要素を読み出す。
    fn read(&self, slot: usize, n: usize) -> Result<Vec<f32>> {
        let f = &self.be.ctx.fns;
        let dev = self.be.device;
        let mem = self.bufs[slot].1;
        let mut p: *mut c_void = ptr::null_mut();
        // SAFETY: mem は HOST_VISIBLE で未マップ。
        let r = unsafe { (f.map_memory)(dev, mem, 0, ffi::WHOLE_SIZE, 0, &mut p) };
        check(r, "vkMapMemory")?;
        let mut out = vec![0.0f32; n];
        // SAFETY: マップ領域は n * 4 バイト以上。out は別の割り当て。
        unsafe {
            ptr::copy_nonoverlapping(p.cast::<f32>(), out.as_mut_ptr(), n);
            (f.unmap_memory)(dev, mem);
        }
        Ok(out)
    }

    /// descriptor set・command buffer・fence を用意して dispatch し、完了を待つ。
    fn record_and_submit(
        &mut self,
        (pipeline, layout): (Handle, Handle),
        push: &[u8],
        groups: [u32; 3],
    ) -> Result<()> {
        let be = self.be;
        let f = &be.ctx.fns;
        let dev = be.device;

        // descriptor pool と set。
        let pool_size = ffi::DescriptorPoolSize {
            descriptor_type: ffi::DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 3,
        };
        let pool_info = ffi::DescriptorPoolCreateInfo {
            s_type: ffi::ST_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        // SAFETY: pool_info と pool_size は呼び出し中生存。
        let r = unsafe { (f.create_descriptor_pool)(dev, &pool_info, ptr::null(), &mut self.pool) };
        check(r, "vkCreateDescriptorPool")?;
        let alloc = ffi::DescriptorSetAllocateInfo {
            s_type: ffi::ST_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: self.pool,
            descriptor_set_count: 1,
            p_set_layouts: &be.set_layout,
        };
        let mut set: Handle = 0;
        // SAFETY: pool は 1 set・3 storage buffer 分の容量で作成済み。set は pool と同時に解放される。
        let r = unsafe { (f.allocate_descriptor_sets)(dev, &alloc, &mut set) };
        check(r, "vkAllocateDescriptorSets")?;

        let buf_infos: [ffi::DescriptorBufferInfo; 3] =
            core::array::from_fn(|i| ffi::DescriptorBufferInfo {
                buffer: self.bufs[i].0,
                offset: 0,
                range: ffi::WHOLE_SIZE,
            });
        let writes: [ffi::WriteDescriptorSet; 3] =
            core::array::from_fn(|i| ffi::WriteDescriptorSet {
                s_type: ffi::ST_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: set,
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: ffi::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_infos[i],
                p_texel_buffer_view: ptr::null(),
            });
        // SAFETY: writes は 3 要素で、参照する buf_infos は呼び出し中生存。
        unsafe { (f.update_descriptor_sets)(dev, 3, writes.as_ptr(), 0, ptr::null()) };

        // command buffer。
        let cb_alloc = ffi::CommandBufferAllocateInfo {
            s_type: ffi::ST_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: be.command_pool,
            level: ffi::COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        // SAFETY: command_pool は有効。lock により外部同期は満たされている。
        let r = unsafe { (f.allocate_command_buffers)(dev, &cb_alloc, &mut self.cmd) };
        check(r, "vkAllocateCommandBuffers")?;
        let cmd = self.cmd;

        let begin = ffi::CommandBufferBeginInfo {
            s_type: ffi::ST_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: ffi::COMMAND_BUFFER_ONE_TIME_SUBMIT,
            p_inheritance_info: ptr::null(),
        };
        let barrier = ffi::MemoryBarrier {
            s_type: ffi::ST_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: ffi::ACCESS_SHADER_WRITE,
            dst_access_mask: ffi::ACCESS_HOST_READ,
        };
        // SAFETY: cmd は初期状態の primary command buffer。pipeline / layout / set は有効で、
        // push constant は layout の range（offset 0、size = push.len()）に一致する。
        // barrier は shader 書き込みをホスト読み出しに可視化する。
        let r = unsafe {
            check(
                (f.begin_command_buffer)(cmd, &begin),
                "vkBeginCommandBuffer",
            )?;
            (f.cmd_bind_pipeline)(cmd, ffi::PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (f.cmd_bind_descriptor_sets)(
                cmd,
                ffi::PIPELINE_BIND_POINT_COMPUTE,
                layout,
                0,
                1,
                &set,
                0,
                ptr::null(),
            );
            (f.cmd_push_constants)(
                cmd,
                layout,
                ffi::SHADER_STAGE_COMPUTE,
                0,
                push.len() as u32,
                push.as_ptr().cast::<c_void>(),
            );
            (f.cmd_dispatch)(cmd, groups[0], groups[1], groups[2]);
            (f.cmd_pipeline_barrier)(
                cmd,
                ffi::PIPELINE_STAGE_COMPUTE,
                ffi::PIPELINE_STAGE_HOST,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
            (f.end_command_buffer)(cmd)
        };
        check(r, "vkEndCommandBuffer")?;

        let fence_info = ffi::FenceCreateInfo {
            s_type: ffi::ST_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        // SAFETY: fence_info は有効。
        let r = unsafe { (f.create_fence)(dev, &fence_info, ptr::null(), &mut self.fence) };
        check(r, "vkCreateFence")?;

        let submit = ffi::SubmitInfo {
            s_type: ffi::ST_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        // SAFETY: queue は有効で lock により外部同期済み。cmd は記録済み、fence は未シグナル。
        let r = unsafe { (f.queue_submit)(be.queue, 1, &submit, self.fence) };
        check(r, "vkQueueSubmit")?;
        // SAFETY: fence は有効。無期限に待つ。
        let r = unsafe { (f.wait_for_fences)(dev, 1, &self.fence, 1, u64::MAX) };
        check(r, "vkWaitForFences")
    }
}

impl Drop for Call<'_> {
    fn drop(&mut self) {
        let f = &self.be.ctx.fns;
        let dev = self.be.device;
        // SAFETY: すべて self.be.device から作成したハンドルで、0/NULL は未作成として除外。
        // 呼び出しは fence 待ちの後（または未投入）なので GPU は使用中でない。
        // descriptor set は pool と一緒に解放される。
        unsafe {
            if self.fence != 0 {
                (f.destroy_fence)(dev, self.fence, ptr::null());
            }
            if !self.cmd.is_null() {
                (f.free_command_buffers)(dev, self.be.command_pool, 1, &self.cmd);
            }
            if self.pool != 0 {
                (f.destroy_descriptor_pool)(dev, self.pool, ptr::null());
            }
            for &(buf, mem) in &self.bufs {
                if buf != 0 {
                    (f.destroy_buffer)(dev, buf, ptr::null());
                }
                if mem != 0 {
                    (f.free_memory)(dev, mem, ptr::null());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU 側の参照実装。
    fn cpu_add(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(x, y)| x + y).collect()
    }

    fn data(n: usize, seed: f32) -> (Vec<f32>, Vec<f32>) {
        let a = (0..n).map(|i| (i as f32) * 0.37 + seed).collect();
        let b = (0..n).map(|i| 1000.0 / (i as f32 + 1.5) - seed).collect();
        (a, b)
    }

    /// 取得できた全デバイスでテストを実行する。
    fn for_each_device(f: impl Fn(&VulkanBackend)) {
        let n = VulkanBackend::device_count().unwrap();
        let mut ran = 0;
        for i in 0..n {
            if let Ok(be) = VulkanBackend::with_device_index(i) {
                println!("device {i}: {:?}", be.device_info());
                f(&be);
                ran += 1;
            }
        }
        assert!(ran > 0, "available but no device could be initialized");
    }

    #[test]
    fn availability_is_bool() {
        let available: bool = VulkanBackend::is_available();
        println!("is_available = {available}");
    }

    #[test]
    fn add_matches_cpu() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            for n in [0usize, 1, 63, 64, 65, 1000] {
                let (a, b) = data(n, 0.25);
                let got = be.add(&a, &b).unwrap();
                assert_eq!(got, cpu_add(&a, &b), "n = {n}");
            }
        });
    }

    #[test]
    fn add_large_matches_cpu() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            let (a, b) = data(100_003, 3.0);
            assert_eq!(be.add(&a, &b).unwrap(), cpu_add(&a, &b));
        });
    }

    #[test]
    fn length_mismatch_is_shape_error() {
        if !VulkanBackend::is_available() {
            return;
        }
        let be = VulkanBackend::new().unwrap();
        let err = be.add(&[1.0, 2.0], &[1.0]).unwrap_err();
        assert!(matches!(err, Error::Shape { .. }), "{err:?}");
    }

    #[test]
    fn repeated_calls_keep_state_valid() {
        if !VulkanBackend::is_available() {
            return;
        }
        let be = VulkanBackend::new().unwrap();
        let (a, b) = data(257, 1.5);
        let first = be.add(&a, &b).unwrap();
        let second = be.add(&a, &b).unwrap();
        assert_eq!(first, second);
        assert_eq!(first, cpu_add(&a, &b));
        // 別の入力でも正しい（前回の結果が残らない）。
        let (c, d) = data(65, 9.0);
        assert_eq!(be.add(&c, &d).unwrap(), cpu_add(&c, &d));
    }

    #[test]
    fn device_info_has_name() {
        if !VulkanBackend::is_available() {
            return;
        }
        let be = VulkanBackend::new().unwrap();
        let info = be.device_info();
        assert!(!info.name.is_empty());
        assert!(info.api_version.0 >= 1);
        assert!(info.queue_count >= 1);
    }

    #[test]
    fn works_across_threads() {
        if !VulkanBackend::is_available() {
            return;
        }
        let be = std::sync::Arc::new(VulkanBackend::new().unwrap());
        let handles: Vec<_> = (0..4)
            .map(|t| {
                let be = be.clone();
                std::thread::spawn(move || {
                    let (a, b) = data(500 + t, t as f32);
                    assert_eq!(be.add(&a, &b).unwrap(), cpu_add(&a, &b));
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    fn cpu_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = sum;
            }
        }
        c
    }

    fn mat(len: usize, seed: u32) -> Vec<f32> {
        // 決定的な擬似乱数で [-1, 1) を作る。
        let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(12_345);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// 絶対 1e-3 または相対 1e-4 の大きい方を許容誤差とし、最大誤差を返す。
    fn assert_close(got: &[f32], want: &[f32], what: &str) -> f32 {
        assert_eq!(got.len(), want.len(), "{what}: length");
        let mut max_err = 0.0f32;
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let err = (g - w).abs();
            let tol = 1e-3f32.max(1e-4 * w.abs());
            assert!(err <= tol, "{what}[{i}]: got {g}, want {w}, err {err}");
            max_err = max_err.max(err);
        }
        max_err
    }

    #[test]
    fn matmul_matches_cpu() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            for (m, k, n) in [
                (1, 1, 1),
                (2, 3, 2),
                (16, 16, 16),
                (17, 19, 23),
                (64, 32, 48),
                (64, 64, 64),
                (128, 128, 128),
                (256, 256, 256),
                (65, 33, 47),
                (31, 17, 29),
                (17, 1, 33),
                (1, 40, 1),
            ] {
                let a = mat(m * k, 1);
                let b = mat(k * n, 2);
                let got = be.matmul(&a, &b, m, k, n).unwrap();
                let err = assert_close(&got, &cpu_matmul(&a, &b, m, k, n), "matmul");
                println!("matmul {m}x{k}x{n}: max abs err {err:e}");
            }
        });
    }

    #[test]
    fn matmul_known_values() {
        if !VulkanBackend::is_available() {
            return;
        }
        let be = VulkanBackend::new().unwrap();
        // [[1,2,3],[4,5,6]] * [[7,8],[9,10],[11,12]] = [[58,64],[139,154]]
        let got = be
            .matmul(
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
                2,
                3,
                2,
            )
            .unwrap();
        assert_eq!(got, vec![58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matmul_empty_dimensions() {
        if !VulkanBackend::is_available() {
            return;
        }
        let be = VulkanBackend::new().unwrap();
        assert!(be.matmul(&[], &[1.0, 2.0], 0, 1, 2).unwrap().is_empty());
        assert!(be.matmul(&[1.0, 2.0], &[], 2, 1, 0).unwrap().is_empty());
        assert!(be.matmul(&[], &[], 0, 0, 0).unwrap().is_empty());
        assert_eq!(be.matmul(&[], &[], 2, 0, 3).unwrap(), vec![0.0; 6]);
    }

    #[test]
    fn matmul_shape_and_overflow_errors() {
        if !VulkanBackend::is_available() {
            return;
        }
        let be = VulkanBackend::new().unwrap();
        let err = be.matmul(&[1.0; 5], &[1.0; 6], 2, 3, 2).unwrap_err();
        assert!(matches!(err, Error::Shape { .. }), "{err:?}");
        let err = be.matmul(&[1.0; 6], &[1.0; 5], 2, 3, 2).unwrap_err();
        assert!(matches!(err, Error::Shape { .. }), "{err:?}");
        let err = be.matmul(&[], &[], usize::MAX, 2, 1).unwrap_err();
        assert!(matches!(err, Error::Overflow), "{err:?}");
    }

    #[test]
    fn matmul_repeated_and_interleaved_with_add() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            let (m, k, n) = (33, 20, 17);
            let a = mat(m * k, 7);
            let b = mat(k * n, 8);
            let want = cpu_matmul(&a, &b, m, k, n);
            let first = be.matmul(&a, &b, m, k, n).unwrap();
            let second = be.matmul(&a, &b, m, k, n).unwrap();
            assert_eq!(first, second);
            assert_close(&first, &want, "matmul");
            let (x, y) = data(100, 1.0);
            assert_eq!(be.add(&x, &y).unwrap(), cpu_add(&x, &y));
            assert_close(
                &be.matmul(&a, &b, m, k, n).unwrap(),
                &want,
                "matmul after add",
            );
        });
    }
}
