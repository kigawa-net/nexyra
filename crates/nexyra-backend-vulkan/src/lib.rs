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
use std::sync::{Mutex, MutexGuard};

use nexyra_backend_cpu::CpuBackend;
use nexyra_compute::{Backend, Device, DeviceKind};
use nexyra_core::{Error, Result};

use nexyra_backend_cpu::CpuBackend;
use nexyra_compute::{Backend, Device, DeviceKind};

use ffi::{check, cstr, Fns, Handle, Library};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-backend-vulkan";

/// 要素演算の dispatch で保証される X 方向ワークグループ数の下限（仕様上の最小値）。
const MAX_GROUPS: u32 = 65_535;

/// バッファプールのサイズクラス（バイト）。要求サイズはこの倍数に切り上げる。
const SIZE_CLASS: usize = 4096;

/// `add_batch` が 1 回の submit にまとめる呼び出し数の上限。
/// 1 呼び出しあたり 6 本（staging 3 + device-local 3）のバッファを使うため、
/// `maxMemoryAllocationCount`（実装により 4096）を超えないように 256 件で区切る。
const MAX_BATCH_CALLS: usize = 256;

/// バッファの置き場所。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// `HOST_VISIBLE | HOST_COHERENT`、常時マップ。staging と単発 `add` / `matmul` で使う。
    Host,
    /// `DEVICE_LOCAL`（無ければ host-visible で代用）。マップしない。`add_batch` で使う。
    Device,
}

/// 待機中バッファの合計容量の上限。超える分は返却時に破棄する。
const MAX_IDLE_BYTES: u64 = 512 * 1024 * 1024;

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

/// 検出した GPU の名前と VRAM。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceMemoryInfo {
    /// デバイス名。
    pub name: String,
    /// device-local ヒープの合計（バイト）。
    pub vram_bytes: u64,
}

const DEVICE_TYPE_CPU: u32 = 4;

/// compute 対応の Vulkan デバイスを列挙し、名前と VRAM を返す。
///
/// バックエンド（パイプライン）は初期化しない。ノード情報の `GpuInfo` を作る
/// 前段で使う。ソフトウェア実装（llvmpipe など、`VK_PHYSICAL_DEVICE_TYPE_CPU`）は
/// GPU として数えない。device-local ヒープを持たないデバイスは `vram_bytes = 0` になる。
pub fn detect_devices() -> Result<Vec<DeviceMemoryInfo>> {
    let ctx = Context::new()?;
    let pds = ctx.physical_devices()?;
    let mut devices = Vec::new();
    for pd in pds {
        if ctx.compute_family(pd).is_none() {
            continue;
        }
        let mut props = ffi::PhysicalDeviceProperties {
            api_version: 0,
            driver_version: 0,
            vendor_id: 0,
            device_id: 0,
            device_type: 0,
            device_name: [0; 256],
            pipeline_cache_uuid: [0; 16],
            limits: Default::default(),
            tail: [0; 512],
        };
        // SAFETY: pd は有効。props はドライバの書き込み量以上の領域を持つ。
        unsafe { (ctx.fns.get_physical_device_properties)(pd, &mut props) };
        if props.device_type == DEVICE_TYPE_CPU {
            continue;
        }
        let mut mem_props = ffi::PhysicalDeviceMemoryProperties {
            memory_type_count: 0,
            memory_types: [ffi::MemoryType::default(); 32],
            memory_heap_count: 0,
            memory_heaps: [[0; 2]; 16],
        };
        // SAFETY: pd は有効で、mem_props は VkPhysicalDeviceMemoryProperties と同レイアウト。
        unsafe { (ctx.fns.get_memory_properties)(pd, &mut mem_props) };
        devices.push(DeviceMemoryInfo {
            name: device_name(&props),
            vram_bytes: device_local_bytes(&mem_props),
        });
    }
    Ok(devices)
}

fn device_name(props: &ffi::PhysicalDeviceProperties) -> String {
    let len = props
        .device_name
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(props.device_name.len());
    String::from_utf8_lossy(&props.device_name[..len]).into_owned()
}

/// device-local なヒープのサイズを合計する。
fn device_local_bytes(props: &ffi::PhysicalDeviceMemoryProperties) -> u64 {
    let count = (props.memory_heap_count as usize).min(props.memory_heaps.len());
    props.memory_heaps[..count]
        .iter()
        .filter(|heap| heap[1] & u64::from(ffi::MEMORY_DEVICE_LOCAL) != 0)
        .map(|heap| heap[0])
        .fold(0u64, u64::saturating_add)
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
    add_relu_pipeline_layout: Handle,
    add_relu_pipeline: Handle,
    vec4_pipeline_layout: Handle,
    vec4_pipeline: Handle,
    matmul_pipeline_layout: Handle,
    matmul_pipeline: Handle,
    matmul_bk8_pipeline_layout: Handle,
    matmul_bk8_pipeline: Handle,
    matmul_bk32_pipeline_layout: Handle,
    matmul_bk32_pipeline: Handle,
    fused_set_layout: Handle,
    fused_pipeline_layout: Handle,
    fused_pipeline: Handle,
    matmul_i8_pipeline_layout: Handle,
    matmul_i8_pipeline: Handle,
    matmul_i4_pipeline_layout: Handle,
    matmul_i4_pipeline: Handle,
    softmax_pipeline_layout: Handle,
    softmax_pipeline: Handle,
    rms_norm_pipeline_layout: Handle,
    rms_norm_pipeline: Handle,
    mem_props: ffi::PhysicalDeviceMemoryProperties,
    info: DeviceInfo,
    /// キューが timestamp query に対応しているか。
    timestamps: bool,
    /// 1 tick あたりのナノ秒（`timestampPeriod`）。
    timestamp_period: f32,
    /// キューとコマンドプールは外部同期が必要なので、呼び出しを直列化する。
    /// 再利用する descriptor set / command buffer / fence とバッファプールもここに置く。
    state: Mutex<State>,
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

    /// このバックエンドのデバイス情報。
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// device-local ヒープの合計（VRAM の上限、バイト）。
    ///
    /// 統合 GPU では共有メモリのうち device-local とされた領域を返す。
    pub fn vram_bytes(&self) -> u64 {
        device_local_bytes(&self.mem_props)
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
            limits: Default::default(),
            tail: [0; 512],
        };
        // SAFETY: pd は有効。props はドライバの書き込み量（824 バイト）以上の領域を持つ。
        unsafe { (ctx.fns.get_physical_device_properties)(pd, &mut props) };
        let info = DeviceInfo {
            name: device_name(&props),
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
            add_relu_pipeline_layout: 0,
            add_relu_pipeline: 0,
            vec4_pipeline_layout: 0,
            vec4_pipeline: 0,
            matmul_pipeline_layout: 0,
            matmul_pipeline: 0,
            matmul_bk8_pipeline_layout: 0,
            matmul_bk8_pipeline: 0,
            matmul_bk32_pipeline_layout: 0,
            matmul_bk32_pipeline: 0,
            fused_set_layout: 0,
            fused_pipeline_layout: 0,
            fused_pipeline: 0,
            matmul_i8_pipeline_layout: 0,
            matmul_i8_pipeline: 0,
            matmul_i4_pipeline_layout: 0,
            matmul_i4_pipeline: 0,
            softmax_pipeline_layout: 0,
            softmax_pipeline: 0,
            rms_norm_pipeline_layout: 0,
            rms_norm_pipeline: 0,
            mem_props,
            info,
            timestamps: family_props.timestamp_valid_bits > 0
                && std::env::var("NEXYRA_VULKAN_TIMESTAMPS")
                    .map(|v| v != "0")
                    .unwrap_or(true),
            timestamp_period: if props.limits.timestamp_period.is_finite()
                && props.limits.timestamp_period > 0.0
            {
                props.limits.timestamp_period
            } else {
                1.0
            },
            state: Mutex::new(State::default()),
            ctx,
        };
        backend.init(pd)?;
        Ok(backend)
    }

    /// デバイス情報。
    pub fn device_info(&self) -> DeviceInfo {
        self.info.clone()
    }

    /// timestamp query が使えるか（キューが timestampValidBits > 0）。
    pub fn has_timestamps(&self) -> bool {
        self.timestamps
    }

    /// 直近の dispatch のカーネル実行時間（ナノ秒）。
    ///
    /// `timestampPeriod` で tick をナノ秒へ直した値。query pool を作れなかった、
    /// または timestamp 非対応の環境では `None`。
    /// 計測は `TOP_OF_PIPE` → `BOTTOM_OF_PIPE` の間で、dispatch 前後の
    /// 固定オーバーヘッド（submit・fence 待ち・ホスト転送）は含まない。
    pub fn last_kernel_ns(&self) -> Option<f64> {
        let ticks = self.lock_state().last_kernel_ticks?;
        Some(ticks as f64 * f64::from(self.timestamp_period))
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
            flags: ffi::COMMAND_POOL_RESET_COMMAND_BUFFER,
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
        let (layout, pipeline) = self.make_pipeline(self.set_layout, &add_code, 4)?;
        self.pipeline_layout = layout;
        self.pipeline = pipeline;
        let add_relu_code = nexyra_kernel::kernels::elementwise_add_relu();
        let (layout, pipeline) = self.make_pipeline(self.set_layout, &add_relu_code, 4)?;
        self.add_relu_pipeline_layout = layout;
        self.add_relu_pipeline = pipeline;
        let vec4_code = nexyra_kernel::kernels::elementwise_add_vec4();
        let (layout, pipeline) = self.make_pipeline(self.set_layout, &vec4_code, 4)?;
        self.vec4_pipeline_layout = layout;
        self.vec4_pipeline = pipeline;
        // 32x32 出力タイル（16x16 スレッド x 2x2 出力）。
        let mm_code = nexyra_kernel::kernels::matmul_f32_tile32();
        let (layout, pipeline) = self.make_pipeline(self.set_layout, &mm_code, 12)?;
        self.matmul_pipeline_layout = layout;
        self.matmul_pipeline = pipeline;
        let bk8_code = nexyra_kernel::kernels::matmul_f32_tile32_bk8();
        let (layout, pipeline) = self.make_pipeline(self.set_layout, &bk8_code, 12)?;
        self.matmul_bk8_pipeline_layout = layout;
        self.matmul_bk8_pipeline = pipeline;
        let bk32_code = nexyra_kernel::kernels::matmul_f32_tile32_bk32();
        let (layout, pipeline) = self.make_pipeline(self.set_layout, &bk32_code, 12)?;
        self.matmul_bk32_pipeline_layout = layout;
        self.matmul_bk32_pipeline = pipeline;

        // 融合カーネル用の 4 binding（A, B, bias, C）の set layout。
        let fused_bindings: [ffi::DescriptorSetLayoutBinding; 4] =
            core::array::from_fn(|i| ffi::DescriptorSetLayoutBinding {
                binding: i as u32,
                descriptor_type: ffi::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: ffi::SHADER_STAGE_COMPUTE,
                p_immutable_samplers: ptr::null(),
            });
        let fused_layout_info = ffi::DescriptorSetLayoutCreateInfo {
            s_type: ffi::ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 4,
            p_bindings: fused_bindings.as_ptr(),
        };
        // SAFETY: fused_bindings は 4 要素で、呼び出し中生存。
        let r = unsafe {
            (fns.create_descriptor_set_layout)(
                device,
                &fused_layout_info,
                ptr::null(),
                &mut self.fused_set_layout,
            )
        };
        check(r, "vkCreateDescriptorSetLayout(fused)")?;
        let fused_code = nexyra_kernel::kernels::matmul_bias_relu_f32();
        let (layout, pipeline) = self.make_pipeline(self.fused_set_layout, &fused_code, 12)?;
        self.fused_pipeline_layout = layout;
        self.fused_pipeline = pipeline;
        let i8_code = nexyra_kernel::kernels::matmul_i8_i32_tiled();
        let (layout, pipeline) = self.make_pipeline(self.set_layout, &i8_code, 12)?;
        self.matmul_i8_pipeline_layout = layout;
        self.matmul_i8_pipeline = pipeline;
        let i4_code = nexyra_kernel::kernels::matmul_i4_i32_tiled();
        let (layout, pipeline) = self.make_pipeline(self.set_layout, &i4_code, 12)?;
        self.matmul_i4_pipeline_layout = layout;
        self.matmul_i4_pipeline = pipeline;
        let softmax_code = nexyra_kernel::kernels::softmax_f32();
        let (layout, pipeline) = self.make_pipeline(self.set_layout, &softmax_code, 8)?;
        self.softmax_pipeline_layout = layout;
        self.softmax_pipeline = pipeline;
        let rms_code = nexyra_kernel::kernels::rms_norm_f32();
        let (layout, pipeline) = self.make_pipeline(self.set_layout, &rms_code, 12)?;
        self.rms_norm_pipeline_layout = layout;
        self.rms_norm_pipeline = pipeline;
        self.init_reusables()
    }

    /// 呼び出し間で再利用する descriptor pool + set、command buffer、fence を 1 つずつ作る。
    fn init_reusables(&mut self) -> Result<()> {
        let fns = self.ctx.fns;
        let dev = self.device;
        let set_layout = self.set_layout;
        let fused_set_layout = self.fused_set_layout;
        let command_pool = self.command_pool;
        let timestamps = self.timestamps;
        let st = self.state.get_mut().unwrap_or_else(|e| e.into_inner());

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
        let r = unsafe {
            (fns.create_descriptor_pool)(dev, &pool_info, ptr::null(), &mut st.descriptor_pool)
        };
        check(r, "vkCreateDescriptorPool")?;
        let alloc = ffi::DescriptorSetAllocateInfo {
            s_type: ffi::ST_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: st.descriptor_pool,
            descriptor_set_count: 1,
            p_set_layouts: &set_layout,
        };
        // SAFETY: pool は 1 set・3 storage buffer 分の容量で作成済み。set は pool と同時に解放される。
        let r = unsafe { (fns.allocate_descriptor_sets)(dev, &alloc, &mut st.descriptor_set) };
        check(r, "vkAllocateDescriptorSets")?;

        // 融合カーネル用: 4 binding の set を 1 個、専用 pool から確保する。
        let fused_size = ffi::DescriptorPoolSize {
            descriptor_type: ffi::DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 4,
        };
        let fused_pool_info = ffi::DescriptorPoolCreateInfo {
            s_type: ffi::ST_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &fused_size,
        };
        // SAFETY: fused_pool_info と fused_size は呼び出し中生存。
        let r = unsafe {
            (fns.create_descriptor_pool)(dev, &fused_pool_info, ptr::null(), &mut st.fused_pool)
        };
        check(r, "vkCreateDescriptorPool(fused)")?;
        let fused_alloc = ffi::DescriptorSetAllocateInfo {
            s_type: ffi::ST_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: st.fused_pool,
            descriptor_set_count: 1,
            p_set_layouts: &fused_set_layout,
        };
        // SAFETY: pool は 1 set・4 storage buffer 分で作成済み。set は pool と同時に解放される。
        let r = unsafe { (fns.allocate_descriptor_sets)(dev, &fused_alloc, &mut st.fused_set) };
        check(r, "vkAllocateDescriptorSets(fused)")?;

        let cb_alloc = ffi::CommandBufferAllocateInfo {
            s_type: ffi::ST_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool,
            level: ffi::COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        // SAFETY: command_pool は有効。&mut self により外部同期は満たされている。
        // command buffer はプール破棄時に解放される。
        let r = unsafe { (fns.allocate_command_buffers)(dev, &cb_alloc, &mut st.cmd) };
        check(r, "vkAllocateCommandBuffers")?;

        let fence_info = ffi::FenceCreateInfo {
            s_type: ffi::ST_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        // SAFETY: fence_info は有効。
        let r = unsafe { (fns.create_fence)(dev, &fence_info, ptr::null(), &mut st.fence) };
        check(r, "vkCreateFence")?;

        // add_batch 用: 1 submit 内の dispatch ごとに 1 set 必要なので MAX_BATCH_CALLS 個確保する。
        let pool_size = ffi::DescriptorPoolSize {
            descriptor_type: ffi::DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 3 * MAX_BATCH_CALLS as u32,
        };
        let pool_info = ffi::DescriptorPoolCreateInfo {
            s_type: ffi::ST_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: MAX_BATCH_CALLS as u32,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        // SAFETY: pool_info と pool_size は呼び出し中生存。
        let r = unsafe {
            (fns.create_descriptor_pool)(dev, &pool_info, ptr::null(), &mut st.batch_pool)
        };
        check(r, "vkCreateDescriptorPool(batch)")?;
        let layouts = vec![set_layout; MAX_BATCH_CALLS];
        let alloc = ffi::DescriptorSetAllocateInfo {
            s_type: ffi::ST_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: st.batch_pool,
            descriptor_set_count: MAX_BATCH_CALLS as u32,
            p_set_layouts: layouts.as_ptr(),
        };
        st.batch_sets = vec![0; MAX_BATCH_CALLS];
        // SAFETY: layouts は MAX_BATCH_CALLS 個、batch_sets も同数の出力領域を持つ。
        // pool は MAX_BATCH_CALLS set・3 倍の storage buffer 分の容量で作成済み。
        let r = unsafe { (fns.allocate_descriptor_sets)(dev, &alloc, st.batch_sets.as_mut_ptr()) };
        check(r, "vkAllocateDescriptorSets(batch)")?;

        // timestamp query（2 個）。失敗してもバックエンドは使えるようにする。
        if timestamps {
            let query_info = ffi::QueryPoolCreateInfo {
                s_type: ffi::ST_QUERY_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                query_type: ffi::QUERY_TYPE_TIMESTAMP,
                query_count: 2,
            };
            let mut pool = 0;
            // SAFETY: query_info は有効。
            let r = unsafe { (fns.create_query_pool)(dev, &query_info, ptr::null(), &mut pool) };
            if r == ffi::SUCCESS {
                st.query_pool = pool;
            }
        }
        Ok(())
    }

    /// 呼び出しを直列化するロックを取る（poison は無視）。
    fn lock_state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// バッファプールの統計のスナップショット。
    ///
    /// 実行中の呼び出しがあれば完了を待ってから返す。
    pub fn pool_stats(&self) -> PoolStats {
        let st = self.lock_state();
        let d = st.dstats;
        PoolStats {
            device_buffers_created: d.buffers_created,
            device_buffers_reused: d.buffers_reused,
            device_buffers_destroyed: d.buffers_destroyed,
            device_buffers_live: d.buffers_live,
            device_buffers_idle: d.buffers_idle,
            device_bytes_allocated: d.bytes_allocated,
            device_bytes_idle: d.bytes_idle,
            ..st.stats
        }
    }

    /// `bytes`（> 0）以上の容量を持つ `kind` のバッファを取る。同じサイズクラスの待機中バッファが
    /// あれば再利用し、なければ新規作成する。作成が OOM で失敗したら待機中を全部破棄して 1 回だけ再試行する。
    fn acquire(&self, st: &mut State, bytes: usize, kind: Kind) -> Result<PooledBuffer> {
        let capacity = bytes
            .div_ceil(SIZE_CLASS)
            .checked_mul(SIZE_CLASS)
            .ok_or(Error::Overflow)?;
        {
            let (idle, stats) = st.pool(kind);
            if let Some(pos) = idle.iter().position(|b| b.capacity == capacity) {
                let buf = idle.swap_remove(pos);
                stats.buffers_reused += 1;
                stats.buffers_idle -= 1;
                stats.bytes_idle -= capacity as u64;
                return Ok(buf);
            }
        }
        let created = match self.create_buffer(capacity, kind) {
            Err(Error::OutOfMemory { .. }) if !st.idle.is_empty() || !st.idle_dev.is_empty() => {
                self.trim_idle(st);
                self.create_buffer(capacity, kind)?
            }
            other => other?,
        };
        let (_, stats) = st.pool(kind);
        stats.buffers_created += 1;
        stats.buffers_live += 1;
        stats.bytes_allocated += capacity as u64;
        Ok(created)
    }

    /// バッファをプールへ返す。待機容量が上限を超える場合は破棄する。
    fn release(&self, st: &mut State, buf: PooledBuffer) {
        let cap = buf.capacity as u64;
        let (idle, stats) = st.pool(buf.kind);
        if stats.bytes_idle + cap > MAX_IDLE_BYTES {
            self.destroy_buffer(st, buf);
            return;
        }
        stats.buffers_idle += 1;
        stats.bytes_idle += cap;
        idle.push(buf);
    }

    /// 待機中のバッファ（両方の種類）をすべて破棄する。
    fn trim_idle(&self, st: &mut State) {
        for kind in [Kind::Host, Kind::Device] {
            let taken = std::mem::take(st.pool(kind).0);
            for buf in taken {
                let (_, stats) = st.pool(kind);
                stats.buffers_idle -= 1;
                stats.bytes_idle -= buf.capacity as u64;
                self.destroy_buffer(st, buf);
            }
        }
    }

    /// プール外にあるバッファ 1 本を破棄し、live / allocated 統計を更新する
    /// （idle 統計は呼び出し側が処理済みの前提）。
    fn destroy_buffer(&self, st: &mut State, buf: PooledBuffer) {
        self.free_buffer(&buf);
        let (_, stats) = st.pool(buf.kind);
        stats.buffers_destroyed += 1;
        stats.buffers_live -= 1;
        stats.bytes_allocated -= buf.capacity as u64;
    }

    /// Vulkan オブジェクトを解放する（統計は触らない）。
    fn free_buffer(&self, buf: &PooledBuffer) {
        let f = &self.ctx.fns;
        let dev = self.device;
        // SAFETY: buffer と memory は self.device から作成したハンドルで、GPU は使用中でない
        // （呼び出しはフェンス待ち後、または Drop が device_wait_idle 後）。0 は未作成として除外。
        // メモリの解放はマップも暗黙に解除する。
        unsafe {
            if buf.buffer != 0 {
                (f.destroy_buffer)(dev, buf.buffer, ptr::null());
            }
            if buf.memory != 0 {
                (f.free_memory)(dev, buf.memory, ptr::null());
            }
        }
    }

    /// `capacity` バイトの storage buffer（転送の src/dst 兼用）を作り、メモリを束縛する。
    /// `Kind::Host` は HOST_VISIBLE|HOST_COHERENT でマップ、`Kind::Device` は DEVICE_LOCAL（無ければ host-visible）でマップしない。
    fn create_buffer(&self, capacity: usize, kind: Kind) -> Result<PooledBuffer> {
        let f = &self.ctx.fns;
        let dev = self.device;
        let info = ffi::BufferCreateInfo {
            s_type: ffi::ST_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: capacity as u64,
            usage: ffi::BUFFER_USAGE_STORAGE
                | ffi::BUFFER_USAGE_TRANSFER_SRC
                | ffi::BUFFER_USAGE_TRANSFER_DST,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut out = PooledBuffer {
            buffer: 0,
            memory: 0,
            capacity,
            mapped: ptr::null_mut(),
            kind,
        };
        // SAFETY: dev は有効、info は有効なスタック上の構造体。
        let r = unsafe { (f.create_buffer)(dev, &info, ptr::null(), &mut out.buffer) };
        check(r, "vkCreateBuffer")?;
        let result = self.back_buffer(&mut out);
        if result.is_err() {
            self.free_buffer(&out);
        }
        result.map(|()| out)
    }

    /// 作成済みの `out.buffer` にメモリを確保・束縛し、全体をマップする。失敗時は呼び出し側が解放する。
    fn back_buffer(&self, out: &mut PooledBuffer) -> Result<()> {
        let f = &self.ctx.fns;
        let dev = self.device;
        let mut req = ffi::MemoryRequirements::default();
        // SAFETY: buffer は作成したばかりの有効なバッファ。
        unsafe { (f.get_buffer_memory_requirements)(dev, out.buffer, &mut req) };
        let type_index = match out.kind {
            Kind::Host => self.find_memory_type(req.memory_type_bits),
            Kind::Device => self.find_device_memory_type(req.memory_type_bits),
        }
        .ok_or(Error::Unsupported("no suitable memory type"))?;
        let alloc = ffi::MemoryAllocateInfo {
            s_type: ffi::ST_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: req.size,
            memory_type_index: type_index,
        };
        // SAFETY: alloc は有効で、type_index は列挙済みのメモリタイプ。
        let r = unsafe { (f.allocate_memory)(dev, &alloc, ptr::null(), &mut out.memory) };
        if r != ffi::SUCCESS {
            out.memory = 0;
            return Err(Error::OutOfMemory {
                requested: req.size as usize,
            });
        }
        // SAFETY: buffer と memory は同じ device のもので、memory は req を満たすサイズ。未束縛。
        let r = unsafe { (f.bind_buffer_memory)(dev, out.buffer, out.memory, 0) };
        check(r, "vkBindBufferMemory")?;
        let mut p: *mut c_void = ptr::null_mut();
        if out.kind == Kind::Device {
            return Ok(());
        }
        // SAFETY: memory は HOST_VISIBLE で未マップ。範囲は全体。
        let r = unsafe { (f.map_memory)(dev, out.memory, 0, ffi::WHOLE_SIZE, 0, &mut p) };
        check(r, "vkMapMemory")?;
        out.mapped = p.cast::<u8>();
        Ok(())
    }

    /// `push_size` バイトの push constant を持つ pipeline layout と、
    /// `code` からのコンピュートパイプラインを作る。失敗時は作りかけを破棄する。
    fn make_pipeline(
        &self,
        set_layout: Handle,
        code: &[u32],
        push_size: u32,
    ) -> Result<(Handle, Handle)> {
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
            p_set_layouts: &set_layout,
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

    /// device-local バッファ用のメモリタイプを選ぶ。
    ///
    /// 優先順: `DEVICE_LOCAL` かつ host 非可視（専用 VRAM）→ `DEVICE_LOCAL`（統合 GPU・BAR）→
    /// `HOST_VISIBLE | HOST_COHERENT`（device-local が無い場合のフォールバック）。
    fn find_device_memory_type(&self, type_bits: u32) -> Option<u32> {
        let props = |i: u32| self.mem_props.memory_types[i as usize].property_flags;
        let candidates =
            || (0..self.mem_props.memory_type_count).filter(|&i| type_bits & (1 << i) != 0);
        candidates()
            .find(|&i| {
                props(i) & ffi::MEMORY_DEVICE_LOCAL != 0 && props(i) & ffi::MEMORY_HOST_VISIBLE == 0
            })
            .or_else(|| candidates().find(|&i| props(i) & ffi::MEMORY_DEVICE_LOCAL != 0))
            .or_else(|| self.find_memory_type(type_bits))
    }

    /// GPU 上で `out[i] = a[i] + b[i]` を計算して返す。
    ///
    /// `a` と `b` の長さが違う場合は `Error::Shape`。長さ 0 は GPU を使わず空の結果を返す。
    /// バッファ・descriptor set・command buffer・fence はプールして再利用する（パイプラインも再利用）。
    pub fn add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        self.add_with(a, b, (self.pipeline, self.pipeline_layout), "add")
    }

    /// GPU 上で `out[i] = max(a[i] + b[i], 0)` を計算して返す。
    ///
    /// 加算と ReLU を 1 カーネルに融合する。長さは `add` と同じ制約。
    pub fn add_relu(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        self.add_with(
            a,
            b,
            (self.add_relu_pipeline, self.add_relu_pipeline_layout),
            "add_relu",
        )
    }

    fn add_with(
        &self,
        a: &[f32],
        b: &[f32],
        (pipeline, layout): (Handle, Handle),
        label: &str,
    ) -> Result<Vec<f32>> {
        if a.len() != b.len() {
            return Err(Error::Shape {
                message: format!("{label}: length mismatch ({} vs {})", a.len(), b.len()),
            });
        }
        if a.is_empty() {
            return Ok(Vec::new());
        }
        // 1 回の dispatch で扱える要素数を超える場合は分割する。
        let max = MAX_GROUPS as usize * nexyra_kernel::kernels::LOCAL_SIZE_X as usize;
        if a.len() <= max {
            return self.add_chunk(a, b, pipeline, layout);
        }
        let mut out = Vec::with_capacity(a.len());
        for (ca, cb) in a.chunks(max).zip(b.chunks(max)) {
            out.extend_from_slice(&self.add_chunk(ca, cb, pipeline, layout)?);
        }
        Ok(out)
    }

    fn add_chunk(
        &self,
        a: &[f32],
        b: &[f32],
        pipeline: Handle,
        layout: Handle,
    ) -> Result<Vec<f32>> {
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

        let mut call = Call::new(self, self.lock_state());
        call.acquire_buffers(&[bytes; 3])?;
        call.write(0, a);
        call.write(1, b);
        let set = call.st.descriptor_set;
        call.record_and_submit(
            set,
            (pipeline, layout),
            &count.to_ne_bytes(),
            [groups, 1, 1],
        )?;
        Ok(call.read(2, n))
    }

    /// GPU 上で `out[i] = a[i] + b[i]` を `vec4` 単位で計算して返す。
    ///
    /// - `a` と `b` の長さが違う場合は `Error::Shape`。
    /// - 長さが 0 なら空、4 の倍数でなければ `Error::InvalidArgument`。
    /// - `count` は vec4 の個数（`len / 4`）。ディスパッチは `ceil(count / 64)`。
    ///
    /// メモリ帯域が支配的な演算なので [`Self::add`] との差は小さいことが多い。
    /// 比較は `examples/add_vec4_bench.rs` を参照。
    pub fn add_vec4(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        if a.len() != b.len() {
            return Err(Error::Shape {
                message: format!("add_vec4: length mismatch ({} vs {})", a.len(), b.len()),
            });
        }
        let n = a.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n % 4 != 0 {
            return Err(Error::invalid_argument(
                "add_vec4: length must be a multiple of 4",
            ));
        }
        let count = u32::try_from(n / 4).map_err(|_| Error::Overflow)?;
        let bytes = n.checked_mul(4).ok_or(Error::Overflow)?;
        let groups = count.div_ceil(nexyra_kernel::kernels::LOCAL_SIZE_X);
        if groups > MAX_GROUPS {
            return Err(Error::Unsupported(
                "add_vec4: too many elements for one dispatch",
            ));
        }

        let mut call = Call::new(self, self.lock_state());
        call.acquire_buffers(&[bytes; 3])?;
        call.write(0, a);
        call.write(1, b);
        let set = call.st.descriptor_set;
        call.record_and_submit(
            set,
            (self.vec4_pipeline, self.vec4_pipeline_layout),
            &count.to_ne_bytes(),
            [groups, 1, 1],
        )?;
        Ok(call.read(2, n))
    }

    /// 複数の要素加算を 1 本の command buffer に記録し、1 回の submit・1 回の fence 待ちで実行する。
    ///
    /// - 各 `(a, b)` の長さが一致しなければ、何も実行せず `Error::Shape`（部分実行なし）。
    /// - dispatch グループ数の合計が 65535 を超える場合は `Error::Unsupported`（検証は実行前）。
    /// - 結果は入力順。長さ 0 の組は空の `Vec`、`calls` が空なら空を返す。
    /// - 入力は host-visible の staging へ書き、device-local バッファへ `vkCmdCopyBuffer` で
    ///   コピーしてから計算し、結果は device-local から staging へコピーして読む。
    /// - command buffer が長くなりすぎないよう、256 件ごとに submit を分ける（それ以下なら 1 submit）。
    pub fn add_batch(&self, calls: &[(&[f32], &[f32])]) -> Result<Vec<Vec<f32>>> {
        let mut total_groups = 0u64;
        for &(a, b) in calls {
            if a.len() != b.len() {
                return Err(Error::Shape {
                    message: format!("add_batch: length mismatch ({} vs {})", a.len(), b.len()),
                });
            }
            let count = u32::try_from(a.len()).map_err(|_| Error::Overflow)?;
            a.len().checked_mul(4).ok_or(Error::Overflow)?;
            total_groups += u64::from(count.div_ceil(nexyra_kernel::kernels::LOCAL_SIZE_X));
        }
        if total_groups > u64::from(MAX_GROUPS) {
            return Err(Error::Unsupported(
                "add_batch: too many dispatch groups in total",
            ));
        }
        let mut results: Vec<Vec<f32>> = vec![Vec::new(); calls.len()];
        let active: Vec<usize> = (0..calls.len())
            .filter(|&i| !calls[i].0.is_empty())
            .collect();
        if active.is_empty() {
            return Ok(results);
        }
        let mut call = Call::new(self, self.lock_state());
        for chunk in active.chunks(MAX_BATCH_CALLS) {
            call.add_chunk(chunk, calls, &mut results)?;
        }
        Ok(results)
    }

    /// GPU 上で行優先 f32 の行列積 `C[m,n] = A[m,k] * B[k,n]` を計算して返す。
    ///
    /// - `a.len() != m*k` または `b.len() != k*n` の場合は `Error::Shape`。
    /// - `m*k` / `k*n` / `m*n` や `u32` に収まらない次元は `Error::Overflow`。
    /// - `m == 0` または `n == 0` は空の結果、`k == 0` は 0 埋めの `m*n` 要素を返す
    ///   （いずれも GPU を使わない）。
    /// - ディスパッチは `(ceil(n/32), ceil(m/32), 1)`。どちらかが 65535 を超える場合は
    ///   `Error::Unsupported`。
    ///
    /// バッファ・descriptor set・command buffer・fence はプールして再利用する（パイプラインも再利用）。
    /// `BK = 16`。比較用に [`Self::matmul_bk8`] / [`Self::matmul_bk32`] もある。
    pub fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
        self.matmul_with(
            a,
            b,
            m,
            k,
            n,
            (self.matmul_pipeline, self.matmul_pipeline_layout),
            "matmul",
        )
    }

    /// `BK = 8` の行列積。共有メモリが半分になる代わりに k ループが増える。
    pub fn matmul_bk8(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        self.matmul_with(
            a,
            b,
            m,
            k,
            n,
            (self.matmul_bk8_pipeline, self.matmul_bk8_pipeline_layout),
            "matmul_bk8",
        )
    }

    /// `BK = 32` の行列積。共有メモリは 8 KiB。
    pub fn matmul_bk32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        self.matmul_with(
            a,
            b,
            m,
            k,
            n,
            (self.matmul_bk32_pipeline, self.matmul_bk32_pipeline_layout),
            "matmul_bk32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_with(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        (pipeline, layout): (Handle, Handle),
        label: &str,
    ) -> Result<Vec<f32>> {
        let mk = m.checked_mul(k).ok_or(Error::Overflow)?;
        let kn = k.checked_mul(n).ok_or(Error::Overflow)?;
        let mn = m.checked_mul(n).ok_or(Error::Overflow)?;
        if a.len() != mk || b.len() != kn {
            return Err(Error::Shape {
                message: format!(
                    "{label}: expected a.len()={mk} (m*k), b.len()={kn} (k*n), got {} and {}",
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
        let tile = nexyra_kernel::kernels::MATMUL32_TILE;
        let groups_x = n32.div_ceil(tile);
        let groups_y = m32.div_ceil(tile);
        if groups_x > MAX_GROUPS || groups_y > MAX_GROUPS {
            return Err(Error::Unsupported(
                "matmul: matrix too large for one dispatch",
            ));
        }
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&m32.to_ne_bytes());
        push[4..8].copy_from_slice(&k32.to_ne_bytes());
        push[8..12].copy_from_slice(&n32.to_ne_bytes());

        let mut call = Call::new(self, self.lock_state());
        call.acquire_buffers(&[a_bytes, b_bytes, c_bytes])?;
        call.write(0, a);
        call.write(1, b);
        let set = call.st.descriptor_set;
        call.record_and_submit(set, (pipeline, layout), &push, [groups_x, groups_y, 1])?;
        Ok(call.read(2, mn))
    }

    /// GPU 上で融合演算 `C[m,n] = relu(A[m,k] * B[k,n] + bias[n])` を計算して返す。
    ///
    /// - `a.len() != m*k`、`b.len() != k*n`、`bias.len() != n` は `Error::Shape`。
    /// - 次元が `u32` に収まらない、または積がオーバーフローする場合は `Error::Overflow`。
    /// - `m == 0` または `n == 0` は空、`k == 0` は各行が `relu(bias)` の `m*n` 要素を返す。
    /// - ディスパッチは matmul と同じ `(ceil(n/32), ceil(m/32), 1)`。
    pub fn matmul_bias_relu(
        &self,
        a: &[f32],
        b: &[f32],
        bias: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        let mk = m.checked_mul(k).ok_or(Error::Overflow)?;
        let kn = k.checked_mul(n).ok_or(Error::Overflow)?;
        let mn = m.checked_mul(n).ok_or(Error::Overflow)?;
        if a.len() != mk || b.len() != kn || bias.len() != n {
            return Err(Error::Shape {
                message: format!(
                    "matmul_bias_relu: expected a.len()={mk}, b.len()={kn}, bias.len()={n}, got {} and {} and {}",
                    a.len(),
                    b.len(),
                    bias.len()
                ),
            });
        }
        if mn == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            let mut out = Vec::with_capacity(mn);
            for _ in 0..m {
                out.extend(bias.iter().map(|&v| v.max(0.0)));
            }
            return Ok(out);
        }
        let m32 = u32::try_from(m).map_err(|_| Error::Overflow)?;
        let k32 = u32::try_from(k).map_err(|_| Error::Overflow)?;
        let n32 = u32::try_from(n).map_err(|_| Error::Overflow)?;
        let a_bytes = mk.checked_mul(4).ok_or(Error::Overflow)?;
        let b_bytes = kn.checked_mul(4).ok_or(Error::Overflow)?;
        let bias_bytes = n.checked_mul(4).ok_or(Error::Overflow)?;
        let c_bytes = mn.checked_mul(4).ok_or(Error::Overflow)?;
        let tile = nexyra_kernel::kernels::MATMUL32_TILE;
        let groups_x = n32.div_ceil(tile);
        let groups_y = m32.div_ceil(tile);
        if groups_x > MAX_GROUPS || groups_y > MAX_GROUPS {
            return Err(Error::Unsupported(
                "matmul_bias_relu: matrix too large for one dispatch",
            ));
        }
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&m32.to_ne_bytes());
        push[4..8].copy_from_slice(&k32.to_ne_bytes());
        push[8..12].copy_from_slice(&n32.to_ne_bytes());

        let mut call = Call::new(self, self.lock_state());
        call.acquire_buffers(&[a_bytes, b_bytes, bias_bytes, c_bytes])?;
        call.write(0, a);
        call.write(1, b);
        call.write(2, bias);
        let set = call.st.fused_set;
        call.record_and_submit(
            set,
            (self.fused_pipeline, self.fused_pipeline_layout),
            &push,
            [groups_x, groups_y, 1],
        )?;
        Ok(call.read(3, mn))
    }

    /// 行ごとの softmax `out[i, j] = exp(x[i,j] - max_i) / sum_j exp(...)`。
    ///
    /// `x` は `[rows, cols]`。1 呼び出しが 1 行を担当する。空なら空を返す。
    pub fn softmax(&self, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
        let n = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        if x.len() != n {
            return Err(Error::Shape {
                message: format!("softmax: expected x.len()={n} (rows*cols), got {}", x.len()),
            });
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let rows32 = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let cols32 = u32::try_from(cols).map_err(|_| Error::Overflow)?;
        let groups = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        if groups > MAX_GROUPS {
            return Err(Error::Unsupported(
                "softmax: too many rows for one dispatch",
            ));
        }
        let bytes = n.checked_mul(4).ok_or(Error::Overflow)?;
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&rows32.to_ne_bytes());
        push[4..8].copy_from_slice(&cols32.to_ne_bytes());

        let mut call = Call::new(self, self.lock_state());
        call.acquire_buffers(&[bytes, bytes])?;
        call.write(0, x);
        let set = call.st.descriptor_set;
        call.record_and_submit(
            set,
            (self.softmax_pipeline, self.softmax_pipeline_layout),
            &push,
            [groups, 1, 1],
        )?;
        Ok(call.read(1, n))
    }

    /// 行ごとの RMSNorm `out = x / sqrt(mean(x^2) + eps) * weight`。
    ///
    /// `x` は `[rows, cols]`、`weight` は `[cols]`。空なら空を返す。
    pub fn rms_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let n = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        if x.len() != n || weight.len() != cols {
            return Err(Error::Shape {
                message: format!(
                    "rms_norm: expected x.len()={n} and weight.len()={cols}, got {} and {}",
                    x.len(),
                    weight.len()
                ),
            });
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let rows32 = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let cols32 = u32::try_from(cols).map_err(|_| Error::Overflow)?;
        let groups = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        if groups > MAX_GROUPS {
            return Err(Error::Unsupported(
                "rms_norm: too many rows for one dispatch",
            ));
        }
        let x_bytes = n.checked_mul(4).ok_or(Error::Overflow)?;
        let w_bytes = cols.checked_mul(4).ok_or(Error::Overflow)?;
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&rows32.to_ne_bytes());
        push[4..8].copy_from_slice(&cols32.to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());

        let mut call = Call::new(self, self.lock_state());
        call.acquire_buffers(&[x_bytes, w_bytes, x_bytes])?;
        call.write(0, x);
        call.write(1, weight);
        let set = call.st.descriptor_set;
        call.record_and_submit(
            set,
            (self.rms_norm_pipeline, self.rms_norm_pipeline_layout),
            &push,
            [groups, 1, 1],
        )?;
        Ok(call.read(2, n))
    }

    /// INT8 行列積 `out[t, r] = sum_c x[t, c] * w[r, c]`（i32 累積）。
    ///
    /// `x` は `[m, k]`、`w` は `[n, k]` の行優先。i8 は内部で 4 バイトずつ u32 に
    /// パックして転送する。スケールは掛けない（呼び出し側で `scale` を適用する）。
    pub fn matmul_i8(&self, x: &[i8], w: &[i8], m: usize, k: usize, n: usize) -> Result<Vec<i32>> {
        let mk = m.checked_mul(k).ok_or(Error::Overflow)?;
        let kn = k.checked_mul(n).ok_or(Error::Overflow)?;
        let mn = m.checked_mul(n).ok_or(Error::Overflow)?;
        if x.len() != mk || w.len() != kn {
            return Err(Error::Shape {
                message: format!(
                    "matmul_i8: expected x.len()={mk}, w.len()={kn}, got {} and {}",
                    x.len(),
                    w.len()
                ),
            });
        }
        if mn == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![0i32; mn]);
        }
        let m32 = u32::try_from(m).map_err(|_| Error::Overflow)?;
        let k32 = u32::try_from(k).map_err(|_| Error::Overflow)?;
        let n32 = u32::try_from(n).map_err(|_| Error::Overflow)?;
        let packed_x = pack_i8(x);
        let packed_w = pack_i8(w);
        let x_bytes = packed_x.len().checked_mul(4).ok_or(Error::Overflow)?;
        let w_bytes = packed_w.len().checked_mul(4).ok_or(Error::Overflow)?;
        let out_bytes = mn.checked_mul(4).ok_or(Error::Overflow)?;
        let groups = int_dispatch_groups(m, n, "matmul_i8: matrix too large for one dispatch")?;
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&m32.to_ne_bytes());
        push[4..8].copy_from_slice(&n32.to_ne_bytes());
        push[8..12].copy_from_slice(&k32.to_ne_bytes());

        let mut call = Call::new(self, self.lock_state());
        call.acquire_buffers(&[x_bytes, w_bytes, out_bytes])?;
        call.write_u32(0, &packed_x);
        call.write_u32(1, &packed_w);
        let set = call.st.descriptor_set;
        call.record_and_submit(
            set,
            (self.matmul_i8_pipeline, self.matmul_i8_pipeline_layout),
            &push,
            groups,
        )?;
        Ok(call.read_i32(2, mn))
    }

    /// INT4 重み × INT8 活性の行列積 `out[t, r] = sum_c x[t, c] * w[r, c]`（i32 累積）。
    ///
    /// `x` は `[m, k]` の INT8、`w` は `[n, k]` の INT4 値（-8..=7）。重みは内部で
    /// 8 個ずつ u32 にパックして転送する。スケールは掛けない。
    pub fn matmul_i4(&self, x: &[i8], w: &[i8], m: usize, k: usize, n: usize) -> Result<Vec<i32>> {
        let mk = m.checked_mul(k).ok_or(Error::Overflow)?;
        let kn = k.checked_mul(n).ok_or(Error::Overflow)?;
        let mn = m.checked_mul(n).ok_or(Error::Overflow)?;
        if x.len() != mk || w.len() != kn {
            return Err(Error::Shape {
                message: format!(
                    "matmul_i4: expected x.len()={mk}, w.len()={kn}, got {} and {}",
                    x.len(),
                    w.len()
                ),
            });
        }
        if mn == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![0i32; mn]);
        }
        let packed_x = pack_i8(x);
        let packed_w = pack_i4(w)?;
        let m32 = u32::try_from(m).map_err(|_| Error::Overflow)?;
        let k32 = u32::try_from(k).map_err(|_| Error::Overflow)?;
        let n32 = u32::try_from(n).map_err(|_| Error::Overflow)?;
        let x_bytes = packed_x.len().checked_mul(4).ok_or(Error::Overflow)?;
        let w_bytes = packed_w.len().checked_mul(4).ok_or(Error::Overflow)?;
        let out_bytes = mn.checked_mul(4).ok_or(Error::Overflow)?;
        let groups = int_dispatch_groups(m, n, "matmul_i4: matrix too large for one dispatch")?;
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&m32.to_ne_bytes());
        push[4..8].copy_from_slice(&n32.to_ne_bytes());
        push[8..12].copy_from_slice(&k32.to_ne_bytes());

        let mut call = Call::new(self, self.lock_state());
        call.acquire_buffers(&[x_bytes, w_bytes, out_bytes])?;
        call.write_u32(0, &packed_x);
        call.write_u32(1, &packed_w);
        let set = call.st.descriptor_set;
        call.record_and_submit(
            set,
            (self.matmul_i4_pipeline, self.matmul_i4_pipeline_layout),
            &push,
            groups,
        )?;
        Ok(call.read_i32(2, mn))
    }

    /// パック済み INT4 重みを使う [`VulkanBackend::matmul_i4`]。
    ///
    /// `w` は下位ニブルが先の 2 値パックで、長さは `(n * k).div_ceil(2)`。
    /// `QuantizedI4` の `data` をそのまま渡せる。
    pub fn matmul_i4_packed(
        &self,
        x: &[i8],
        w: &[u8],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<i32>> {
        let mk = m.checked_mul(k).ok_or(Error::Overflow)?;
        let kn = k.checked_mul(n).ok_or(Error::Overflow)?;
        let mn = m.checked_mul(n).ok_or(Error::Overflow)?;
        if x.len() != mk || w.len() != kn.div_ceil(2) {
            return Err(Error::Shape {
                message: format!(
                    "matmul_i4_packed: expected x.len()={mk}, w.len()={}, got {} and {}",
                    kn.div_ceil(2),
                    x.len(),
                    w.len()
                ),
            });
        }
        if mn == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![0i32; mn]);
        }
        let packed_x = pack_i8(x);
        let packed_w = pack_i4_bytes(w);
        let m32 = u32::try_from(m).map_err(|_| Error::Overflow)?;
        let k32 = u32::try_from(k).map_err(|_| Error::Overflow)?;
        let n32 = u32::try_from(n).map_err(|_| Error::Overflow)?;
        let x_bytes = packed_x.len().checked_mul(4).ok_or(Error::Overflow)?;
        let w_bytes = packed_w.len().checked_mul(4).ok_or(Error::Overflow)?;
        let out_bytes = mn.checked_mul(4).ok_or(Error::Overflow)?;
        let groups =
            int_dispatch_groups(m, n, "matmul_i4_packed: matrix too large for one dispatch")?;
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&m32.to_ne_bytes());
        push[4..8].copy_from_slice(&n32.to_ne_bytes());
        push[8..12].copy_from_slice(&k32.to_ne_bytes());

        let mut call = Call::new(self, self.lock_state());
        call.acquire_buffers(&[x_bytes, w_bytes, out_bytes])?;
        call.write_u32(0, &packed_x);
        call.write_u32(1, &packed_w);
        let set = call.st.descriptor_set;
        call.record_and_submit(
            set,
            (self.matmul_i4_pipeline, self.matmul_i4_pipeline_layout),
            &push,
            groups,
        )?;
        Ok(call.read_i32(2, mn))
    }
}

fn int_dispatch_groups(m: usize, n: usize, too_large: &'static str) -> Result<[u32; 3]> {
    let x = u32::try_from(n.div_ceil(nexyra_kernel::kernels::MATMUL_LOCAL_X as usize))
        .map_err(|_| Error::Overflow)?;
    let y = u32::try_from(m.div_ceil(nexyra_kernel::kernels::MATMUL_LOCAL_Y as usize))
        .map_err(|_| Error::Overflow)?;
    if x > MAX_GROUPS || y > MAX_GROUPS {
        return Err(Error::Unsupported(too_large));
    }
    Ok([x, y, 1])
}

fn pack_i4_bytes(data: &[u8]) -> Vec<u32> {
    let mut words = vec![0u32; data.len().div_ceil(4)];
    for (index, &value) in data.iter().enumerate() {
        words[index / 4] |= u32::from(value) << ((index % 4) * 8);
    }
    words
}

fn pack_i4(data: &[i8]) -> Result<Vec<u32>> {
    let mut words = vec![0u32; data.len().div_ceil(8)];
    for (index, &value) in data.iter().enumerate() {
        if !(-8..=7).contains(&value) {
            return Err(Error::invalid_argument(format!(
                "matmul_i4: weight {value} at index {index} is out of range -8..=7"
            )));
        }
        words[index / 8] |= u32::from(value as u8 & 0x0f) << ((index % 8) * 4);
    }
    Ok(words)
}

fn pack_i8(data: &[i8]) -> Vec<u32> {
    let mut words = vec![0u32; data.len().div_ceil(4)];
    for (index, &value) in data.iter().enumerate() {
        words[index / 4] |= u32::from(value as u8) << ((index % 4) * 8);
    }
    words
}

impl Backend for VulkanBackend {
    fn device(&self) -> Device {
        Device::new(DeviceKind::Vulkan, 0)
    }

    fn name(&self) -> &'static str {
        "vulkan"
    }

    fn vram_bytes(&self) -> Option<u64> {
        Some(self.vram_bytes())
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        let got = VulkanBackend::add(self, a, b)?;
        if got.len() != out.len() {
            return Err(Error::shape(format!(
                "vulkan add: expected out.len()={}, got {}",
                got.len(),
                out.len()
            )));
        }
        out.copy_from_slice(&got);
        Ok(())
    }

    fn sub(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().sub(a, b, out)
    }

    fn mul(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().mul(a, b, out)
    }

    fn div(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().div(a, b, out)
    }

    fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        let got = VulkanBackend::matmul(self, a, b, m, k, n)?;
        if got.len() != out.len() {
            return Err(Error::shape(format!(
                "vulkan matmul: expected out.len()={}, got {}",
                got.len(),
                out.len()
            )));
        }
        out.copy_from_slice(&got);
        Ok(())
    }

    fn transpose(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
        CpuBackend::new().transpose(a, out, rows, cols)
    }

    fn sum(&self, a: &[f32]) -> Result<f32> {
        CpuBackend::new().sum(a)
    }

    fn mean(&self, a: &[f32]) -> Result<f32> {
        CpuBackend::new().mean(a)
    }

    fn max(&self, a: &[f32]) -> Result<f32> {
        CpuBackend::new().max(a)
    }

    fn relu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().relu(a, out)
    }

    fn silu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().silu(a, out)
    }

    fn gelu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().gelu(a, out)
    }

    fn softmax(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
        // ホスト⇔デバイスの転送が毎回入るため、現状のカーネルは CPU より遅い。
        // 明示 API（`VulkanBackend::softmax`）だけ提供し、Backend 経路は CPU を使う。
        CpuBackend::new().softmax(a, out, rows, cols)
    }

    fn rms_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        CpuBackend::new().rms_norm(x, weight, out, rows, cols, eps)
    }

    fn layer_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        CpuBackend::new().layer_norm(x, weight, bias, out, rows, cols, eps)
    }
}

impl nexyra_compute::QuantizedMatmul for VulkanBackend {
    fn matmul_i8(&self, x: &[i8], w: &[i8], m: usize, k: usize, n: usize) -> Result<Vec<i32>> {
        VulkanBackend::matmul_i8(self, x, w, m, k, n)
    }

    fn matmul_i4_packed(
        &self,
        x: &[i8],
        w: &[u8],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<i32>> {
        VulkanBackend::matmul_i4_packed(self, x, w, m, k, n)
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
        }
        // 待機中バッファはデバイスより先に破棄する（呼び出し中のバッファは Call が返却済み）。
        let st = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        let mut idle = std::mem::take(&mut st.idle);
        idle.append(&mut st.idle_dev);
        let (fence, descriptor_pool, batch_pool) = (st.fence, st.descriptor_pool, st.batch_pool);
        let fused_pool = st.fused_pool;
        let query_pool = st.query_pool;
        for buf in &idle {
            self.free_buffer(buf);
        }
        let f = &self.ctx.fns;
        // SAFETY: 上と同じ。device_wait_idle 済みで、バッファは破棄済み。
        unsafe {
            if fence != 0 {
                (f.destroy_fence)(d, fence, ptr::null());
            }
            if query_pool != 0 {
                (f.destroy_query_pool)(d, query_pool, ptr::null());
            }
            // set は pool と一緒に、command buffer は command pool と一緒に解放される。
            for pool in [descriptor_pool, batch_pool, fused_pool] {
                if pool != 0 {
                    (f.destroy_descriptor_pool)(d, pool, ptr::null());
                }
            }
            for pipeline in [
                self.pipeline,
                self.add_relu_pipeline,
                self.vec4_pipeline,
                self.matmul_pipeline,
                self.matmul_bk8_pipeline,
                self.matmul_bk32_pipeline,
                self.fused_pipeline,
                self.matmul_i8_pipeline,
                self.matmul_i4_pipeline,
                self.softmax_pipeline,
                self.rms_norm_pipeline,
            ] {
                if pipeline != 0 {
                    (f.destroy_pipeline)(d, pipeline, ptr::null());
                }
            }
            for layout in [
                self.pipeline_layout,
                self.add_relu_pipeline_layout,
                self.vec4_pipeline_layout,
                self.matmul_pipeline_layout,
                self.matmul_bk8_pipeline_layout,
                self.matmul_bk32_pipeline_layout,
                self.fused_pipeline_layout,
                self.matmul_i8_pipeline_layout,
                self.matmul_i4_pipeline_layout,
                self.softmax_pipeline_layout,
                self.rms_norm_pipeline_layout,
            ] {
                if layout != 0 {
                    (f.destroy_pipeline_layout)(d, layout, ptr::null());
                }
            }
            if self.set_layout != 0 {
                (f.destroy_descriptor_set_layout)(d, self.set_layout, ptr::null());
            }
            if self.fused_set_layout != 0 {
                (f.destroy_descriptor_set_layout)(d, self.fused_set_layout, ptr::null());
            }
            if self.command_pool != 0 {
                (f.destroy_command_pool)(d, self.command_pool, ptr::null());
            }
            (f.destroy_device)(d, ptr::null());
        }
    }
}

/// プールが保持するバッファ 1 本。`VkBuffer` と `VkDeviceMemory` と容量（サイズクラス）を持ち、
/// `Kind::Host` は `HOST_VISIBLE | HOST_COHERENT` のメモリを常時マップし、`Kind::Device` はマップしない。
struct PooledBuffer {
    buffer: Handle,
    memory: Handle,
    /// バッファの実サイズ（バイト、`SIZE_CLASS` の倍数）。
    capacity: usize,
    /// マップ済みホストポインタ（`capacity` バイト有効）。
    mapped: *mut u8,
    /// 置き場所。`Device` は `mapped` がヌル。
    kind: Kind,
}

/// プールの統計。`buffers_created` / `buffers_reused` / `buffers_destroyed` は累計、
/// それ以外は現在値。常に `buffers_live == buffers_created - buffers_destroyed`。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// これまでに新規作成したバッファ数（累計）。
    pub buffers_created: u64,
    /// プールから再利用した回数（累計）。
    pub buffers_reused: u64,
    /// 破棄したバッファ数（累計。上限超過での返却時破棄・OOM 時の整理を含む）。
    pub buffers_destroyed: u64,
    /// 現在存在するバッファ数（使用中 + 待機中）。
    pub buffers_live: u64,
    /// そのうち待機中（プール内）のバッファ数。
    pub buffers_idle: u64,
    /// 現在存在するバッファの合計バイト数（サイズクラス単位）。
    pub bytes_allocated: u64,
    /// そのうち待機中のバッファの合計バイト数。
    pub bytes_idle: u64,
    /// device-local プールの `buffers_created`（累計）。上の無印フィールドは host-visible
    /// プール（単発 `add` / `matmul` のバッファと `add_batch` の staging）の値。
    pub device_buffers_created: u64,
    /// device-local プールの `buffers_reused`（累計）。
    pub device_buffers_reused: u64,
    /// device-local プールの `buffers_destroyed`（累計）。
    pub device_buffers_destroyed: u64,
    /// device-local バッファの現在数（使用中 + 待機中）。
    pub device_buffers_live: u64,
    /// device-local の待機中バッファ数。
    pub device_buffers_idle: u64,
    /// device-local バッファの合計バイト数。
    pub device_bytes_allocated: u64,
    /// device-local の待機中バッファの合計バイト数。
    pub device_bytes_idle: u64,
}

/// 呼び出しを直列化する Mutex の中身。キュー・コマンドプールと、再利用する
/// descriptor set / command buffer / fence、バッファプールを持つ。
#[derive(Default)]
struct State {
    /// サイズクラスごとに区別せず保持する待機中バッファ（容量一致で検索する）。
    idle: Vec<PooledBuffer>,
    /// device-local の待機中バッファ。
    idle_dev: Vec<PooledBuffer>,
    /// host-visible プールの統計。
    stats: PoolStats,
    /// device-local プールの統計（無印フィールドだけ使う。公開時に `device_*` へ移す）。
    dstats: PoolStats,
    /// `add_batch` 用の descriptor pool と、確保済みの set（`MAX_BATCH_CALLS` 個）。
    batch_pool: Handle,
    batch_sets: Vec<Handle>,
    descriptor_pool: Handle,
    descriptor_set: Handle,
    /// 融合カーネル（4 binding）用の descriptor pool と set。
    fused_pool: Handle,
    fused_set: Handle,
    cmd: ffi::CommandBuffer,
    fence: Handle,
    /// timestamp query 用の pool（2 クエリ）。0 なら計測しない。
    query_pool: Handle,
    /// 直近の dispatch の経過（tick）。
    last_kernel_ticks: Option<u64>,
}

impl State {
    /// `kind` に対応する待機リストと統計。
    fn pool(&mut self, kind: Kind) -> (&mut Vec<PooledBuffer>, &mut PoolStats) {
        match kind {
            Kind::Host => (&mut self.idle, &mut self.stats),
            Kind::Device => (&mut self.idle_dev, &mut self.dstats),
        }
    }
}

impl Default for ffi::CommandBuffer {
    fn default() -> Self {
        Self::NULL
    }
}

/// 1 回の `add` / `matmul` 呼び出し。ロックを保持し、取得したバッファを Drop でプールへ返す。
struct Call<'a> {
    be: &'a VulkanBackend,
    st: MutexGuard<'a, State>,
    /// 取得中のバッファ（a, b, [bias,] out の順）。
    bufs: Vec<PooledBuffer>,
    /// 各バッファの要求バイト数（descriptor の range に使う）。
    sizes: Vec<usize>,
}

impl<'a> Call<'a> {
    fn new(be: &'a VulkanBackend, st: MutexGuard<'a, State>) -> Self {
        Self {
            be,
            st,
            bufs: Vec::new(),
            sizes: Vec::new(),
        }
    }

    /// 指定したバイト数の storage buffer を、プールから順に取る。
    fn acquire_buffers(&mut self, sizes: &[usize]) -> Result<()> {
        self.sizes = sizes.to_vec();
        for &bytes in sizes {
            let buf = self.be.acquire(&mut self.st, bytes, Kind::Host)?;
            self.bufs.push(buf);
        }
        Ok(())
    }

    /// バッファ `slot` にデータを書き込む（常時マップ・HOST_COHERENT なので flush 不要）。
    fn write(&self, slot: usize, data: &[f32]) {
        let b = &self.bufs[slot];
        debug_assert!(data.len() * 4 <= b.capacity);
        // SAFETY: mapped は capacity バイト有効なマップ済み領域で、data.len() * 4 <= capacity
        // （要求サイズを切り上げた容量）。data とは別の割り当てなので重ならない。
        // マップ先は 64 バイト以上に整列しており f32 に十分。
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), b.mapped.cast::<f32>(), data.len()) };
    }

    /// バッファ `slot` に `u32` 列を書き込む。
    fn write_u32(&self, slot: usize, data: &[u32]) {
        let b = &self.bufs[slot];
        let bytes = data.len() * 4;
        debug_assert!(bytes <= b.capacity);
        // SAFETY: mapped は capacity バイト有効なマップ済み領域で、bytes <= capacity。
        // data とは別の割り当てなので重ならない。
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), b.mapped, bytes);
        }
    }

    /// バッファ `slot` から `n` 要素を読み出す。
    fn read(&self, slot: usize, n: usize) -> Vec<f32> {
        let b = &self.bufs[slot];
        debug_assert!(n * 4 <= b.capacity);
        let mut out = vec![0.0f32; n];
        // SAFETY: mapped は capacity >= n * 4 バイト有効。out は別の割り当て。
        // 呼び出しはフェンス待ちの後なので GPU の書き込みはホストから可視。
        unsafe { ptr::copy_nonoverlapping(b.mapped.cast::<f32>(), out.as_mut_ptr(), n) };
        out
    }

    /// バッファ `slot` から `n` 個の `i32` を読み出す。
    fn read_i32(&self, slot: usize, n: usize) -> Vec<i32> {
        let b = &self.bufs[slot];
        debug_assert!(n * 4 <= b.capacity);
        let mut out = vec![0i32; n];
        // SAFETY: mapped は capacity >= n * 4 バイト有効。out は別の割り当て。
        // 呼び出しはフェンス待ちの後なので GPU の書き込みはホストから可視。
        unsafe { ptr::copy_nonoverlapping(b.mapped.cast::<i32>(), out.as_mut_ptr(), n) };
        out
    }

    /// 再利用する descriptor set を書き換え、command buffer を記録し直して dispatch、完了を待つ。
    fn record_and_submit(
        &mut self,
        set: Handle,
        (pipeline, layout): (Handle, Handle),
        push: &[u8],
        groups: [u32; 3],
    ) -> Result<()> {
        let be = self.be;
        let f = &be.ctx.fns;
        let dev = be.device;
        let cmd = self.st.cmd;
        let fence = self.st.fence;
        let query_pool = self.st.query_pool;

        let buf_infos: Vec<ffi::DescriptorBufferInfo> = self
            .bufs
            .iter()
            .zip(&self.sizes)
            .map(|(buf, &size)| ffi::DescriptorBufferInfo {
                buffer: buf.buffer,
                offset: 0,
                range: size as u64,
            })
            .collect();
        let writes: Vec<ffi::WriteDescriptorSet> = buf_infos
            .iter()
            .enumerate()
            .map(|(i, info)| ffi::WriteDescriptorSet {
                s_type: ffi::ST_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: set,
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: ffi::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: info,
                p_texel_buffer_view: ptr::null(),
            })
            .collect();
        // SAFETY: set は有効で、前回の submit はフェンス待ちで完了済み（lock 下で直列）なので
        // GPU は set を使っていない。writes は buf_infos と同じ要素数で、参照先は呼び出し中生存。
        unsafe {
            (f.update_descriptor_sets)(dev, writes.len() as u32, writes.as_ptr(), 0, ptr::null())
        };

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
        // SAFETY: cmd は RESET_COMMAND_BUFFER フラグ付きプールから確保した primary command
        // buffer で、前回の実行は完了済み。pipeline / layout / set は有効で、push constant は
        // layout の range（offset 0、size = push.len()）に一致する。lock により外部同期済み。
        // barrier は shader 書き込みをホスト読み出しに可視化する。
        let r = unsafe {
            check((f.reset_command_buffer)(cmd, 0), "vkResetCommandBuffer")?;
            check(
                (f.begin_command_buffer)(cmd, &begin),
                "vkBeginCommandBuffer",
            )?;
            if query_pool != 0 {
                (f.cmd_reset_query_pool)(cmd, query_pool, 0, 2);
                (f.cmd_write_timestamp)(cmd, ffi::PIPELINE_STAGE_TOP_OF_PIPE, query_pool, 0);
            }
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
            if query_pool != 0 {
                (f.cmd_write_timestamp)(cmd, ffi::PIPELINE_STAGE_BOTTOM_OF_PIPE, query_pool, 1);
            }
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

        // SAFETY: fence は有効で、前回の wait で完了済み（または未使用）。キューへ未投入。
        let r = unsafe { (f.reset_fences)(dev, 1, &fence) };
        check(r, "vkResetFences")?;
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
        let r = unsafe { (f.queue_submit)(be.queue, 1, &submit, fence) };
        check(r, "vkQueueSubmit")?;
        // SAFETY: fence は有効。無期限に待つ。
        let r = unsafe { (f.wait_for_fences)(dev, 1, &fence, 1, u64::MAX) };
        check(r, "vkWaitForFences")?;

        if query_pool != 0 {
            let mut ticks = [0u64; 2];
            // SAFETY: query_pool は 2 クエリ分で、両方に timestamp を書いた。
            // WAIT と 64BIT を指定し、8 バイト間隔で 2 個受け取る。
            let r = unsafe {
                (f.get_query_pool_results)(
                    dev,
                    query_pool,
                    0,
                    2,
                    core::mem::size_of_val(&ticks),
                    ticks.as_mut_ptr().cast::<c_void>(),
                    8,
                    ffi::QUERY_RESULT_64_BIT | ffi::QUERY_RESULT_WAIT,
                )
            };
            if r == ffi::SUCCESS && ticks[1] >= ticks[0] {
                self.st.last_kernel_ticks = Some(ticks[1] - ticks[0]);
            }
        }
        Ok(())
    }
}

impl Call<'_> {
    /// 取得中のバッファをすべてプールへ返す。
    /// 呼び出し時点で GPU は使用中でない（fence 待ちの後、または未投入）こと。
    fn release_all(&mut self) {
        for buf in self.bufs.drain(..) {
            self.be.release(&mut self.st, buf);
        }
    }

    /// `idx` の各呼び出し（最大 `MAX_BATCH_CALLS` 件）を 1 submit で加算し、`results` に書く。
    ///
    /// 呼び出し `j` のバッファは `bufs[6j..6j+6]` = staging(a, b, out) + device-local(a, b, out)。
    fn add_chunk(
        &mut self,
        idx: &[usize],
        calls: &[(&[f32], &[f32])],
        results: &mut [Vec<f32>],
    ) -> Result<()> {
        let be = self.be;
        for &i in idx {
            let bytes = calls[i].0.len() * 4;
            for kind in [
                Kind::Host,
                Kind::Host,
                Kind::Host,
                Kind::Device,
                Kind::Device,
                Kind::Device,
            ] {
                let buf = be.acquire(&mut self.st, bytes, kind)?;
                self.bufs.push(buf);
            }
        }
        for (j, &i) in idx.iter().enumerate() {
            self.write(6 * j, calls[i].0);
            self.write(6 * j + 1, calls[i].1);
        }
        let lens: Vec<usize> = idx.iter().map(|&i| calls[i].0.len()).collect();
        self.record_batch(&lens)?;
        for (j, &i) in idx.iter().enumerate() {
            results[i] = self.read(6 * j + 2, lens[j]);
        }
        self.release_all();
        Ok(())
    }

    /// `lens[j]` 要素の加算 `j` について、host→device コピー、dispatch、device→host コピーを
    /// 1 本の command buffer に記録して 1 回 submit し、完了を待つ。
    fn record_batch(&mut self, lens: &[usize]) -> Result<()> {
        let be = self.be;
        let f = &be.ctx.fns;
        let dev = be.device;
        let cmd = self.st.cmd;
        let fence = self.st.fence;
        let m = lens.len();
        debug_assert!(m <= self.st.batch_sets.len());

        let infos: Vec<ffi::DescriptorBufferInfo> = (0..m)
            .flat_map(|j| {
                let bytes = (lens[j] * 4) as u64;
                (0..3).map(move |s| (j, s, bytes))
            })
            .map(|(j, s, bytes)| ffi::DescriptorBufferInfo {
                buffer: self.bufs[6 * j + 3 + s].buffer,
                offset: 0,
                range: bytes,
            })
            .collect();
        let writes: Vec<ffi::WriteDescriptorSet> = (0..3 * m)
            .map(|k| ffi::WriteDescriptorSet {
                s_type: ffi::ST_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: self.st.batch_sets[k / 3],
                dst_binding: (k % 3) as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: ffi::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &infos[k],
                p_texel_buffer_view: ptr::null(),
            })
            .collect();
        // SAFETY: batch_sets の先頭 m 個は有効な set で、前回の submit は fence 待ちで完了済み
        // （lock 下で直列）なので GPU は使っていない。writes は 3m 要素で、参照する infos は
        // 呼び出し中生存。
        unsafe { (f.update_descriptor_sets)(dev, (3 * m) as u32, writes.as_ptr(), 0, ptr::null()) };

        let begin = ffi::CommandBufferBeginInfo {
            s_type: ffi::ST_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: ffi::COMMAND_BUFFER_ONE_TIME_SUBMIT,
            p_inheritance_info: ptr::null(),
        };
        // SAFETY: cmd は RESET_COMMAND_BUFFER フラグ付きプールの primary command buffer で、
        // 前回の実行は完了済み。lock により外部同期済み。
        unsafe {
            check((f.reset_command_buffer)(cmd, 0), "vkResetCommandBuffer")?;
            check(
                (f.begin_command_buffer)(cmd, &begin),
                "vkBeginCommandBuffer",
            )?;
        }
        // ホスト書き込み → 転送読み取り。
        // SAFETY: cmd は記録中。
        unsafe {
            barrier(
                f,
                cmd,
                (ffi::PIPELINE_STAGE_HOST, ffi::ACCESS_HOST_WRITE),
                (ffi::PIPELINE_STAGE_TRANSFER, ffi::ACCESS_TRANSFER_READ),
            );
        }
        for (j, &n) in lens.iter().enumerate() {
            for s in 0..2 {
                let region = ffi::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (n * 4) as u64,
                };
                // SAFETY: staging（src）と device-local（dst）は同じ device のバッファで、
                // どちらも n*4 バイト以上の容量と TRANSFER_SRC/DST usage を持つ。cmd は記録中で、
                // render pass の外。
                unsafe {
                    (f.cmd_copy_buffer)(
                        cmd,
                        self.bufs[6 * j + s].buffer,
                        self.bufs[6 * j + 3 + s].buffer,
                        1,
                        &region,
                    );
                }
            }
        }
        // 転送書き込み → シェーダ読み取り。
        // SAFETY: cmd は記録中。
        unsafe {
            barrier(
                f,
                cmd,
                (ffi::PIPELINE_STAGE_TRANSFER, ffi::ACCESS_TRANSFER_WRITE),
                (ffi::PIPELINE_STAGE_COMPUTE, ffi::ACCESS_SHADER_READ),
            );
            (f.cmd_bind_pipeline)(cmd, ffi::PIPELINE_BIND_POINT_COMPUTE, be.pipeline);
        }
        for (j, &n) in lens.iter().enumerate() {
            let count = n as u32; // add_batch が u32 に収まることを検証済み
            let groups = count.div_ceil(nexyra_kernel::kernels::LOCAL_SIZE_X);
            let set = self.st.batch_sets[j];
            // SAFETY: pipeline / layout / set は有効で、push constant は layout の range
            // （offset 0、size 4）に一致する。cmd は記録中。
            unsafe {
                (f.cmd_bind_descriptor_sets)(
                    cmd,
                    ffi::PIPELINE_BIND_POINT_COMPUTE,
                    be.pipeline_layout,
                    0,
                    1,
                    &set,
                    0,
                    ptr::null(),
                );
                (f.cmd_push_constants)(
                    cmd,
                    be.pipeline_layout,
                    ffi::SHADER_STAGE_COMPUTE,
                    0,
                    4,
                    (&count as *const u32).cast::<c_void>(),
                );
                (f.cmd_dispatch)(cmd, groups, 1, 1);
            }
        }
        // シェーダ書き込み → 転送読み取り。
        // SAFETY: cmd は記録中。
        unsafe {
            barrier(
                f,
                cmd,
                (ffi::PIPELINE_STAGE_COMPUTE, ffi::ACCESS_SHADER_WRITE),
                (ffi::PIPELINE_STAGE_TRANSFER, ffi::ACCESS_TRANSFER_READ),
            );
        }
        for (j, &n) in lens.iter().enumerate() {
            let region = ffi::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: (n * 4) as u64,
            };
            // SAFETY: 上のコピーと同様。src は device-local out、dst は staging out。
            unsafe {
                (f.cmd_copy_buffer)(
                    cmd,
                    self.bufs[6 * j + 5].buffer,
                    self.bufs[6 * j + 2].buffer,
                    1,
                    &region,
                );
            }
        }
        // 転送書き込み → ホスト読み取り。
        // SAFETY: cmd は記録中。
        let r = unsafe {
            barrier(
                f,
                cmd,
                (ffi::PIPELINE_STAGE_TRANSFER, ffi::ACCESS_TRANSFER_WRITE),
                (ffi::PIPELINE_STAGE_HOST, ffi::ACCESS_HOST_READ),
            );
            (f.end_command_buffer)(cmd)
        };
        check(r, "vkEndCommandBuffer")?;

        // SAFETY: fence は有効で、前回の wait で完了済み（または未使用）。キューへ未投入。
        let r = unsafe { (f.reset_fences)(dev, 1, &fence) };
        check(r, "vkResetFences")?;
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
        let r = unsafe { (f.queue_submit)(be.queue, 1, &submit, fence) };
        check(r, "vkQueueSubmit")?;
        // SAFETY: fence は有効。無期限に待つ。
        let r = unsafe { (f.wait_for_fences)(dev, 1, &fence, 1, u64::MAX) };
        check(r, "vkWaitForFences")
    }
}

/// グローバルなメモリバリアを 1 つ記録する。`(stage, access)` の組で src → dst を指定する。
///
/// # Safety
/// `cmd` は記録中の command buffer で、`f` はそれを作った device の関数テーブルであること。
unsafe fn barrier(f: &Fns, cmd: ffi::CommandBuffer, src: (u32, u32), dst: (u32, u32)) {
    let b = ffi::MemoryBarrier {
        s_type: ffi::ST_MEMORY_BARRIER,
        p_next: ptr::null(),
        src_access_mask: src.1,
        dst_access_mask: dst.1,
    };
    // SAFETY: 呼び出し側が cmd の状態を保証。b は呼び出し中生存し、他の配列は個数 0。
    unsafe {
        (f.cmd_pipeline_barrier)(cmd, src.0, dst.0, 0, 1, &b, 0, ptr::null(), 0, ptr::null());
    }
}

impl Drop for Call<'_> {
    fn drop(&mut self) {
        // 呼び出しの成否に関わらず、取得したバッファをプールへ返す。
        self.release_all();
    }
}

/// Vulkan が対応する `add` / `matmul` だけ GPU で実行し、それ以外は CPU に
/// フォールバックする [`Backend`] 実装。学習・推論の行列積を GPU に逃がす。
impl Backend for VulkanBackend {
    fn device(&self) -> Device {
        Device::new(DeviceKind::Vulkan, 0)
    }

    fn name(&self) -> &'static str {
        "vulkan"
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        let got = VulkanBackend::add(self, a, b)?;
        if got.len() != out.len() {
            return Err(Error::shape("vulkan add: output length mismatch"));
        }
        out.copy_from_slice(&got);
        Ok(())
    }

    fn sub(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().sub(a, b, out)
    }

    fn mul(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().mul(a, b, out)
    }

    fn div(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().div(a, b, out)
    }

    fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        let got = VulkanBackend::matmul(self, a, b, m, k, n)?;
        if got.len() != out.len() {
            return Err(Error::shape("vulkan matmul: output length mismatch"));
        }
        out.copy_from_slice(&got);
        Ok(())
    }

    fn transpose(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
        CpuBackend::new().transpose(a, out, rows, cols)
    }

    fn sum(&self, a: &[f32]) -> Result<f32> {
        CpuBackend::new().sum(a)
    }

    fn mean(&self, a: &[f32]) -> Result<f32> {
        CpuBackend::new().mean(a)
    }

    fn max(&self, a: &[f32]) -> Result<f32> {
        CpuBackend::new().max(a)
    }

    fn relu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().relu(a, out)
    }

    fn silu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().silu(a, out)
    }

    fn gelu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        CpuBackend::new().gelu(a, out)
    }

    fn softmax(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
        CpuBackend::new().softmax(a, out, rows, cols)
    }

    fn rms_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        CpuBackend::new().rms_norm(x, weight, out, rows, cols, eps)
    }

    fn layer_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        CpuBackend::new().layer_norm(x, weight, bias, out, rows, cols, eps)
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
    fn add_relu_matches_cpu() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            for n in [0usize, 1, 63, 64, 65, 1000] {
                let (a, b) = data(n, 0.5);
                let mut want = cpu_add(&a, &b);
                for v in &mut want {
                    if v.is_nan() || *v <= 0.0 {
                        *v = 0.0;
                    }
                }
                assert_eq!(be.add_relu(&a, &b).unwrap(), want, "n = {n}");
            }
        });
    }

    #[test]
    fn add_vec4_matches_cpu() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            for n in [4usize, 64, 256, 100_000] {
                let (a, b) = data(n, 0.5);
                let got = be.add_vec4(&a, &b).unwrap();
                assert_eq!(got, cpu_add(&a, &b), "n = {n}");
            }
            let (a, b) = data(4, 0.0);
            let err = be.add_vec4(&a[..3], &b[..3]).unwrap_err();
            assert!(matches!(err, Error::InvalidArgument { .. }), "{err:?}");
        });
    }

    #[test]
    fn timestamp_query_reports_kernel_time() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            let (a, b) = data(1 << 20, 0.25);
            be.add(&a, &b).unwrap();
            if be.has_timestamps() {
                if let Some(ns) = be.last_kernel_ns() {
                    assert!(ns > 0.0 && ns < 1e9, "implausible kernel time {ns} ns");
                    println!("add 2^20 timestamp: {ns:.3} us");
                }
            }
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
    fn pool_reuses_buffers_for_same_size() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            assert_eq!(be.pool_stats(), PoolStats::default());
            let (a, b) = data(1024, 2.0);
            let want = cpu_add(&a, &b);
            assert_eq!(be.add(&a, &b).unwrap(), want);
            let first = be.pool_stats();
            assert_eq!(first.buffers_created, 3);
            assert_eq!(first.buffers_reused, 0);
            for _ in 0..9 {
                assert_eq!(be.add(&a, &b).unwrap(), want);
            }
            let s = be.pool_stats();
            assert_eq!(s.buffers_created, 3, "no new buffers for same size");
            assert_eq!(s.buffers_reused, 27);
            assert_eq!(s.buffers_live, 3);
            assert_eq!(s.buffers_idle, 3);
            assert_eq!(s.bytes_allocated, 3 * 4096);
            assert_eq!(s.bytes_idle, s.bytes_allocated);
        });
    }

    #[test]
    fn pool_allocates_for_new_size_and_stats_are_consistent() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            let (a, b) = data(1024, 2.0); // 4096 バイト = 1 クラス
            be.add(&a, &b).unwrap();
            let (c, d) = data(2048, 3.0); // 8192 バイト = 別クラス
            assert_eq!(be.add(&c, &d).unwrap(), cpu_add(&c, &d));
            let s = be.pool_stats();
            assert_eq!(s.buffers_created, 6);
            assert_eq!(s.buffers_reused, 0);
            assert_eq!(s.bytes_allocated, 3 * 4096 + 3 * 8192);
            // 同じクラスに収まる別サイズ（1000 要素 = 4000 バイト → 4096）は再利用される。
            let (e, g) = data(1000, 4.0);
            assert_eq!(be.add(&e, &g).unwrap(), cpu_add(&e, &g));
            let s2 = be.pool_stats();
            assert_eq!(s2.buffers_created, 6);
            assert_eq!(s2.buffers_reused, 3);
            for s in [s, s2] {
                assert_eq!(s.buffers_live, s.buffers_created - s.buffers_destroyed);
                assert_eq!(s.buffers_idle, s.buffers_live, "all returned after calls");
                assert_eq!(s.bytes_idle, s.bytes_allocated);
            }
        });
    }

    #[test]
    fn pool_survives_errors_and_alternating_ops() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            let (m, k, n) = (20, 30, 25);
            let ma = mat(m * k, 3);
            let mb = mat(k * n, 4);
            let want_mm = cpu_matmul(&ma, &mb, m, k, n);
            let (a, b) = data(m * k, 1.0);
            for _ in 0..5 {
                assert_close(&be.matmul(&ma, &mb, m, k, n).unwrap(), &want_mm, "mm");
                assert_eq!(be.add(&a, &b).unwrap(), cpu_add(&a, &b));
            }
            // 検証エラー・空入力はバッファを消費しない。
            let before = be.pool_stats();
            assert!(be.add(&[1.0], &[]).is_err());
            assert_eq!(be.add(&[], &[]).unwrap(), Vec::<f32>::new());
            assert_eq!(be.pool_stats(), before);
            // エラー後も、返却済みバッファで正しく動く。
            assert_eq!(be.add(&a, &b).unwrap(), cpu_add(&a, &b));
            let s = be.pool_stats();
            assert_eq!(s.buffers_live, s.buffers_created - s.buffers_destroyed);
            assert_eq!(s.buffers_idle, s.buffers_live);
            // 再利用したバッファに前回の内容が残っていても結果に影響しない。
            let zeros = vec![0.0f32; m * k];
            assert_eq!(be.add(&zeros, &zeros).unwrap(), zeros);
        });
    }

    #[test]
    fn backend_trait_mixes_gpu_and_cpu_fallback() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            assert_eq!(be.name(), "vulkan");
            assert_eq!(be.device().kind(), DeviceKind::Vulkan);
            assert!(<VulkanBackend as Backend>::vram_bytes(be).is_some());

            let a = [1.0f32, -2.0, 3.0, 0.0];
            let b = [0.5f32, 2.0, -1.5, 4.0];
            let mut out = [0.0f32; 4];
            Backend::add(be, &a, &b, &mut out).unwrap();
            assert_eq!(out, [1.5, 0.0, 1.5, 4.0]);
            Backend::sub(be, &a, &b, &mut out).unwrap();
            assert_eq!(out, [0.5, -4.0, 4.5, -4.0]);
            Backend::relu(be, &a, &mut out).unwrap();
            assert_eq!(out, [1.0, 0.0, 3.0, 0.0]);
            assert!((Backend::sum(be, &a).unwrap() - 2.0).abs() < 1e-6);

            let x = [1.0f32, 2.0, 3.0, 4.0];
            let y = [5.0f32, 6.0, 7.0, 8.0];
            let mut m = [0.0f32; 4];
            Backend::matmul(be, &x, &y, &mut m, 2, 2, 2).unwrap();
            assert_eq!(m, [19.0, 22.0, 43.0, 50.0]);
        });
    }

    #[test]
    fn softmax_and_rms_norm_match_cpu() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            let cpu = CpuBackend::new();
            for (rows, cols) in [
                (1usize, 1usize),
                (3, 5),
                (7, 64),
                (2, 100),
                (17, 33),
                (257, 1024),
            ] {
                let n = rows * cols;
                let x: Vec<f32> = (0..n)
                    .map(|i| ((i * 37) % 101) as f32 / 10.0 - 5.0)
                    .collect();
                let mut want = vec![0.0f32; n];
                cpu.softmax(&x, &mut want, rows, cols).unwrap();
                let got = be.softmax(&x, rows, cols).unwrap();
                let max_diff = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_diff < 1e-4, "softmax {rows}x{cols}: {max_diff}");

                let weight: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
                let mut want = vec![0.0f32; n];
                cpu.rms_norm(&x, &weight, &mut want, rows, cols, 1e-5)
                    .unwrap();
                let got = be.rms_norm(&x, &weight, rows, cols, 1e-5).unwrap();
                let max_diff = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_diff < 1e-4, "rms_norm {rows}x{cols}: {max_diff}");
            }
        });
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

    fn i8_data(len: usize, seed: usize) -> Vec<i8> {
        (0..len)
            .map(|i| (((i * 37 + seed * 11) % 255) as i32 - 127) as i8)
            .collect()
    }

    fn i4_data(len: usize, seed: usize) -> Vec<i8> {
        (0..len)
            .map(|i| ((i * 7 + seed * 3) % 16) as i32 - 8)
            .map(|v| v as i8)
            .collect()
    }

    fn cpu_matmul_i8(x: &[i8], w: &[i8], m: usize, k: usize, n: usize) -> Vec<i32> {
        let mut out = vec![0i32; m * n];
        for t in 0..m {
            for r in 0..n {
                let mut sum = 0i32;
                for c in 0..k {
                    sum += i32::from(x[t * k + c]) * i32::from(w[r * k + c]);
                }
                out[t * n + r] = sum;
            }
        }
        out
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
                (33, 35, 37),
                (63, 65, 67),
                (127, 129, 131),
                (512, 512, 512),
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
    fn matmul_i8_matches_cpu() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            for (m, k, n) in [
                (1, 1, 1),
                (2, 3, 2),
                (2, 5, 3),
                (7, 9, 5),
                (16, 16, 16),
                (17, 19, 23),
                (33, 35, 37),
                (64, 65, 63),
                (1, 40, 1),
                (3, 4, 0),
                (0, 3, 2),
                (2, 0, 3),
            ] {
                let x = i8_data(m * k, 1);
                let w = i8_data(n * k, 2);
                let got = be.matmul_i8(&x, &w, m, k, n).unwrap();
                assert_eq!(got, cpu_matmul_i8(&x, &w, m, k, n), "{m}x{k}x{n}");
            }

            let err = be.matmul_i8(&[1i8; 3], &[1i8; 4], 2, 2, 2);
            assert!(matches!(err, Err(Error::Shape { .. })));
        });
    }

    #[test]
    fn matmul_i4_matches_cpu() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            for (m, k, n) in [
                (1, 1, 1),
                (2, 3, 2),
                (2, 5, 3),
                (7, 9, 5),
                (16, 16, 16),
                (17, 19, 23),
                (33, 35, 37),
                (3, 4, 0),
                (0, 3, 2),
                (2, 0, 3),
            ] {
                let x = i8_data(m * k, 1);
                let w = i4_data(n * k, 2);
                let got = be.matmul_i4(&x, &w, m, k, n).unwrap();
                assert_eq!(got, cpu_matmul_i8(&x, &w, m, k, n), "{m}x{k}x{n}");
            }

            assert!(matches!(
                be.matmul_i4(&[1i8; 4], &[8i8; 4], 2, 2, 2),
                Err(Error::InvalidArgument { .. })
            ));
        });
    }

    #[test]
    fn matmul_i4_packed_matches_unpacked_values() {
        if !VulkanBackend::is_available() {
            return;
        }
        let pack = |values: &[i8]| -> Vec<u8> {
            let mut bytes = vec![0u8; values.len().div_ceil(2)];
            for (i, &v) in values.iter().enumerate() {
                bytes[i / 2] |= (v as u8 & 0x0f) << ((i % 2) * 4);
            }
            bytes
        };
        for_each_device(|be| {
            for (m, k, n) in [(1, 1, 1), (2, 5, 3), (7, 9, 5), (16, 16, 16), (3, 4, 0)] {
                let x = i8_data(m * k, 1);
                let w = i4_data(n * k, 2);
                let packed = pack(&w);
                assert_eq!(
                    be.matmul_i4_packed(&x, &packed, m, k, n).unwrap(),
                    be.matmul_i4(&x, &w, m, k, n).unwrap(),
                    "{m}x{k}x{n}"
                );
            }
        });
    }

    #[test]
    fn matmul_bk_variants_match_cpu() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            for (m, k, n) in [(1usize, 1usize, 1usize), (33, 35, 37), (64, 64, 64)] {
                let a = mat(m * k, 1);
                let b = mat(k * n, 2);
                let want = cpu_matmul(&a, &b, m, k, n);
                let e8 = assert_close(&be.matmul_bk8(&a, &b, m, k, n).unwrap(), &want, "bk8");
                let e32 = assert_close(&be.matmul_bk32(&a, &b, m, k, n).unwrap(), &want, "bk32");
                println!("matmul_bk {m}x{k}x{n}: bk8 {e8:e}, bk32 {e32:e}");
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

    fn batch_refs(inputs: &[(Vec<f32>, Vec<f32>)]) -> Vec<(&[f32], &[f32])> {
        inputs.iter().map(|(a, b)| (&a[..], &b[..])).collect()
    }

    #[test]
    fn add_batch_empty_and_single() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            assert!(be.add_batch(&[]).unwrap().is_empty());
            assert_eq!(be.pool_stats(), PoolStats::default());
            let (a, b) = data(1000, 0.5);
            let got = be.add_batch(&[(&a, &b)]).unwrap();
            assert_eq!(got, vec![cpu_add(&a, &b)]);
            // 空の組は空の結果。
            let got = be.add_batch(&[(&[], &[]), (&a, &b)]).unwrap();
            assert_eq!(got, vec![Vec::new(), cpu_add(&a, &b)]);
        });
    }

    #[test]
    fn add_batch_three_different_sizes_keeps_order() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            let inputs = [data(7, 1.0), data(5000, 2.0), data(65, 3.0)];
            let got = be.add_batch(&batch_refs(&inputs)).unwrap();
            assert_eq!(got.len(), 3);
            for (g, (a, b)) in got.iter().zip(&inputs) {
                assert_eq!(g, &cpu_add(a, b));
            }
        });
    }

    #[test]
    fn add_batch_hundred_small_calls() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            let inputs: Vec<_> = (0..100).map(|i| data(10 + i * 3, i as f32)).collect();
            let got = be.add_batch(&batch_refs(&inputs)).unwrap();
            assert_eq!(got.len(), 100);
            for (i, (g, (a, b))) in got.iter().zip(&inputs).enumerate() {
                assert_eq!(g, &cpu_add(a, b), "call {i}");
            }
            let s = be.pool_stats();
            assert_eq!(s.device_buffers_live, s.device_buffers_idle);
            assert_eq!(s.device_buffers_created, 300);
            // 2 回目は device-local / staging とも再利用される。
            be.add_batch(&batch_refs(&inputs)).unwrap();
            let s2 = be.pool_stats();
            assert_eq!(s2.device_buffers_created, 300);
            assert_eq!(s2.device_buffers_reused, 300);
            assert_eq!(s2.buffers_created, s.buffers_created);
        });
    }

    #[test]
    fn add_batch_more_than_chunk_size() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            let n = MAX_BATCH_CALLS * 2 + 17;
            let inputs: Vec<_> = (0..n).map(|i| data(1 + i % 50, i as f32)).collect();
            let got = be.add_batch(&batch_refs(&inputs)).unwrap();
            for (i, (g, (a, b))) in got.iter().zip(&inputs).enumerate() {
                assert_eq!(g, &cpu_add(a, b), "call {i}");
            }
        });
    }

    #[test]
    fn add_batch_mismatch_is_shape_error_and_recovers() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            let (a, b) = data(100, 1.0);
            let before = be.pool_stats();
            let err = be
                .add_batch(&[(&a, &b), (&a[..5], &b[..4]), (&a, &b)])
                .unwrap_err();
            assert!(matches!(err, Error::Shape { .. }), "{err:?}");
            assert_eq!(be.pool_stats(), before, "nothing acquired or submitted");
            let got = be.add_batch(&[(&a, &b), (&b, &a)]).unwrap();
            assert_eq!(got, vec![cpu_add(&a, &b), cpu_add(&b, &a)]);
            assert_eq!(be.add(&a, &b).unwrap(), cpu_add(&a, &b));
        });
    }

    #[test]
    fn add_batch_total_groups_limit() {
        if !VulkanBackend::is_available() {
            return;
        }
        let be = VulkanBackend::new().unwrap();
        let local = nexyra_kernel::kernels::LOCAL_SIZE_X as usize;
        // 合計グループ数が 65535 + 1 になるが、実行前に弾かれるのでメモリは使わない想定の小さな共有入力。
        let half = local * 32_768;
        let big = vec![0.0f32; half];
        let err = be.add_batch(&[(&big, &big), (&big, &big)]).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
        assert_eq!(be.pool_stats(), PoolStats::default());
    }

    #[test]
    fn add_batch_device_local_large() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            let (a, b) = data(100_003, 3.0);
            let (c, d) = data(3, 1.0);
            let got = be.add_batch(&[(&a, &b), (&c, &d)]).unwrap();
            assert_eq!(got[0], cpu_add(&a, &b));
            assert_eq!(got[1], cpu_add(&c, &d));
            assert!(be.pool_stats().device_buffers_created >= 6);
        });
    }

    fn cpu_matmul_bias_relu(
        a: &[f32],
        b: &[f32],
        bias: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = (sum + bias[j]).max(0.0);
            }
        }
        c
    }

    #[test]
    fn matmul_bias_relu_matches_cpu() {
        if !VulkanBackend::is_available() {
            return;
        }
        for_each_device(|be| {
            for (m, k, n) in [
                (1, 1, 1),
                (2, 3, 2),
                (16, 16, 16),
                (17, 19, 23),
                (32, 32, 32),
                (33, 35, 37),
                (64, 32, 48),
                (65, 33, 47),
                (128, 128, 128),
            ] {
                let a = mat(m * k, 7);
                let b = mat(k * n, 11);
                let bias = mat(n, 13);
                let got = be.matmul_bias_relu(&a, &b, &bias, m, k, n).unwrap();
                let want = cpu_matmul_bias_relu(&a, &b, &bias, m, k, n);
                let err = assert_close(&got, &want, "fused");
                println!("fused {m}x{k}x{n}: max abs err {err:e}");
            }
        });
    }

    #[test]
    fn matmul_bias_relu_edges_and_errors() {
        if !VulkanBackend::is_available() {
            return;
        }
        let be = VulkanBackend::new().unwrap();
        // k == 0 は各行 relu(bias)。
        let bias = [-2.0, 0.0, 3.5];
        let got = be.matmul_bias_relu(&[], &[], &bias, 2, 0, 3).unwrap();
        assert_eq!(got, vec![0.0, 0.0, 3.5, 0.0, 0.0, 3.5]);
        assert!(be.matmul_bias_relu(&[], &[], &bias, 0, 0, 3).is_ok());
        assert!(be
            .matmul_bias_relu(&[0.0; 4], &[], &[], 2, 2, 0)
            .unwrap()
            .is_empty());
        let err = be.matmul_bias_relu(&[1.0; 5], &[1.0; 6], &[0.0; 2], 2, 3, 2);
        assert!(matches!(err, Err(Error::Shape { .. })));
        let err = be.matmul_bias_relu(&[1.0; 6], &[1.0; 6], &[0.0; 1], 2, 3, 2);
        assert!(matches!(err, Err(Error::Shape { .. })));
        let err = be.matmul_bias_relu(&[], &[], &[], usize::MAX, 2, 1);
        assert!(matches!(err, Err(Error::Overflow)));
    }

    #[test]
    fn device_name_stops_at_nul() {
        let mut props = ffi::PhysicalDeviceProperties {
            api_version: 0,
            driver_version: 0,
            vendor_id: 0,
            device_id: 0,
            device_type: 0,
            device_name: [0; 256],
            pipeline_cache_uuid: [0; 16],
            limits: Default::default(),
            tail: [0; 512],
        };
        props.device_name[..4].copy_from_slice(b"gpu!");
        assert_eq!(device_name(&props), "gpu!");
    }

    #[test]
    fn device_local_bytes_sums_only_device_local_heaps() {
        let mut heaps = [[0u64; 2]; 16];
        heaps[0] = [8 << 30, u64::from(ffi::MEMORY_DEVICE_LOCAL)];
        heaps[1] = [16 << 30, 0];
        heaps[2] = [4 << 30, u64::from(ffi::MEMORY_DEVICE_LOCAL)];
        let props = ffi::PhysicalDeviceMemoryProperties {
            memory_type_count: 0,
            memory_types: [ffi::MemoryType::default(); 32],
            memory_heap_count: 3,
            memory_heaps: heaps,
        };
        assert_eq!(device_local_bytes(&props), 12 << 30);
    }

    #[test]
    fn detect_devices_reports_compute_devices() {
        if !VulkanBackend::is_available() {
            return;
        }
        let devices = detect_devices().unwrap();
        assert!(!devices.is_empty());
        for device in devices {
            assert!(!device.name.is_empty());
        }
    }
}
