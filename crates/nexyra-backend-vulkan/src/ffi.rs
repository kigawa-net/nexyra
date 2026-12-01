//! Vulkan の FFI 定義と `libvulkan.so.1` のローダ。
//!
//! 外部 crate を使わず、`dlopen` で共有ライブラリを開いて
//! `vkGetInstanceProcAddr` から全関数を解決する。型は必要な分だけ自前で定義する。

use core::ffi::{c_char, c_int, c_void, CStr};
use core::mem::{size_of, transmute_copy};
use core::ptr;

use nexyra_core::{Error, Result};

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

/// 文字列リテラルから `&CStr` を作る（MSRV 1.75 のため `c""` リテラルは使わない）。
macro_rules! cstr {
    ($s:literal) => {
        match ::core::ffi::CStr::from_bytes_with_nul(concat!($s, "\0").as_bytes()) {
            Ok(c) => c,
            Err(_) => unreachable!(),
        }
    };
}
pub(crate) use cstr;

// ---- ハンドル ----------------------------------------------------------

macro_rules! dispatchable {
    ($($name:ident),*) => {$(
        /// ディスパッチ可能な Vulkan ハンドル（ポインタ）。
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name(pub *mut c_void);
        impl $name {
            /// ヌルハンドル。
            pub const NULL: Self = Self(ptr::null_mut());
            /// ヌルか。
            #[allow(dead_code)]
            pub fn is_null(self) -> bool { self.0.is_null() }
        }
    )*};
}
dispatchable!(Instance, PhysicalDevice, Device, Queue, CommandBuffer);

/// 非ディスパッチ可能ハンドル（64 ビット整数）。0 がヌル。
pub type Handle = u64;

// ---- 定数 --------------------------------------------------------------

pub const SUCCESS: i32 = 0;
pub const INCOMPLETE: i32 = 5;

pub const ST_APPLICATION_INFO: u32 = 0;
pub const ST_INSTANCE_CREATE_INFO: u32 = 1;
pub const ST_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const ST_DEVICE_CREATE_INFO: u32 = 3;
pub const ST_SUBMIT_INFO: u32 = 4;
pub const ST_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const ST_FENCE_CREATE_INFO: u32 = 8;
pub const ST_BUFFER_CREATE_INFO: u32 = 12;
pub const ST_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const ST_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const ST_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const ST_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const ST_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub const ST_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub const ST_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const ST_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const ST_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const ST_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const ST_MEMORY_BARRIER: u32 = 46;
pub const ST_QUERY_POOL_CREATE_INFO: u32 = 11;

pub const QUEUE_COMPUTE_BIT: u32 = 0x2;
pub const MEMORY_DEVICE_LOCAL: u32 = 0x1;
pub const MEMORY_HOST_VISIBLE: u32 = 0x2;
pub const MEMORY_HOST_COHERENT: u32 = 0x4;
pub const BUFFER_USAGE_TRANSFER_SRC: u32 = 0x1;
pub const BUFFER_USAGE_TRANSFER_DST: u32 = 0x2;
pub const BUFFER_USAGE_STORAGE: u32 = 0x20;
pub const DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const SHADER_STAGE_COMPUTE: u32 = 0x20;
pub const PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const COMMAND_BUFFER_ONE_TIME_SUBMIT: u32 = 0x1;
pub const COMMAND_POOL_RESET_COMMAND_BUFFER: u32 = 0x2;
pub const PIPELINE_STAGE_COMPUTE: u32 = 0x800;
pub const PIPELINE_STAGE_TRANSFER: u32 = 0x1000;
pub const PIPELINE_STAGE_HOST: u32 = 0x4000;
pub const PIPELINE_STAGE_TOP_OF_PIPE: u32 = 0x1;
pub const PIPELINE_STAGE_BOTTOM_OF_PIPE: u32 = 0x2000;
pub const QUERY_TYPE_TIMESTAMP: u32 = 2;
pub const QUERY_RESULT_64_BIT: u32 = 0x1;
pub const QUERY_RESULT_WAIT: u32 = 0x2;
pub const ACCESS_SHADER_READ: u32 = 0x20;
pub const ACCESS_SHADER_WRITE: u32 = 0x40;
pub const ACCESS_TRANSFER_READ: u32 = 0x800;
pub const ACCESS_TRANSFER_WRITE: u32 = 0x1000;
pub const ACCESS_HOST_WRITE: u32 = 0x4000;
pub const ACCESS_HOST_READ: u32 = 0x2000;
pub const WHOLE_SIZE: u64 = !0;

// ---- 構造体 ------------------------------------------------------------

#[repr(C)]
pub struct ApplicationInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub p_application_name: *const c_char,
    pub application_version: u32,
    pub p_engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

#[repr(C)]
pub struct InstanceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub p_application_info: *const ApplicationInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
pub struct DeviceQueueCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub p_queue_priorities: *const f32,
}

#[repr(C)]
pub struct DeviceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_create_info_count: u32,
    pub p_queue_create_infos: *const DeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
    pub p_enabled_features: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QueueFamilyProperties {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: [u32; 3],
}

/// `VkPhysicalDeviceLimits` のうち `timestampPeriod` までの部分。
///
/// timestamp query の値をナノ秒に直すために `timestampPeriod` だけ読む。
/// それ以降のフィールドは [`PhysicalDeviceProperties::tail`] に任せる。
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PhysicalDeviceLimits {
    pub max_image_dimension_1d: u32,
    pub max_image_dimension_2d: u32,
    pub max_image_dimension_3d: u32,
    pub max_image_dimension_cube: u32,
    pub max_image_array_layers: u32,
    pub max_texel_buffer_elements: u32,
    pub max_uniform_buffer_range: u32,
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub max_memory_allocation_count: u32,
    pub max_sampler_allocation_count: u32,
    pub buffer_image_granularity: u64,
    pub sparse_address_space_size: u64,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_descriptor_samplers: u32,
    pub max_per_stage_descriptor_uniform_buffers: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub max_per_stage_descriptor_storage_images: u32,
    pub max_per_stage_descriptor_input_attachments: u32,
    pub max_per_stage_resources: u32,
    pub max_descriptor_set_samplers: u32,
    pub max_descriptor_set_uniform_buffers: u32,
    pub max_descriptor_set_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers_dynamic: u32,
    pub max_descriptor_set_sampled_images: u32,
    pub max_descriptor_set_storage_images: u32,
    pub max_descriptor_set_input_attachments: u32,
    pub max_vertex_input_attributes: u32,
    pub max_vertex_input_bindings: u32,
    pub max_vertex_input_attribute_offset: u32,
    pub max_vertex_input_binding_stride: u32,
    pub max_vertex_output_components: u32,
    pub max_tessellation_generation_level: u32,
    pub max_tessellation_patch_size: u32,
    pub max_tessellation_control_per_vertex_input_components: u32,
    pub max_tessellation_control_per_vertex_output_components: u32,
    pub max_tessellation_control_per_patch_output_components: u32,
    pub max_tessellation_control_total_output_components: u32,
    pub max_tessellation_evaluation_input_components: u32,
    pub max_tessellation_evaluation_output_components: u32,
    pub max_geometry_shader_invocations: u32,
    pub max_geometry_input_components: u32,
    pub max_geometry_output_components: u32,
    pub max_geometry_output_vertices: u32,
    pub max_geometry_total_output_components: u32,
    pub max_fragment_input_components: u32,
    pub max_fragment_output_attachments: u32,
    pub max_fragment_dual_src_attachments: u32,
    pub max_fragment_combined_output_resources: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub sub_pixel_precision_bits: u32,
    pub sub_texel_precision_bits: u32,
    pub mipmap_precision_bits: u32,
    pub max_draw_indexed_index_value: u32,
    pub max_draw_indirect_count: u32,
    pub max_sampler_lod_bias: f32,
    pub max_sampler_anisotropy: f32,
    pub max_viewports: u32,
    pub max_viewport_dimensions: [u32; 2],
    pub viewport_bounds_range: [f32; 2],
    pub viewport_sub_pixel_bits: u32,
    pub min_memory_map_alignment: usize,
    pub min_texel_buffer_offset_alignment: u64,
    pub min_uniform_buffer_offset_alignment: u64,
    pub min_storage_buffer_offset_alignment: u64,
    pub min_texel_offset: i32,
    pub max_texel_offset: u32,
    pub min_texel_gather_offset: i32,
    pub max_texel_gather_offset: u32,
    pub min_interpolation_offset: f32,
    pub max_interpolation_offset: f32,
    pub sub_pixel_interpolation_offset_bits: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    pub max_framebuffer_layers: u32,
    pub framebuffer_color_sample_counts: u32,
    pub framebuffer_depth_sample_counts: u32,
    pub framebuffer_stencil_sample_counts: u32,
    pub framebuffer_no_attachments_sample_counts: u32,
    pub max_color_attachments: u32,
    pub sampled_image_color_sample_counts: u32,
    pub sampled_image_integer_sample_counts: u32,
    pub sampled_image_depth_sample_counts: u32,
    pub sampled_image_stencil_sample_counts: u32,
    pub storage_image_sample_counts: u32,
    pub max_sample_mask_words: u32,
    pub timestamp_compute_and_graphics: u32,
    pub timestamp_period: f32,
}

/// `VkPhysicalDeviceProperties`。`timestampPeriod` までを型付きで読み、
/// それ以降は不透明なバイト列で受ける（実サイズ 824 バイトより大きく取る）。
#[repr(C, align(8))]
pub struct PhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub device_name: [u8; 256],
    pub pipeline_cache_uuid: [u8; 16],
    pub limits: PhysicalDeviceLimits,
    pub tail: [u8; 512],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MemoryType {
    pub property_flags: u32,
    pub heap_index: u32,
}

/// `VkPhysicalDeviceMemoryProperties`（ヒープは未使用なので不透明）。
#[repr(C)]
pub struct PhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [MemoryType; 32],
    pub memory_heap_count: u32,
    pub memory_heaps: [[u64; 2]; 16],
}

#[repr(C)]
#[derive(Default)]
pub struct MemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

#[repr(C)]
pub struct BufferCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
}

#[repr(C)]
pub struct MemoryAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub allocation_size: u64,
    pub memory_type_index: u32,
}

#[repr(C)]
pub struct DescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub descriptor_count: u32,
    pub stage_flags: u32,
    pub p_immutable_samplers: *const Handle,
}

#[repr(C)]
pub struct DescriptorSetLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub binding_count: u32,
    pub p_bindings: *const DescriptorSetLayoutBinding,
}

#[repr(C)]
pub struct PushConstantRange {
    pub stage_flags: u32,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub struct PipelineLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub set_layout_count: u32,
    pub p_set_layouts: *const Handle,
    pub push_constant_range_count: u32,
    pub p_push_constant_ranges: *const PushConstantRange,
}

#[repr(C)]
pub struct ShaderModuleCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub code_size: usize,
    pub p_code: *const u32,
}

#[repr(C)]
pub struct PipelineShaderStageCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: Handle,
    pub p_name: *const c_char,
    pub p_specialization_info: *const c_void,
}

#[repr(C)]
pub struct ComputePipelineCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub stage: PipelineShaderStageCreateInfo,
    pub layout: Handle,
    pub base_pipeline_handle: Handle,
    pub base_pipeline_index: i32,
}

#[repr(C)]
pub struct DescriptorPoolSize {
    pub descriptor_type: u32,
    pub descriptor_count: u32,
}

#[repr(C)]
pub struct DescriptorPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub max_sets: u32,
    pub pool_size_count: u32,
    pub p_pool_sizes: *const DescriptorPoolSize,
}

#[repr(C)]
pub struct DescriptorSetAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub descriptor_pool: Handle,
    pub descriptor_set_count: u32,
    pub p_set_layouts: *const Handle,
}

#[repr(C)]
pub struct DescriptorBufferInfo {
    pub buffer: Handle,
    pub offset: u64,
    pub range: u64,
}

#[repr(C)]
pub struct WriteDescriptorSet {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub dst_set: Handle,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: u32,
    pub p_image_info: *const c_void,
    pub p_buffer_info: *const DescriptorBufferInfo,
    pub p_texel_buffer_view: *const Handle,
}

#[repr(C)]
pub struct CommandPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
}

#[repr(C)]
pub struct CommandBufferAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub command_pool: Handle,
    pub level: u32,
    pub command_buffer_count: u32,
}

#[repr(C)]
pub struct CommandBufferBeginInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub p_inheritance_info: *const c_void,
}

#[repr(C)]
pub struct MemoryBarrier {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_access_mask: u32,
    pub dst_access_mask: u32,
}

#[repr(C)]
pub struct BufferCopy {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

#[repr(C)]
pub struct SubmitInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub wait_semaphore_count: u32,
    pub p_wait_semaphores: *const Handle,
    pub p_wait_dst_stage_mask: *const u32,
    pub command_buffer_count: u32,
    pub p_command_buffers: *const CommandBuffer,
    pub signal_semaphore_count: u32,
    pub p_signal_semaphores: *const Handle,
}

#[repr(C)]
pub struct FenceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct QueryPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub query_type: u32,
    pub query_count: u32,
}

// ---- 関数ポインタ ------------------------------------------------------

type Alloc = *const c_void;
type GetInstanceProcAddr = unsafe extern "C" fn(Instance, *const c_char) -> *const c_void;
type CreateInstance = unsafe extern "C" fn(*const InstanceCreateInfo, Alloc, *mut Instance) -> i32;

/// 解決済みの Vulkan 関数テーブル。
///
/// 関数ポインタは生成元の `Library` が生きている間だけ有効。
#[derive(Clone, Copy)]
pub struct Fns {
    pub destroy_instance: unsafe extern "C" fn(Instance, Alloc),
    pub enumerate_physical_devices:
        unsafe extern "C" fn(Instance, *mut u32, *mut PhysicalDevice) -> i32,
    pub get_physical_device_properties:
        unsafe extern "C" fn(PhysicalDevice, *mut PhysicalDeviceProperties),
    pub get_queue_family_properties:
        unsafe extern "C" fn(PhysicalDevice, *mut u32, *mut QueueFamilyProperties),
    pub get_memory_properties:
        unsafe extern "C" fn(PhysicalDevice, *mut PhysicalDeviceMemoryProperties),
    pub create_device:
        unsafe extern "C" fn(PhysicalDevice, *const DeviceCreateInfo, Alloc, *mut Device) -> i32,
    pub destroy_device: unsafe extern "C" fn(Device, Alloc),
    pub get_device_queue: unsafe extern "C" fn(Device, u32, u32, *mut Queue),
    pub device_wait_idle: unsafe extern "C" fn(Device) -> i32,
    pub create_command_pool:
        unsafe extern "C" fn(Device, *const CommandPoolCreateInfo, Alloc, *mut Handle) -> i32,
    pub destroy_command_pool: unsafe extern "C" fn(Device, Handle, Alloc),
    pub allocate_command_buffers:
        unsafe extern "C" fn(Device, *const CommandBufferAllocateInfo, *mut CommandBuffer) -> i32,
    pub create_buffer:
        unsafe extern "C" fn(Device, *const BufferCreateInfo, Alloc, *mut Handle) -> i32,
    pub destroy_buffer: unsafe extern "C" fn(Device, Handle, Alloc),
    pub get_buffer_memory_requirements:
        unsafe extern "C" fn(Device, Handle, *mut MemoryRequirements),
    pub allocate_memory:
        unsafe extern "C" fn(Device, *const MemoryAllocateInfo, Alloc, *mut Handle) -> i32,
    pub free_memory: unsafe extern "C" fn(Device, Handle, Alloc),
    pub bind_buffer_memory: unsafe extern "C" fn(Device, Handle, Handle, u64) -> i32,
    pub map_memory: unsafe extern "C" fn(Device, Handle, u64, u64, u32, *mut *mut c_void) -> i32,
    pub create_descriptor_set_layout: unsafe extern "C" fn(
        Device,
        *const DescriptorSetLayoutCreateInfo,
        Alloc,
        *mut Handle,
    ) -> i32,
    pub destroy_descriptor_set_layout: unsafe extern "C" fn(Device, Handle, Alloc),
    pub create_pipeline_layout:
        unsafe extern "C" fn(Device, *const PipelineLayoutCreateInfo, Alloc, *mut Handle) -> i32,
    pub destroy_pipeline_layout: unsafe extern "C" fn(Device, Handle, Alloc),
    pub create_shader_module:
        unsafe extern "C" fn(Device, *const ShaderModuleCreateInfo, Alloc, *mut Handle) -> i32,
    pub destroy_shader_module: unsafe extern "C" fn(Device, Handle, Alloc),
    pub create_compute_pipelines: unsafe extern "C" fn(
        Device,
        Handle,
        u32,
        *const ComputePipelineCreateInfo,
        Alloc,
        *mut Handle,
    ) -> i32,
    pub destroy_pipeline: unsafe extern "C" fn(Device, Handle, Alloc),
    pub create_descriptor_pool:
        unsafe extern "C" fn(Device, *const DescriptorPoolCreateInfo, Alloc, *mut Handle) -> i32,
    pub destroy_descriptor_pool: unsafe extern "C" fn(Device, Handle, Alloc),
    pub allocate_descriptor_sets:
        unsafe extern "C" fn(Device, *const DescriptorSetAllocateInfo, *mut Handle) -> i32,
    pub update_descriptor_sets:
        unsafe extern "C" fn(Device, u32, *const WriteDescriptorSet, u32, *const c_void),
    pub begin_command_buffer:
        unsafe extern "C" fn(CommandBuffer, *const CommandBufferBeginInfo) -> i32,
    pub end_command_buffer: unsafe extern "C" fn(CommandBuffer) -> i32,
    pub cmd_bind_pipeline: unsafe extern "C" fn(CommandBuffer, u32, Handle),
    pub cmd_bind_descriptor_sets:
        unsafe extern "C" fn(CommandBuffer, u32, Handle, u32, u32, *const Handle, u32, *const u32),
    pub cmd_push_constants:
        unsafe extern "C" fn(CommandBuffer, Handle, u32, u32, u32, *const c_void),
    pub cmd_dispatch: unsafe extern "C" fn(CommandBuffer, u32, u32, u32),
    pub cmd_pipeline_barrier: unsafe extern "C" fn(
        CommandBuffer,
        u32,
        u32,
        u32,
        u32,
        *const MemoryBarrier,
        u32,
        *const c_void,
        u32,
        *const c_void,
    ),
    pub cmd_copy_buffer:
        unsafe extern "C" fn(CommandBuffer, Handle, Handle, u32, *const BufferCopy),
    pub queue_submit: unsafe extern "C" fn(Queue, u32, *const SubmitInfo, Handle) -> i32,
    pub create_fence:
        unsafe extern "C" fn(Device, *const FenceCreateInfo, Alloc, *mut Handle) -> i32,
    pub destroy_fence: unsafe extern "C" fn(Device, Handle, Alloc),
    pub wait_for_fences: unsafe extern "C" fn(Device, u32, *const Handle, u32, u64) -> i32,
    pub reset_fences: unsafe extern "C" fn(Device, u32, *const Handle) -> i32,
    pub create_query_pool:
        unsafe extern "C" fn(Device, *const QueryPoolCreateInfo, Alloc, *mut Handle) -> i32,
    pub destroy_query_pool: unsafe extern "C" fn(Device, Handle, Alloc),
    pub cmd_reset_query_pool: unsafe extern "C" fn(CommandBuffer, Handle, u32, u32),
    pub cmd_write_timestamp: unsafe extern "C" fn(CommandBuffer, u32, Handle, u32),
    pub get_query_pool_results:
        unsafe extern "C" fn(Device, Handle, u32, u32, usize, *mut c_void, u64, u32) -> i32,
    pub reset_command_buffer: unsafe extern "C" fn(CommandBuffer, u32) -> i32,
}

/// `dlopen` したローダ共有ライブラリ。Drop で `dlclose` する。
pub struct Library {
    handle: *mut c_void,
    get_instance_proc_addr: GetInstanceProcAddr,
}

impl Library {
    /// `libvulkan.so.1` を開き `vkGetInstanceProcAddr` を解決する。
    pub fn open() -> Result<Self> {
        // SAFETY: 引数は NUL 終端の静的文字列。dlopen は任意の文字列を受け付ける。
        let handle = unsafe { dlopen(cstr!("libvulkan.so.1").as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(Error::Unsupported("libvulkan.so.1 could not be loaded"));
        }
        // SAFETY: handle は dlopen が返した有効なハンドル、シンボル名は NUL 終端。
        let sym = unsafe { dlsym(handle, cstr!("vkGetInstanceProcAddr").as_ptr()) };
        if sym.is_null() {
            // SAFETY: handle は上で開いた有効なハンドルで、以後使わない。
            unsafe { dlclose(handle) };
            return Err(Error::Unsupported("vkGetInstanceProcAddr not found"));
        }
        // SAFETY: vkGetInstanceProcAddr は Vulkan 仕様で定義されたこのシグネチャを持つ。
        let gipa = unsafe { transmute_copy::<*mut c_void, GetInstanceProcAddr>(&sym) };
        Ok(Self {
            handle,
            get_instance_proc_addr: gipa,
        })
    }

    /// `vkCreateInstance` を呼ぶ。
    ///
    /// # Safety
    /// `info` は有効な `VkInstanceCreateInfo` で、参照するポインタがすべて有効であること。
    pub unsafe fn create_instance(&self, info: &InstanceCreateInfo) -> Result<Instance> {
        // SAFETY: インスタンス無しで解決できるグローバル関数。
        let f: CreateInstance = unsafe { self.resolve(Instance::NULL, cstr!("vkCreateInstance"))? };
        let mut inst = Instance::NULL;
        // SAFETY: 呼び出し側が info の有効性を保証。out ポインタはローカル変数。
        let r = unsafe { f(info, ptr::null(), &mut inst) };
        check(r, "vkCreateInstance")?;
        Ok(inst)
    }

    /// インスタンスを使って関数テーブルを解決する。
    ///
    /// # Safety
    /// `instance` は有効なインスタンスであること。戻り値の関数ポインタは
    /// `self` とインスタンスが生きている間だけ使える。
    pub unsafe fn load_fns(&self, instance: Instance) -> Result<Fns> {
        macro_rules! f {
            ($name:literal) => {
                // SAFETY: 名前に対応する Vulkan 関数のシグネチャを Fns のフィールド型として宣言している。
                unsafe { self.resolve(instance, cstr!($name))? }
            };
        }
        Ok(Fns {
            destroy_instance: f!("vkDestroyInstance"),
            enumerate_physical_devices: f!("vkEnumeratePhysicalDevices"),
            get_physical_device_properties: f!("vkGetPhysicalDeviceProperties"),
            get_queue_family_properties: f!("vkGetPhysicalDeviceQueueFamilyProperties"),
            get_memory_properties: f!("vkGetPhysicalDeviceMemoryProperties"),
            create_device: f!("vkCreateDevice"),
            destroy_device: f!("vkDestroyDevice"),
            get_device_queue: f!("vkGetDeviceQueue"),
            device_wait_idle: f!("vkDeviceWaitIdle"),
            create_command_pool: f!("vkCreateCommandPool"),
            destroy_command_pool: f!("vkDestroyCommandPool"),
            allocate_command_buffers: f!("vkAllocateCommandBuffers"),
            create_buffer: f!("vkCreateBuffer"),
            destroy_buffer: f!("vkDestroyBuffer"),
            get_buffer_memory_requirements: f!("vkGetBufferMemoryRequirements"),
            allocate_memory: f!("vkAllocateMemory"),
            free_memory: f!("vkFreeMemory"),
            bind_buffer_memory: f!("vkBindBufferMemory"),
            map_memory: f!("vkMapMemory"),
            create_descriptor_set_layout: f!("vkCreateDescriptorSetLayout"),
            destroy_descriptor_set_layout: f!("vkDestroyDescriptorSetLayout"),
            create_pipeline_layout: f!("vkCreatePipelineLayout"),
            destroy_pipeline_layout: f!("vkDestroyPipelineLayout"),
            create_shader_module: f!("vkCreateShaderModule"),
            destroy_shader_module: f!("vkDestroyShaderModule"),
            create_compute_pipelines: f!("vkCreateComputePipelines"),
            destroy_pipeline: f!("vkDestroyPipeline"),
            create_descriptor_pool: f!("vkCreateDescriptorPool"),
            destroy_descriptor_pool: f!("vkDestroyDescriptorPool"),
            allocate_descriptor_sets: f!("vkAllocateDescriptorSets"),
            update_descriptor_sets: f!("vkUpdateDescriptorSets"),
            begin_command_buffer: f!("vkBeginCommandBuffer"),
            end_command_buffer: f!("vkEndCommandBuffer"),
            cmd_bind_pipeline: f!("vkCmdBindPipeline"),
            cmd_bind_descriptor_sets: f!("vkCmdBindDescriptorSets"),
            cmd_push_constants: f!("vkCmdPushConstants"),
            cmd_dispatch: f!("vkCmdDispatch"),
            cmd_pipeline_barrier: f!("vkCmdPipelineBarrier"),
            cmd_copy_buffer: f!("vkCmdCopyBuffer"),
            queue_submit: f!("vkQueueSubmit"),
            create_fence: f!("vkCreateFence"),
            destroy_fence: f!("vkDestroyFence"),
            wait_for_fences: f!("vkWaitForFences"),
            reset_fences: f!("vkResetFences"),
            create_query_pool: f!("vkCreateQueryPool"),
            destroy_query_pool: f!("vkDestroyQueryPool"),
            cmd_reset_query_pool: f!("vkCmdResetQueryPool"),
            cmd_write_timestamp: f!("vkCmdWriteTimestamp"),
            get_query_pool_results: f!("vkGetQueryPoolResults"),
            reset_command_buffer: f!("vkResetCommandBuffer"),
        })
    }

    /// 名前から関数ポインタ型 `T` として解決する。
    ///
    /// # Safety
    /// `T` は名前に対応する Vulkan 関数の正しいシグネチャを持つ関数ポインタ型であること。
    pub unsafe fn resolve<T: Copy>(&self, instance: Instance, name: &CStr) -> Result<T> {
        assert_eq!(size_of::<T>(), size_of::<*const c_void>());
        // SAFETY: gipa はローダの関数で、name は NUL 終端。instance はヌルか有効。
        let p = unsafe { (self.get_instance_proc_addr)(instance, name.as_ptr()) };
        if p.is_null() {
            return Err(Error::Unsupported("required Vulkan function not found"));
        }
        // SAFETY: T はポインタと同サイズ（上で検証）で、呼び出し側が型の正しさを保証。
        Ok(unsafe { transmute_copy::<*const c_void, T>(&p) })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: handle は open() で得た有効なハンドルで、ここで一度だけ閉じる。
        unsafe { dlclose(self.handle) };
    }
}

/// `VkResult` を `Result` に変換する。
pub fn check(r: i32, what: &'static str) -> Result<()> {
    if r == SUCCESS {
        Ok(())
    } else {
        Err(Error::Io {
            message: format!("{what} failed with VkResult {r}"),
        })
    }
}
