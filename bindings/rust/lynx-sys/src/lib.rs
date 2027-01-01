//! Low-level C11 bindings for Lynx 2.0 (include/lynx/lynx.h).
#![no_std]
#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_void};
use core::mem::{offset_of, size_of};

pub type LynxResult = i32;
pub type lynx_profile_t = u32;
pub type lynx_isa_t = u32;
pub type LynxCode = u32;
pub type LynxLayout = u32;
pub type LynxOperation = u32;
pub type LynxRepairMode = u32;
pub type LynxEcMode = u32;
pub type LynxIntegrityScheme = u32;
pub type LynxSlotSpace = u32;
pub const LYNX_VERSION_MAJOR: u32 = 2;
pub const LYNX_VERSION_MINOR: u32 = 1;
pub const LYNX_VERSION_PATCH: u32 = 0;
pub const LYNX_ABI_VERSION: u32 = 0x00020000;
pub const LYNX_MAX_PLAN_BYTES: usize = 8192;
pub const LYNX_WIRE_VERSION: u32 = 1;
pub const LYNX_WIRE_DESCRIPTOR_BYTES: usize = 64;
pub const LYNX_HASH_BYTES: usize = 32;
pub const LYNX_ALIGNMENT: usize = 64;
pub const LYNX_GRANULARITY: usize = 64;
pub const LYNX_MAX_NODES: usize = 256;
pub const LYNX_MAX_WORKERS: u32 = 256;
pub const LYNX_WIRE_MAGIC: &[u8] = b"LYNX";
pub const LYNX_WIRE_MAGIC_BYTES: usize = 4;
pub const LYNX_ZERO: u32 = 0xffffffff;
pub const LYNX_EC_MAX_RADIUS: u32 = 0xffffffff;
// Domain labels omit the terminating NUL. The C preimage lengths include it.
pub const LYNX_STRIPE_DIGEST_DOMAIN: &[u8] = b"LYNX-STRIPE-V2";
pub const LYNX_SHARD_DIGEST_DOMAIN: &[u8] = b"LYNX-SHARD-V2";
pub const LYNX_SHARD_DIGEST_DOMAIN_BYTES: usize = 14;
pub const LYNX_STRIPE_DIGEST_DOMAIN_BYTES: usize = 15;
pub const LYNX_LEAF_DIGEST_DOMAIN: &[u8] = b"LYNX-LEAF-V1";
pub const LYNX_LEAF_DIGEST_DOMAIN_BYTES: usize = 13;
pub const LYNX_WIRE_OFF_MAGIC: usize = 0x00;
pub const LYNX_WIRE_OFF_WIRE_VERSION: usize = 0x04;
pub const LYNX_WIRE_OFF_FAMILY: usize = 0x06;
pub const LYNX_WIRE_OFF_PROFILE: usize = 0x08;
pub const LYNX_WIRE_OFF_LAYOUT: usize = 0x0A;
pub const LYNX_WIRE_OFF_LAYOUT_PARAMETER: usize = 0x0C;
pub const LYNX_WIRE_OFF_K: usize = 0x10;
pub const LYNX_WIRE_OFF_R: usize = 0x14;
pub const LYNX_WIRE_OFF_L: usize = 0x18;
pub const LYNX_WIRE_OFF_ALPHA: usize = 0x1C;
pub const LYNX_WIRE_OFF_SHARD_BYTES: usize = 0x20;
pub const LYNX_WIRE_OFF_FIELD_TAG: usize = 0x28;
pub const LYNX_WIRE_OFF_RING_PARAM: usize = 0x2C;
pub const LYNX_WIRE_OFF_GENERATOR_TAG: usize = 0x30;
pub const LYNX_WIRE_OFF_GROUP_TAG: usize = 0x34;
pub const LYNX_WIRE_OFF_RESERVED0: usize = 0x38;
pub const LYNX_WIRE_OFF_RESERVED1: usize = 0x3C;
pub const LYNX_CAP_MDS: u64 = 1 << 0;
pub const LYNX_CAP_MR: u64 = 1 << 1;
pub const LYNX_CAP_BDD: u64 = 1 << 11;
pub const LYNX_CAP_AUTH_PMDS: u64 = 1 << 13;
pub const LYNX_CAP_LEAVES: u64 = 1 << 14;

pub const LYNX_SUCCESS: LynxResult = 0;
pub const LYNX_INVALID_ARGUMENT: LynxResult = -1;
pub const LYNX_INVALID_SIZE: LynxResult = -2;
pub const LYNX_BAD_ALIGNMENT: LynxResult = -3;
pub const LYNX_INVALID_GEOMETRY: LynxResult = -4;
pub const LYNX_UNSUPPORTED: LynxResult = -5;
pub const LYNX_PLATFORM_UNSUPPORTED: LynxResult = -6;
pub const LYNX_NOT_INITIALIZED: LynxResult = -7;
pub const LYNX_WORKSPACE_TOO_SMALL: LynxResult = -8;
pub const LYNX_STORAGE_TOO_SMALL: LynxResult = -9;
pub const LYNX_NEED_MORE_DATA: LynxResult = -10;
pub const LYNX_DATA_CORRUPTED: LynxResult = -11;
pub const LYNX_UNCORRECTABLE: LynxResult = -12;
pub const LYNX_OVERLAP: LynxResult = -13;
pub const LYNX_OVERFLOW: LynxResult = -14;
pub const LYNX_BAD_SLICE: LynxResult = -15;
pub const LYNX_IO_BUDGET_EXCEEDED: LynxResult = -16;
pub const LYNX_WIRE_MISMATCH: LynxResult = -17;
pub const LYNX_INTEGRITY_FAILURE: LynxResult = -18;
pub const LYNX_OUT_OF_MEMORY: LynxResult = -19;
pub const LYNX_INTERNAL_ERROR: LynxResult = -20;
pub const LYNX_AUTH_REQUIRED: LynxResult = -22;
pub const LYNX_STALE: LynxResult = -24;
pub const LYNX_DUPLICATE: LynxResult = -25;
pub const LYNX_BAD_STATE: LynxResult = -26;

pub const LYNX_CODE_CLAY: u32 = 1;
pub const LYNX_CODE_WIDE: u32 = 2;
pub const LYNX_CODE_LRC: u32 = 3;

pub const LYNX_PROFILE_AUTO: u32 = 0;
pub const LYNX_PROFILE_CLAY_SHARED16: u32 = 101;
pub const LYNX_PROFILE_SHARED16_R6: u32 = 105;
pub const LYNX_PROFILE_FLAT64_R6: u32 = 106;
pub const LYNX_PROFILE_TRANSPOSE_FLAT_T16: u32 = 230;
pub const LYNX_PROFILE_LRC_MR_SUMRANK: u32 = 300;
pub const LYNX_PROFILE_LRC_MR2_GF8: u32 = 311;
pub const LYNX_PROFILE_LRC_MR3_GF8: u32 = 312;

pub const LYNX_LAYOUT_AUTO: u32 = 0;
pub const LYNX_LAYOUT_LINEAR: u32 = 1;
pub const LYNX_LAYOUT_SHARED_ROTATE: u32 = 7;
pub const LYNX_LAYOUT_CIRCULAR_INTERLEAVED: u32 = 8;
pub const LYNX_LAYOUT_DIAGONAL_MDS: u32 = 9;

pub const LYNX_ISA_AUTO: u32 = 0;
pub const LYNX_ISA_SCALAR: u32 = 1;
pub const LYNX_ISA_SSSE3: u32 = 2;
pub const LYNX_ISA_AVX2: u32 = 3;
pub const LYNX_ISA_AVX2_GFNI: u32 = 4;
pub const LYNX_ISA_AVX512: u32 = 5;
pub const LYNX_ISA_AVX512_GFNI: u32 = 6;
pub const LYNX_ISA_NEON: u32 = 7;
pub const LYNX_ISA_WASM_SIMD128: u32 = 8;

pub const LYNX_OP_ENCODE: u32 = 1;
pub const LYNX_OP_REPAIR: u32 = 2;
pub const LYNX_OP_VERIFY: u32 = 5;
pub const LYNX_OP_LOCATE: u32 = 6;
pub const LYNX_OP_CORRECT: u32 = 7;
pub const LYNX_OP_DIGEST: u32 = 13;

pub const LYNX_OBJECT: u32 = 1;
pub const LYNX_MUTABLE: u32 = 2;
pub const LYNX_ARCHIVE: u32 = 3;

pub const LYNX_DATA: u32 = 1;
pub const LYNX_LOCAL: u32 = 2;
pub const LYNX_GLOBAL: u32 = 3;

pub const LYNX_EXACT_SLOTS: u32 = 0;
pub const LYNX_SOURCE_SLOTS: u32 = 1;

pub const LYNX_IO_EXACT: u32 = 0;
pub const LYNX_IO_DEVICE: u32 = 1;

pub const LYNX_STORED: u32 = 0;

pub const LYNX_READ: u32 = 1;
pub const LYNX_RESIDENT: u32 = 2;

pub const LYNX_REPAIR_AUTO: u32 = 0;
pub const LYNX_SINGLE: u32 = 1;
pub const LYNX_PAIR: u32 = 2;
pub const LYNX_FULL: u32 = 4;
pub const LYNX_LOCAL_GROUP: u32 = 6;
pub const LYNX_MULTI: u32 = 8;

pub const LYNX_MIN_COST: u32 = 1;
pub const LYNX_MIN_FANOUT: u32 = 2;
pub const LYNX_MIN_TIME: u32 = 3;
pub const LYNX_MIN_BYTES: u32 = 4;

pub const LYNX_TRUST_INPUTS: u32 = 1;
pub const LYNX_REQUIRE_LEAVES: u32 = 2;

pub const LYNX_STRIPE_SHA256: u32 = 1;
pub const LYNX_LEAF_SHA256: u32 = 2;
pub const LYNX_HELPER_AND_TARGET_SHA256: u32 = 3;

pub const LYNX_EC_BOUNDED_DISTANCE: u32 = 0;
pub const LYNX_EC_AUTH_PMDS: u32 = 2;

#[repr(C)]
pub struct lynx_plan_t {
    _private: [u8; 0],
}
#[repr(C)]
pub struct lynx_schedule_t {
    _private: [u8; 0],
}

pub type LynxTaskFn = Option<unsafe extern "C" fn(*mut c_void, u32, usize, usize)>;
pub type LynxParallelForFn =
    Option<unsafe extern "C" fn(*mut c_void, u32, usize, LynxTaskFn, *mut c_void)>;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct lynx_wire_t {
    pub bytes: [u8; LYNX_WIRE_DESCRIPTOR_BYTES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_wire_header_t {
    pub magic: [u8; LYNX_WIRE_MAGIC_BYTES],
    pub wire_version: u16,
    pub family: u16,
    pub profile: u16,
    pub layout: u16,
    pub layout_parameter: u32,
    pub k: u32,
    pub r: u32,
    pub l: u32,
    pub alpha: u32,
    pub shard_bytes: u64,
    pub field_tag: u32,
    pub ring_param: u32,
    pub generator_tag: u32,
    pub group_tag: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_hash_t {
    pub bytes: [u8; LYNX_HASH_BYTES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_mask_t {
    pub words: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lynx_ro_t {
    pub data: *const c_void,
    pub bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lynx_rw_t {
    pub data: *mut c_void,
    pub bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_range_t {
    pub node: u32,
    pub role: u32,
    pub off: u64,
    pub len: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_piece_t {
    pub slot: u32,
    pub buffer: u32,
    pub slot_off: u64,
    pub buffer_off: u64,
    pub len: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lynx_in_t {
    pub reserved: u32,
    pub space: LynxSlotSpace,
    pub buffers: *const lynx_ro_t,
    pub count: usize,
    pub pieces: *const lynx_piece_t,
    pub piece_count: usize,
    pub binding: *const lynx_hash_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lynx_out_t {
    pub reserved: u32,
    pub flags: u32,
    pub buffers: *const lynx_rw_t,
    pub count: usize,
    pub pieces: *const lynx_piece_t,
    pub piece_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_config_t {
    pub profile: lynx_profile_t,
    pub layout: LynxLayout,
    pub layout_parameter: u32,
    pub k: u32,
    pub r: u32,
    pub l: u32,
    pub shard_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_workload_t {
    pub workload: u32,
    pub min_distance: u32,
    pub require_caps: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct lynx_info_t {
    pub profile: lynx_profile_t,
    pub n: u32,
    pub alpha: u32,
    pub symbol_bytes: u32,
    pub distance: u32,
    pub isa: lynx_isa_t,
    pub caps: u64,
    pub subpacket_bytes: u64,
    pub min_shard_bytes: u64,
    pub shard_multiple: u64,
    pub plan_bytes: u64,
    pub wire: lynx_wire_t,
    pub wire_hash: lynx_hash_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_node_info_t {
    pub node: u32,
    pub kind: u32,
    pub local_group: u32,
    pub rack_group: u32,
    pub repair_group: u32,
    pub position: u32,
    pub caps: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_region_t {
    pub node: u32,
    pub device: u32,
    pub offset_align: u32,
    pub mem_align: u32,
    pub node_off: u64,
    pub len: u64,
    pub base: u64,
    pub lo: u64,
    pub hi: u64,
    pub max_transfer: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_cost_t {
    pub rack: u32,
    pub reserved: u32,
    pub price: u64,
    pub setup_ns: u64,
    pub request_ns: u64,
    pub bytes_per_sec: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_plane_extent_t {
    pub offset: u64,
    pub length: u64,
    pub component: u32,
    pub repair_group: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lynx_io_policy_t {
    pub policy: u32,
    pub sector_bytes: u32,
    pub max_extents_per_helper: u32,
    pub reserved: u32,
    pub max_overread_bytes: u64,
    pub max_read_bytes: u64,
    pub regions: *const lynx_region_t,
    pub region_count: usize,
    pub resident: *const lynx_range_t,
    pub resident_count: usize,
    pub helper_price: *const lynx_cost_t,
    pub helper_price_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_repair_request_t {
    pub unavailable: lynx_mask_t,
    pub wanted: lynx_mask_t,
    pub slow: lynx_mask_t,
    pub method: LynxRepairMode,
    pub objective: u32,
    pub trust: u32,
    pub max_helpers: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_repair_sizes_t {
    pub storage_bytes: usize,
    pub scratch_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_source_t {
    pub kind: u32,
    pub node: u32,
    pub region: u32,
    pub mem_align: u32,
    pub off: u64,
    pub len: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lynx_schedule_info_t {
    pub objective: u32,
    pub op: LynxOperation,
    pub method: LynxRepairMode,
    pub helper_count: u32,
    pub read_count: u32,
    pub max_helpers: u32,
    pub helpers: lynx_mask_t,
    pub logical_bytes: u64,
    pub cached_bytes: u64,
    pub physical_bytes: u64,
    pub overread_bytes: u64,
    pub output_bytes: u64,
    pub max_helper_bytes: u64,
    pub max_helper_extents: u32,
    pub trust: u32,
    pub regions: *const lynx_region_t,
    pub region_count: usize,
    pub exact: *const lynx_range_t,
    pub exact_count: usize,
    pub sources: *const lynx_source_t,
    pub source_count: usize,
    pub map: *const lynx_piece_t,
    pub map_count: usize,
    pub outputs: *const lynx_range_t,
    pub output_count: usize,
    pub source_nodes: *const u32,
    pub output_nodes: *const u32,
    pub wire_hash: lynx_hash_t,
    pub recipe_hash: lynx_hash_t,
    pub binding_hash: lynx_hash_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lynx_flat_io_t {
    pub space: LynxSlotSpace,
    pub reserved: u32,
    pub binding: *const lynx_hash_t,
    pub src_data: *const c_void,
    pub src_bytes: usize,
    pub input_pieces: *const lynx_piece_t,
    pub input_piece_count: usize,
    pub dst_data: *mut c_void,
    pub dst_bytes: usize,
    pub output_pieces: *const lynx_piece_t,
    pub output_piece_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_leaf_t {
    pub generation: u64,
    pub digest: lynx_hash_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lynx_integrity_t {
    pub reserved: u32,
    pub scheme: LynxIntegrityScheme,
    pub stripe_id: u64,
    pub generation: u64,
    pub expected_digest: lynx_hash_t,
    pub leaves: *const lynx_leaf_t,
    pub leaf_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_ec_request_t {
    pub mode: LynxEcMode,
    pub error_budget: u32,
    pub erased: lynx_mask_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_ec_result_t {
    pub reserved: u32,
    pub mode: LynxEcMode,
    pub errors: u32,
    pub erasures: u32,
    pub rank: u32,
    pub authenticated: u32,
    pub error_nodes: lynx_mask_t,
    pub erased_nodes: lynx_mask_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_diag_t {
    pub status: LynxResult,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lynx_exec_t {
    pub reserved: u32,
    pub workers: u32,
    pub workspace: lynx_rw_t,
    pub parallel_for: LynxParallelForFn,
    pub ctx: *mut c_void,
    pub auth: *const lynx_integrity_t,
    pub diag: *mut lynx_diag_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lynx_need_t {
    pub alignment: usize,
    pub workspace_bytes: usize,
    pub staging_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lynx_job_t {
    pub reserved: u32,
    pub flags: u32,
    pub r#in: *const lynx_in_t,
    pub out: *const lynx_out_t,
    pub exec: *const lynx_exec_t,
}

// Raw pointers do not implement Default on the minimum supported Rust.
macro_rules! zero_default {
    ($($ty:ty),+ $(,)?) => {$(
        impl Default for $ty {
            fn default() -> Self {
                // SAFETY: these C records contain only integers, raw pointers,
                // integer arrays and a nullable function pointer (None).
                unsafe { core::mem::zeroed() }
            }
        }
    )+};
}

zero_default!(
    lynx_ro_t,
    lynx_rw_t,
    lynx_in_t,
    lynx_out_t,
    lynx_io_policy_t,
    lynx_schedule_info_t,
    lynx_flat_io_t,
    lynx_integrity_t,
    lynx_exec_t,
    lynx_job_t,
);

const _: () = {
    assert!(size_of::<lynx_wire_t>() == 64);
    assert!(size_of::<lynx_wire_header_t>() == 64);
    assert!(size_of::<lynx_hash_t>() == 32);
    assert!(size_of::<lynx_mask_t>() == 32);
    assert!(size_of::<lynx_range_t>() == 24);
    assert!(size_of::<lynx_piece_t>() == 32);
    assert!(size_of::<lynx_config_t>() == 32);
    assert!(size_of::<lynx_info_t>() == 160);
    assert!(size_of::<lynx_region_t>() == 64);
    assert!(size_of::<lynx_leaf_t>() == 40);
    assert!(size_of::<lynx_repair_request_t>() == 112);
    assert!(size_of::<lynx_ec_request_t>() == 40);
    assert!(size_of::<lynx_ec_result_t>() == 88);
    assert!(size_of::<lynx_plane_extent_t>() == 24);
    assert!(offset_of!(lynx_config_t, shard_bytes) == 24);
    assert!(offset_of!(lynx_range_t, off) == 8);
    assert!(offset_of!(lynx_piece_t, len) == 24);
};

extern "C" {
    pub fn lynx_abi_version() -> u32;
    pub fn lynx_result_string(result: LynxResult) -> *const c_char;
    pub fn lynx_detected_isa() -> lynx_isa_t;
    pub fn lynx_alloc_aligned(bytes: usize) -> *mut c_void;
    pub fn lynx_free_aligned(ptr: *mut c_void);
    pub fn lynx_wire_pack(hdr: *const lynx_wire_header_t, out_wire: *mut lynx_wire_t)
        -> LynxResult;
    pub fn lynx_wire_unpack(
        wire: *const lynx_wire_t,
        out_hdr: *mut lynx_wire_header_t,
    ) -> LynxResult;
    pub fn lynx_recommend_profile(
        requested: *const lynx_config_t,
        workload: *const lynx_workload_t,
        out_cfg: *mut lynx_config_t,
    ) -> LynxResult;
    pub fn lynx_describe(
        cfg: *const lynx_config_t,
        isa: lynx_isa_t,
        out: *mut lynx_info_t,
    ) -> LynxResult;
    pub fn lynx_inspect_wire(
        wire: *const lynx_wire_t,
        isa: lynx_isa_t,
        out: *mut lynx_info_t,
    ) -> LynxResult;
    pub fn lynx_round_shard_bytes(
        cfg: *const lynx_config_t,
        requested_bytes: u64,
        out_rounded_bytes: *mut u64,
    ) -> LynxResult;
    pub fn lynx_plan_create(
        cfg: *const lynx_config_t,
        isa: lynx_isa_t,
        out: *mut *mut lynx_plan_t,
    ) -> LynxResult;
    pub fn lynx_plan_from_wire(
        wire: *const lynx_wire_t,
        isa: lynx_isa_t,
        out: *mut *mut lynx_plan_t,
    ) -> LynxResult;
    pub fn lynx_plan_init(
        cfg: *const lynx_config_t,
        isa: lynx_isa_t,
        arena: *mut c_void,
        arena_bytes: usize,
        out: *mut *mut lynx_plan_t,
    ) -> LynxResult;
    pub fn lynx_plan_init_from_wire(
        wire: *const lynx_wire_t,
        isa: lynx_isa_t,
        arena: *mut c_void,
        arena_bytes: usize,
        out: *mut *mut lynx_plan_t,
    ) -> LynxResult;
    pub fn lynx_plan_destroy(plan: *mut lynx_plan_t);
    pub fn lynx_plan_info(plan: *const lynx_plan_t, out_info: *mut lynx_info_t) -> LynxResult;
    pub fn lynx_node_info(
        plan: *const lynx_plan_t,
        node_index: u32,
        out_info: *mut lynx_node_info_t,
    ) -> LynxResult;
    pub fn lynx_plane_info(
        plan: *const lynx_plan_t,
        node: u32,
        logical_plane: u32,
        out: *mut lynx_plane_extent_t,
    ) -> LynxResult;
    pub fn lynx_repair_sizes(
        plan: *const lynx_plan_t,
        req: *const lynx_repair_request_t,
        io: *const lynx_io_policy_t,
        out: *mut lynx_repair_sizes_t,
    ) -> LynxResult;
    pub fn lynx_prepare_repair(
        plan: *const lynx_plan_t,
        req: *const lynx_repair_request_t,
        io: *const lynx_io_policy_t,
        storage: *mut c_void,
        storage_bytes: usize,
        scratch: *mut c_void,
        scratch_bytes: usize,
        out: *mut *mut lynx_schedule_t,
    ) -> LynxResult;
    pub fn lynx_schedule_create(
        plan: *const lynx_plan_t,
        req: *const lynx_repair_request_t,
        io: *const lynx_io_policy_t,
        out: *mut *mut lynx_schedule_t,
    ) -> LynxResult;
    pub fn lynx_rebind_sizes(
        plan: *const lynx_plan_t,
        schedule: *const lynx_schedule_t,
        io: *const lynx_io_policy_t,
        out: *mut lynx_repair_sizes_t,
    ) -> LynxResult;
    pub fn lynx_rebind_io(
        plan: *const lynx_plan_t,
        schedule: *const lynx_schedule_t,
        io: *const lynx_io_policy_t,
        storage: *mut c_void,
        storage_bytes: usize,
        scratch: *mut c_void,
        scratch_bytes: usize,
        out: *mut *mut lynx_schedule_t,
    ) -> LynxResult;
    pub fn lynx_schedule_info(
        schedule: *const lynx_schedule_t,
        out_info: *mut lynx_schedule_info_t,
    ) -> LynxResult;
    pub fn lynx_schedule_destroy(schedule: *mut lynx_schedule_t);
    pub fn lynx_requirements(
        plan: *const lynx_plan_t,
        op: LynxOperation,
        schedule: *const lynx_schedule_t,
        ec: *const lynx_ec_request_t,
        workers: u32,
        descriptors: usize,
        out_need: *mut lynx_need_t,
    ) -> LynxResult;
    pub fn lynx_encode_shards(
        plan: *const lynx_plan_t,
        data_shards: *const *const c_void,
        parity_shards: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_verify_shards(
        plan: *const lynx_plan_t,
        shards: *const *const c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_recover_erasures(
        plan: *const lynx_plan_t,
        erased: lynx_mask_t,
        shards: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_correct_errors(
        plan: *const lynx_plan_t,
        req: *const lynx_ec_request_t,
        shards: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        out_result: *mut lynx_ec_result_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_repair_flat(
        plan: *const lynx_plan_t,
        schedule: *const lynx_schedule_t,
        io: *const lynx_flat_io_t,
        workspace: *mut c_void,
        workspace_bytes: usize,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_encode(
        plan: *const lynx_plan_t,
        r#in: *const lynx_in_t,
        out: *const lynx_out_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_verify(
        plan: *const lynx_plan_t,
        r#in: *const lynx_in_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_repair_from_slices(
        plan: *const lynx_plan_t,
        schedule: *const lynx_schedule_t,
        r#in: *const lynx_in_t,
        out: *const lynx_out_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_repair_batch(
        plan: *const lynx_plan_t,
        schedule: *const lynx_schedule_t,
        jobs: *const *const lynx_job_t,
        count: usize,
        out_statuses: *mut LynxResult,
    ) -> LynxResult;
    pub fn lynx_locate(
        plan: *const lynx_plan_t,
        ec: *const lynx_ec_request_t,
        r#in: *const lynx_in_t,
        out_report: *mut lynx_ec_result_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_correct_views(
        plan: *const lynx_plan_t,
        ec: *const lynx_ec_request_t,
        nodes: *const lynx_out_t,
        out_report: *mut lynx_ec_result_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_digest(
        plan: *const lynx_plan_t,
        r#in: *const lynx_in_t,
        stripe_id: u64,
        generation: u64,
        leaf: *const lynx_range_t,
        out_hash: *mut lynx_hash_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_xor_diff(
        old_data: *const c_void,
        new_data: *const c_void,
        diff: *mut c_void,
        bytes: usize,
    ) -> LynxResult;
}
