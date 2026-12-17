//! Low-level C11 FFI bindings for Lynx v1.0 (`include/lynx/lynx.h`, 47 exports).

#![no_std]
#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_void};
use core::mem::{offset_of, size_of};

pub const LYNX_VERSION_MAJOR: u32 = 1;
pub const LYNX_VERSION_MINOR: u32 = 0;
pub const LYNX_VERSION_PATCH: u32 = 0;

pub const LYNX_ABI_VERSION: u32 = 0x0001_0000;
pub const LYNX_WIRE_VERSION: u32 = 1;
pub const LYNX_RECIPE_VERSION: u32 = 1;

pub const LYNX_WIRE_DESCRIPTOR_BYTES: usize = 64;
pub const LYNX_RECIPE_HEADER_BYTES: usize = 48;
pub const LYNX_HASH_BYTES: usize = 32;
pub const LYNX_OBJECT_ID_BYTES: usize = 16;
pub const LYNX_ALIGNMENT: usize = 64;
pub const LYNX_GRANULARITY: usize = 64;
pub const LYNX_MAX_NODES: usize = 256;

pub const LYNX_NONE: u32 = u32::MAX;
pub const LYNX_ZERO: u32 = u32::MAX;
pub const LYNX_ROOT: u32 = u32::MAX;

pub type LynxResult = i32;
pub type LynxCode = u32;
pub type LynxProfile = u32;
pub type LynxLayout = u32;
pub type LynxCpuIsa = u32;
pub type LynxOperation = u32;
pub type LynxIoPolicy = u32;
pub type LynxRepairMode = u32;
pub type LynxScrubMode = u32;
pub type LynxRoute = u32;
pub type LynxEcMode = u32;
pub type LynxIntegrityScheme = u32;
pub type LynxBuildMode = u32;
pub type LynxSlotSpace = u32;
pub type LynxScrubCoverage = u32;
pub type LynxScrubVerdict = u32;

// Result codes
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
pub const LYNX_ABI_MISMATCH: LynxResult = -21;
pub const LYNX_AUTH_REQUIRED: LynxResult = -22;
pub const LYNX_BYZANTINE_HELPER_DETECTED: LynxResult = -23;
pub const LYNX_STALE: LynxResult = -24;
pub const LYNX_DUPLICATE: LynxResult = -25;
pub const LYNX_BAD_STATE: LynxResult = -26;
pub const LYNX_BAD_RECIPE: LynxResult = -27;
pub const LYNX_AMBIGUOUS: LynxResult = -28;
pub const LYNX_SEARCH_LIMIT: LynxResult = -29;

// Code families
pub const LYNX_CODE_CLAY: LynxCode = 1;
pub const LYNX_CODE_CLAY_MSR: LynxCode = 1;
pub const LYNX_CODE_WIDE: LynxCode = 2;
pub const LYNX_CODE_CYCLIC_MDS: LynxCode = 2;
pub const LYNX_CODE_LRC: LynxCode = 3;
pub const LYNX_CODE_RACK: LynxCode = 4;

// Profiles (focusing on AUTO + the 4 orthogonal production winners + frozen registry IDs)
pub const LYNX_PROFILE_AUTO: LynxProfile = 0;
pub const LYNX_PROFILE_CLAY_STANDARD: LynxProfile = 100;
pub const LYNX_PROFILE_CLAY_SHARED16: LynxProfile = 101;
pub const LYNX_CLAY_SHARED16: LynxProfile = 101;
pub const LYNX_PROFILE_SHARED16_R6: LynxProfile = 105;
pub const LYNX_SHARED16_R6: LynxProfile = 105;
pub const LYNX_PROFILE_FLAT64_R6: LynxProfile = 106;
pub const LYNX_FLAT64_R6: LynxProfile = 106;
pub const LYNX_PROFILE_TRANSPOSE_FLAT_T16: LynxProfile = 230;
pub const LYNX_TRANSPOSE_FLAT_T16: LynxProfile = 230;
pub const LYNX_LRC_MR_SUMRANK: LynxProfile = 300;
pub const LYNX_MR_LRC: LynxProfile = 300;
pub const LYNX_LRC_CAUCHY_OPT_DIST: LynxProfile = 301;
pub const LYNX_CAUCHY_LRC: LynxProfile = 301;

// Layouts
pub const LYNX_LAYOUT_AUTO: LynxLayout = 0;
pub const LYNX_LAYOUT_LINEAR: LynxLayout = 1;
pub const LYNX_LAYOUT_BALANCED: LynxLayout = 2;
pub const LYNX_LAYOUT_HOT_GROUP: LynxLayout = 3;
pub const LYNX_LAYOUT_SECTOR_AWARE: LynxLayout = 4;
pub const LYNX_LAYOUT_GRAY_BUCKET: LynxLayout = 5;
pub const LYNX_LAYOUT_HELPER_MINIMAX: LynxLayout = 6;
pub const LYNX_LAYOUT_SHARED_ROTATE: LynxLayout = 7;

// CPU ISAs
pub const LYNX_ISA_AUTO: LynxCpuIsa = 0;
pub const LYNX_ISA_SCALAR: LynxCpuIsa = 1;
pub const LYNX_ISA_SSSE3: LynxCpuIsa = 2;
pub const LYNX_ISA_AVX2: LynxCpuIsa = 3;
pub const LYNX_ISA_AVX2_GFNI: LynxCpuIsa = 4;
pub const LYNX_ISA_AVX512: LynxCpuIsa = 5;
pub const LYNX_ISA_AVX512_GFNI: LynxCpuIsa = 6;
pub const LYNX_ISA_NEON: LynxCpuIsa = 7;

// Capability bits
pub const LYNX_CAP_MDS: u64 = 1u64 << 0;
pub const LYNX_CAP_MR: u64 = 1u64 << 1;
pub const LYNX_CAP_PMDS: u64 = LYNX_CAP_MR;
pub const LYNX_CAP_RANGE: u64 = 1u64 << 2;
pub const LYNX_CAP_TILE: u64 = 1u64 << 3;
pub const LYNX_CAP_DELTA: u64 = 1u64 << 4;
pub const LYNX_CAP_SAME_OFFSET: u64 = 1u64 << 5;
pub const LYNX_CAP_WITNESS: u64 = 1u64 << 6;
pub const LYNX_CAP_MK: u64 = 1u64 << 7;
pub const LYNX_CAP_PROJECT: u64 = 1u64 << 8;
pub const LYNX_CAP_REDUCE: u64 = 1u64 << 9;
pub const LYNX_CAP_RACK_LOSS: u64 = 1u64 << 10;
pub const LYNX_CAP_BDD: u64 = 1u64 << 11;
pub const LYNX_CAP_SCRUB: u64 = 1u64 << 12;
pub const LYNX_CAP_AUTH_PMDS: u64 = 1u64 << 13;
pub const LYNX_CAP_LEAVES: u64 = 1u64 << 14;
pub const LYNX_CAP_FLEX: u64 = 1u64 << 15;

// Operations
pub const LYNX_OP_ENCODE: LynxOperation = 1;
pub const LYNX_OP_REPAIR: LynxOperation = 2;
pub const LYNX_OP_UPDATE: LynxOperation = 3;
pub const LYNX_OP_SCRUB: LynxOperation = 4;
pub const LYNX_OP_VERIFY: LynxOperation = 5;
pub const LYNX_OP_LOCATE: LynxOperation = 6;
pub const LYNX_OP_CORRECT: LynxOperation = 7;
pub const LYNX_OP_TILE: LynxOperation = 8;
pub const LYNX_OP_PROJECT: LynxOperation = 9;
pub const LYNX_OP_REDUCE: LynxOperation = 10;
pub const LYNX_OP_ACCUMULATE: LynxOperation = 11;
pub const LYNX_OP_FINALIZE: LynxOperation = 12;
pub const LYNX_OP_DIGEST: LynxOperation = 13;
pub const LYNX_OP_PRIVATE: LynxOperation = 14;

// Workload classes
pub const LYNX_OBJECT: u32 = 1;
pub const LYNX_MUTABLE: u32 = 2;
pub const LYNX_ARCHIVE: u32 = 3;
pub const LYNX_RACK: u32 = 4;

// Node kinds
pub const LYNX_DATA: u32 = 1;
pub const LYNX_LOCAL: u32 = 2;
pub const LYNX_GLOBAL: u32 = 3;

// Slot space
pub const LYNX_EXACT_SLOTS: LynxSlotSpace = 0;
pub const LYNX_SOURCE_SLOTS: LynxSlotSpace = 1;

// I/O policy
pub const LYNX_IO_EXACT: LynxIoPolicy = 0;
pub const LYNX_IO_MIN_BYTES: LynxIoPolicy = 1;
pub const LYNX_IO_MIN_REQUESTS: LynxIoPolicy = 2;
pub const LYNX_IO_MIN_ESTIMATED_TIME: LynxIoPolicy = 3;

// Range roles
pub const LYNX_STORED: u32 = 0;
pub const LYNX_NEW_DATA: u32 = 1;
pub const LYNX_DATA_XOR: u32 = 2;
pub const LYNX_PARITY_XOR: u32 = 3;
pub const LYNX_FRAME: u32 = 4;

// Source kinds
pub const LYNX_READ: u32 = 1;
pub const LYNX_RESIDENT: u32 = 2;
pub const LYNX_SUPPLIED: u32 = 3;

// Repair modes
pub const LYNX_REPAIR_AUTO: LynxRepairMode = 0;
pub const LYNX_SINGLE: LynxRepairMode = 1;
pub const LYNX_PAIR: LynxRepairMode = 2;
pub const LYNX_FULL: LynxRepairMode = 4;
pub const LYNX_LOCAL_GROUP: LynxRepairMode = 6;
pub const LYNX_PROJECTED: LynxRepairMode = 7;
pub const LYNX_MULTI: LynxRepairMode = 8;

// Repair objectives
pub const LYNX_MIN_COST: u32 = 1;
pub const LYNX_MIN_FANOUT: u32 = 2;
pub const LYNX_MIN_TIME: u32 = 3;
pub const LYNX_MIN_BYTES: u32 = 4;

// Trust policies
pub const LYNX_TRUST_INPUTS: u32 = 1;
pub const LYNX_REQUIRE_LEAVES: u32 = 2;

// Repair flags
pub const LYNX_WITNESS: u32 = 1;
pub const LYNX_WHOLE_HELPERS: u32 = 2;
pub const LYNX_EQUAL_PACKED: u32 = 4;

// Routes
pub const LYNX_DIRECT: LynxRoute = 0;
pub const LYNX_STAR: LynxRoute = 1;
pub const LYNX_TREE: LynxRoute = 2;
pub const LYNX_PIPE: LynxRoute = 3;
pub const LYNX_RACK_TREE: LynxRoute = 4;

// Update modes
pub const LYNX_OLD_NEW: u32 = 1;
pub const LYNX_PREXOR: u32 = 2;
pub const LYNX_RECOMPUTE: u32 = 3;
pub const LYNX_EMIT: u32 = 1;
pub const LYNX_APPLY: u32 = 2;
pub const LYNX_REPLACE: u32 = 3;

// Scrub modes
pub const LYNX_SCRUB_TARGET: LynxScrubMode = 1;
pub const LYNX_SCRUB_PLANE: LynxScrubMode = 2;
pub const LYNX_SCRUB_LOCAL: LynxScrubMode = 3;
pub const LYNX_SCRUB_ROW: LynxScrubMode = 4;
pub const LYNX_SCRUB_DIGIT: LynxScrubMode = 5;
pub const LYNX_SCRUB_FULL: LynxScrubMode = 6;

// Build modes
pub const LYNX_BOUND: LynxBuildMode = 0;
pub const LYNX_MEASURE: LynxBuildMode = 1;
pub const LYNX_BUILD: LynxBuildMode = 2;

// Integrity schemes
pub const LYNX_STRIPE_SHA256: LynxIntegrityScheme = 1;
pub const LYNX_LEAF_SHA256: LynxIntegrityScheme = 2;

// EC modes
pub const LYNX_EC_BOUNDED_DISTANCE: LynxEcMode = 0;
pub const LYNX_EC_AUTH_MK: LynxEcMode = 1;
pub const LYNX_EC_AUTH_PMDS: LynxEcMode = 2;

// Scrub coverage & verdict
pub const LYNX_FULL_STRIPE: LynxScrubCoverage = 1;
pub const LYNX_PARTIAL_SLICE_BEST_EFFORT: LynxScrubCoverage = 2;
pub const LYNX_LOCAL_GROUP_EXACT: LynxScrubCoverage = 3;
pub const LYNX_TARGET_EXACT_IF_HELPERS_GOOD: LynxScrubCoverage = 4;
pub const LYNX_PASS: LynxScrubVerdict = 1;
pub const LYNX_FAIL: LynxScrubVerdict = 2;

// Opaque C handles
#[repr(C)]
pub struct LynxPlan {
    _private: [u8; 0],
}

#[repr(C)]
pub struct lynx_io_plan_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct lynx_accum_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct lynx_wire_descriptor_t {
    pub bytes: [u8; LYNX_WIRE_DESCRIPTOR_BYTES],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct lynx_wire_header_t {
    pub magic: [u8; 4],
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
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct lynx_recipe_header_t {
    pub magic: [u8; 4],
    pub recipe_version: u16,
    pub flags: u16,
    pub total_bytes: u32,
    pub reserved: u32,
    pub wire_hash: [u8; LYNX_HASH_BYTES],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_hash_t {
    pub bytes: [u8; LYNX_HASH_BYTES],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_mask_t {
    pub words: [u64; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_ro_t {
    pub data: *const c_void,
    pub bytes: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_rw_t {
    pub data: *mut c_void,
    pub bytes: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_range_t {
    pub node: u32,
    pub role: u32,
    pub off: u64,
    pub len: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_piece_t {
    pub slot: u32,
    pub buffer: u32,
    pub slot_off: u64,
    pub buffer_off: u64,
    pub len: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_in_t {
    pub struct_size: u32,
    pub space: LynxSlotSpace,
    pub buffers: *const lynx_ro_t,
    pub count: usize,
    pub pieces: *const lynx_piece_t,
    pub piece_count: usize,
    pub binding: *const lynx_hash_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_out_t {
    pub struct_size: u32,
    pub flags: u32,
    pub buffers: *const lynx_rw_t,
    pub count: usize,
    pub pieces: *const lynx_piece_t,
    pub piece_count: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_config_t {
    pub struct_size: u32,
    pub family: LynxCode,
    pub profile: LynxProfile,
    pub layout: LynxLayout,
    pub layout_parameter: u32,
    pub k: u32,
    pub r: u32,
    pub l: u32,
    pub shard_bytes: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_workload_t {
    pub struct_size: u32,
    pub workload: u32,
    pub sector_bytes: u32,
    pub min_distance: u32,
    pub require_caps: u64,
    pub typical_get: u64,
    pub typical_write: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct lynx_info_t {
    pub struct_size: u32,
    pub n: u32,
    pub alpha: u32,
    pub symbol_bytes: u32,
    pub distance: u32,
    pub isa: LynxCpuIsa,
    pub caps: u64,
    pub subpacket_bytes: u64,
    pub min_shard_bytes: u64,
    pub shard_multiple: u64,
    pub plan_bytes: u64,
    pub wire: lynx_wire_descriptor_t,
    pub wire_hash: lynx_hash_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_node_info_t {
    pub struct_size: u32,
    pub kind: u32,
    pub local_group: u32,
    pub rack_group: u32,
    pub repair_group: u32,
    pub position: u32,
    pub caps: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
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
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_cost_t {
    pub rack: u32,
    pub reserved: u32,
    pub price: u64,
    pub setup_ns: u64,
    pub request_ns: u64,
    pub bytes_per_sec: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_io_limits_t {
    pub struct_size: u32,
    pub policy: LynxIoPolicy,
    pub sector_bytes: u32,
    pub max_extents_per_helper: u32,
    pub max_extents: u32,
    pub reserved: u32,
    pub max_transfer: u64,
    pub max_gap: u64,
    pub overread_budget: u64,
    pub max_read: u64,
    pub max_helper_read: u64,
    pub regions: *const lynx_region_t,
    pub region_count: usize,
    pub resident: *const lynx_range_t,
    pub resident_count: usize,
    pub costs: *const lynx_cost_t,
    pub cost_count: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_repair_request_t {
    pub struct_size: u32,
    pub method: LynxRepairMode,
    pub objective: u32,
    pub flags: u32,
    pub unavailable: lynx_mask_t,
    pub slow: lynx_mask_t,
    pub wanted: lynx_mask_t,
    pub max_helpers: u32,
    pub trust: u32,
    pub leaf_bytes: u32,
    pub route: LynxRoute,
    pub target_rack: u32,
    pub packet_bytes: u32,
    pub slow_penalty: u64,
    pub targets: *const lynx_range_t,
    pub target_count: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_update_request_t {
    pub struct_size: u32,
    pub input: u32,
    pub result: u32,
    pub flags: u32,
    pub changes: *const lynx_range_t,
    pub change_count: usize,
    pub parity: lynx_mask_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_scrub_request_t {
    pub struct_size: u32,
    pub mode: LynxScrubMode,
    pub index: u32,
    pub value: u32,
    pub first_plane: u32,
    pub plane_count: u32,
    pub lane_off: u64,
    pub lane_len: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_tile_t {
    pub struct_size: u32,
    pub flags: u32,
    pub lane_off: u64,
    pub lane_len: u64,
    pub parity: lynx_mask_t,
    pub targets: *const lynx_range_t,
    pub target_count: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_build_t {
    pub struct_size: u32,
    pub mode: LynxBuildMode,
    pub storage: lynx_rw_t,
    pub scratch: lynx_rw_t,
    pub storage_bytes: usize,
    pub scratch_bytes: usize,
    pub plan: *mut lynx_io_plan_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_source_t {
    pub kind: u32,
    pub node: u32,
    pub region: u32,
    pub mem_align: u32,
    pub off: u64,
    pub len: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_io_info_t {
    pub struct_size: u32,
    pub op: LynxOperation,
    pub method: LynxRepairMode,
    pub flags: u32,
    pub helper_count: u32,
    pub read_count: u32,
    pub helpers: lynx_mask_t,
    pub logical_bytes: u64,
    pub cached_bytes: u64,
    pub physical_bytes: u64,
    pub overread_bytes: u64,
    pub output_bytes: u64,
    pub network_bytes: u64,
    pub cross_rack_bytes: u64,
    pub root_ingress: u64,
    pub max_helper_bytes: u64,
    pub max_helper_extents: u32,
    pub witness_kind: u32,
    pub trust: u32,
    pub leaf_bytes: u32,
    pub route: LynxRoute,
    pub frame: u32,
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
    pub wire_hash: lynx_hash_t,
    pub recipe_hash: lynx_hash_t,
    pub binding_hash: lynx_hash_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_leaf_t {
    pub generation: u64,
    pub digest: lynx_hash_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_integrity_t {
    pub struct_size: u32,
    pub scheme: LynxIntegrityScheme,
    pub stripe_id: u64,
    pub generation: u64,
    pub expected_digest: lynx_hash_t,
    pub leaves: *const lynx_leaf_t,
    pub leaf_count: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_ec_t {
    pub struct_size: u32,
    pub mode: LynxEcMode,
    pub max_errors: u32,
    pub flags: u32,
    pub erased: lynx_mask_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_error_report_t {
    pub struct_size: u32,
    pub mode: LynxEcMode,
    pub errors: u32,
    pub erasures: u32,
    pub rank: u32,
    pub authenticated: u32,
    pub error_nodes: lynx_mask_t,
    pub erased_nodes: lynx_mask_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_scrub_result_t {
    pub struct_size: u32,
    pub coverage_model: LynxScrubCoverage,
    pub verdict: LynxScrubVerdict,
    pub mode: LynxScrubMode,
    pub index: u32,
    pub value: u32,
    pub tested_bytes: u64,
    pub equations: u64,
    pub read_nodes: lynx_mask_t,
    pub possibly_blind: lynx_mask_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_diag_t {
    pub struct_size: u32,
    pub witness_kind: u32,
    pub status: LynxResult,
    pub first_frame: u32,
    pub suspects: lynx_mask_t,
    pub first_failure: lynx_range_t,
}

pub type LynxTaskFn = Option<unsafe extern "C" fn(arg: *mut c_void, worker: u32, begin: usize, end: usize)>;
pub type LynxParallelForFn = Option<
    unsafe extern "C" fn(
        ctx: *mut c_void,
        workers: u32,
        count: usize,
        task: LynxTaskFn,
        arg: *mut c_void,
    ),
>;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_exec_t {
    pub struct_size: u32,
    pub workers: u32,
    pub workspace: lynx_rw_t,
    pub parallel_for: LynxParallelForFn,
    pub ctx: *mut c_void,
    pub auth: *const lynx_integrity_t,
    pub diag: *mut lynx_diag_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_need_t {
    pub struct_size: u32,
    pub alignment: u32,
    pub workspace_bytes: usize,
    pub staging_bytes: usize,
    pub state_bytes: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_job_t {
    pub struct_size: u32,
    pub flags: u32,
    pub in_view: *const lynx_in_t,
    pub out_view: *const lynx_out_t,
    pub exec: *const lynx_exec_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_frame_t {
    pub from: u32,
    pub to: u32,
    pub kind: u32,
    pub basis: u32,
    pub transform: u32,
    pub stream: u32,
    pub packet: u32,
    pub reserved: u32,
    pub bit_offset: u64,
    pub valid_bits: u64,
    pub first_parent: u32,
    pub parent_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct lynx_graph_t {
    pub struct_size: u32,
    pub version: u32,
    pub frames: *const lynx_frame_t,
    pub frame_count: usize,
    pub parents: *const u32,
    pub parent_count: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_epoch_t {
    pub object: [u8; LYNX_OBJECT_ID_BYTES],
    pub stripe_id: u64,
    pub generation: u64,
    pub attempt: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct lynx_packet_id_t {
    pub recipe_hash: lynx_hash_t,
    pub epoch: lynx_epoch_t,
    pub frame: u32,
    pub reserved: u32,
}

// Compile-time ABI layout invariants matching include/lynx/lynx.h 1-to-1.
const _: () = {
    assert!(size_of::<lynx_wire_descriptor_t>() == 64);
    assert!(size_of::<lynx_wire_header_t>() == 64);
    assert!(size_of::<lynx_recipe_header_t>() == 48);
    assert!(size_of::<lynx_hash_t>() == 32);
    assert!(size_of::<lynx_mask_t>() == 32);
    assert!(size_of::<lynx_range_t>() == 24);
    assert!(offset_of!(lynx_range_t, off) == 8);
    assert!(size_of::<lynx_piece_t>() == 32);
    assert!(offset_of!(lynx_piece_t, len) == 24);
    assert!(size_of::<lynx_info_t>() == 160);
    assert!(size_of::<lynx_region_t>() == 64);
    assert!(size_of::<lynx_leaf_t>() == 40);
    assert!(size_of::<lynx_frame_t>() == 56);
    assert!(size_of::<lynx_packet_id_t>() == 80);
};

// All 47 frozen LYNX_1.0 C11 ABI functions.
extern "C" {
    pub fn lynx_abi_version() -> u32;
    pub fn lynx_result_string(result: LynxResult) -> *const c_char;
    pub fn lynx_detected_isa() -> LynxCpuIsa;

    pub fn lynx_alloc_aligned(bytes: usize) -> *mut c_void;
    pub fn lynx_free_aligned(ptr: *mut c_void);

    pub fn lynx_wire_pack(
        hdr: *const lynx_wire_header_t,
        out_wire: *mut lynx_wire_descriptor_t,
    ) -> LynxResult;
    pub fn lynx_wire_unpack(
        wire: *const lynx_wire_descriptor_t,
        out_hdr: *mut lynx_wire_header_t,
    ) -> LynxResult;
    pub fn lynx_inspect_wire(
        wire: *const lynx_wire_descriptor_t,
        out_cfg: *mut lynx_config_t,
    ) -> LynxResult;
    pub fn lynx_recommend_profile(
        requested: *const lynx_config_t,
        workload: *const lynx_workload_t,
        out_cfg: *mut lynx_config_t,
    ) -> LynxResult;
    pub fn lynx_describe(
        cfg: *const lynx_config_t,
        wire: *const lynx_wire_descriptor_t,
        isa: LynxCpuIsa,
        out_info: *mut lynx_info_t,
    ) -> LynxResult;
    pub fn lynx_plan_info(plan: *const LynxPlan, out_info: *mut lynx_info_t) -> LynxResult;
    pub fn lynx_node_info(
        plan: *const LynxPlan,
        node_index: u32,
        out_info: *mut lynx_node_info_t,
    ) -> LynxResult;
    pub fn lynx_plane_slot(
        plan: *const LynxPlan,
        node_index: u32,
        logical_plane: u32,
        out_physical_slot: *mut u32,
    ) -> LynxResult;
    pub fn lynx_plan_destroy(plan: *mut LynxPlan);
    pub fn lynx_io_plan_info(
        schedule: *const lynx_io_plan_t,
        out_info: *mut lynx_io_info_t,
    ) -> LynxResult;
    pub fn lynx_io_plan_destroy(schedule: *mut lynx_io_plan_t);
    pub fn lynx_requirements(
        plan: *const LynxPlan,
        op: LynxOperation,
        schedule: *const lynx_io_plan_t,
        ec: *const lynx_ec_t,
        workers: u32,
        descriptors: usize,
        out_need: *mut lynx_need_t,
    ) -> LynxResult;

    pub fn lynx_plan_create(
        cfg: *const lynx_config_t,
        wire: *const lynx_wire_descriptor_t,
        isa: LynxCpuIsa,
        plan_storage: *mut c_void,
        plan_storage_bytes: usize,
        out_plan: *mut *mut LynxPlan,
    ) -> LynxResult;
    pub fn lynx_encode(
        plan: *const LynxPlan,
        in_view: *const lynx_in_t,
        out_view: *const lynx_out_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_plan_repair(
        plan: *const LynxPlan,
        request: *const lynx_repair_request_t,
        limits: *const lynx_io_limits_t,
        build: *mut lynx_build_t,
    ) -> LynxResult;
    pub fn lynx_repair_from_slices(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        in_view: *const lynx_in_t,
        out_view: *const lynx_out_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_plan_update(
        plan: *const LynxPlan,
        request: *const lynx_update_request_t,
        limits: *const lynx_io_limits_t,
        build: *mut lynx_build_t,
    ) -> LynxResult;
    pub fn lynx_update_delta(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        in_view: *const lynx_in_t,
        out_view: *const lynx_out_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_plan_scrub(
        plan: *const LynxPlan,
        request: *const lynx_scrub_request_t,
        limits: *const lynx_io_limits_t,
        build: *mut lynx_build_t,
    ) -> LynxResult;
    pub fn lynx_scrub(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        in_view: *const lynx_in_t,
        out_result: *mut lynx_scrub_result_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_verify(
        plan: *const LynxPlan,
        in_view: *const lynx_in_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_correct(
        plan: *const LynxPlan,
        ec: *const lynx_ec_t,
        nodes: *const lynx_out_t,
        out_report: *mut lynx_error_report_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;

    pub fn lynx_plan_encode_range(
        plan: *const LynxPlan,
        tile: *const lynx_tile_t,
        limits: *const lynx_io_limits_t,
        build: *mut lynx_build_t,
    ) -> LynxResult;
    pub fn lynx_rebind_io(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        limits: *const lynx_io_limits_t,
        build: *mut lynx_build_t,
    ) -> LynxResult;
    pub fn lynx_encode_range(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        in_view: *const lynx_in_t,
        out_view: *const lynx_out_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_degraded_read_range(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        in_view: *const lynx_in_t,
        out_view: *const lynx_out_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_repair_private(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        in_view: *const lynx_in_t,
        scratch_pages: *const lynx_out_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_xor_diff(
        old_data: *const c_void,
        new_data: *const c_void,
        diff: *mut c_void,
        bytes: usize,
    ) -> LynxResult;
    pub fn lynx_locate(
        plan: *const LynxPlan,
        ec: *const lynx_ec_t,
        in_view: *const lynx_in_t,
        out_report: *mut lynx_error_report_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_digest(
        plan: *const LynxPlan,
        in_view: *const lynx_in_t,
        stripe_id: u64,
        generation: u64,
        leaf: *const lynx_range_t,
        out_hash: *mut lynx_hash_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_repair_batch(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        jobs: *const *const lynx_job_t,
        count: usize,
        out_statuses: *mut LynxResult,
    ) -> LynxResult;
    pub fn lynx_repair_flat(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        space: LynxSlotSpace,
        binding: *const lynx_hash_t,
        src_data: *const c_void,
        src_bytes: usize,
        input_pieces: *const lynx_piece_t,
        input_piece_count: usize,
        dst_data: *mut c_void,
        dst_bytes: usize,
        output_pieces: *const lynx_piece_t,
        output_piece_count: usize,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stripe_id: u64,
        generation: u64,
        leaves: *const lynx_leaf_t,
        leaf_count: usize,
        out_diag: *mut lynx_diag_t,
    ) -> LynxResult;

    pub fn lynx_recipe_export(
        schedule: *const lynx_io_plan_t,
        out_buf: *mut c_void,
        out_cap: usize,
        out_written: *mut usize,
    ) -> LynxResult;
    pub fn lynx_recipe_import(
        plan: *const LynxPlan,
        recipe_buf: *const c_void,
        recipe_bytes: usize,
        build: *mut lynx_build_t,
    ) -> LynxResult;
    pub fn lynx_graph(
        schedule: *const lynx_io_plan_t,
        out_graph: *mut lynx_graph_t,
    ) -> LynxResult;
    pub fn lynx_helper_plan(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        frame_index: u32,
        limits: *const lynx_io_limits_t,
        build: *mut lynx_build_t,
    ) -> LynxResult;
    pub fn lynx_helper_project(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        in_view: *const lynx_in_t,
        out_view: *const lynx_out_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_rack_aggregate(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        result_id: *const lynx_packet_id_t,
        parent_ids: *const lynx_packet_id_t,
        parent_count: usize,
        in_view: *const lynx_in_t,
        out_view: *const lynx_out_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_repair_begin(
        plan: *const LynxPlan,
        schedule: *const lynx_io_plan_t,
        epoch: *const lynx_epoch_t,
        state_storage: *mut c_void,
        state_bytes: usize,
        out_accum: *mut *mut lynx_accum_t,
    ) -> LynxResult;
    pub fn lynx_repair_accumulate(
        accum: *mut lynx_accum_t,
        packet_id: *const lynx_packet_id_t,
        in_view: *const lynx_in_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_repair_finalize(
        accum: *mut lynx_accum_t,
        out_view: *const lynx_out_t,
        exec: *const lynx_exec_t,
    ) -> LynxResult;
    pub fn lynx_repair_destroy(accum: *mut lynx_accum_t);
}
