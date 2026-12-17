//! Safe, idiomatic Rust bindings for **Lynx v1.0** (`LYNX_1.0`) storage-native
//! erasure coding with explicit physical I/O scheduling.
//!
//! Focuses cleanly on Lynx's 4 orthogonal production winners:
//! - [`Config::clay_shared16`] (`Clay101 Shared16`, e.g. `10+4`, minimum-I/O MDS)
//! - [`Config::transpose_flat_t16`] (`Cyc230 Flat-T16`, e.g. `64+16`, wide-stripe MDS)
//! - [`Config::lrc_mr_sumrank`] (`LRC300`, e.g. `(12,2,2)`, maximally recoverable LRC)
//! - [`Config::lrc_cauchy`] (`LRC301`, e.g. `(12,2,2)`, fast Cauchy LRC)

use core::ffi::{c_void, CStr};
use core::fmt;
use core::marker::PhantomData;
use core::mem::{size_of, zeroed};
use core::ptr::{self, NonNull};

pub use lynx_sys as sys;

/// Error returned by Lynx C11 ABI entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error {
    code: sys::LynxResult,
}

impl Error {
    /// Raw C11 `LynxResult` error code (`< 0`).
    #[must_use]
    pub const fn code(self) -> sys::LynxResult {
        self.code
    }

    /// Canonical C status name from `lynx_result_string`.
    #[must_use]
    pub fn name(self) -> &'static str {
        // SAFETY: `lynx_result_string` always returns a static NUL-terminated ASCII string.
        unsafe {
            let ptr = sys::lynx_result_string(self.code);
            if ptr.is_null() {
                "LYNX_UNKNOWN"
            } else {
                CStr::from_ptr(ptr).to_str().unwrap_or("LYNX_UNKNOWN")
            }
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.name(), self.code)
    }
}

impl std::error::Error for Error {}

/// Result alias using [`Error`].
pub type Result<T> = core::result::Result<T, Error>;

#[inline]
fn check(rc: sys::LynxResult) -> Result<()> {
    if rc == sys::LYNX_SUCCESS {
        Ok(())
    } else {
        Err(Error { code: rc })
    }
}

/// Lynx code family selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum CodeFamily {
    Auto = 0,
    Clay = sys::LYNX_CODE_CLAY,
    Wide = sys::LYNX_CODE_WIDE,
    Lrc = sys::LYNX_CODE_LRC,
}

/// Lynx codec profile selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Profile(pub u32);

impl Profile {
    pub const AUTO: Self = Self(sys::LYNX_PROFILE_AUTO);
    pub const CLAY_STANDARD: Self = Self(sys::LYNX_PROFILE_CLAY_STANDARD);
    pub const CLAY_SHARED16: Self = Self(sys::LYNX_PROFILE_CLAY_SHARED16);
    pub const SHARED16_R6: Self = Self(sys::LYNX_PROFILE_SHARED16_R6);
    pub const FLAT64_R6: Self = Self(sys::LYNX_PROFILE_FLAT64_R6);
    pub const TRANSPOSE_FLAT_T16: Self = Self(sys::LYNX_PROFILE_TRANSPOSE_FLAT_T16);
    pub const LRC_MR_SUMRANK: Self = Self(sys::LYNX_LRC_MR_SUMRANK);
    pub const LRC_CAUCHY_OPT_DIST: Self = Self(sys::LYNX_LRC_CAUCHY_OPT_DIST);
}

/// Subpacket storage layout selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout(pub u32);

impl Layout {
    pub const AUTO: Self = Self(sys::LYNX_LAYOUT_AUTO);
    pub const LINEAR: Self = Self(sys::LYNX_LAYOUT_LINEAR);
    pub const BALANCED: Self = Self(sys::LYNX_LAYOUT_BALANCED);
    pub const HOT_GROUP: Self = Self(sys::LYNX_LAYOUT_HOT_GROUP);
    pub const SECTOR_AWARE: Self = Self(sys::LYNX_LAYOUT_SECTOR_AWARE);
    pub const HELPER_MINIMAX: Self = Self(sys::LYNX_LAYOUT_HELPER_MINIMAX);
    pub const SHARED_ROTATE: Self = Self(sys::LYNX_LAYOUT_SHARED_ROTATE);
}

/// CPU ISA execution tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Isa {
    Auto = sys::LYNX_ISA_AUTO,
    Scalar = sys::LYNX_ISA_SCALAR,
    Ssse3 = sys::LYNX_ISA_SSSE3,
    Avx2 = sys::LYNX_ISA_AVX2,
    Avx2Gfni = sys::LYNX_ISA_AVX2_GFNI,
    Avx512 = sys::LYNX_ISA_AVX512,
    Avx512Gfni = sys::LYNX_ISA_AVX512_GFNI,
    Neon = sys::LYNX_ISA_NEON,
}

impl Isa {
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            sys::LYNX_ISA_SCALAR => Self::Scalar,
            sys::LYNX_ISA_SSSE3 => Self::Ssse3,
            sys::LYNX_ISA_AVX2 => Self::Avx2,
            sys::LYNX_ISA_AVX2_GFNI => Self::Avx2Gfni,
            sys::LYNX_ISA_AVX512 => Self::Avx512,
            sys::LYNX_ISA_AVX512_GFNI => Self::Avx512Gfni,
            sys::LYNX_ISA_NEON => Self::Neon,
            _ => Self::Auto,
        }
    }
}

/// Repair planning method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RepairMode {
    Auto = sys::LYNX_REPAIR_AUTO,
    Single = sys::LYNX_SINGLE,
    Pair = sys::LYNX_PAIR,
    Full = sys::LYNX_FULL,
    LocalGroup = sys::LYNX_LOCAL_GROUP,
    Multi = sys::LYNX_MULTI,
}

/// Scrub planning mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ScrubMode {
    Target = sys::LYNX_SCRUB_TARGET,
    Plane = sys::LYNX_SCRUB_PLANE,
    Local = sys::LYNX_SCRUB_LOCAL,
    Row = sys::LYNX_SCRUB_ROW,
    Digit = sys::LYNX_SCRUB_DIGIT,
    Full = sys::LYNX_SCRUB_FULL,
}

/// Silent-corruption error-correction mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum EcMode {
    BoundedDistance = sys::LYNX_EC_BOUNDED_DISTANCE,
    AuthMk = sys::LYNX_EC_AUTH_MK,
    AuthPmds = sys::LYNX_EC_AUTH_PMDS,
}

/// Node role inside a Lynx stripe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    Data,
    LocalParity,
    GlobalParity,
    Unknown(u32),
}

/// 32-byte SHA-256 hash.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Hash(pub [u8; sys::LYNX_HASH_BYTES]);

impl Hash {
    #[must_use]
    pub const fn to_raw(self) -> sys::lynx_hash_t {
        sys::lynx_hash_t { bytes: self.0 }
    }

    #[must_use]
    pub const fn from_raw(raw: sys::lynx_hash_t) -> Self {
        Self(raw.bytes)
    }
}

/// 64-byte canonical little-endian wire descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireDescriptor(pub [u8; sys::LYNX_WIRE_DESCRIPTOR_BYTES]);

impl WireDescriptor {
    #[must_use]
    pub const fn to_raw(self) -> sys::lynx_wire_descriptor_t {
        sys::lynx_wire_descriptor_t { bytes: self.0 }
    }

    #[must_use]
    pub const fn from_raw(raw: sys::lynx_wire_descriptor_t) -> Self {
        Self(raw.bytes)
    }

    /// Unpack into a host-endian [`sys::lynx_wire_header_t`].
    pub fn unpack(&self) -> Result<sys::lynx_wire_header_t> {
        let raw = self.to_raw();
        let mut hdr: sys::lynx_wire_header_t = unsafe { zeroed() };
        check(unsafe { sys::lynx_wire_unpack(&raw, &mut hdr) })?;
        Ok(hdr)
    }

    /// Pack a host-endian [`sys::lynx_wire_header_t`] into canonical 64-byte form.
    pub fn pack(hdr: &sys::lynx_wire_header_t) -> Result<Self> {
        let mut out: sys::lynx_wire_descriptor_t = unsafe { zeroed() };
        check(unsafe { sys::lynx_wire_pack(hdr, &mut out) })?;
        Ok(Self::from_raw(out))
    }

    /// Inspect a stored wire descriptor back into a [`Config`].
    pub fn inspect(&self) -> Result<Config> {
        let raw = self.to_raw();
        let mut cfg: sys::lynx_config_t = unsafe { zeroed() };
        cfg.struct_size = size_of::<sys::lynx_config_t>() as u32;
        check(unsafe { sys::lynx_inspect_wire(&raw, &mut cfg) })?;
        Ok(Config::from_raw(cfg))
    }
}

/// 256-node bitmask.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeMask(pub [u64; 4]);

impl NodeMask {
    #[must_use]
    pub const fn empty() -> Self {
        Self([0; 4])
    }

    #[must_use]
    pub fn from_nodes(nodes: &[u32]) -> Self {
        let mut m = Self::empty();
        for &n in nodes {
            m.insert(n);
        }
        m
    }

    pub fn insert(&mut self, node: u32) {
        if (node as usize) < sys::LYNX_MAX_NODES {
            let word = (node as usize) >> 6;
            let bit = node & 63;
            self.0[word] |= 1u64 << bit;
        }
    }

    #[must_use]
    pub const fn contains(self, node: u32) -> bool {
        if (node as usize) >= sys::LYNX_MAX_NODES {
            return false;
        }
        let word = (node as usize) >> 6;
        let bit = node & 63;
        (self.0[word] & (1u64 << bit)) != 0
    }

    #[must_use]
    pub const fn to_raw(self) -> sys::lynx_mask_t {
        sys::lynx_mask_t { words: self.0 }
    }

    #[must_use]
    pub const fn from_raw(raw: sys::lynx_mask_t) -> Self {
        Self(raw.words)
    }
}

/// Codec geometry and profile configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub family: CodeFamily,
    pub profile: Profile,
    pub layout: Layout,
    pub layout_parameter: u32,
    pub k: u32,
    pub r: u32,
    pub l: u32,
    pub shard_bytes: u64,
}

impl Config {
    /// **Winner 1 — Clay101 Shared16 (`LYNX_PROFILE_CLAY_SHARED16`):**
    /// Minimum-I/O MDS coupled-layer code (`alpha = 16`, e.g. `10+4`, `16+4`).
    #[must_use]
    pub const fn clay_shared16(k: u32, r: u32, shard_bytes: u64) -> Self {
        Self {
            family: CodeFamily::Clay,
            profile: Profile::CLAY_SHARED16,
            layout: Layout::SHARED_ROTATE,
            layout_parameter: 0,
            k,
            r,
            l: 0,
            shard_bytes,
        }
    }

    /// **Additive r=6 Winner A — Shared16-r6 (`LYNX_PROFILE_SHARED16_R6`):**
    /// All-node optimal `r = 6` Exact-MDS regenerating coupled-layer code (`alpha = 16`, `k in [6, 18]`).
    #[must_use]
    pub const fn shared16_r6(k: u32, shard_bytes: u64) -> Self {
        Self {
            family: CodeFamily::Clay,
            profile: Profile::SHARED16_R6,
            layout: Layout::SHARED_ROTATE,
            layout_parameter: 0,
            k,
            r: 6,
            l: 0,
            shard_bytes,
        }
    }

    /// **Additive r=6 Winner B — Flat64-r6 (`LYNX_PROFILE_FLAT64_R6`):**
    /// Compute-optimal `r = 6` Exact-MDS `alpha = 6 + 4` direct-sum code (`k in [6, 24]`).
    #[must_use]
    pub const fn flat64_r6(k: u32, shard_bytes: u64) -> Self {
        Self {
            family: CodeFamily::Clay,
            profile: Profile::FLAT64_R6,
            layout: Layout::LINEAR,
            layout_parameter: 0,
            k,
            r: 6,
            l: 0,
            shard_bytes,
        }
    }

    /// **Winner 2 — Cyc230 Flat-T16 (`LYNX_PROFILE_TRANSPOSE_FLAT_T16`):**
    /// Wide-stripe MDS transposed array code (`alpha = 16`, e.g. `64+16`).
    #[must_use]
    pub const fn transpose_flat_t16(k: u32, r: u32, shard_bytes: u64) -> Self {
        Self {
            family: CodeFamily::Wide,
            profile: Profile::TRANSPOSE_FLAT_T16,
            layout: Layout::LINEAR,
            layout_parameter: 0,
            k,
            r,
            l: 0,
            shard_bytes,
        }
    }

    /// **Winner 3 — LRC300 (`LYNX_LRC_MR_SUMRANK`):**
    /// Maximally recoverable sum-rank LRC (e.g. `(12, 2, 2)`, `(16, 2, 4)`).
    #[must_use]
    pub const fn lrc_mr_sumrank(k: u32, l: u32, r: u32, shard_bytes: u64) -> Self {
        Self {
            family: CodeFamily::Lrc,
            profile: Profile::LRC_MR_SUMRANK,
            layout: Layout::LINEAR,
            layout_parameter: 0,
            k,
            r,
            l,
            shard_bytes,
        }
    }

    /// **Winner 4 — LRC301 (`LYNX_LRC_CAUCHY_OPT_DIST`):**
    /// Optimal-distance Cauchy LRC (e.g. `(12, 2, 2)`, `(16, 2, 4)`).
    #[must_use]
    pub const fn lrc_cauchy(k: u32, l: u32, r: u32, shard_bytes: u64) -> Self {
        Self {
            family: CodeFamily::Lrc,
            profile: Profile::LRC_CAUCHY_OPT_DIST,
            layout: Layout::LINEAR,
            layout_parameter: 0,
            k,
            r,
            l,
            shard_bytes,
        }
    }

    /// Auto-selected profile configuration (`LYNX_PROFILE_AUTO`).
    #[must_use]
    pub const fn auto(k: u32, l: u32, r: u32, shard_bytes: u64) -> Self {
        Self {
            family: CodeFamily::Auto,
            profile: Profile::AUTO,
            layout: Layout::AUTO,
            layout_parameter: 0,
            k,
            r,
            l,
            shard_bytes,
        }
    }

    #[must_use]
    pub const fn with_layout(mut self, layout: Layout) -> Self {
        self.layout = layout;
        self
    }

    #[must_use]
    pub const fn with_layout_parameter(mut self, param: u32) -> Self {
        self.layout_parameter = param;
        self
    }

    #[must_use]
    pub const fn to_raw(self) -> sys::lynx_config_t {
        sys::lynx_config_t {
            struct_size: size_of::<sys::lynx_config_t>() as u32,
            family: self.family as u32,
            profile: self.profile.0,
            layout: self.layout.0,
            layout_parameter: self.layout_parameter,
            k: self.k,
            r: self.r,
            l: self.l,
            shard_bytes: self.shard_bytes,
        }
    }

    #[must_use]
    pub const fn from_raw(raw: sys::lynx_config_t) -> Self {
        let family = match raw.family {
            sys::LYNX_CODE_CLAY => CodeFamily::Clay,
            sys::LYNX_CODE_WIDE => CodeFamily::Wide,
            sys::LYNX_CODE_LRC => CodeFamily::Lrc,
            _ => CodeFamily::Auto,
        };
        Self {
            family,
            profile: Profile(raw.profile),
            layout: Layout(raw.layout),
            layout_parameter: raw.layout_parameter,
            k: raw.k,
            r: raw.r,
            l: raw.l,
            shard_bytes: raw.shard_bytes,
        }
    }
}

/// Resolved plan geometry, alignment grid, capabilities, and canonical wire descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanInfo {
    pub n: u32,
    pub alpha: u32,
    pub symbol_bytes: u32,
    pub distance: u32,
    pub isa: Isa,
    pub caps: u64,
    pub subpacket_bytes: u64,
    pub min_shard_bytes: u64,
    pub shard_multiple: u64,
    pub plan_bytes: u64,
    pub wire: WireDescriptor,
    pub wire_hash: Hash,
}

impl PlanInfo {
    fn from_raw(raw: sys::lynx_info_t) -> Self {
        Self {
            n: raw.n,
            alpha: raw.alpha,
            symbol_bytes: raw.symbol_bytes,
            distance: raw.distance,
            isa: Isa::from_raw(raw.isa),
            caps: raw.caps,
            subpacket_bytes: raw.subpacket_bytes,
            min_shard_bytes: raw.min_shard_bytes,
            shard_multiple: raw.shard_multiple,
            plan_bytes: raw.plan_bytes,
            wire: WireDescriptor::from_raw(raw.wire),
            wire_hash: Hash::from_raw(raw.wire_hash),
        }
    }
}

/// Per-node topology descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeInfo {
    pub kind: NodeKind,
    pub local_group: u32,
    pub rack_group: u32,
    pub repair_group: u32,
    pub position: u32,
    pub caps: u64,
}

/// Physical read/resident/supplied source slot from a schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceSlot {
    pub kind: u32,
    pub node: u32,
    pub region: u32,
    pub mem_align: u32,
    pub off: u64,
    pub len: u64,
}

/// Logical byte range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Range {
    pub node: u32,
    pub role: u32,
    pub off: u64,
    pub len: u64,
}

/// Owned introspection summary of an immutable Lynx I/O schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoInfo {
    pub op: u32,
    pub method: u32,
    pub helper_count: u32,
    pub read_count: u32,
    pub helpers: NodeMask,
    pub logical_bytes: u64,
    pub physical_bytes: u64,
    pub overread_bytes: u64,
    pub output_bytes: u64,
    pub sources: Vec<SourceSlot>,
    pub outputs: Vec<Range>,
    pub wire_hash: Hash,
    pub recipe_hash: Hash,
    pub binding_hash: Hash,
}

/// Full-stripe SHA-256 authentication context (`LYNX_STRIPE_SHA256`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StripeAuth {
    pub stripe_id: u64,
    pub generation: u64,
    pub expected_digest: Hash,
}

impl StripeAuth {
    fn to_raw(self) -> sys::lynx_integrity_t {
        sys::lynx_integrity_t {
            struct_size: size_of::<sys::lynx_integrity_t>() as u32,
            scheme: sys::LYNX_STRIPE_SHA256,
            stripe_id: self.stripe_id,
            generation: self.generation,
            expected_digest: self.expected_digest.to_raw(),
            leaves: ptr::null(),
            leaf_count: 0,
        }
    }
}

/// Silent-corruption error report from `locate` / `correct`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErrorReport {
    pub mode: u32,
    pub errors: u32,
    pub erasures: u32,
    pub rank: u32,
    pub authenticated: bool,
    pub error_nodes: NodeMask,
    pub erased_nodes: NodeMask,
}

/// Scrub verdict and coverage report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScrubResult {
    pub coverage_model: u32,
    pub passed: bool,
    pub mode: u32,
    pub tested_bytes: u64,
    pub equations: u64,
    pub read_nodes: NodeMask,
    pub possibly_blind: NodeMask,
}

/// 64-byte aligned arena allocated via `lynx_alloc_aligned` / `lynx_free_aligned`.
struct AlignedArena {
    ptr: *mut c_void,
    len: usize,
}

// SAFETY: AlignedArena owns an exclusive heap allocation freed via `lynx_free_aligned`.
unsafe impl Send for AlignedArena {}
unsafe impl Sync for AlignedArena {}

impl AlignedArena {
    fn new(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                len: 0,
            });
        }
        let ptr = unsafe { sys::lynx_alloc_aligned(bytes) };
        if ptr.is_null() {
            return Err(Error {
                code: sys::LYNX_OUT_OF_MEMORY,
            });
        }
        Ok(Self { ptr, len: bytes })
    }

    fn as_rw(&mut self) -> sys::lynx_rw_t {
        sys::lynx_rw_t {
            data: self.ptr,
            bytes: self.len,
        }
    }
}

impl Drop for AlignedArena {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sys::lynx_free_aligned(self.ptr) };
            self.ptr = ptr::null_mut();
            self.len = 0;
        }
    }
}

/// Reusable 64-byte aligned execution workspace (zero hidden allocations on reuse).
pub struct Workspace {
    arena: AlignedArena,
}

impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}

impl Workspace {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            arena: AlignedArena {
                ptr: ptr::null_mut(),
                len: 0,
            },
        }
    }

    pub fn with_capacity(bytes: usize) -> Result<Self> {
        Ok(Self {
            arena: AlignedArena::new(bytes)?,
        })
    }

    /// Ensure at least `bytes` of 64-byte aligned capacity.
    pub fn ensure(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.arena.len {
            self.arena = AlignedArena::new(bytes)?;
        }
        Ok(())
    }

    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.arena.len
    }
}

/// Return the compiled library ABI version (`0x0001_0000` for v1.0).
#[must_use]
pub fn abi_version() -> u32 {
    unsafe { sys::lynx_abi_version() }
}

/// Return the highest CPU ISA detected on the current host.
#[must_use]
pub fn detected_isa() -> Isa {
    Isa::from_raw(unsafe { sys::lynx_detected_isa() })
}

/// Query resolved geometry, alignment grid, capabilities, and wire descriptor.
pub fn describe(cfg: &Config, isa: Isa) -> Result<PlanInfo> {
    let raw_cfg = cfg.to_raw();
    let mut info: sys::lynx_info_t = unsafe { zeroed() };
    info.struct_size = size_of::<sys::lynx_info_t>() as u32;
    check(unsafe { sys::lynx_describe(&raw_cfg, ptr::null(), isa as u32, &mut info) })?;
    Ok(PlanInfo::from_raw(info))
}

/// Describe directly from a stored 64-byte wire descriptor.
pub fn describe_wire(wire: &WireDescriptor, isa: Isa) -> Result<PlanInfo> {
    let raw_wire = wire.to_raw();
    let mut info: sys::lynx_info_t = unsafe { zeroed() };
    info.struct_size = size_of::<sys::lynx_info_t>() as u32;
    check(unsafe { sys::lynx_describe(ptr::null(), &raw_wire, isa as u32, &mut info) })?;
    Ok(PlanInfo::from_raw(info))
}

/// Ask Lynx's cold-path recommender to resolve a profile for `requested`.
pub fn recommend_profile(
    requested: &Config,
    workload: Option<&sys::lynx_workload_t>,
) -> Result<Config> {
    let raw_req = requested.to_raw();
    let mut out: sys::lynx_config_t = unsafe { zeroed() };
    out.struct_size = size_of::<sys::lynx_config_t>() as u32;
    let wl_ptr = workload.map_or(ptr::null(), |w| w as *const sys::lynx_workload_t);
    check(unsafe { sys::lynx_recommend_profile(&raw_req, wl_ptr, &mut out) })?;
    Ok(Config::from_raw(out))
}

/// Multi-ISA XOR diff: `diff[i] = old_data[i] ^ new_data[i]`.
pub fn xor_diff(old_data: &[u8], new_data: &[u8], diff: &mut [u8]) -> Result<()> {
    if old_data.len() != new_data.len() || old_data.len() != diff.len() {
        return Err(Error {
            code: sys::LYNX_INVALID_SIZE,
        });
    }
    check(unsafe {
        sys::lynx_xor_diff(
            old_data.as_ptr().cast(),
            new_data.as_ptr().cast(),
            diff.as_mut_ptr().cast(),
            old_data.len(),
        )
    })
}

/// Immutable, placement-constructed Lynx codec plan.
pub struct Plan {
    ptr: NonNull<sys::LynxPlan>,
    _arena: AlignedArena,
    k: usize,
    n: usize,
    shard_bytes: usize,
}

// SAFETY: `LynxPlan` is immutable after construction and thread-safe for concurrent reads.
unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}

impl Drop for Plan {
    fn drop(&mut self) {
        // Run in-place C++ destructor BEFORE `_arena` drops and frees the 64B-aligned storage.
        unsafe { sys::lynx_plan_destroy(self.ptr.as_ptr()) };
    }
}

/// Immutable slice-planned repair schedule borrowing its parent [`Plan`].
pub struct RepairSchedule<'a> {
    ptr: NonNull<sys::lynx_io_plan_t>,
    _arena: AlignedArena,
    _parent: PhantomData<&'a Plan>,
}

unsafe impl Send for RepairSchedule<'_> {}
unsafe impl Sync for RepairSchedule<'_> {}

impl Drop for RepairSchedule<'_> {
    fn drop(&mut self) {
        unsafe { sys::lynx_io_plan_destroy(self.ptr.as_ptr()) };
    }
}

/// Immutable scrub schedule borrowing its parent [`Plan`].
pub struct ScrubSchedule<'a> {
    ptr: NonNull<sys::lynx_io_plan_t>,
    _arena: AlignedArena,
    _parent: PhantomData<&'a Plan>,
}

unsafe impl Send for ScrubSchedule<'_> {}
unsafe impl Sync for ScrubSchedule<'_> {}

impl Drop for ScrubSchedule<'_> {
    fn drop(&mut self) {
        unsafe { sys::lynx_io_plan_destroy(self.ptr.as_ptr()) };
    }
}

fn read_io_info(sched: *const sys::lynx_io_plan_t) -> Result<IoInfo> {
    let mut raw: sys::lynx_io_info_t = unsafe { zeroed() };
    raw.struct_size = size_of::<sys::lynx_io_info_t>() as u32;
    check(unsafe { sys::lynx_io_plan_info(sched, &mut raw) })?;

    let sources = if raw.source_count == 0 || raw.sources.is_null() {
        Vec::new()
    } else {
        let sl = unsafe { core::slice::from_raw_parts(raw.sources, raw.source_count) };
        sl.iter()
            .map(|s| SourceSlot {
                kind: s.kind,
                node: s.node,
                region: s.region,
                mem_align: s.mem_align,
                off: s.off,
                len: s.len,
            })
            .collect()
    };

    let outputs = if raw.output_count == 0 || raw.outputs.is_null() {
        Vec::new()
    } else {
        let sl = unsafe { core::slice::from_raw_parts(raw.outputs, raw.output_count) };
        sl.iter()
            .map(|r| Range {
                node: r.node,
                role: r.role,
                off: r.off,
                len: r.len,
            })
            .collect()
    };

    Ok(IoInfo {
        op: raw.op,
        method: raw.method,
        helper_count: raw.helper_count,
        read_count: raw.read_count,
        helpers: NodeMask::from_raw(raw.helpers),
        logical_bytes: raw.logical_bytes,
        physical_bytes: raw.physical_bytes,
        overread_bytes: raw.overread_bytes,
        output_bytes: raw.output_bytes,
        sources,
        outputs,
        wire_hash: Hash::from_raw(raw.wire_hash),
        recipe_hash: Hash::from_raw(raw.recipe_hash),
        binding_hash: Hash::from_raw(raw.binding_hash),
    })
}

impl RepairSchedule<'_> {
    /// Inspect physical sources, outputs, byte savings, and binding/recipe hashes.
    pub fn io_info(&self) -> Result<IoInfo> {
        read_io_info(self.ptr.as_ptr())
    }
}

impl ScrubSchedule<'_> {
    /// Inspect physical sources and byte accounting for this scrub schedule.
    pub fn io_info(&self) -> Result<IoInfo> {
        read_io_info(self.ptr.as_ptr())
    }
}

impl Plan {
    /// Placement-construct a new [`Plan`] from a [`Config`].
    pub fn new(cfg: &Config, isa: Isa) -> Result<Self> {
        let info = describe(cfg, isa)?;
        let plan_bytes = usize::try_from(info.plan_bytes).map_err(|_| Error {
            code: sys::LYNX_OVERFLOW,
        })?;
        let arena = AlignedArena::new(plan_bytes)?;
        let raw_cfg = cfg.to_raw();
        let mut out_plan: *mut sys::LynxPlan = ptr::null_mut();
        check(unsafe {
            sys::lynx_plan_create(
                &raw_cfg,
                ptr::null(),
                isa as u32,
                arena.ptr,
                arena.len,
                &mut out_plan,
            )
        })?;
        let ptr = NonNull::new(out_plan).ok_or(Error {
            code: sys::LYNX_INTERNAL_ERROR,
        })?;
        let shard_bytes = usize::try_from(cfg.shard_bytes).map_err(|_| Error {
            code: sys::LYNX_OVERFLOW,
        })?;
        Ok(Self {
            ptr,
            _arena: arena,
            k: cfg.k as usize,
            n: info.n as usize,
            shard_bytes,
        })
    }

    /// Reconstruct a [`Plan`] directly from a stored 64-byte [`WireDescriptor`].
    pub fn from_wire(wire: &WireDescriptor, isa: Isa) -> Result<Self> {
        let cfg = wire.inspect()?;
        let info = describe_wire(wire, isa)?;
        let plan_bytes = usize::try_from(info.plan_bytes).map_err(|_| Error {
            code: sys::LYNX_OVERFLOW,
        })?;
        let arena = AlignedArena::new(plan_bytes)?;
        let raw_wire = wire.to_raw();
        let mut out_plan: *mut sys::LynxPlan = ptr::null_mut();
        check(unsafe {
            sys::lynx_plan_create(
                ptr::null(),
                &raw_wire,
                isa as u32,
                arena.ptr,
                arena.len,
                &mut out_plan,
            )
        })?;
        let ptr = NonNull::new(out_plan).ok_or(Error {
            code: sys::LYNX_INTERNAL_ERROR,
        })?;
        let shard_bytes = usize::try_from(cfg.shard_bytes).map_err(|_| Error {
            code: sys::LYNX_OVERFLOW,
        })?;
        Ok(Self {
            ptr,
            _arena: arena,
            k: cfg.k as usize,
            n: info.n as usize,
            shard_bytes,
        })
    }

    #[must_use]
    pub const fn data_shards(&self) -> usize {
        self.k
    }

    #[must_use]
    pub const fn total_shards(&self) -> usize {
        self.n
    }

    #[must_use]
    pub const fn parity_shards(&self) -> usize {
        self.n - self.k
    }

    #[must_use]
    pub const fn shard_bytes(&self) -> usize {
        self.shard_bytes
    }

    /// Query resolved [`PlanInfo`].
    pub fn info(&self) -> Result<PlanInfo> {
        let mut raw: sys::lynx_info_t = unsafe { zeroed() };
        raw.struct_size = size_of::<sys::lynx_info_t>() as u32;
        check(unsafe { sys::lynx_plan_info(self.ptr.as_ptr(), &mut raw) })?;
        Ok(PlanInfo::from_raw(raw))
    }

    /// Query per-node topology information.
    pub fn node_info(&self, node_index: u32) -> Result<NodeInfo> {
        let mut raw: sys::lynx_node_info_t = unsafe { zeroed() };
        raw.struct_size = size_of::<sys::lynx_node_info_t>() as u32;
        check(unsafe { sys::lynx_node_info(self.ptr.as_ptr(), node_index, &mut raw) })?;
        let kind = match raw.kind {
            sys::LYNX_DATA => NodeKind::Data,
            sys::LYNX_LOCAL => NodeKind::LocalParity,
            sys::LYNX_GLOBAL => NodeKind::GlobalParity,
            other => NodeKind::Unknown(other),
        };
        Ok(NodeInfo {
            kind,
            local_group: raw.local_group,
            rack_group: raw.rack_group,
            repair_group: raw.repair_group,
            position: raw.position,
            caps: raw.caps,
        })
    }

    /// Map `(node_index, logical_plane)` to its physical subpacket slot.
    pub fn plane_slot(&self, node_index: u32, logical_plane: u32) -> Result<u32> {
        let mut slot = 0u32;
        check(unsafe {
            sys::lynx_plane_slot(self.ptr.as_ptr(), node_index, logical_plane, &mut slot)
        })?;
        Ok(slot)
    }

    fn ensure_workspace(
        &self,
        op: sys::LynxOperation,
        schedule: *const sys::lynx_io_plan_t,
        ec: *const sys::lynx_ec_t,
        descriptors: usize,
        ws: &mut Workspace,
    ) -> Result<()> {
        let mut need: sys::lynx_need_t = unsafe { zeroed() };
        need.struct_size = size_of::<sys::lynx_need_t>() as u32;
        check(unsafe {
            sys::lynx_requirements(
                self.ptr.as_ptr(),
                op,
                schedule,
                ec,
                1,
                descriptors,
                &mut need,
            )
        })?;
        ws.ensure(need.workspace_bytes)
    }

    fn make_exec(ws: &mut Workspace, auth: Option<&sys::lynx_integrity_t>) -> sys::lynx_exec_t {
        sys::lynx_exec_t {
            struct_size: size_of::<sys::lynx_exec_t>() as u32,
            workers: 1,
            workspace: ws.arena.as_rw(),
            parallel_for: None,
            ctx: ptr::null_mut(),
            auth: auth.map_or(ptr::null(), |a| a as *const sys::lynx_integrity_t),
            diag: ptr::null_mut(),
        }
    }

    /// Systematic full-stripe encode: writes all `N - K` parity shards from `K` data shards.
    pub fn encode<T: AsRef<[u8]>, U: AsMut<[u8]>>(
        &self,
        data: &[T],
        parity: &mut [U],
        ws: &mut Workspace,
    ) -> Result<()> {
        if data.len() != self.k || parity.len() != self.parity_shards() {
            return Err(Error {
                code: sys::LYNX_INVALID_SIZE,
            });
        }
        let in_bufs: Vec<sys::lynx_ro_t> = data
            .iter()
            .map(|s| {
                let b = s.as_ref();
                sys::lynx_ro_t {
                    data: b.as_ptr().cast(),
                    bytes: b.len(),
                }
            })
            .collect();
        let out_bufs: Vec<sys::lynx_rw_t> = parity
            .iter_mut()
            .map(|s| {
                let b = s.as_mut();
                sys::lynx_rw_t {
                    data: b.as_mut_ptr().cast(),
                    bytes: b.len(),
                }
            })
            .collect();

        self.ensure_workspace(
            sys::LYNX_OP_ENCODE,
            ptr::null(),
            ptr::null(),
            in_bufs.len() + out_bufs.len(),
            ws,
        )?;
        let in_view = sys::lynx_in_t {
            struct_size: size_of::<sys::lynx_in_t>() as u32,
            space: sys::LYNX_EXACT_SLOTS,
            buffers: in_bufs.as_ptr(),
            count: in_bufs.len(),
            pieces: ptr::null(),
            piece_count: 0,
            binding: ptr::null(),
        };
        let out_view = sys::lynx_out_t {
            struct_size: size_of::<sys::lynx_out_t>() as u32,
            flags: 0,
            buffers: out_bufs.as_ptr(),
            count: out_bufs.len(),
            pieces: ptr::null(),
            piece_count: 0,
        };
        let exec = Self::make_exec(ws, None);
        check(unsafe { sys::lynx_encode(self.ptr.as_ptr(), &in_view, &out_view, &exec) })
    }

    /// Compute the domain-separated `"LYNX-STRIPE-V1\0"` SHA-256 digest over the `K` data shards.
    pub fn stripe_digest<T: AsRef<[u8]>>(
        &self,
        data: &[T],
        stripe_id: u64,
        generation: u64,
        ws: &mut Workspace,
    ) -> Result<Hash> {
        if data.len() != self.k {
            return Err(Error {
                code: sys::LYNX_INVALID_SIZE,
            });
        }
        let in_bufs: Vec<sys::lynx_ro_t> = data
            .iter()
            .map(|s| {
                let b = s.as_ref();
                sys::lynx_ro_t {
                    data: b.as_ptr().cast(),
                    bytes: b.len(),
                }
            })
            .collect();
        self.ensure_workspace(
            sys::LYNX_OP_DIGEST,
            ptr::null(),
            ptr::null(),
            in_bufs.len(),
            ws,
        )?;
        let in_view = sys::lynx_in_t {
            struct_size: size_of::<sys::lynx_in_t>() as u32,
            space: sys::LYNX_EXACT_SLOTS,
            buffers: in_bufs.as_ptr(),
            count: in_bufs.len(),
            pieces: ptr::null(),
            piece_count: 0,
            binding: ptr::null(),
        };
        let exec = Self::make_exec(ws, None);
        let mut out_hash: sys::lynx_hash_t = unsafe { zeroed() };
        check(unsafe {
            sys::lynx_digest(
                self.ptr.as_ptr(),
                &in_view,
                stripe_id,
                generation,
                ptr::null(),
                &mut out_hash,
                &exec,
            )
        })?;
        Ok(Hash::from_raw(out_hash))
    }

    /// Verify all `N` stripe shards against parity equations and optional full-stripe SHA-256.
    pub fn verify<T: AsRef<[u8]>>(
        &self,
        shards: &[T],
        auth: Option<StripeAuth>,
        ws: &mut Workspace,
    ) -> Result<()> {
        if shards.len() != self.n {
            return Err(Error {
                code: sys::LYNX_INVALID_SIZE,
            });
        }
        let in_bufs: Vec<sys::lynx_ro_t> = shards
            .iter()
            .map(|s| {
                let b = s.as_ref();
                sys::lynx_ro_t {
                    data: b.as_ptr().cast(),
                    bytes: b.len(),
                }
            })
            .collect();
        self.ensure_workspace(
            sys::LYNX_OP_VERIFY,
            ptr::null(),
            ptr::null(),
            in_bufs.len(),
            ws,
        )?;
        let in_view = sys::lynx_in_t {
            struct_size: size_of::<sys::lynx_in_t>() as u32,
            space: sys::LYNX_EXACT_SLOTS,
            buffers: in_bufs.as_ptr(),
            count: in_bufs.len(),
            pieces: ptr::null(),
            piece_count: 0,
            binding: ptr::null(),
        };
        let raw_auth = auth.map(StripeAuth::to_raw);
        let exec = Self::make_exec(ws, raw_auth.as_ref());
        check(unsafe { sys::lynx_verify(self.ptr.as_ptr(), &in_view, &exec) })
    }

    /// Build an immutable slice-planned repair schedule for `wanted` nodes given `unavailable` nodes.
    pub fn plan_repair(
        &self,
        unavailable: &[u32],
        wanted: &[u32],
        mode: RepairMode,
    ) -> Result<RepairSchedule<'_>> {
        self.plan_repair_sector(unavailable, wanted, mode, 0)
    }

    /// Build an immutable slice-planned repair schedule with optional physical `sector_bytes` rounding (`0` = exact).
    pub fn plan_repair_sector(
        &self,
        unavailable: &[u32],
        wanted: &[u32],
        mode: RepairMode,
        sector_bytes: u32,
    ) -> Result<RepairSchedule<'_>> {
        let mut req: sys::lynx_repair_request_t = unsafe { zeroed() };
        req.struct_size = size_of::<sys::lynx_repair_request_t>() as u32;
        req.method = mode as u32;
        req.objective = sys::LYNX_MIN_BYTES;
        req.unavailable = NodeMask::from_nodes(unavailable).to_raw();
        req.wanted = NodeMask::from_nodes(wanted).to_raw();
        req.trust = sys::LYNX_TRUST_INPUTS;
        req.route = sys::LYNX_DIRECT;

        let mut lim: sys::lynx_io_limits_t = unsafe { zeroed() };
        let lim_ptr: *const sys::lynx_io_limits_t = if sector_bytes > 0 {
            lim.struct_size = size_of::<sys::lynx_io_limits_t>() as u32;
            lim.policy = sys::LYNX_IO_MIN_BYTES;
            lim.sector_bytes = sector_bytes;
            &lim
        } else {
            ptr::null()
        };

        let mut build: sys::lynx_build_t = unsafe { zeroed() };
        build.struct_size = size_of::<sys::lynx_build_t>() as u32;
        build.mode = sys::LYNX_BOUND;
        check(unsafe { sys::lynx_plan_repair(self.ptr.as_ptr(), &req, lim_ptr, &mut build) })?;

        let mut scratch = AlignedArena::new(build.scratch_bytes)?;
        build.mode = sys::LYNX_MEASURE;
        build.scratch = scratch.as_rw();
        check(unsafe { sys::lynx_plan_repair(self.ptr.as_ptr(), &req, lim_ptr, &mut build) })?;

        let mut storage = AlignedArena::new(build.storage_bytes)?;
        build.mode = sys::LYNX_BUILD;
        build.storage = storage.as_rw();
        check(unsafe { sys::lynx_plan_repair(self.ptr.as_ptr(), &req, lim_ptr, &mut build) })?;

        let ptr = NonNull::new(build.plan).ok_or(Error {
            code: sys::LYNX_INTERNAL_ERROR,
        })?;
        Ok(RepairSchedule {
            ptr,
            _arena: storage,
            _parent: PhantomData,
        })
    }

    /// Execute a slice-planned repair using exact source slices matching `schedule.io_info().sources`.
    pub fn repair_from_slices<T: AsRef<[u8]>, U: AsMut<[u8]>>(
        &self,
        schedule: &RepairSchedule<'_>,
        sources: &[T],
        outputs: &mut [U],
        ws: &mut Workspace,
    ) -> Result<()> {
        let info = schedule.io_info()?;
        if sources.len() != info.sources.len() || outputs.len() != info.outputs.len() {
            return Err(Error {
                code: sys::LYNX_INVALID_SIZE,
            });
        }
        let in_bufs: Vec<sys::lynx_ro_t> = sources
            .iter()
            .map(|s| {
                let b = s.as_ref();
                sys::lynx_ro_t {
                    data: b.as_ptr().cast(),
                    bytes: b.len(),
                }
            })
            .collect();
        let out_bufs: Vec<sys::lynx_rw_t> = outputs
            .iter_mut()
            .map(|s| {
                let b = s.as_mut();
                sys::lynx_rw_t {
                    data: b.as_mut_ptr().cast(),
                    bytes: b.len(),
                }
            })
            .collect();

        self.ensure_workspace(
            sys::LYNX_OP_REPAIR,
            schedule.ptr.as_ptr(),
            ptr::null(),
            in_bufs.len() + out_bufs.len(),
            ws,
        )?;
        let raw_binding = info.binding_hash.to_raw();
        let in_view = sys::lynx_in_t {
            struct_size: size_of::<sys::lynx_in_t>() as u32,
            space: sys::LYNX_SOURCE_SLOTS,
            buffers: in_bufs.as_ptr(),
            count: in_bufs.len(),
            pieces: ptr::null(),
            piece_count: 0,
            binding: &raw_binding,
        };
        let out_view = sys::lynx_out_t {
            struct_size: size_of::<sys::lynx_out_t>() as u32,
            flags: 0,
            buffers: out_bufs.as_ptr(),
            count: out_bufs.len(),
            pieces: ptr::null(),
            piece_count: 0,
        };
        let exec = Self::make_exec(ws, None);
        check(unsafe {
            sys::lynx_repair_from_slices(
                self.ptr.as_ptr(),
                schedule.ptr.as_ptr(),
                &in_view,
                &out_view,
                &exec,
            )
        })
    }

    /// Convenience helper: extract ONLY the required helper byte slices from `all_shards`
    /// according to `schedule.io_info().sources` and repair into `outputs`.
    pub fn repair_shards<T: AsRef<[u8]>, U: AsMut<[u8]>>(
        &self,
        schedule: &RepairSchedule<'_>,
        all_shards: &[T],
        outputs: &mut [U],
        ws: &mut Workspace,
    ) -> Result<()> {
        if all_shards.len() != self.n {
            return Err(Error {
                code: sys::LYNX_INVALID_SIZE,
            });
        }
        let info = schedule.io_info()?;
        let mut padded_tail: Vec<Vec<u8>> = Vec::new();
        let mut refs: Vec<Result<&[u8]>> = Vec::with_capacity(info.sources.len());
        let mut pad_indices: Vec<(usize, usize)> = Vec::new();
        for (idx, src) in info.sources.iter().enumerate() {
            let shard = all_shards
                .get(src.node as usize)
                .ok_or(Error {
                    code: sys::LYNX_INVALID_ARGUMENT,
                })?
                .as_ref();
            if shard.len() != self.shard_bytes {
                return Err(Error {
                    code: sys::LYNX_INVALID_SIZE,
                });
            }
            let off = usize::try_from(src.off).map_err(|_| Error {
                code: sys::LYNX_OVERFLOW,
            })?;
            let len = usize::try_from(src.len).map_err(|_| Error {
                code: sys::LYNX_OVERFLOW,
            })?;
            let end = off.checked_add(len).ok_or(Error {
                code: sys::LYNX_OVERFLOW,
            })?;
            if off > self.shard_bytes {
                return Err(Error {
                    code: sys::LYNX_BAD_SLICE,
                });
            }
            if end <= self.shard_bytes {
                refs.push(Ok(&shard[off..end]));
            } else {
                // Zero-pad exclusively beyond plan.shard_bytes on sector-rounded tail reads!
                let mut buf = vec![0u8; len];
                let avail = self.shard_bytes - off;
                buf[..avail].copy_from_slice(&shard[off..self.shard_bytes]);
                let p_idx = padded_tail.len();
                padded_tail.push(buf);
                refs.push(Err(Error { code: 0 }));
                pad_indices.push((idx, p_idx));
            }
        }
        let mut slices: Vec<&[u8]> = Vec::with_capacity(info.sources.len());
        let mut pad_cur = 0usize;
        for (idx, item) in refs.into_iter().enumerate() {
            match item {
                Ok(sl) => slices.push(sl),
                Err(_) => {
                    let (eidx, p_idx) = pad_indices[pad_cur];
                    debug_assert_eq!(eidx, idx);
                    pad_cur += 1;
                    slices.push(padded_tail[p_idx].as_slice());
                }
            }
        }
        self.repair_from_slices(schedule, &slices, outputs, ws)
    }

    /// Execute flat single-buffer repair via `lynx_repair_flat`.
    pub fn repair_flat(
        &self,
        schedule: &RepairSchedule<'_>,
        src_data: &[u8],
        input_pieces: &[sys::lynx_piece_t],
        dst_data: &mut [u8],
        output_pieces: &[sys::lynx_piece_t],
        ws: &mut Workspace,
    ) -> Result<()> {
        let info = schedule.io_info()?;
        let descriptors = 2 + input_pieces.len() + output_pieces.len();
        self.ensure_workspace(
            sys::LYNX_OP_REPAIR,
            schedule.ptr.as_ptr(),
            ptr::null(),
            descriptors,
            ws,
        )?;
        let raw_binding = info.binding_hash.to_raw();
        let ws_rw = ws.arena.as_rw();
        check(unsafe {
            sys::lynx_repair_flat(
                self.ptr.as_ptr(),
                schedule.ptr.as_ptr(),
                sys::LYNX_SOURCE_SLOTS,
                &raw_binding,
                src_data.as_ptr().cast(),
                src_data.len(),
                input_pieces.as_ptr(),
                input_pieces.len(),
                dst_data.as_mut_ptr().cast(),
                dst_data.len(),
                output_pieces.as_ptr(),
                output_pieces.len(),
                ws_rw.data,
                ws_rw.bytes,
                0,
                0,
                ptr::null(),
                0,
                ptr::null_mut(),
            )
        })
    }

    /// Build an immutable scrub schedule.
    pub fn plan_scrub(&self, mode: ScrubMode, index: u32) -> Result<ScrubSchedule<'_>> {
        let mut req: sys::lynx_scrub_request_t = unsafe { zeroed() };
        req.struct_size = size_of::<sys::lynx_scrub_request_t>() as u32;
        req.mode = mode as u32;
        req.index = index;

        let mut build: sys::lynx_build_t = unsafe { zeroed() };
        build.struct_size = size_of::<sys::lynx_build_t>() as u32;
        build.mode = sys::LYNX_BOUND;
        check(unsafe { sys::lynx_plan_scrub(self.ptr.as_ptr(), &req, ptr::null(), &mut build) })?;

        let mut scratch = AlignedArena::new(build.scratch_bytes)?;
        build.mode = sys::LYNX_MEASURE;
        build.scratch = scratch.as_rw();
        check(unsafe { sys::lynx_plan_scrub(self.ptr.as_ptr(), &req, ptr::null(), &mut build) })?;

        let mut storage = AlignedArena::new(build.storage_bytes)?;
        build.mode = sys::LYNX_BUILD;
        build.storage = storage.as_rw();
        check(unsafe { sys::lynx_plan_scrub(self.ptr.as_ptr(), &req, ptr::null(), &mut build) })?;

        let ptr = NonNull::new(build.plan).ok_or(Error {
            code: sys::LYNX_INTERNAL_ERROR,
        })?;
        Ok(ScrubSchedule {
            ptr,
            _arena: storage,
            _parent: PhantomData,
        })
    }

    /// Execute a scrub schedule against `all_shards`.
    pub fn scrub_shards<T: AsRef<[u8]>>(
        &self,
        schedule: &ScrubSchedule<'_>,
        all_shards: &[T],
        ws: &mut Workspace,
    ) -> Result<ScrubResult> {
        if all_shards.len() != self.n {
            return Err(Error {
                code: sys::LYNX_INVALID_SIZE,
            });
        }
        let info = schedule.io_info()?;
        let mut in_bufs: Vec<sys::lynx_ro_t> = Vec::with_capacity(info.sources.len());
        for src in &info.sources {
            let shard = all_shards
                .get(src.node as usize)
                .ok_or(Error {
                    code: sys::LYNX_INVALID_ARGUMENT,
                })?
                .as_ref();
            let off = usize::try_from(src.off).map_err(|_| Error {
                code: sys::LYNX_OVERFLOW,
            })?;
            let len = usize::try_from(src.len).map_err(|_| Error {
                code: sys::LYNX_OVERFLOW,
            })?;
            let end = off.checked_add(len).ok_or(Error {
                code: sys::LYNX_OVERFLOW,
            })?;
            let slice = shard.get(off..end).ok_or(Error {
                code: sys::LYNX_BAD_SLICE,
            })?;
            in_bufs.push(sys::lynx_ro_t {
                data: slice.as_ptr().cast(),
                bytes: slice.len(),
            });
        }
        self.ensure_workspace(
            sys::LYNX_OP_SCRUB,
            schedule.ptr.as_ptr(),
            ptr::null(),
            in_bufs.len(),
            ws,
        )?;
        let raw_binding = info.binding_hash.to_raw();
        let in_view = sys::lynx_in_t {
            struct_size: size_of::<sys::lynx_in_t>() as u32,
            space: sys::LYNX_SOURCE_SLOTS,
            buffers: in_bufs.as_ptr(),
            count: in_bufs.len(),
            pieces: ptr::null(),
            piece_count: 0,
            binding: &raw_binding,
        };
        let exec = Self::make_exec(ws, None);
        let mut out_res: sys::lynx_scrub_result_t = unsafe { zeroed() };
        out_res.struct_size = size_of::<sys::lynx_scrub_result_t>() as u32;
        check(unsafe {
            sys::lynx_scrub(
                self.ptr.as_ptr(),
                schedule.ptr.as_ptr(),
                &in_view,
                &mut out_res,
                &exec,
            )
        })?;
        Ok(ScrubResult {
            coverage_model: out_res.coverage_model,
            passed: out_res.verdict == sys::LYNX_PASS,
            mode: out_res.mode,
            tested_bytes: out_res.tested_bytes,
            equations: out_res.equations,
            read_nodes: NodeMask::from_raw(out_res.read_nodes),
            possibly_blind: NodeMask::from_raw(out_res.possibly_blind),
        })
    }

    /// Read-only silent-corruption location across all `N` shards.
    pub fn locate<T: AsRef<[u8]>>(
        &self,
        mode: EcMode,
        erased: NodeMask,
        shards: &[T],
        auth: Option<StripeAuth>,
        ws: &mut Workspace,
    ) -> Result<ErrorReport> {
        if shards.len() != self.n {
            return Err(Error {
                code: sys::LYNX_INVALID_SIZE,
            });
        }
        let in_bufs: Vec<sys::lynx_ro_t> = shards
            .iter()
            .map(|s| {
                let b = s.as_ref();
                sys::lynx_ro_t {
                    data: b.as_ptr().cast(),
                    bytes: b.len(),
                }
            })
            .collect();
        let ec = sys::lynx_ec_t {
            struct_size: size_of::<sys::lynx_ec_t>() as u32,
            mode: mode as u32,
            max_errors: 0,
            flags: 0,
            erased: erased.to_raw(),
        };
        self.ensure_workspace(sys::LYNX_OP_LOCATE, ptr::null(), &ec, in_bufs.len(), ws)?;
        let in_view = sys::lynx_in_t {
            struct_size: size_of::<sys::lynx_in_t>() as u32,
            space: sys::LYNX_EXACT_SLOTS,
            buffers: in_bufs.as_ptr(),
            count: in_bufs.len(),
            pieces: ptr::null(),
            piece_count: 0,
            binding: ptr::null(),
        };
        let raw_auth = auth.map(StripeAuth::to_raw);
        let exec = Self::make_exec(ws, raw_auth.as_ref());
        let mut rep: sys::lynx_error_report_t = unsafe { zeroed() };
        rep.struct_size = size_of::<sys::lynx_error_report_t>() as u32;
        check(unsafe { sys::lynx_locate(self.ptr.as_ptr(), &ec, &in_view, &mut rep, &exec) })?;
        Ok(ErrorReport {
            mode: rep.mode,
            errors: rep.errors,
            erasures: rep.erasures,
            rank: rep.rank,
            authenticated: rep.authenticated != 0,
            error_nodes: NodeMask::from_raw(rep.error_nodes),
            erased_nodes: NodeMask::from_raw(rep.erased_nodes),
        })
    }

    /// Transactional in-place silent-corruption and erasure healing across all `N` shards.
    pub fn correct<U: AsMut<[u8]>>(
        &self,
        mode: EcMode,
        erased: NodeMask,
        shards: &mut [U],
        auth: Option<StripeAuth>,
        ws: &mut Workspace,
    ) -> Result<ErrorReport> {
        if shards.len() != self.n {
            return Err(Error {
                code: sys::LYNX_INVALID_SIZE,
            });
        }
        let out_bufs: Vec<sys::lynx_rw_t> = shards
            .iter_mut()
            .map(|s| {
                let b = s.as_mut();
                sys::lynx_rw_t {
                    data: b.as_mut_ptr().cast(),
                    bytes: b.len(),
                }
            })
            .collect();
        let ec = sys::lynx_ec_t {
            struct_size: size_of::<sys::lynx_ec_t>() as u32,
            mode: mode as u32,
            max_errors: 0,
            flags: 0,
            erased: erased.to_raw(),
        };
        self.ensure_workspace(sys::LYNX_OP_CORRECT, ptr::null(), &ec, out_bufs.len(), ws)?;
        let out_view = sys::lynx_out_t {
            struct_size: size_of::<sys::lynx_out_t>() as u32,
            flags: 0,
            buffers: out_bufs.as_ptr(),
            count: out_bufs.len(),
            pieces: ptr::null(),
            piece_count: 0,
        };
        let raw_auth = auth.map(StripeAuth::to_raw);
        let exec = Self::make_exec(ws, raw_auth.as_ref());
        let mut rep: sys::lynx_error_report_t = unsafe { zeroed() };
        rep.struct_size = size_of::<sys::lynx_error_report_t>() as u32;
        check(unsafe { sys::lynx_correct(self.ptr.as_ptr(), &ec, &out_view, &mut rep, &exec) })?;
        Ok(ErrorReport {
            mode: rep.mode,
            errors: rep.errors,
            erasures: rep.erasures,
            rank: rep.rank,
            authenticated: rep.authenticated != 0,
            error_nodes: NodeMask::from_raw(rep.error_nodes),
            erased_nodes: NodeMask::from_raw(rep.erased_nodes),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_pattern(seed: usize, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for (i, b) in out.iter_mut().enumerate() {
            *b = ((((i * 73) ^ (seed * 131) ^ ((i >> 8) * 37)) + 19) & 0xFF) as u8;
        }
        out
    }

    fn run_winner_roundtrip(
        name: &str,
        cfg: Config,
        single_missing: u32,
        multi_missing: &[u32],
        expect_sub_k_io: bool,
        test_ec_corrupt_node: Option<u32>,
    ) {
        let plan = Plan::new(&cfg, Isa::Auto).unwrap_or_else(|e| panic!("{name}: Plan::new: {e}"));
        let info = plan.info().unwrap();
        let k = plan.data_shards();
        let n = plan.total_shards();
        let s = plan.shard_bytes();

        // Wire descriptor pack/unpack/inspect/from_wire round-trip.
        let hdr = info.wire.unpack().unwrap();
        let repacked = WireDescriptor::pack(&hdr).unwrap();
        assert_eq!(repacked, info.wire, "{name}: wire pack/unpack mismatch");
        let plan_wire = Plan::from_wire(&info.wire, Isa::Auto).unwrap();
        assert_eq!(plan_wire.info().unwrap().wire_hash, info.wire_hash);

        let mut shards: Vec<Vec<u8>> = (0..n)
            .map(|i| {
                if i < k {
                    fill_pattern(i + 1, s)
                } else {
                    vec![0u8; s]
                }
            })
            .collect();
        let mut ws = Workspace::new();

        {
            let (data_part, parity_part) = shards.split_at_mut(k);
            plan.encode(data_part, parity_part, &mut ws)
                .unwrap_or_else(|e| panic!("{name}: encode: {e}"));
        }

        let digest = plan.stripe_digest(&shards[..k], 42, 7, &mut ws).unwrap();
        let auth = StripeAuth {
            stripe_id: 42,
            generation: 7,
            expected_digest: digest,
        };
        plan.verify(&shards, Some(auth), &mut ws)
            .unwrap_or_else(|e| panic!("{name}: verify: {e}"));

        // 1. Minimum-I/O single-node repair via slice schedule AND via lynx_repair_flat!
        let sched1 = plan
            .plan_repair(&[single_missing], &[single_missing], RepairMode::Auto)
            .unwrap_or_else(|e| panic!("{name}: plan_repair single: {e}"));
        let io1 = sched1.io_info().unwrap();
        if expect_sub_k_io {
            let full_rs = (k as u64) * (s as u64);
            let phys_cap = if s >= 16384 || cfg.l > 0 {
                full_rs
            } else {
                let ceil_4k = ((s as u64) + 4095) & !4095;
                ((n as u64) - 1) * ceil_4k + 1
            };
            assert!(
                io1.logical_bytes < full_rs && io1.physical_bytes < phys_cap,
                "{name}: expected sub-K repair I/O, got logical={} physical={} vs K*S={} (cap={})",
                io1.logical_bytes,
                io1.physical_bytes,
                full_rs,
                phys_cap
            );
        }

        let mut recovered = vec![vec![0xCCu8; s]];
        plan.repair_shards(&sched1, &shards, &mut recovered, &mut ws)
            .unwrap_or_else(|e| panic!("{name}: repair_shards single: {e}"));
        assert_eq!(
            recovered[0], shards[single_missing as usize],
            "{name}: single repair mismatch"
        );

        // Flat single-buffer repair check (lynx_repair_flat).
        let total_src: usize = io1.sources.iter().map(|x| x.len as usize).sum();
        let mut flat_src = Vec::with_capacity(total_src);
        let mut in_pcs = Vec::with_capacity(io1.sources.len());
        for (slot_idx, src) in io1.sources.iter().enumerate() {
            let off = src.off as usize;
            let len = src.len as usize;
            let buf_off = flat_src.len() as u64;
            let sh = &shards[src.node as usize];
            let end = (off + len).min(sh.len());
            flat_src.extend_from_slice(&sh[off..end]);
            if end < off + len {
                flat_src.resize(flat_src.len() + (off + len - end), 0u8);
            }
            in_pcs.push(sys::lynx_piece_t {
                slot: slot_idx as u32,
                buffer: 0,
                slot_off: 0,
                buffer_off: buf_off,
                len: src.len,
            });
        }
        let mut flat_dst = vec![0x55u8; s];
        let out_pcs = [sys::lynx_piece_t {
            slot: 0,
            buffer: 0,
            slot_off: 0,
            buffer_off: 0,
            len: s as u64,
        }];
        plan.repair_flat(&sched1, &flat_src, &in_pcs, &mut flat_dst, &out_pcs, &mut ws)
            .unwrap_or_else(|e| panic!("{name}: repair_flat: {e}"));
        assert_eq!(
            flat_dst, shards[single_missing as usize],
            "{name}: repair_flat mismatch"
        );

        // 2. Multi-erasure repair check.
        let sched_m = plan
            .plan_repair(multi_missing, multi_missing, RepairMode::Auto)
            .unwrap_or_else(|e| panic!("{name}: plan_repair multi: {e}"));
        let mut rec_m: Vec<Vec<u8>> = (0..multi_missing.len()).map(|_| vec![0xAAu8; s]).collect();
        plan.repair_shards(&sched_m, &shards, &mut rec_m, &mut ws)
            .unwrap_or_else(|e| panic!("{name}: repair_shards multi: {e}"));
        for (idx, &node) in multi_missing.iter().enumerate() {
            assert_eq!(
                rec_m[idx], shards[node as usize],
                "{name}: multi repair mismatch at node {node}"
            );
        }

        // 3. Scrub schedule check (v1.0 returns LYNX_UNSUPPORTED or executes cleanly if implemented).
        match plan.plan_scrub(ScrubMode::Full, 0) {
            Ok(scrub_sched) => {
                let sres = plan.scrub_shards(&scrub_sched, &shards, &mut ws).unwrap();
                assert!(sres.passed, "{name}: full scrub failed");
            }
            Err(e) => assert_eq!(e.code(), sys::LYNX_UNSUPPORTED, "{name}: unexpected plan_scrub err {e}"),
        }

        // 4. 1-bit silent corruption locate + transactional correct (when supported).
        if let Some(bad_node) = test_ec_corrupt_node {
            if (info.caps & sys::LYNX_CAP_BDD) != 0 {
                let mut corrupted = shards.clone();
                corrupted[bad_node as usize][77] ^= 0x80;
                assert!(plan.verify(&corrupted, Some(auth), &mut ws).is_err());

                let loc = plan
                    .locate(
                        EcMode::BoundedDistance,
                        NodeMask::empty(),
                        &corrupted,
                        Some(auth),
                        &mut ws,
                    )
                    .unwrap_or_else(|e| panic!("{name}: locate: {e}"));
                assert_eq!(loc.errors, 1);
                assert!(loc.error_nodes.contains(bad_node));
                assert!(loc.authenticated);

                let cor = plan
                    .correct(
                        EcMode::BoundedDistance,
                        NodeMask::empty(),
                        &mut corrupted,
                        Some(auth),
                        &mut ws,
                    )
                    .unwrap_or_else(|e| panic!("{name}: correct: {e}"));
                assert_eq!(cor.errors, 1);
                assert!(cor.error_nodes.contains(bad_node));
                assert_eq!(corrupted, shards, "{name}: silent corruption not healed");
            }
        }
    }

    #[test]
    fn abi_and_helpers() {
        assert_eq!(abi_version(), sys::LYNX_ABI_VERSION);
        assert_ne!(detected_isa(), Isa::Auto);

        let a = fill_pattern(11, 4096);
        let b = fill_pattern(29, 4096);
        let mut diff = vec![0u8; 4096];
        xor_diff(&a, &b, &mut diff).unwrap();
        for i in 0..4096 {
            assert_eq!(diff[i], a[i] ^ b[i]);
        }

        // Invalid geometry rejected cleanly with typed error.
        let bad = Config::clay_shared16(0, 4, 4096);
        let err = Plan::new(&bad, Isa::Auto).err().expect("expected error");
        assert_ne!(err.code(), sys::LYNX_SUCCESS);
        assert!(!err.name().is_empty());
    }

    #[test]
    fn winner_clay101_shared16_10_4() {
        run_winner_roundtrip(
            "Clay101 Shared16 10+4",
            Config::clay_shared16(10, 4, 65536),
            0,
            &[0, 3, 7, 12],
            true,
            Some(2),
        );
    }

    #[test]
    fn winner_shared16_r6_10_6() {
        run_winner_roundtrip(
            "Shared16-r6 10+6",
            Config::shared16_r6(10, 65536),
            12,
            &[3, 6, 7, 10, 12, 13],
            true,
            Some(2),
        );
    }

    #[test]
    fn non_4k_shard_bytes_r6() {
        for &sb in &[2048u64, 6144] {
            run_winner_roundtrip(
                "Shared16-r6 non-4K",
                Config::shared16_r6(10, sb),
                0,
                &[1, 10],
                true,
                None,
            );
        }
        for &sb in &[4608u64, 5120, 6144, 33280, 65024, 66048] {
            run_winner_roundtrip(
                "Flat64-r6 non-4K",
                Config::flat64_r6(10, sb),
                1,
                &[0, 5],
                true,
                None,
            );
        }
    }

    #[test]
    fn winner_flat64_r6_10_6() {
        run_winner_roundtrip(
            "Flat64-r6 10+6",
            Config::flat64_r6(10, 32768),
            3,
            &[0, 1, 2, 5, 6, 7],
            true,
            Some(4),
        );
    }

    #[test]
    fn winner_cyc230_flat_t16_64_16() {
        run_winner_roundtrip(
            "Cyc230 Flat-T16 64+16",
            Config::transpose_flat_t16(64, 16, 65536),
            0,
            &[0, 17, 45, 70],
            true,
            None,
        );
    }

    #[test]
    fn winner_lrc300_mr_sumrank_12_2_2() {
        run_winner_roundtrip(
            "LRC300 MR-SumRank (12,2,2)",
            Config::lrc_mr_sumrank(12, 2, 2, 4096),
            0,
            &[1, 8, 14],
            true,
            Some(3),
        );
    }

    #[test]
    fn winner_lrc301_cauchy_12_2_2() {
        run_winner_roundtrip(
            "LRC301 Cauchy (12,2,2)",
            Config::lrc_cauchy(12, 2, 2, 4096),
            0,
            &[0, 7, 15],
            true,
            Some(4),
        );
    }

    #[test]
    fn p0_r2_2_truncated_and_empty_helpers_rejected() {
        let cfgs = [
            Config::shared16_r6(10, 6144),
            Config::flat64_r6(10, 6144),
        ];
        let loss_cases: [&[u32]; 3] = [&[0], &[0, 5], &[0, 1, 2, 5, 10, 13]];
        for cfg in &cfgs {
            let plan = Plan::new(cfg, Isa::Auto).unwrap();
            let k = plan.data_shards();
            let n = plan.total_shards();
            let sb = plan.shard_bytes();
            let mut shards: Vec<Vec<u8>> = (0..n)
                .map(|i| if i < k { fill_pattern(i + 3, sb) } else { vec![0u8; sb] })
                .collect();
            let mut ws = Workspace::new();
            {
                let (d, p) = shards.split_at_mut(k);
                plan.encode(d, p, &mut ws).unwrap();
            }

            for erased in &loss_cases {
                let sched = plan.plan_repair(erased, erased, RepairMode::Auto).unwrap();
                let info = sched.io_info().unwrap();
                assert!(!info.sources.is_empty());
                let helper_node = info.sources[0].node as usize;

                let mut base_partial = shards.clone();
                for &e in *erased {
                    base_partial[e as usize].clear();
                }

                for bad_len in [0usize, sb - 1, sb + 1] {
                    let mut bad = base_partial.clone();
                    bad[helper_node] = shards[helper_node][..bad_len.min(sb)].to_vec();
                    if bad_len > sb {
                        bad[helper_node].push(0u8);
                    }
                    let mut outputs: Vec<Vec<u8>> = (0..erased.len()).map(|_| vec![0xA5u8; sb]).collect();
                    let err = plan
                        .repair_shards(&sched, &bad, &mut outputs, &mut ws)
                        .expect_err("expected LYNX_INVALID_SIZE on malformed participating helper");
                    assert_eq!(err.code(), sys::LYNX_INVALID_SIZE);
                    for out in &outputs {
                        assert!(out.iter().all(|&b| b == 0xA5u8), "outputs mutated on helper validation error");
                    }
                }
            }
        }
    }

    #[test]
    fn p0_r2_2_sector_4096_rounded_tail_positive() {
        let cfgs = [
            Config::shared16_r6(10, 6144),
            Config::flat64_r6(10, 4608),
            Config::flat64_r6(10, 6144),
        ];
        let loss_cases: [&[u32]; 2] = [&[0], &[0, 1]];
        for cfg in &cfgs {
            let plan = Plan::new(cfg, Isa::Auto).unwrap();
            let k = plan.data_shards();
            let n = plan.total_shards();
            let sb = plan.shard_bytes();
            let mut shards: Vec<Vec<u8>> = (0..n)
                .map(|i| if i < k { fill_pattern(i + 29, sb) } else { vec![0u8; sb] })
                .collect();
            let mut ws = Workspace::new();
            {
                let (d, p) = shards.split_at_mut(k);
                plan.encode(d, p, &mut ws).unwrap();
            }

            for erased in &loss_cases {
                let sched = plan.plan_repair_sector(erased, erased, RepairMode::Auto, 4096).unwrap();
                let info = sched.io_info().unwrap();
                assert!(
                    info.sources.iter().any(|s| (s.off + s.len) as usize > sb),
                    "expected sector_bytes=4096 schedule to cross shard_bytes={sb}"
                );
                let mut partial = shards.clone();
                for &e in *erased {
                    partial[e as usize].clear();
                }
                let mut outputs: Vec<Vec<u8>> = (0..erased.len()).map(|_| vec![0xEEu8; sb]).collect();
                plan.repair_shards(&sched, &partial, &mut outputs, &mut ws).unwrap();
                for (idx, &e) in erased.iter().enumerate() {
                    assert_eq!(outputs[idx], shards[e as usize]);
                }
            }
        }
    }
}
