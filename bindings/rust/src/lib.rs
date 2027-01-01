//! Storage erasure coding and physical repair schedules over Lynx 2.0.
mod pool;
use core::ffi::{c_void, CStr};
use core::fmt;
use core::mem::{zeroed, MaybeUninit};
use core::ptr;
pub use purrfec_lynx_sys as sys;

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

/// Seven production profiles use byte grids (minimum m, multiple b).
/// 101 (1024, 1024), 105 (2048, 2048), 106 (4096, 512), 230 (1024, 1024),
/// and 300, 311, 312 (64, 64). Pad to b * ceil(max(requested, m) / b).
/// For Flat64 (106) the plane quantum is gcd(L6, L4).
/// Clay101 (k = 6, 10, 12, 16, 20) and Shared16 R6 use reduced-subpacketization
/// coupled-layer MDS. Uniform single-target reads average 5.95 S at 16+4
/// and 3.50 S at 10+6 respectively, above the MSR cut-set bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Profile(pub u32);

impl Profile {
    pub const AUTO: Self = Self(sys::LYNX_PROFILE_AUTO);
    pub const CLAY_SHARED16: Self = Self(sys::LYNX_PROFILE_CLAY_SHARED16);
    pub const SHARED16_R6: Self = Self(sys::LYNX_PROFILE_SHARED16_R6);
    pub const FLAT64_R6: Self = Self(sys::LYNX_PROFILE_FLAT64_R6);
    pub const TRANSPOSE_FLAT_T16: Self = Self(sys::LYNX_PROFILE_TRANSPOSE_FLAT_T16);
    pub const LRC_MR_SUMRANK: Self = Self(sys::LYNX_PROFILE_LRC_MR_SUMRANK);
    pub const LRC_MR2_GF8: Self = Self(sys::LYNX_PROFILE_LRC_MR2_GF8);
    pub const LRC_MR3_GF8: Self = Self(sys::LYNX_PROFILE_LRC_MR3_GF8);
}

/// Subpacket storage layout selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout(pub u32);

impl Layout {
    pub const AUTO: Self = Self(sys::LYNX_LAYOUT_AUTO);
    pub const LINEAR: Self = Self(sys::LYNX_LAYOUT_LINEAR);
    pub const SHARED_ROTATE: Self = Self(sys::LYNX_LAYOUT_SHARED_ROTATE);
    pub const CIRCULAR_INTERLEAVED: Self = Self(sys::LYNX_LAYOUT_CIRCULAR_INTERLEAVED);
    pub const DIAGONAL_MDS: Self = Self(sys::LYNX_LAYOUT_DIAGONAL_MDS);
}

#[must_use]
pub const fn lrc_logical_to_ring_slot(k: u32, l: u32, r: u32, logical_node: u32) -> Option<u32> {
    let n = (k as u64) + (l as u64) + (r as u64);
    if l == 0 || r == 0 || k < l || (k % l) != 0 || n > 256 || (logical_node as u64) >= n {
        return None;
    }
    if logical_node < k {
        let g_data = k / l;
        return Some((logical_node % g_data) * l + (logical_node / g_data));
    }
    Some(logical_node)
}

#[must_use]
pub const fn lrc_ring_slot_to_logical(k: u32, l: u32, r: u32, ring_slot: u32) -> Option<u32> {
    let n = (k as u64) + (l as u64) + (r as u64);
    if l == 0 || r == 0 || k < l || (k % l) != 0 || n > 256 || (ring_slot as u64) >= n {
        return None;
    }
    if ring_slot < k {
        let g_data = k / l;
        return Some((ring_slot % l) * g_data + (ring_slot / l));
    }
    Some(ring_slot)
}

#[must_use]
pub const fn flat_t16_logical_to_physical_slot(logical_node: u32, stripe_id: u64) -> Option<u32> {
    if logical_node >= 80 {
        return None;
    }
    if logical_node >= 64 {
        return Some(logical_node);
    }
    let mut a = 1 + (logical_node >> 4);
    let mut s = (stripe_id & 15) as u32;
    let mut p = 0u32;
    let mut bit = 0;
    while bit < 4 {
        if (s & 1) != 0 {
            p ^= a;
        }
        s >>= 1;
        a <<= 1;
        if (a & 16) != 0 {
            a ^= 0x13;
        }
        bit += 1;
    }
    Some((logical_node & 0x30) | ((logical_node & 15) ^ (p & 15)))
}

#[must_use]
pub const fn flat_t16_physical_to_logical_slot(physical_slot: u32, stripe_id: u64) -> Option<u32> {
    flat_t16_logical_to_physical_slot(physical_slot, stripe_id)
}

#[must_use]
pub const fn flat_t16_diagonal_logical_to_physical_sector(
    node: u32,
    total_sectors: u64,
    logical_plane: u32,
    plane_sector: u64,
) -> Option<u64> {
    if node >= 80 || logical_plane >= 16 || total_sectors < 16 || (total_sectors & 15) != 0 {
        return None;
    }
    let l_sec = total_sectors >> 4;
    if plane_sector >= l_sec {
        return None;
    }
    let a = if node < 64 { 1u64 + ((node >> 4) as u64) } else { 0u64 };
    let g = ((node & 15) as u64) ^ (logical_plane as u64);
    let delta = (a * l_sec) / 5;
    let pu = if plane_sector + delta >= l_sec {
        plane_sector + delta - l_sec
    } else {
        plane_sector + delta
    };
    Some(g * l_sec + pu)
}

#[must_use]
pub const fn flat_t16_diagonal_physical_to_logical_sector(
    node: u32,
    total_sectors: u64,
    physical_sector: u64,
) -> Option<(u32, u64)> {
    if node >= 80 || total_sectors < 16 || (total_sectors & 15) != 0 || physical_sector >= total_sectors {
        return None;
    }
    let l_sec = total_sectors >> 4;
    let a = if node < 64 { 1u64 + ((node >> 4) as u64) } else { 0u64 };
    let g = node & 15;
    let slot = (physical_sector / l_sec) as u32;
    let pu = physical_sector % l_sec;
    let delta = (a * l_sec) / 5;
    let sector = if pu >= delta { pu - delta } else { pu + l_sec - delta };
    Some((slot ^ g, sector))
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
    WasmSimd128 = sys::LYNX_ISA_WASM_SIMD128,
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
            sys::LYNX_ISA_WASM_SIMD128 => Self::WasmSimd128,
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
/// Silent-corruption error-correction mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum EcMode {
    BoundedDistance = sys::LYNX_EC_BOUNDED_DISTANCE,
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
    pub const fn to_raw(self) -> sys::lynx_wire_t {
        sys::lynx_wire_t { bytes: self.0 }
    }

    #[must_use]
    pub const fn from_raw(raw: sys::lynx_wire_t) -> Self {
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
        let mut out: sys::lynx_wire_t = unsafe { zeroed() };
        check(unsafe { sys::lynx_wire_pack(hdr, &mut out) })?;
        Ok(Self::from_raw(out))
    }

    pub fn inspect(&self) -> Result<Config> {
        describe_wire(self, Isa::Auto)?;
        let h = self.unpack()?;
        Ok(Config {
            profile: Profile(h.profile.into()),
            layout: Layout(h.layout.into()),
            layout_parameter: h.layout_parameter,
            k: h.k,
            r: h.r,
            l: h.l,
            shard_bytes: h.shard_bytes,
        })
    }
}

const INVALID: Error = Error {
    code: sys::LYNX_INVALID_ARGUMENT,
};
const SIZE: Error = Error {
    code: sys::LYNX_INVALID_SIZE,
};
pub const MAX_RADIUS: u32 = sys::LYNX_EC_MAX_RADIUS;

/// 256-node bitmask.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeMask(pub [u64; 4]);

impl NodeMask {
    #[must_use]
    pub const fn empty() -> Self {
        Self([0; 4])
    }

    pub fn try_from_nodes(nodes: &[u32]) -> Result<Self> {
        let mut mask = Self::empty();
        for &node in nodes {
            mask.insert(node)?;
        }
        Ok(mask)
    }
    pub fn insert(&mut self, node: u32) -> Result<()> {
        if node >= sys::LYNX_MAX_NODES as u32 {
            return Err(INVALID);
        }
        self.0[(node >> 6) as usize] |= 1 << (node & 63);
        Ok(())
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
    pub profile: Profile,
    pub layout: Layout,
    pub layout_parameter: u32,
    pub k: u32,
    pub r: u32,
    pub l: u32,
    pub shard_bytes: u64,
}

impl Config {
    const fn geometry(profile: Profile, k: u32, l: u32, r: u32, shard_bytes: u64) -> Self {
        Self {
            profile,
            layout: Layout::AUTO,
            layout_parameter: 0,
            k,
            r,
            l,
            shard_bytes,
        }
    }
    pub const fn clay4(k: u32, bytes: u64) -> Self {
        Self::geometry(Profile::CLAY_SHARED16, k, 0, 4, bytes)
    }
    pub const fn shared6(k: u32, bytes: u64) -> Self {
        Self::geometry(Profile::SHARED16_R6, k, 0, 6, bytes)
    }
    pub const fn flat6(k: u32, bytes: u64) -> Self {
        Self::geometry(Profile::FLAT64_R6, k, 0, 6, bytes)
    }
    pub const fn wide16(bytes: u64) -> Self {
        Self::geometry(Profile::TRANSPOSE_FLAT_T16, 64, 0, 16, bytes)
    }
    pub const fn wide16_diagonal(bytes: u64) -> Self {
        Self::geometry(Profile::TRANSPOSE_FLAT_T16, 64, 0, 16, bytes).with_layout(Layout::DIAGONAL_MDS)
    }
    pub const fn lrc_mr(k: u32, groups: u32, globals: u32, bytes: u64) -> Self {
        Self::geometry(Profile::LRC_MR_SUMRANK, k, groups, globals, bytes)
    }
    pub const fn lrc_mr2(k: u32, globals: u32, bytes: u64) -> Self {
        Self::geometry(Profile::LRC_MR2_GF8, k, 2, globals, bytes)
    }
    pub const fn lrc_mr3(k: u32, globals: u32, bytes: u64) -> Self {
        Self::geometry(Profile::LRC_MR3_GF8, k, 3, globals, bytes)
    }
    pub const fn auto(k: u32, groups: u32, globals: u32, bytes: u64) -> Self {
        Self::geometry(Profile::AUTO, k, groups, globals, bytes)
    }
    pub fn round_shard_bytes(&self, requested: u64) -> Result<u64> {
        round_shard_bytes(self, requested)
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
        Self {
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
    pub profile: Profile,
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
            profile: Profile(raw.profile),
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

pub use sys::{
    lynx_piece_t as Piece, lynx_plane_extent_t as PlaneExtent, lynx_range_t as Range,
    lynx_source_t as SourceSlot, LYNX_MIN_BYTES as MIN_BYTES, LYNX_MIN_COST as MIN_COST,
    LYNX_MIN_FANOUT as MIN_FANOUT, LYNX_MIN_TIME as MIN_TIME,
    LYNX_REQUIRE_LEAVES as REQUIRE_LEAVES, LYNX_TRUST_INPUTS as TRUST_INPUTS,
};

/// Workload category hint for [`recommend_profile`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum WorkloadKind {
    /// Unspecified workload (geometry-only profile selection).
    #[default]
    Auto = 0,
    /// Immutable object-store stripes (`LYNX_OBJECT`).
    Object = sys::LYNX_OBJECT,
    /// Mutable / frequent partial-update stripes (`LYNX_MUTABLE`).
    Mutable = sys::LYNX_MUTABLE,
    /// Deep-archive wide/high-parity stripes (`LYNX_ARCHIVE`).
    Archive = sys::LYNX_ARCHIVE,
}

/// Safe workload constraints for [`recommend_profile`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Workload {
    pub workload: WorkloadKind,
    pub min_distance: u32,
    pub require_caps: u64,
}

impl Workload {
    #[must_use]
    pub const fn object() -> Self {
        Self {
            workload: WorkloadKind::Object,
            min_distance: 0,
            require_caps: 0,
        }
    }

    #[must_use]
    pub const fn mutable() -> Self {
        Self {
            workload: WorkloadKind::Mutable,
            min_distance: 0,
            require_caps: 0,
        }
    }

    #[must_use]
    pub const fn archive() -> Self {
        Self {
            workload: WorkloadKind::Archive,
            min_distance: 0,
            require_caps: 0,
        }
    }

    #[must_use]
    pub const fn with_min_distance(mut self, min_distance: u32) -> Self {
        self.min_distance = min_distance;
        self
    }

    #[must_use]
    pub const fn with_require_caps(mut self, require_caps: u64) -> Self {
        self.require_caps = require_caps;
        self
    }

    #[must_use]
    pub const fn to_raw(self) -> sys::lynx_workload_t {
        sys::lynx_workload_t {
            workload: self.workload as u32,
            min_distance: self.min_distance,
            require_caps: self.require_caps,
        }
    }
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
    pub exact: Vec<Range>,
    pub map: Vec<Piece>,
    pub wire_hash: Hash,
    pub recipe_hash: Hash,
    pub binding_hash: Hash,
}

/// C integrity scheme identifiers. Range schemes apply to repair via [`LeafAuth`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum IntegrityScheme {
    StripeSha256 = sys::LYNX_STRIPE_SHA256,
    LeafSha256 = sys::LYNX_LEAF_SHA256,
    HelperAndTargetSha256 = sys::LYNX_HELPER_AND_TARGET_SHA256,
}

/// Full-stripe V2 commitment to ordered, index-bound data shard digests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StripeAuth {
    pub stripe_id: u64,
    pub generation: u64,
    pub expected_digest: Hash,
}

impl StripeAuth {
    fn to_raw(self) -> sys::lynx_integrity_t {
        sys::lynx_integrity_t {
            reserved: 0,
            scheme: IntegrityScheme::StripeSha256 as u32,
            stripe_id: self.stripe_id,
            generation: self.generation,
            expected_digest: self.expected_digest.to_raw(),
            leaves: ptr::null(),
            leaf_count: 0,
        }
    }
}

/// Per-range V1 commitment (`LYNX-LEAF-V1`) for authenticated partial repair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Leaf {
    pub generation: u64,
    pub digest: Hash,
}

impl Leaf {
    #[must_use]
    pub const fn new(generation: u64, digest: Hash) -> Self {
        Self { generation, digest }
    }

    fn to_raw(self) -> sys::lynx_leaf_t {
        sys::lynx_leaf_t {
            generation: self.generation,
            digest: self.digest.to_raw(),
        }
    }
}

/// Leaf-range commitment set for authenticated [`Schedule`] repair execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafAuth<'a> {
    pub scheme: IntegrityScheme,
    pub stripe_id: u64,
    pub generation: u64,
    pub leaves: &'a [Leaf],
}

impl<'a> LeafAuth<'a> {
    /// Authenticate reconstructed target output ranges (`LYNX_LEAF_SHA256`).
    #[must_use]
    pub const fn targets(stripe_id: u64, generation: u64, leaves: &'a [Leaf]) -> Self {
        Self {
            scheme: IntegrityScheme::LeafSha256,
            stripe_id,
            generation,
            leaves,
        }
    }

    /// Authenticate exact helper ranges followed by target output ranges (`LYNX_HELPER_AND_TARGET_SHA256`).
    #[must_use]
    pub const fn helpers_and_targets(stripe_id: u64, generation: u64, leaves: &'a [Leaf]) -> Self {
        Self {
            scheme: IntegrityScheme::HelperAndTargetSha256,
            stripe_id,
            generation,
            leaves,
        }
    }
}

const INLINE_LEAVES: usize = 64;

fn with_raw_leaf_auth<R>(
    auth: Option<LeafAuth<'_>>,
    f: impl FnOnce(Option<&sys::lynx_integrity_t>) -> Result<R>,
) -> Result<R> {
    let Some(auth) = auth else {
        return f(None);
    };
    if !matches!(
        auth.scheme,
        IntegrityScheme::LeafSha256 | IntegrityScheme::HelperAndTargetSha256
    ) {
        return Err(INVALID);
    }
    let mut inline = [MaybeUninit::<sys::lynx_leaf_t>::uninit(); INLINE_LEAVES];
    let mut heap = Vec::<sys::lynx_leaf_t>::new();
    let count = auth.leaves.len();
    let leaves_ptr = if count == 0 {
        ptr::null()
    } else if count <= INLINE_LEAVES {
        fill(&mut inline, auth.leaves.iter().copied(), count, |lf| {
            Ok(lf.to_raw())
        })?
    } else {
        heap.try_reserve_exact(count).map_err(|_| Error {
            code: sys::LYNX_OUT_OF_MEMORY,
        })?;
        fill(
            heap.spare_capacity_mut(),
            auth.leaves.iter().copied(),
            count,
            |lf| Ok(lf.to_raw()),
        )?
    };
    let raw = sys::lynx_integrity_t {
        reserved: 0,
        scheme: auth.scheme as u32,
        stripe_id: auth.stripe_id,
        generation: auth.generation,
        expected_digest: sys::lynx_hash_t::default(),
        leaves: leaves_ptr,
        leaf_count: count,
    };
    f(Some(&raw))
}

/// Silent-corruption error report from `locate` / `correct_errors`.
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

/// Return the compiled library ABI version (`0x0002_0000` for v2.0).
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
    check(unsafe { sys::lynx_describe(&raw_cfg, isa as u32, &mut info) })?;
    Ok(PlanInfo::from_raw(info))
}

/// Describe directly from a stored 64-byte wire descriptor.
pub fn describe_wire(wire: &WireDescriptor, isa: Isa) -> Result<PlanInfo> {
    let raw_wire = wire.to_raw();
    let mut info: sys::lynx_info_t = unsafe { zeroed() };
    check(unsafe { sys::lynx_inspect_wire(&raw_wire, isa as u32, &mut info) })?;
    Ok(PlanInfo::from_raw(info))
}

/// Ask Lynx's cold-path recommender to resolve a profile for `requested`.
pub fn recommend_profile(requested: &Config, workload: Option<&Workload>) -> Result<Config> {
    let raw_req = requested.to_raw();
    let raw_wl = workload.map(|w| w.to_raw());
    let wl_ptr = raw_wl
        .as_ref()
        .map_or(ptr::null(), |w| w as *const sys::lynx_workload_t);
    let mut out: sys::lynx_config_t = unsafe { zeroed() };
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
            slice_ptr(old_data).cast(),
            slice_ptr(new_data).cast(),
            slice_mut_ptr(diff).cast(),
            old_data.len(),
        )
    })
}

pub fn round_shard_bytes(cfg: &Config, requested: u64) -> Result<u64> {
    let mut size = 0;
    check(unsafe { sys::lynx_round_shard_bytes(&cfg.to_raw(), requested, &mut size) })?;
    Ok(size)
}
fn slice_ptr<T>(s: &[T]) -> *const T {
    if s.is_empty() {
        ptr::null()
    } else {
        s.as_ptr()
    }
}
fn slice_mut_ptr<T>(s: &mut [T]) -> *mut T {
    if s.is_empty() {
        ptr::null_mut()
    } else {
        s.as_mut_ptr()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RepairRequest {
    pub unavailable: NodeMask,
    pub wanted: NodeMask,
    pub slow: NodeMask,
    pub method: RepairMode,
    pub objective: u32,
    pub trust: u32,
    pub max_helpers: u32,
}
impl RepairRequest {
    pub fn new(unavailable: &[u32], wanted: &[u32]) -> Result<Self> {
        Ok(Self {
            unavailable: NodeMask::try_from_nodes(unavailable)?,
            wanted: NodeMask::try_from_nodes(wanted)?,
            slow: NodeMask::empty(),
            method: RepairMode::Auto,
            objective: 0,
            trust: 0,
            max_helpers: 0,
        })
    }
    fn raw(&self) -> sys::lynx_repair_request_t {
        sys::lynx_repair_request_t {
            unavailable: self.unavailable.to_raw(),
            wanted: self.wanted.to_raw(),
            slow: self.slow.to_raw(),
            method: self.method as u32,
            objective: self.objective,
            trust: self.trust,
            max_helpers: self.max_helpers,
        }
    }
}
#[derive(Debug, Clone, Copy, Default)]
pub enum ReadPolicy {
    #[default]
    Exact,
    Device(u32),
}
impl ReadPolicy {
    pub const fn exact_reads() -> Self {
        Self::Exact
    }
    pub const fn device_reads(sector_bytes: u32) -> Self {
        Self::Device(sector_bytes)
    }
    fn raw(self) -> Result<sys::lynx_io_policy_t> {
        let mut io = sys::lynx_io_policy_t::default();
        if let Self::Device(bytes) = self {
            if !bytes.is_power_of_two() {
                return Err(INVALID);
            }
            io.policy = sys::LYNX_IO_DEVICE;
            io.sector_bytes = bytes;
        }
        Ok(io)
    }
}

pub struct Plan {
    ptr: *mut sys::lynx_plan_t,
    k: usize,
    n: usize,
    shard_bytes: usize,
    workers: u32,
    pool: Option<pool::Pool>,
}
// SAFETY: Lynx plans are immutable, workspaces exclusive, pool dispatch synchronized.
unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}
impl Drop for Plan {
    fn drop(&mut self) {
        unsafe { sys::lynx_plan_destroy(self.ptr) }
    }
}

impl Plan {
    pub fn new(cfg: &Config, isa: Isa) -> Result<Self> {
        let mut plan = Self::empty(cfg)?;
        check(unsafe { sys::lynx_plan_create(&cfg.to_raw(), isa as u32, &mut plan.ptr) })?;
        plan.n = plan.info()?.n as usize;
        Ok(plan)
    }
    pub fn from_wire(wire: &WireDescriptor, isa: Isa) -> Result<Self> {
        let mut plan = Self::empty(&wire.inspect()?)?;
        check(unsafe { sys::lynx_plan_from_wire(&wire.to_raw(), isa as u32, &mut plan.ptr) })?;
        plan.n = plan.info()?.n as usize;
        Ok(plan)
    }
    fn empty(cfg: &Config) -> Result<Self> {
        Ok(Self {
            ptr: ptr::null_mut(),
            k: cfg.k as usize,
            n: 0,
            shard_bytes: usize::try_from(cfg.shard_bytes).map_err(|_| Error {
                code: sys::LYNX_OVERFLOW,
            })?,
            workers: 1,
            pool: None,
        })
    }
    /// Use a persistent pool of 1 to 256 workers, including the calling thread.
    pub fn with_workers(mut self, workers: u32) -> Result<Self> {
        if !(1..=256).contains(&workers) {
            return Err(INVALID);
        }
        self.pool = if workers > 1 {
            Some(pool::Pool::new(workers)?)
        } else {
            None
        };
        self.workers = workers;
        Ok(self)
    }
    pub fn workers(&self) -> u32 {
        self.workers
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
        check(unsafe { sys::lynx_plan_info(self.ptr, &mut raw) })?;
        Ok(PlanInfo::from_raw(raw))
    }

    /// Query per-node topology information.
    pub fn node_info(&self, node_index: u32) -> Result<NodeInfo> {
        let mut raw: sys::lynx_node_info_t = unsafe { zeroed() };
        check(unsafe { sys::lynx_node_info(self.ptr, node_index, &mut raw) })?;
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
    pub fn plane_info(&self, node: u32, logical_plane: u32) -> Result<PlaneExtent> {
        let mut out = PlaneExtent::default();
        check(unsafe { sys::lynx_plane_info(self.ptr, node, logical_plane, &mut out) })?;
        Ok(out)
    }

    fn need(
        &self,
        op: u32,
        schedule: *const sys::lynx_schedule_t,
        ec: Option<&sys::lynx_ec_request_t>,
        count: usize,
    ) -> Result<usize> {
        let mut need = sys::lynx_need_t::default();
        check(unsafe {
            sys::lynx_requirements(
                self.ptr,
                op,
                schedule,
                ec.map_or(ptr::null(), ptr::from_ref),
                self.workers,
                count,
                &mut need,
            )
        })?;
        Ok(need.workspace_bytes)
    }
    fn exec(
        &self,
        ws: &mut Workspace,
        bytes: usize,
        auth: Option<&sys::lynx_integrity_t>,
    ) -> Result<sys::lynx_exec_t> {
        ws.ensure(bytes)?;
        let mut x = sys::lynx_exec_t {
            workers: self.workers,
            workspace: ws.arena.as_rw(),
            auth: auth.map_or(ptr::null(), ptr::from_ref),
            ..Default::default()
        };
        if let Some(pool) = &self.pool {
            pool.bind(&mut x)
        }
        Ok(x)
    }

    pub fn encode<T: AsRef<[u8]>, U: AsMut<[u8]>>(
        &self,
        data: &[T],
        parity: &mut [U],
        ws: &mut Workspace,
    ) -> Result<()> {
        let mut inputs = [MaybeUninit::uninit(); sys::LYNX_MAX_NODES];
        let mut outputs = [MaybeUninit::uninit(); sys::LYNX_MAX_NODES];
        let inputs = fill(&mut inputs, data.iter(), self.k, |s| {
            Ok(slice_ptr(sized(s.as_ref(), self.shard_bytes)?).cast())
        })?;
        let outputs = write_ptrs(&mut outputs, parity, self.n - self.k, self.shard_bytes)?;
        let x = self.exec(
            ws,
            self.need(sys::LYNX_OP_ENCODE, ptr::null(), None, 0)?,
            None,
        )?;
        check(unsafe {
            sys::lynx_encode_shards(
                self.ptr,
                inputs,
                outputs,
                x.workspace.data,
                x.workspace.bytes,
                &x,
            )
        })
    }
    pub fn verify<T: AsRef<[u8]>>(
        &self,
        shards: &[T],
        auth: Option<StripeAuth>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let mut inputs = [MaybeUninit::uninit(); sys::LYNX_MAX_NODES];
        let inputs = fill(&mut inputs, shards.iter(), self.n, |s| {
            Ok(slice_ptr(sized(s.as_ref(), self.shard_bytes)?).cast())
        })?;
        let auth = auth.map(StripeAuth::to_raw);
        let x = self.exec(
            ws,
            self.need(sys::LYNX_OP_VERIFY, ptr::null(), None, self.n)?,
            auth.as_ref(),
        )?;
        check(unsafe {
            sys::lynx_verify_shards(self.ptr, inputs, x.workspace.data, x.workspace.bytes, &x)
        })
    }

    pub fn stripe_digest<T: AsRef<[u8]>>(
        &self,
        data: &[T],
        stripe_id: u64,
        generation: u64,
        ws: &mut Workspace,
    ) -> Result<Hash> {
        let mut bufs = [MaybeUninit::uninit(); sys::LYNX_MAX_NODES];
        let input = read_view(&mut bufs, data, self.k, self.shard_bytes)?;
        let mut out = sys::lynx_hash_t::default();
        let x = self.exec(
            ws,
            self.need(sys::LYNX_OP_DIGEST, ptr::null(), None, self.k)?,
            None,
        )?;
        check(unsafe {
            sys::lynx_digest(
                self.ptr,
                &input,
                stripe_id,
                generation,
                ptr::null(),
                &mut out,
                &x,
            )
        })?;
        Ok(Hash::from_raw(out))
    }

    pub fn leaf_digest(
        &self,
        data: &[u8],
        stripe_id: u64,
        generation: u64,
        leaf: Range,
        ws: &mut Workspace,
    ) -> Result<Hash> {
        let buf = ro(data);
        let input = sys::lynx_in_t {
            buffers: &buf,
            count: 1,
            ..Default::default()
        };
        let mut out = sys::lynx_hash_t::default();
        let x = self.exec(
            ws,
            self.need(sys::LYNX_OP_DIGEST, ptr::null(), None, 1)?,
            None,
        )?;
        check(unsafe {
            sys::lynx_digest(self.ptr, &input, stripe_id, generation, &leaf, &mut out, &x)
        })?;
        Ok(Hash::from_raw(out))
    }

    pub fn locate<T: AsRef<[u8]>>(
        &self,
        mode: EcMode,
        erased: NodeMask,
        error_budget: u32,
        shards: &[T],
        auth: Option<StripeAuth>,
        ws: &mut Workspace,
    ) -> Result<ErrorReport> {
        let ec = sys::lynx_ec_request_t {
            mode: mode as u32,
            erased: erased.to_raw(),
            error_budget,
        };
        let mut bufs = [MaybeUninit::uninit(); sys::LYNX_MAX_NODES];
        let input = read_view(&mut bufs, shards, self.n, self.shard_bytes)?;
        let auth = auth.map(StripeAuth::to_raw);
        let x = self.exec(
            ws,
            self.need(sys::LYNX_OP_LOCATE, ptr::null(), Some(&ec), self.n)?,
            auth.as_ref(),
        )?;
        let mut report = sys::lynx_ec_result_t::default();
        check(unsafe { sys::lynx_locate(self.ptr, &ec, &input, &mut report, &x) })?;
        Ok(report.into())
    }

    pub fn recover_erasures<U: AsMut<[u8]>>(
        &self,
        erased: NodeMask,
        shards: &mut [U],
        ws: &mut Workspace,
    ) -> Result<()> {
        let ec = sys::lynx_ec_request_t {
            erased: erased.to_raw(),
            ..Default::default()
        };
        let mut outputs = [MaybeUninit::uninit(); sys::LYNX_MAX_NODES];
        let outputs = write_ptrs(&mut outputs, shards, self.n, self.shard_bytes)?;
        let x = self.exec(
            ws,
            self.need(sys::LYNX_OP_CORRECT, ptr::null(), Some(&ec), self.n)?,
            None,
        )?;
        check(unsafe {
            sys::lynx_recover_erasures(
                self.ptr,
                ec.erased,
                outputs,
                x.workspace.data,
                x.workspace.bytes,
                &x,
            )
        })
    }

    /// Zero allows erasures only. MAX_RADIUS selects the full bounded-distance radius.
    pub fn correct_errors<U: AsMut<[u8]>>(
        &self,
        mode: EcMode,
        erased: NodeMask,
        error_budget: u32,
        shards: &mut [U],
        auth: Option<StripeAuth>,
        ws: &mut Workspace,
    ) -> Result<ErrorReport> {
        let ec = sys::lynx_ec_request_t {
            mode: mode as u32,
            erased: erased.to_raw(),
            error_budget,
        };
        let mut outputs = [MaybeUninit::uninit(); sys::LYNX_MAX_NODES];
        let outputs = write_ptrs(&mut outputs, shards, self.n, self.shard_bytes)?;
        let auth = auth.map(StripeAuth::to_raw);
        let x = self.exec(
            ws,
            self.need(sys::LYNX_OP_CORRECT, ptr::null(), Some(&ec), self.n)?,
            auth.as_ref(),
        )?;
        let mut report = sys::lynx_ec_result_t::default();
        check(unsafe {
            sys::lynx_correct_errors(
                self.ptr,
                &ec,
                outputs,
                x.workspace.data,
                x.workspace.bytes,
                &mut report,
                &x,
            )
        })?;
        Ok(report.into())
    }

    pub fn prepare_repair(
        &self,
        request: &RepairRequest,
        policy: ReadPolicy,
    ) -> Result<Schedule<'_>> {
        let mut handle = ScheduleHandle::default();
        check(unsafe {
            sys::lynx_schedule_create(self.ptr, &request.raw(), &policy.raw()?, &mut handle.ptr)
        })?;
        Schedule::new(self, handle)
    }
}

fn sized(s: &[u8], size: usize) -> Result<&[u8]> {
    if s.len() != size {
        return Err(SIZE);
    }
    Ok(s)
}

// The caller keeps both the table and backing slices alive through the synchronous
// call. The C API reads only the initialized prefix of each table.
fn fill<I: ExactSizeIterator, T>(
    table: &mut [MaybeUninit<T>],
    items: I,
    count: usize,
    mut convert: impl FnMut(I::Item) -> Result<T>,
) -> Result<*const T> {
    if items.len() != count || table.len() < count {
        return Err(SIZE);
    }
    for (dst, s) in table.iter_mut().zip(items) {
        dst.write(convert(s)?);
    }
    Ok(slice_ptr(&table[..count]).cast())
}
fn write_ptrs<U: AsMut<[u8]>>(
    table: &mut [MaybeUninit<*mut c_void>],
    shards: &mut [U],
    n: usize,
    size: usize,
) -> Result<*const *mut c_void> {
    fill(table, shards.iter_mut(), n, |s| {
        let b = s.as_mut();
        if b.len() != size {
            return Err(SIZE);
        }
        Ok(slice_mut_ptr(b).cast())
    })
}
fn ro(b: &[u8]) -> sys::lynx_ro_t {
    sys::lynx_ro_t {
        data: slice_ptr(b).cast(),
        bytes: b.len(),
    }
}
fn read_view<T: AsRef<[u8]>>(
    table: &mut [MaybeUninit<sys::lynx_ro_t>],
    shards: &[T],
    count: usize,
    size: usize,
) -> Result<sys::lynx_in_t> {
    let buffers = fill(table, shards.iter(), count, |s| {
        Ok(ro(sized(s.as_ref(), size)?))
    })?;
    Ok(sys::lynx_in_t {
        buffers,
        count,
        ..Default::default()
    })
}
impl From<sys::lynx_ec_result_t> for ErrorReport {
    fn from(r: sys::lynx_ec_result_t) -> Self {
        Self {
            mode: r.mode,
            errors: r.errors,
            erasures: r.erasures,
            rank: r.rank,
            authenticated: r.authenticated != 0,
            error_nodes: NodeMask::from_raw(r.error_nodes),
            erased_nodes: NodeMask::from_raw(r.erased_nodes),
        }
    }
}

// Keep placement storage attached even if introspection fails during construction.
// Drop runs before Rust releases the fields.
struct ScheduleHandle {
    ptr: *mut sys::lynx_schedule_t,
    storage: Option<AlignedArena>,
}
impl Default for ScheduleHandle {
    fn default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            storage: None,
        }
    }
}
impl Drop for ScheduleHandle {
    fn drop(&mut self) {
        unsafe { sys::lynx_schedule_destroy(self.ptr) }
    }
}

// Eight disjoint plane runs per helper on an unsplit 80-node Flat-T16 stripe.
const INLINE_SOURCES: usize = 80 * 8;
const INLINE_OUTPUTS: usize = sys::LYNX_MAX_NODES;

// Keep the two stack arrays (10 KiB and 4 KiB) out of each other's frames
// and off the native repair call chain. Only the initialized prefixes are
// copied into the reserved tail of the caller's workspace.
#[inline(never)]
fn repair_table<const N: usize, T: Copy, I: ExactSizeIterator>(
    items: I,
    tail: &mut [MaybeUninit<T>],
    heap: &mut Vec<T>,
    convert: impl FnMut(I::Item) -> Result<T>,
) -> Result<*const T> {
    let count = items.len();
    if count > N {
        heap.try_reserve_exact(count).map_err(|_| Error {
            code: sys::LYNX_OUT_OF_MEMORY,
        })?;
        return fill(heap.spare_capacity_mut(), items, count, convert);
    }
    let mut table = [MaybeUninit::uninit(); N];
    fill(&mut table, items, count, convert)?;
    tail.copy_from_slice(&table[..count]);
    Ok(slice_ptr(tail).cast())
}

pub struct Schedule<'a> {
    plan: &'a Plan,
    handle: ScheduleHandle,
    info: IoInfo,
    trust: u32,
    binding: sys::lynx_hash_t,
    engine_bytes: usize,
    workspace_bytes: usize,
}
// SAFETY: All metadata is immutable. Each execution has an exclusive workspace.
unsafe impl Send for Schedule<'_> {}
unsafe impl Sync for Schedule<'_> {}

impl<'a> Schedule<'a> {
    fn new(plan: &'a Plan, handle: ScheduleHandle) -> Result<Self> {
        let mut i = sys::lynx_schedule_info_t::default();
        check(unsafe { sys::lynx_schedule_info(handle.ptr, &mut i) })?;
        let engine_bytes = plan.need(sys::LYNX_OP_REPAIR, handle.ptr, None, 0)?;
        let tables = i.source_count.min(INLINE_SOURCES) * size_of::<sys::lynx_ro_t>()
            + i.output_count.min(INLINE_OUTPUTS) * size_of::<sys::lynx_rw_t>();
        let workspace_bytes = engine_bytes.checked_add(tables).ok_or(Error {
            code: sys::LYNX_OVERFLOW,
        })?;
        // SAFETY: The handle owns these arrays for at least the duration of the copies.
        unsafe fn copy<T: Copy>(p: *const T, n: usize) -> Vec<T> {
            if n == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
            }
        }
        let info = unsafe {
            IoInfo {
                op: i.op,
                method: i.method,
                helper_count: i.helper_count,
                read_count: i.read_count,
                helpers: NodeMask::from_raw(i.helpers),
                logical_bytes: i.logical_bytes,
                physical_bytes: i.physical_bytes,
                overread_bytes: i.overread_bytes,
                output_bytes: i.output_bytes,
                sources: copy(i.sources, i.source_count),
                outputs: copy(i.outputs, i.output_count),
                exact: copy(i.exact, i.exact_count),
                map: copy(i.map, i.map_count),
                wire_hash: Hash::from_raw(i.wire_hash),
                recipe_hash: Hash::from_raw(i.recipe_hash),
                binding_hash: Hash::from_raw(i.binding_hash),
            }
        };
        Ok(Self {
            plan,
            handle,
            info,
            trust: i.trust,
            binding: i.binding_hash,
            engine_bytes,
            workspace_bytes,
        })
    }

    pub fn io_info(&self) -> &IoInfo {
        &self.info
    }
    pub fn sources(&self) -> &[SourceSlot] {
        &self.info.sources
    }
    pub fn outputs(&self) -> &[Range] {
        &self.info.outputs
    }
    pub fn exact(&self) -> &[Range] {
        &self.info.exact
    }
    pub fn trust(&self) -> u32 {
        self.trust
    }
    /// Logical recipe hash. Rebinding can change the physical binding hash.
    pub fn recipe(&self) -> Hash {
        self.info.recipe_hash
    }
    pub fn logical_bytes(&self) -> u64 {
        self.info.logical_bytes
    }
    pub fn physical_bytes(&self) -> u64 {
        self.info.physical_bytes
    }
    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }

    pub fn rebind_io(&self, policy: ReadPolicy) -> Result<Self> {
        let io = policy.raw()?;
        let mut sizes = sys::lynx_repair_sizes_t::default();
        check(unsafe { sys::lynx_rebind_sizes(self.plan.ptr, self.handle.ptr, &io, &mut sizes) })?;
        let storage = AlignedArena::new(sizes.storage_bytes)?;
        let scratch = AlignedArena::new(sizes.scratch_bytes)?;
        let mut handle = ScheduleHandle::default();
        check(unsafe {
            sys::lynx_rebind_io(
                self.plan.ptr,
                self.handle.ptr,
                &io,
                storage.ptr,
                storage.len,
                scratch.ptr,
                scratch.len,
                &mut handle.ptr,
            )
        })?;
        handle.storage = Some(storage);
        Self::new(self.plan, handle)
    }

    pub fn repair_into<T: AsRef<[u8]>, U: AsMut<[u8]>>(
        &self,
        sources: &[T],
        outputs: &mut [U],
        ws: &mut Workspace,
    ) -> Result<()> {
        self.repair_into_authenticated(sources, outputs, None, ws)
    }

    pub fn repair_into_authenticated<T: AsRef<[u8]>, U: AsMut<[u8]>>(
        &self,
        sources: &[T],
        outputs: &mut [U],
        auth: Option<LeafAuth<'_>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        if sources.len() != self.sources().len() {
            return Err(SIZE);
        }
        self.repair(
            |i, s| sized(sources[i].as_ref(), usize::try_from(s.len).map_err(|_| SIZE)?),
            outputs,
            auth,
            ws,
        )
    }

    /// Select scheduled source extents from whole shards, ignoring missing nodes.
    pub fn repair_shards<T: AsRef<[u8]>, U: AsMut<[u8]>>(
        &self,
        shards: &[T],
        outputs: &mut [U],
        ws: &mut Workspace,
    ) -> Result<()> {
        self.repair_shards_authenticated(shards, outputs, None, ws)
    }

    pub fn repair_shards_authenticated<T: AsRef<[u8]>, U: AsMut<[u8]>>(
        &self,
        shards: &[T],
        outputs: &mut [U],
        auth: Option<LeafAuth<'_>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        if shards.len() != self.plan.n {
            return Err(SIZE);
        }
        self.repair(
            |_, s| {
                let idx = usize::try_from(s.node).map_err(|_| SIZE)?;
                let shard = shards.get(idx).ok_or(SIZE)?;
                let b = sized(shard.as_ref(), self.plan.shard_bytes)?;
                let off = usize::try_from(s.off).map_err(|_| SIZE)?;
                let end = s
                    .off
                    .checked_add(s.len)
                    .and_then(|e| usize::try_from(e).ok())
                    .ok_or(SIZE)?;
                b.get(off..end).ok_or(SIZE)
            },
            outputs,
            auth,
            ws,
        )
    }

    fn repair<'b, U: AsMut<[u8]>>(
        &self,
        source: impl Fn(usize, &SourceSlot) -> Result<&'b [u8]>,
        outputs: &mut [U],
        auth: Option<LeafAuth<'_>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let count = self.sources().len();
        if outputs.len() != self.outputs().len() {
            return Err(SIZE);
        }
        with_raw_leaf_auth(auth, |raw_auth| {
            let mut x = self.plan.exec(ws, self.workspace_bytes, raw_auth)?;
            x.workspace.bytes = self.engine_bytes;
            // SAFETY: new() reserved these disjoint tables past the 64-byte
            // aligned native workspace. ws is exclusive through the synchronous call.
            let (src, dst) = unsafe {
                let base = x
                    .workspace
                    .data
                    .byte_add(self.engine_bytes)
                    .cast::<MaybeUninit<sys::lynx_ro_t>>();
                let n = count.min(INLINE_SOURCES);
                (
                    std::slice::from_raw_parts_mut(base, n),
                    std::slice::from_raw_parts_mut(
                        base.add(n).cast(),
                        outputs.len().min(INLINE_OUTPUTS),
                    ),
                )
            };
            let mut extra_inputs = Vec::new();
            let mut extra_outputs = Vec::new();
            let inputs = repair_table::<INLINE_SOURCES, _, _>(
                self.sources().iter().enumerate(),
                src,
                &mut extra_inputs,
                |(i, s)| Ok(ro(source(i, s)?)),
            )?;
            let dests = repair_table::<INLINE_OUTPUTS, _, _>(
                outputs.iter_mut().enumerate(),
                dst,
                &mut extra_outputs,
                |(i, out)| {
                    let b = out.as_mut();
                    if usize::try_from(self.outputs()[i].len).ok() != Some(b.len()) {
                        return Err(SIZE);
                    }
                    Ok(sys::lynx_rw_t {
                        data: slice_mut_ptr(b).cast(),
                        bytes: b.len(),
                    })
                },
            )?;
            let input = sys::lynx_in_t {
                space: sys::LYNX_SOURCE_SLOTS,
                binding: &self.binding,
                buffers: inputs,
                count,
                ..Default::default()
            };
            let output = sys::lynx_out_t {
                buffers: dests,
                count: outputs.len(),
                ..Default::default()
            };
            check(unsafe {
                sys::lynx_repair_from_slices(self.plan.ptr, self.handle.ptr, &input, &output, &x)
            })
        })
    }

    pub fn repair_flat(
        &self,
        src: &[u8],
        input: &[Piece],
        dst: &mut [u8],
        output: &[Piece],
        ws: &mut Workspace,
    ) -> Result<()> {
        self.repair_flat_authenticated(src, input, dst, output, None, ws)
    }

    pub fn repair_flat_authenticated(
        &self,
        src: &[u8],
        input: &[Piece],
        dst: &mut [u8],
        output: &[Piece],
        auth: Option<LeafAuth<'_>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let io = sys::lynx_flat_io_t {
            space: sys::LYNX_SOURCE_SLOTS,
            binding: &self.binding,
            src_data: slice_ptr(src).cast(),
            src_bytes: src.len(),
            input_pieces: slice_ptr(input),
            input_piece_count: input.len(),
            dst_data: slice_mut_ptr(dst).cast(),
            dst_bytes: dst.len(),
            output_pieces: slice_ptr(output),
            output_piece_count: output.len(),
            ..Default::default()
        };
        let bytes = self.plan.need(
            sys::LYNX_OP_REPAIR,
            self.handle.ptr,
            None,
            2 + input.len() + output.len(),
        )?;
        with_raw_leaf_auth(auth, |raw_auth| {
            let x = self.plan.exec(ws, bytes, raw_auth)?;
            check(unsafe {
                sys::lynx_repair_flat(
                    self.plan.ptr,
                    self.handle.ptr,
                    &io,
                    x.workspace.data,
                    x.workspace.bytes,
                    &x,
                )
            })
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
            .prepare_repair(
                &RepairRequest::new(&[single_missing], &[single_missing]).unwrap(),
                ReadPolicy::Exact,
            )
            .unwrap_or_else(|e| panic!("{name}: prepare_repair single: {e}"));
        let io1 = sched1.io_info();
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
        sched1
            .repair_shards(&shards, &mut recovered, &mut ws)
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
        sched1
            .repair_flat(&flat_src, &in_pcs, &mut flat_dst, &out_pcs, &mut ws)
            .unwrap_or_else(|e| panic!("{name}: repair_flat: {e}"));
        assert_eq!(
            flat_dst, shards[single_missing as usize],
            "{name}: repair_flat mismatch"
        );

        // 2. Multi-erasure repair check.
        let sched_m = plan
            .prepare_repair(
                &RepairRequest::new(multi_missing, multi_missing).unwrap(),
                ReadPolicy::Exact,
            )
            .unwrap_or_else(|e| panic!("{name}: prepare_repair multi: {e}"));
        let mut rec_m: Vec<Vec<u8>> = (0..multi_missing.len()).map(|_| vec![0xAAu8; s]).collect();
        sched_m
            .repair_shards(&shards, &mut rec_m, &mut ws)
            .unwrap_or_else(|e| panic!("{name}: repair_shards multi: {e}"));
        for (idx, &node) in multi_missing.iter().enumerate() {
            assert_eq!(
                rec_m[idx], shards[node as usize],
                "{name}: multi repair mismatch at node {node}"
            );
        }

        // 3. 1-bit silent corruption locate + transactional correct (when supported).
        if let Some(bad_node) = test_ec_corrupt_node {
            if (info.caps & sys::LYNX_CAP_BDD) != 0 {
                let mut corrupted = shards.clone();
                corrupted[bad_node as usize][77] ^= 0x80;
                assert!(plan.verify(&corrupted, Some(auth), &mut ws).is_err());

                let loc = plan
                    .locate(
                        EcMode::BoundedDistance,
                        NodeMask::empty(),
                        MAX_RADIUS,
                        &corrupted,
                        Some(auth),
                        &mut ws,
                    )
                    .unwrap_or_else(|e| panic!("{name}: locate: {e}"));
                assert_eq!(loc.errors, 1);
                assert!(loc.error_nodes.contains(bad_node));
                assert!(loc.authenticated);

                let cor = plan
                    .correct_errors(
                        EcMode::BoundedDistance,
                        NodeMask::empty(),
                        MAX_RADIUS,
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
    fn stripe_v2_vector() {
        let plan = Plan::new(&Config::clay4(6, 1024), Isa::Auto).unwrap();
        let data: Vec<_> = (0..6u8).map(|i| vec![i; 1024]).collect();
        let digest = plan
            .stripe_digest(&data, 42, 7, &mut Workspace::new())
            .unwrap();
        assert_eq!(
            digest.0,
            [
                0xd2, 0x25, 0x42, 0x79, 0x8f, 0xb2, 0x0b, 0x8f, 0x3f, 0x99, 0x23, 0x68, 0xa3, 0xcd,
                0xb8, 0xcd, 0xd4, 0x1a, 0x9b, 0xe5, 0x9c, 0xab, 0x5f, 0x33, 0x1c, 0xa5, 0x27, 0x27,
                0xc0, 0x19, 0x01, 0xf2,
            ]
        );
        assert_eq!(sys::LYNX_STRIPE_DIGEST_DOMAIN, b"LYNX-STRIPE-V2");
        assert_eq!(sys::LYNX_SHARD_DIGEST_DOMAIN, b"LYNX-SHARD-V2");
        assert_eq!(IntegrityScheme::HelperAndTargetSha256 as u32, 3);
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
        let bad = Config::clay4(0, 4096);
        let err = Plan::new(&bad, Isa::Auto).err().expect("expected error");
        assert_ne!(err.code(), sys::LYNX_SUCCESS);
        assert!(!err.name().is_empty());
    }

    #[test]
    fn winner_clay101_shared16_10_4() {
        run_winner_roundtrip(
            "Clay101 Shared16 10+4",
            Config::clay4(10, 65536),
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
            Config::shared6(10, 65536),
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
                Config::shared6(10, sb),
                0,
                &[1, 10],
                true,
                None,
            );
        }
        for &sb in &[4608u64, 5120, 6144, 33280, 65024, 66048] {
            run_winner_roundtrip(
                "Flat64-r6 non-4K",
                Config::flat6(10, sb),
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
            Config::flat6(10, 32768),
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
            Config::wide16(65536),
            0,
            &[0, 17, 45, 70],
            true,
            None,
        );
    }

    #[test]
    fn wide16_many_sources() {
        let e5 = &[0, 2, 4, 6, 8][..];
        let e8 = &[0, 2, 4, 6, 8, 10, 12, 14][..];
        let e9 = &[0, 1, 3, 5, 7, 9, 11, 13, 15][..];
        for (size, missing, policy, count) in [
            (65536, e5, ReadPolicy::Exact, 295),
            (65536, e8, ReadPolicy::Exact, 352),
            (1 << 20, e9, ReadPolicy::Device(4096), 316),
        ] {
            let plan = Plan::new(&Config::wide16(size), Isa::Auto).unwrap();
            let mut shards: Vec<_> = (0..80)
                .map(|i| fill_pattern(i + 1, size as usize))
                .collect();
            let (data, parity) = shards.split_at_mut(64);
            plan.encode(data, parity, &mut Workspace::new()).unwrap();
            let req = RepairRequest::new(missing, missing).unwrap();
            let check_repair = |schedule: Schedule<'_>, expected: usize| {
                assert_eq!(schedule.sources().len(), expected);
                assert_eq!(schedule.outputs().len(), missing.len());
                let src: Vec<_> = schedule
                    .sources()
                    .iter()
                    .map(|r| &shards[r.node as usize][r.off as usize..(r.off + r.len) as usize])
                    .collect();
                let mut available: Vec<_> = shards.iter().map(Vec::as_slice).collect();
                for &node in missing {
                    available[node as usize] = &[];
                }
                let mut dst = vec![vec![0u8; size as usize]; missing.len()];
                let mut ws = Workspace::with_capacity(schedule.workspace_bytes()).unwrap();
                for whole in [true, false] {
                    if whole {
                        schedule
                            .repair_shards(&available, &mut dst, &mut ws)
                            .unwrap();
                    } else {
                        schedule.repair_into(&src, &mut dst, &mut ws).unwrap();
                    }
                    for (bytes, &node) in dst.iter_mut().zip(missing) {
                        assert!(
                            bytes == &shards[node as usize],
                            "wrong node {node} with {expected} sources"
                        );
                        bytes.fill(0);
                    }
                }
            };
            check_repair(plan.prepare_repair(&req, policy).unwrap(), count);
            if missing == e8 {
                // Per-region transfer limits are exposed through the raw API.
                // Splitting 52 shards of reads at 4 KiB forces the Vec path.
                let regions: Vec<_> = (0..80)
                    .map(|node| sys::lynx_region_t {
                        node,
                        device: node,
                        offset_align: 1,
                        mem_align: 1,
                        len: size,
                        hi: size,
                        max_transfer: 4096,
                        ..Default::default()
                    })
                    .collect();
                let io = sys::lynx_io_policy_t {
                    regions: regions.as_ptr(),
                    region_count: regions.len(),
                    ..Default::default()
                };
                let mut handle = ScheduleHandle::default();
                check(unsafe {
                    sys::lynx_schedule_create(plan.ptr, &req.raw(), &io, &mut handle.ptr)
                })
                .unwrap();
                check_repair(Schedule::new(&plan, handle).unwrap(), 832);
            }
        }
    }

    #[test]
    fn winner_lrc300_mr_sumrank_12_2_2() {
        run_winner_roundtrip(
            "LRC300 MR-SumRank (12,2,2)",
            Config::lrc_mr(12, 2, 2, 4096),
            0,
            &[1, 8, 14],
            true,
            Some(3),
        );
    }

    #[test]
    fn winner_lrc311_and_lrc312_mr_gf8() {
        run_winner_roundtrip(
            "LRC311 MR2-GF8 (20,2,3)",
            Config::lrc_mr2(20, 3, 4096).with_layout(Layout::CIRCULAR_INTERLEAVED),
            0,
            &[0, 1, 2, 10, 11],
            true,
            Some(4),
        );
        run_winner_roundtrip(
            "LRC312 MR3-GF8 (21,3,3)",
            Config::lrc_mr3(21, 3, 4096),
            0,
            &[0, 1, 7, 8, 14, 15],
            true,
            Some(5),
        );
        for i in 0..25 {
            let slot = lrc_logical_to_ring_slot(20, 2, 3, i).unwrap();
            assert_eq!(lrc_ring_slot_to_logical(20, 2, 3, slot), Some(i));
        }
        for i in 0..80 {
            let slot = flat_t16_logical_to_physical_slot(i, 11).unwrap();
            assert_eq!(flat_t16_physical_to_logical_slot(slot, 11), Some(i));
        }
    }

    #[test]
    fn diagonal_mds_bijection_and_wide16_repair() {
        for l in [1u64, 4, 16] {
            let tot = 16 * l;
            for nd in [0u32, 7, 23, 63, 64, 79] {
                for t in 0..16u32 {
                    for u in 0..l {
                        let ps = flat_t16_diagonal_logical_to_physical_sector(nd, tot, t, u).unwrap();
                        assert_eq!(
                            flat_t16_diagonal_physical_to_logical_sector(nd, tot, ps),
                            Some((t, u))
                        );
                    }
                }
            }
        }
        assert_eq!(flat_t16_diagonal_logical_to_physical_sector(80, 64, 0, 0), None);
        assert_eq!(flat_t16_diagonal_physical_to_logical_sector(0, 64, 64), None);

        let size = 65536usize;
        let plan = Plan::new(&Config::wide16_diagonal(size as u64), Isa::Auto).unwrap();
        let mut shards: Vec<_> = (0..80).map(|i| fill_pattern(i + 1, size)).collect();
        let (data, parity) = shards.split_at_mut(64);
        let data_refs: Vec<&[u8]> = data.iter().map(|s| s.as_slice()).collect();
        let mut par_refs: Vec<&mut [u8]> = parity.iter_mut().map(|s| s.as_mut_slice()).collect();
        let mut ws = Workspace::new();
        plan.encode(&data_refs, &mut par_refs, &mut ws).unwrap();

        let all_refs: Vec<&[u8]> = shards.iter().map(|s| s.as_slice()).collect();
        plan.verify(&all_refs, None, &mut ws).unwrap();

        let req = RepairRequest::new(&[13], &[13]).unwrap();
        let sched = plan.prepare_repair(&req, ReadPolicy::Device(4096)).unwrap();
        assert_eq!(sched.logical_bytes(), ((139 * size) / 16) as u64);
        assert_eq!(sched.sources().len(), 79);
        let mut recovered = vec![vec![0u8; size]];
        sched.repair_shards(&all_refs, &mut recovered, &mut ws).unwrap();
        assert_eq!(recovered[0], shards[13]);
    }

    #[test]
    fn p0_r2_2_truncated_and_empty_helpers_rejected() {
        let cfgs = [Config::shared6(10, 6144), Config::flat6(10, 6144)];
        let loss_cases: [&[u32]; 3] = [&[0], &[0, 5], &[0, 1, 2, 5, 10, 13]];
        for cfg in &cfgs {
            let plan = Plan::new(cfg, Isa::Auto).unwrap();
            let k = plan.data_shards();
            let n = plan.total_shards();
            let sb = plan.shard_bytes();
            let mut shards: Vec<Vec<u8>> = (0..n)
                .map(|i| {
                    if i < k {
                        fill_pattern(i + 3, sb)
                    } else {
                        vec![0u8; sb]
                    }
                })
                .collect();
            let mut ws = Workspace::new();
            {
                let (d, p) = shards.split_at_mut(k);
                plan.encode(d, p, &mut ws).unwrap();
            }

            for erased in &loss_cases {
                let sched = plan
                    .prepare_repair(
                        &RepairRequest::new(erased, erased).unwrap(),
                        ReadPolicy::Exact,
                    )
                    .unwrap();
                let info = sched.io_info();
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
                    let mut outputs: Vec<Vec<u8>> =
                        (0..erased.len()).map(|_| vec![0xA5u8; sb]).collect();
                    let err = sched
                        .repair_shards(&bad, &mut outputs, &mut ws)
                        .expect_err("expected LYNX_INVALID_SIZE on malformed participating helper");
                    assert_eq!(err.code(), sys::LYNX_INVALID_SIZE);
                    for out in &outputs {
                        assert!(
                            out.iter().all(|&b| b == 0xA5u8),
                            "outputs mutated on helper validation error"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn p0_r2_2_sector_4096_rounded_tail_positive() {
        let cfgs = [
            Config::shared6(10, 6144),
            Config::flat6(10, 4608),
            Config::flat6(10, 6144),
        ];
        let loss_cases: [&[u32]; 2] = [&[0], &[0, 1]];
        for cfg in &cfgs {
            let plan = Plan::new(cfg, Isa::Auto).unwrap();
            let k = plan.data_shards();
            let n = plan.total_shards();
            let sb = plan.shard_bytes();
            let mut shards: Vec<Vec<u8>> = (0..n)
                .map(|i| {
                    if i < k {
                        fill_pattern(i + 29, sb)
                    } else {
                        vec![0u8; sb]
                    }
                })
                .collect();
            let mut ws = Workspace::new();
            {
                let (d, p) = shards.split_at_mut(k);
                plan.encode(d, p, &mut ws).unwrap();
            }

            for erased in &loss_cases {
                let sched = plan
                    .prepare_repair(
                        &RepairRequest::new(erased, erased).unwrap(),
                        ReadPolicy::Device(4096),
                    )
                    .unwrap();
                let info = sched.io_info();
                assert!(
                    info.sources.iter().all(|s| (s.off + s.len) as usize <= sb
                        && s.off % (sb & sb.wrapping_neg()).min(4096) as u64 == 0),
                    "expected sector_bytes=4096 schedule to stay inside shard_bytes={sb}"
                );
                let mut partial = shards.clone();
                for &e in *erased {
                    partial[e as usize].clear();
                }
                let mut outputs: Vec<Vec<u8>> =
                    (0..erased.len()).map(|_| vec![0xEEu8; sb]).collect();
                sched
                    .repair_shards(&partial, &mut outputs, &mut ws)
                    .unwrap();
                for (idx, &e) in erased.iter().enumerate() {
                    assert_eq!(outputs[idx], shards[e as usize]);
                }
            }
        }
    }

    #[test]
    fn invalid_nodes_and_empty_slices() {
        for node in [300, u32::MAX] {
            assert_eq!(NodeMask::try_from_nodes(&[0, node]), Err(INVALID));
            assert_eq!(RepairRequest::new(&[0, node], &[0]).unwrap_err(), INVALID);
        }
        assert!(slice_ptr::<Piece>(&[]).is_null());
        assert!(slice_mut_ptr::<u8>(&mut []).is_null());
        xor_diff(&[], &[], &mut []).unwrap();
        let plan = Plan::new(&Config::lrc_mr(12, 2, 2, 64), Isa::Auto).unwrap();
        let mut ws = Workspace::new();
        let schedule = plan
            .prepare_repair(&RepairRequest::new(&[0], &[0]).unwrap(), ReadPolicy::Exact)
            .unwrap();
        assert!(schedule
            .repair_flat(&[], &[], &mut [], &[], &mut ws)
            .is_err());
        assert!(plan
            .encode::<Vec<u8>, Vec<u8>>(&[], &mut [], &mut ws)
            .is_err());
    }
    #[test]
    fn exact_reads_and_rebind() {
        let cfg = Config::lrc_mr(12, 2, 2, 64);
        assert_eq!(cfg.round_shard_bytes(63).unwrap(), 64);
        let plan = Plan::new(&cfg, Isa::Auto).unwrap();
        assert_eq!(plan.plane_info(0, 0).unwrap().length, 64);
        let schedule = plan
            .prepare_repair(&RepairRequest::new(&[0], &[0]).unwrap(), ReadPolicy::Exact)
            .unwrap();
        assert_eq!(
            (schedule.logical_bytes(), schedule.physical_bytes()),
            (384, 384)
        );
        let rebound = schedule.rebind_io(ReadPolicy::Device(4096)).unwrap();
        assert_eq!(rebound.recipe(), schedule.recipe());
        assert!(schedule.rebind_io(ReadPolicy::Device(0)).is_err());
        let mut ws = Workspace::new();
        let mut shards = vec![vec![0; 64]; 16];
        shards[0].fill(3);
        let (d, p) = shards.split_at_mut(12);
        plan.encode(d, p, &mut ws).unwrap();
        for s in [&schedule, &rebound] {
            let src: Vec<_> = s
                .sources()
                .iter()
                .map(|r| &shards[r.node as usize])
                .collect();
            let mut out = [[0u8; 64]];
            s.repair_into(&src, &mut out, &mut ws).unwrap();
            assert_eq!(out[0].as_slice(), shards[0]);
        }
    }
    #[test]
    fn rebind_changes_only_physical_reads() {
        let plan = Plan::new(&Config::shared6(10, 4096), Isa::Auto).unwrap();
        let req = RepairRequest::new(&[0], &[0]).unwrap();
        let exact = plan.prepare_repair(&req, ReadPolicy::Exact).unwrap();
        let device = exact.rebind_io(ReadPolicy::Device(4096)).unwrap();
        assert_eq!(exact.logical_bytes(), exact.physical_bytes());
        assert!(device.physical_bytes() > exact.physical_bytes());
        assert_eq!(device.logical_bytes(), exact.logical_bytes());
        assert_eq!(device.recipe(), exact.recipe());
        assert_ne!(device.io_info().binding_hash, exact.io_info().binding_hash);
        assert!(device
            .sources()
            .iter()
            .all(|s| s.off % 4096 == 0 && s.len % 4096 == 0));
    }

    #[test]
    fn workers_and_error_budget() {
        let cfg = Config::shared6(10, 262144);
        let serial = Plan::new(&cfg, Isa::Auto).unwrap();
        let mt = Plan::from_wire(&serial.info().unwrap().wire, Isa::Auto)
            .unwrap()
            .with_workers(4)
            .unwrap();
        let mut ws = Workspace::new();
        let mut shards: Vec<_> = (0..16).map(|i| fill_pattern(i, 262144)).collect();
        let (d, p) = shards.split_at_mut(10);
        serial.encode(d, p, &mut ws).unwrap();
        let mut got = vec![vec![0; 262144]; 6];
        mt.encode(d, &mut got, &mut ws).unwrap();
        assert_eq!(p, got);
        mt.verify(&shards, None, &mut ws).unwrap();
        let req = RepairRequest::new(&[0], &[0]).unwrap();
        let sched = mt.prepare_repair(&req, ReadPolicy::Exact).unwrap();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let mut local = Workspace::new();
                    let mut out = vec![vec![0; mt.shard_bytes()]];
                    sched.repair_shards(&shards, &mut out, &mut local).unwrap();
                    assert_eq!(out[0], shards[0]);
                });
            }
        });
        let expected = shards.clone();
        shards[0].fill(0);
        mt.recover_erasures(
            NodeMask::try_from_nodes(&[0]).unwrap(),
            &mut shards,
            &mut ws,
        )
        .unwrap();
        assert_eq!(shards, expected);
        shards[1][7] ^= 1;
        assert!(mt
            .correct_errors(
                EcMode::BoundedDistance,
                NodeMask::empty(),
                0,
                &mut shards,
                None,
                &mut ws
            )
            .is_err());
        mt.correct_errors(
            EcMode::BoundedDistance,
            NodeMask::empty(),
            MAX_RADIUS,
            &mut shards,
            None,
            &mut ws,
        )
        .unwrap();
        assert_eq!(shards, expected);
    }

    #[test]
    fn isa_wasm_simd128_constants_and_large_lrc_plan() {
        assert_eq!(sys::LYNX_MAX_WORKERS, 256);
        assert_eq!(sys::LYNX_ISA_WASM_SIMD128, 8);
        assert_eq!(Isa::WasmSimd128 as u32, 8);
        assert_eq!(Isa::from_raw(8), Isa::WasmSimd128);

        let cfg = Config::clay4(10, 4096);
        let Err(err) = Plan::new(&cfg, Isa::WasmSimd128) else {
            panic!("expected LYNX_PLATFORM_UNSUPPORTED on native host");
        };
        assert_eq!(err.code(), sys::LYNX_PLATFORM_UNSUPPORTED);

        // 16 MiB & 32 MiB LRC plans (above old UINT32_MAX / 256 cap) must succeed
        let mut big_lrc = Config::lrc_mr2(20, 3, 16 * 1024 * 1024);
        big_lrc.layout = Layout::CIRCULAR_INTERLEAVED;
        let lp = Plan::new(&big_lrc, Isa::Auto).unwrap();
        assert_eq!(lp.shard_bytes(), 16 * 1024 * 1024);
    }

    #[test]
    fn require_leaves_repair_auth_roundtrip_and_tamper() {
        let cfg = Config::clay4(10, 4096);
        let plan = Plan::new(&cfg, Isa::Auto).unwrap();
        let mut ws = Workspace::new();
        let data: Vec<Vec<u8>> = (0..10).map(|i| fill_pattern(200 + i, 4096)).collect();
        let mut parity: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 4096]).collect();
        plan.encode(&data, &mut parity, &mut ws).unwrap();
        let mut shards = data.clone();
        shards.extend(parity);

        let mut req = RepairRequest::new(&[2], &[2]).unwrap();
        req.trust = REQUIRE_LEAVES;
        let sched = plan.prepare_repair(&req, ReadPolicy::exact_reads()).unwrap();
        assert_eq!(sched.trust(), REQUIRE_LEAVES);

        let mut out = vec![vec![0xCCu8; 4096]];
        let err = sched.repair_shards(&shards, &mut out, &mut ws).unwrap_err();
        assert_eq!(err.code(), sys::LYNX_AUTH_REQUIRED);
        assert!(out[0].iter().all(|&b| b == 0xCCu8));

        let stripe_id = 42u64;
        let gen = 7u64;
        let out_range = sched.outputs()[0];
        let target_hash = plan
            .leaf_digest(&shards[out_range.node as usize], stripe_id, gen, out_range, &mut ws)
            .unwrap();
        let target_leaves = [Leaf::new(gen, target_hash)];

        sched
            .repair_shards_authenticated(
                &shards,
                &mut out,
                Some(LeafAuth::targets(stripe_id, gen, &target_leaves)),
                &mut ws,
            )
            .unwrap();
        assert_eq!(out[0], shards[2]);

        let sources: Vec<Vec<u8>> = sched
            .sources()
            .iter()
            .map(|s| shards[s.node as usize][s.off as usize..(s.off + s.len) as usize].to_vec())
            .collect();
        out[0].fill(0);
        sched
            .repair_into_authenticated(
                &sources,
                &mut out,
                Some(LeafAuth::targets(stripe_id, gen, &target_leaves)),
                &mut ws,
            )
            .unwrap();
        assert_eq!(out[0], shards[2]);

        let mut flat_src = Vec::new();
        let mut in_pieces = Vec::new();
        for (slot, s) in sources.iter().enumerate() {
            let off = flat_src.len() as u64;
            flat_src.extend_from_slice(s);
            in_pieces.push(Piece {
                slot: slot as u32,
                buffer: 0,
                slot_off: 0,
                buffer_off: off,
                len: s.len() as u64,
            });
        }
        let mut flat_dst = vec![0xEEu8; 4096];
        let out_pieces = [Piece {
            slot: 0,
            buffer: 0,
            slot_off: 0,
            buffer_off: 0,
            len: 4096,
        }];
        sched
            .repair_flat_authenticated(
                &flat_src,
                &in_pieces,
                &mut flat_dst,
                &out_pieces,
                Some(LeafAuth::targets(stripe_id, gen, &target_leaves)),
                &mut ws,
            )
            .unwrap();
        assert_eq!(flat_dst, shards[2]);

        let mut all_leaves: Vec<Leaf> = sched
            .exact()
            .iter()
            .map(|&ex| {
                let slice = &shards[ex.node as usize][ex.off as usize..(ex.off + ex.len) as usize];
                let d = plan.leaf_digest(slice, stripe_id, gen, ex, &mut ws).unwrap();
                Leaf::new(gen, d)
            })
            .collect();
        all_leaves.push(Leaf::new(gen, target_hash));

        out[0].fill(0x55);
        sched
            .repair_into_authenticated(
                &sources,
                &mut out,
                Some(LeafAuth::helpers_and_targets(stripe_id, gen, &all_leaves)),
                &mut ws,
            )
            .unwrap();
        assert_eq!(out[0], shards[2]);

        let mut forged = all_leaves.clone();
        forged[0].digest.0[0] ^= 0x01;
        out[0].fill(0xAA);
        let err = sched
            .repair_into_authenticated(
                &sources,
                &mut out,
                Some(LeafAuth::helpers_and_targets(stripe_id, gen, &forged)),
                &mut ws,
            )
            .unwrap_err();
        assert_eq!(err.code(), sys::LYNX_INTEGRITY_FAILURE);
        assert!(out[0].iter().all(|&b| b == 0xAAu8));

        // Future leaf generation (> auth.generation) must also fail closed with 0 bytes mutated
        let stale_err = sched
            .repair_into_authenticated(
                &sources,
                &mut out,
                Some(LeafAuth::targets(stripe_id, gen - 1, &target_leaves)),
                &mut ws,
            )
            .unwrap_err();
        assert_eq!(stale_err.code(), sys::LYNX_INTEGRITY_FAILURE);
        assert!(out[0].iter().all(|&b| b == 0xAAu8));
    }

    #[test]
    fn recommend_profile_objectives_and_auth_pmds() {
        let req_auto = Config::auto(10, 0, 6, 4096);
        let rec_obj = recommend_profile(&req_auto, Some(&Workload::object().with_min_distance(7))).unwrap();
        assert_eq!(rec_obj.profile, Profile::SHARED16_R6);
        let rec_mut = recommend_profile(&req_auto, Some(&Workload::mutable().with_min_distance(7))).unwrap();
        assert_eq!(rec_mut.profile, Profile::FLAT64_R6);

        let req_512_grid = Config::auto(10, 0, 6, 4608);
        let rec_512_grid = recommend_profile(&req_512_grid, None).unwrap();
        assert_eq!(rec_512_grid.profile, Profile::FLAT64_R6);

        let req_lrc = Config::auto(12, 2, 3, 4096);
        let wl_pmds = Workload::mutable().with_require_caps(sys::LYNX_CAP_AUTH_PMDS);
        let rec_lrc = recommend_profile(&req_lrc, Some(&wl_pmds)).unwrap();
        assert_eq!(rec_lrc.profile, Profile::LRC_MR2_GF8);

        let info = describe(&rec_lrc, Isa::Auto).unwrap();
        let plan = Plan::from_wire(&info.wire, Isa::Auto).unwrap();
        let mut ws = Workspace::new();
        let data: Vec<Vec<u8>> = (0..12).map(|i| fill_pattern(300 + i, 4096)).collect();
        let mut parity: Vec<Vec<u8>> = (0..5).map(|_| vec![0u8; 4096]).collect();
        plan.encode(&data, &mut parity, &mut ws).unwrap();
        let mut shards = data.clone();
        shards.extend(parity);

        // Objectives MIN_BYTES / MIN_FANOUT / MIN_COST / MIN_TIME + slow + max_helpers
        for &obj in &[MIN_BYTES, MIN_FANOUT, MIN_COST, MIN_TIME] {
            let mut rreq = RepairRequest::new(&[0], &[0]).unwrap();
            rreq.objective = obj;
            rreq.slow = NodeMask::try_from_nodes(&[1]).unwrap();
            rreq.max_helpers = 6;
            let sched = plan.prepare_repair(&rreq, ReadPolicy::exact_reads()).unwrap();
            let mut out = vec![vec![0u8; 4096]];
            sched.repair_shards(&shards, &mut out, &mut ws).unwrap();
            assert_eq!(out[0], shards[0]);
        }

        // Authenticated PMDS beyond-half-distance recovery (2 erasures + 1 silent error on d=5 MR-LRC)
        let digest = plan.stripe_digest(&data, 99, 3, &mut ws).unwrap();
        let auth = StripeAuth {
            stripe_id: 99,
            generation: 3,
            expected_digest: digest,
        };
        let mut corrupted = shards.clone();
        corrupted[0].fill(0xDE);
        corrupted[1].fill(0xAD);
        corrupted[5][13] ^= 0x5A;
        let rep = plan
            .correct_errors(EcMode::AuthPmds, NodeMask::try_from_nodes(&[0, 1]).unwrap(), 1, &mut corrupted, Some(auth), &mut ws)
            .unwrap();
        assert!(rep.authenticated);
        assert_eq!(rep.errors, 1);
        assert_eq!(corrupted[0], shards[0]);
        assert_eq!(corrupted[1], shards[1]);
        assert_eq!(corrupted[5], shards[5]);
    }

    #[test]
    fn pool_dispatch_adversarial_bounds_and_concurrent_plan() {
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::Arc;

        unsafe extern "C" fn mark_range(
            arg: *mut c_void,
            worker: u32,
            begin: usize,
            end: usize,
        ) {
            assert!(worker < 3, "worker id {worker} exceeded pool capacity");
            let hits = unsafe { std::slice::from_raw_parts(arg.cast::<AtomicU32>(), 137) };
            for slot in &hits[begin..end] {
                slot.fetch_add(1, Ordering::Relaxed);
            }
        }

        let p = pool::Pool::new(3).unwrap();
        let mut x = sys::lynx_exec_t::default();
        p.bind(&mut x);

        let hits: Vec<AtomicU32> = (0..137).map(|_| AtomicU32::new(0)).collect();
        let arg = hits.as_ptr().cast_mut().cast::<c_void>();

        // Edge cases: None task, count == 0, null ctx, workers == 0, and workers (64) > pool threads (3)
        unsafe {
            pool::dispatch(x.ctx, 0, 0, None, ptr::null_mut());
            pool::dispatch(x.ctx, 3, 0, Some(mark_range), arg);
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 0));

            pool::dispatch(x.ctx, 0, 137, Some(mark_range), arg);
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));

            for h in &hits {
                h.store(0, Ordering::Relaxed);
            }
            pool::dispatch(ptr::null_mut(), 8, 137, Some(mark_range), arg);
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));

            for h in &hits {
                h.store(0, Ordering::Relaxed);
            }
            pool::dispatch(x.ctx, 64, 137, Some(mark_range), arg);
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }

        // Concurrent multi-thread encode + repair sharing a single multi-worker Plan
        let plan = Arc::new(
            Plan::new(&Config::clay4(6, 4096), Isa::Auto)
                .unwrap()
                .with_workers(3)
                .unwrap(),
        );
        let handles: Vec<_> = (0..4usize)
            .map(|tid| {
                let pl = Arc::clone(&plan);
                std::thread::spawn(move || {
                    let mut ws = Workspace::new();
                    let data: Vec<Vec<u8>> = (0..6usize)
                        .map(|i| fill_pattern(tid * 100 + i, 4096))
                        .collect();
                    let mut parity: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 4096]).collect();
                    for _ in 0..8 {
                        pl.encode(&data, &mut parity, &mut ws).unwrap();
                        let mut shards = data.clone();
                        shards.extend(parity.iter().cloned());
                        pl.verify(&shards, None, &mut ws).unwrap();
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }
}
