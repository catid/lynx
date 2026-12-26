/* Lynx C11 ABI v2 (2.0.2). Persistent wire format v1 (64-byte lynx_wire_t).
 *
 * Canonical persistence workflow:
 *   1. Resolve a profile once on the write path via lynx_recommend_profile()
 *      (optionally probing grid floors first via lynx_describe() with
 *      shard_bytes == 0 and padding via lynx_round_shard_bytes()).
 *   2. Persist the 64-byte info.wire (lynx_wire_t) from lynx_describe() /
 *      lynx_plan_info() alongside stripe metadata.
 *   3. Reopen persisted stripes EXCLUSIVELY via lynx_plan_from_wire() or
 *      lynx_plan_init_from_wire(). NEVER reopen persisted data with
 *      LYNX_PROFILE_AUTO: AUTO selection can switch between SHARED16_R6 (105)
 *      and FLAT64_R6 (106) across shard_bytes grids or workloads, or between
 *      LRC_MR2_GF8 / LRC_MR3_GF8 (311/312) and LRC_MR_SUMRANK (300).
 *
 * Contract summary:
 *   - Nonempty arenas and workspaces require LYNX_ALIGNMENT (64 B).
 *   - Only *_create, *_from_wire and lynx_alloc_aligned acquire heap memory;
 *     placement *_init / lynx_prepare_repair / lynx_rebind_io / hot-path calls
 *     perform zero allocations. Caller arenas must outlive placement handles.
 *   - layout_parameter MUST be 0 across all 7 production profiles; reserved
 *     fields and flags (lynx_out_t.flags, lynx_job_t.flags) MUST be 0.
 *   - Note argument ordering: lynx_config_t stores {k, r, l}, whereas the LRC
 *     builder lynx_lrc(profile, k, l, r, shard_bytes) takes local groups l
 *     before global parities r to match standard (k, l, r) LRC notation.
 *   - Plans address logical nodes [0..n); physical drive/sector rotation
 *     (lynx_flat_t16_logical_to_physical_slot with agreed stripe_id, diagonal
 *     sector mapping, or lynx_lrc_logical_to_ring_slot) is caller-managed.
 *   - Full-stripe digests use "LYNX-STRIPE-V2\0" + "LYNX-SHARD-V2\0" (1.x V1
 *     stripe digests must be recomputed via lynx_digest); partial-repair range
 *     digests use "LYNX-LEAF-V1\0".
 */
#ifndef LYNX_H
#define LYNX_H

#include <stddef.h>
#include <stdint.h>

#ifndef LYNX_API
#if defined(LYNX_STATIC)
#define LYNX_API extern
#elif defined(_WIN32) && defined(LYNX_BUILD_DLL)
#define LYNX_API extern __declspec(dllexport)
#elif defined(_WIN32) && defined(LYNX_USE_DLL)
#define LYNX_API extern __declspec(dllimport)
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
#define LYNX_API extern __attribute__((visibility("default")))
#else
#define LYNX_API extern
#endif
#endif

#ifndef LYNX_CALL
#define LYNX_CALL
#endif

#ifdef __cplusplus
extern "C" {
#define LYNX_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define LYNX_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define LYNX_STATIC_ASSERT(cond, msg) extern int lynx_static_assert_[(cond) ? 1 : -1]
#endif

#define LYNX_VERSION_MAJOR 2u
#define LYNX_VERSION_MINOR 0u
#define LYNX_VERSION_PATCH 2u
#define LYNX_ABI_VERSION 0x00020000u
#define LYNX_MAX_PLAN_BYTES 8192u
#define LYNX_WIRE_VERSION 1u
#define LYNX_WIRE_DESCRIPTOR_BYTES 64u
#define LYNX_HASH_BYTES 32u
#define LYNX_ALIGNMENT 64u
#define LYNX_GRANULARITY 64u
#define LYNX_MAX_NODES 256u
#define LYNX_MAX_WORKERS 256u
#define LYNX_WIRE_MAGIC "LYNX"
#define LYNX_WIRE_MAGIC_BYTES 4u
#define LYNX_ZERO UINT32_MAX /* implicit zero piece */
#define LYNX_EC_MAX_RADIUS UINT32_MAX
/* Stripe V2 hashes the ordered, index-bound V2 data shard digests.
 * Existing V1 stripe commitments must be recomputed. Range leaves stay V1. */
#define LYNX_STRIPE_DIGEST_DOMAIN       "LYNX-STRIPE-V2"
#define LYNX_STRIPE_DIGEST_DOMAIN_BYTES 15u
#define LYNX_SHARD_DIGEST_DOMAIN        "LYNX-SHARD-V2"
#define LYNX_SHARD_DIGEST_DOMAIN_BYTES  14u
#define LYNX_LEAF_DIGEST_DOMAIN         "LYNX-LEAF-V1"
#define LYNX_LEAF_DIGEST_DOMAIN_BYTES   13u

/* Canonical 64-byte wire descriptor byte offsets (<4s4H5IQ6I, little-endian). */
#define LYNX_WIRE_OFF_MAGIC            0x00u /* 4B: "LYNX"                    */
#define LYNX_WIRE_OFF_WIRE_VERSION     0x04u /* 2B: uint16 LE                 */
#define LYNX_WIRE_OFF_FAMILY           0x06u /* 2B: uint16 LE (LynxCode)      */
#define LYNX_WIRE_OFF_PROFILE          0x08u /* 2B: uint16 LE (lynx_profile_t)   */
#define LYNX_WIRE_OFF_LAYOUT           0x0Au /* 2B: uint16 LE (LynxLayout)    */
#define LYNX_WIRE_OFF_LAYOUT_PARAMETER 0x0Cu /* 4B: uint32 LE                 */
#define LYNX_WIRE_OFF_K                0x10u /* 4B: uint32 LE (data nodes)    */
#define LYNX_WIRE_OFF_R                0x14u /* 4B: uint32 LE (global parity) */
#define LYNX_WIRE_OFF_L                0x18u /* 4B: uint32 LE (local parity)  */
#define LYNX_WIRE_OFF_ALPHA            0x1Cu /* 4B: uint32 LE (subpackets)    */
#define LYNX_WIRE_OFF_SHARD_BYTES      0x20u /* 8B: uint64 LE (S > 0 stored)  */
#define LYNX_WIRE_OFF_FIELD_TAG        0x28u /* 4B: uint32 LE                 */
#define LYNX_WIRE_OFF_RING_PARAM       0x2Cu /* 4B: uint32 LE                 */
#define LYNX_WIRE_OFF_GENERATOR_TAG    0x30u /* 4B: uint32 LE                 */
#define LYNX_WIRE_OFF_GROUP_TAG        0x34u /* 4B: uint32 LE                 */
#define LYNX_WIRE_OFF_RESERVED0        0x38u /* 4B: uint32 LE (must be 0)     */
#define LYNX_WIRE_OFF_RESERVED1        0x3Cu /* 4B: uint32 LE (must be 0)     */

typedef int32_t LynxResult;
typedef uint32_t lynx_profile_t;
typedef uint32_t lynx_isa_t;
typedef uint32_t LynxCode;
typedef uint32_t LynxLayout;
typedef uint32_t LynxOperation;
typedef uint32_t LynxRepairMode;
typedef uint32_t LynxEcMode;
typedef uint32_t LynxIntegrityScheme;
typedef uint32_t LynxSlotSpace;

enum {
    LYNX_SUCCESS                   =   0,
    LYNX_INVALID_ARGUMENT          =  -1,
    LYNX_INVALID_SIZE              =  -2,
    LYNX_BAD_ALIGNMENT             =  -3,
    LYNX_INVALID_GEOMETRY          =  -4,
    LYNX_UNSUPPORTED               =  -5,
    LYNX_PLATFORM_UNSUPPORTED      =  -6,
    LYNX_NOT_INITIALIZED           =  -7,
    LYNX_WORKSPACE_TOO_SMALL       =  -8,
    LYNX_STORAGE_TOO_SMALL         =  -9,
    LYNX_NEED_MORE_DATA            = -10,
    LYNX_DATA_CORRUPTED            = -11,
    LYNX_UNCORRECTABLE             = -12,
    LYNX_OVERLAP                   = -13,
    LYNX_OVERFLOW                  = -14,
    LYNX_BAD_SLICE                 = -15,
    LYNX_IO_BUDGET_EXCEEDED        = -16,
    LYNX_WIRE_MISMATCH             = -17,
    LYNX_INTEGRITY_FAILURE         = -18,
    LYNX_OUT_OF_MEMORY             = -19,
    LYNX_INTERNAL_ERROR            = -20,
    LYNX_AUTH_REQUIRED             = -22,
    LYNX_STALE                     = -24,
    LYNX_DUPLICATE                 = -25,
    LYNX_BAD_STATE                 = -26
};

/* Seven persistent profiles (legacy non-MR 301 retired fail-closed).
 * Family 1: 101 (k = 6, 10, 12, 16, 20), 105 (6..18), 106 (6..24).
 * Family 2: 230 (64+16).
 * Family 3: 300 (MR Sum-Rank), 311 (2-group GF(2^8) MR curve, k<=20, r<=3),
 *           312 (3-group GF(2^8) coset-tagged MR curve, k<=21, r<=3).
 * 101 and 105 are reduced-subpacketization coupled-layer MDS codes.
 * Uniform single-target means are 5.95 S at 16+4 and 3.50 S at 10+6,
 * respectively, above the corresponding all-helper MSR cut-set bounds. */
enum { LYNX_CODE_CLAY = 1, LYNX_CODE_WIDE = 2, LYNX_CODE_LRC = 3 };
enum {
    LYNX_PROFILE_AUTO = 0,
    LYNX_PROFILE_CLAY_SHARED16 = 101,
    LYNX_PROFILE_SHARED16_R6 = 105,
    LYNX_PROFILE_FLAT64_R6 = 106,
    LYNX_PROFILE_TRANSPOSE_FLAT_T16 = 230,
    LYNX_PROFILE_LRC_MR_SUMRANK = 300,
    LYNX_PROFILE_LRC_MR2_GF8 = 311,
    LYNX_PROFILE_LRC_MR3_GF8 = 312
};
enum {
    LYNX_LAYOUT_AUTO = 0,
    LYNX_LAYOUT_LINEAR = 1,
    LYNX_LAYOUT_SHARED_ROTATE = 7,
    LYNX_LAYOUT_CIRCULAR_INTERLEAVED = 8,
    LYNX_LAYOUT_DIAGONAL_MDS = 9
};
enum {
    LYNX_ISA_AUTO = 0, LYNX_ISA_SCALAR = 1, LYNX_ISA_SSSE3 = 2,
    LYNX_ISA_AVX2 = 3, LYNX_ISA_AVX2_GFNI = 4, LYNX_ISA_AVX512 = 5,
    LYNX_ISA_AVX512_GFNI = 6, LYNX_ISA_NEON = 7, LYNX_ISA_WASM_SIMD128 = 8
};
#define LYNX_CAP_MDS         (UINT64_C(1) << 0)
#define LYNX_CAP_MR          (UINT64_C(1) << 1)
#define LYNX_CAP_BDD         (UINT64_C(1) << 11)
#define LYNX_CAP_AUTH_PMDS   (UINT64_C(1) << 13)
#define LYNX_CAP_LEAVES      (UINT64_C(1) << 14)

enum {
    LYNX_OP_ENCODE = 1, LYNX_OP_REPAIR = 2, LYNX_OP_VERIFY = 5,
    LYNX_OP_LOCATE = 6, LYNX_OP_CORRECT = 7, LYNX_OP_DIGEST = 13
};
enum { LYNX_OBJECT = 1, LYNX_MUTABLE = 2, LYNX_ARCHIVE = 3 };
enum { LYNX_DATA = 1, LYNX_LOCAL = 2, LYNX_GLOBAL = 3 };
enum { LYNX_EXACT_SLOTS = 0, LYNX_SOURCE_SLOTS = 1 };
enum { LYNX_IO_EXACT = 0, LYNX_IO_DEVICE = 1 };
enum { LYNX_STORED = 0 };
enum { LYNX_READ = 1, LYNX_RESIDENT = 2 };
enum {
    LYNX_REPAIR_AUTO = 0, LYNX_SINGLE = 1, LYNX_PAIR = 2,
    LYNX_FULL = 4, LYNX_LOCAL_GROUP = 6, LYNX_MULTI = 8
};
enum { LYNX_MIN_COST = 1, LYNX_MIN_FANOUT = 2, LYNX_MIN_TIME = 3, LYNX_MIN_BYTES = 4 };
enum { LYNX_TRUST_INPUTS = 1, LYNX_REQUIRE_LEAVES = 2 };
enum { LYNX_STRIPE_SHA256 = 1, LYNX_LEAF_SHA256 = 2,
       /* Repair only. Exact helper ranges in schedule order followed
        * by wanted outputs, all using the LYNX-LEAF-V1 range domain. */
       LYNX_HELPER_AND_TARGET_SHA256 = 3 };
enum { LYNX_EC_BOUNDED_DISTANCE = 0, LYNX_EC_AUTH_PMDS = 2 };

typedef struct lynx_plan lynx_plan_t;
typedef struct lynx_schedule lynx_schedule_t;

typedef struct lynx_wire_t {
    uint8_t bytes[LYNX_WIRE_DESCRIPTOR_BYTES];
} lynx_wire_t;

typedef struct lynx_wire_header_t {
    uint8_t  magic[LYNX_WIRE_MAGIC_BYTES]; /* "LYNX" */
    uint16_t wire_version;                 /* LYNX_WIRE_VERSION (1) */
    uint16_t family;                       /* LynxCode (1..3) */
    uint16_t profile;                      /* Explicit resolved lynx_profile_t */
    uint16_t layout;                       /* Explicit resolved LynxLayout */
    uint32_t layout_parameter;             /* Offset 0x0C: layout param */
    uint32_t k;                            /* Data nodes K */
    uint32_t r;                            /* Global parities R */
    uint32_t l;                            /* Local parities L */
    uint32_t alpha;                        /* Subpacketization alpha */
    uint64_t shard_bytes;                  /* Bound shard bytes S (>0 stored) */
    uint32_t field_tag;                    /* Field polynomial / tag */
    uint32_t ring_param;                   /* Tower or ring parameter */
    uint32_t generator_tag;                /* Generator / construction tag */
    uint32_t group_tag;                    /* Shortening or group tag */
    uint32_t reserved0;                    /* Must be 0 */
    uint32_t reserved1;                    /* Must be 0 */
} lynx_wire_header_t;

typedef struct lynx_hash_t {
    uint8_t bytes[LYNX_HASH_BYTES];
} lynx_hash_t;

typedef struct lynx_mask_t {
    uint64_t words[4]; /* 256-node bitmask (word[i>>6] & (1ULL << (i&63))) */
} lynx_mask_t;

typedef struct lynx_ro_t {
    const void *data;
    size_t      bytes;
} lynx_ro_t;

typedef struct lynx_rw_t {
    void  *data;
    size_t bytes;
} lynx_rw_t;

typedef struct lynx_range_t {
    uint32_t node;
    uint32_t role;
    uint64_t off;
    uint64_t len;
} lynx_range_t;

typedef struct lynx_piece_t {
    uint32_t slot;
    uint32_t buffer;
    uint64_t slot_off;
    uint64_t buffer_off;
    uint64_t len;
} lynx_piece_t;

typedef struct lynx_in_t {
    uint32_t            reserved;
    LynxSlotSpace       space;
    const lynx_ro_t    *buffers;
    size_t              count;
    const lynx_piece_t *pieces;
    size_t              piece_count;
    const lynx_hash_t  *binding; /* NULL for EXACT_SLOTS; submission-time hash for SOURCE_SLOTS */
} lynx_in_t;

typedef struct lynx_out_t {
    uint32_t            reserved;
    uint32_t            flags;
    const lynx_rw_t    *buffers;
    size_t              count;
    const lynx_piece_t *pieces;
    size_t              piece_count;
} lynx_out_t;

typedef struct lynx_config_t {
    lynx_profile_t profile;          /* Explicit profile, or LYNX_PROFILE_AUTO on cold creation only */
    LynxLayout  layout;              /* LYNX_LAYOUT_AUTO or profile-compatible explicit layout */
    uint32_t    layout_parameter;    /* Reserved across all 7 v2.0 profiles; MUST be 0 */
    uint32_t    k;                   /* Data shards K */
    uint32_t    r;                   /* Global parity shards R (note: lynx_lrc() takes (k, l, r)) */
    uint32_t    l;                   /* Local parity groups L (0 for MDS profiles 101/105/106/230) */
    uint64_t    shard_bytes;         /* 0 allowed for size-agnostic lynx_describe() (wire zeroed) */
} lynx_config_t;

typedef struct lynx_workload_t {
    uint32_t workload;
    uint32_t min_distance;
    uint64_t require_caps;
} lynx_workload_t;

typedef struct lynx_info_t {
    lynx_profile_t         profile;
    uint32_t               n;
    uint32_t               alpha;
    uint32_t               symbol_bytes;
    uint32_t               distance;
    lynx_isa_t             isa;
    uint64_t               caps;
    uint64_t               subpacket_bytes; /* S / alpha for uniform profiles; gcd(L6, L4) subpacket quantum for heterogeneous FLAT64_R6 */
    uint64_t               min_shard_bytes; /* Algebraic floor; bound shards satisfy S >= min_shard_bytes AND S % shard_multiple == 0 */
    uint64_t               shard_multiple;  /* Required divisibility grid (first bindable S = ceil(min/mult) * mult) */
    uint64_t               plan_bytes;
    lynx_wire_t wire;
    lynx_hash_t            wire_hash;
} lynx_info_t;

typedef struct lynx_node_info_t {
    uint32_t node;
    uint32_t kind;
    uint32_t local_group;
    uint32_t rack_group;
    uint32_t repair_group;
    uint32_t position;
    uint64_t caps;
} lynx_node_info_t;

typedef struct lynx_region_t {
    uint32_t node;
    uint32_t device;
    uint32_t offset_align;
    uint32_t mem_align;
    uint64_t node_off;
    uint64_t len;
    uint64_t base;
    uint64_t lo;
    uint64_t hi;
    uint64_t max_transfer;
} lynx_region_t;

typedef struct lynx_cost_t {
    uint32_t rack;
    uint32_t reserved;
    uint64_t price;
    uint64_t setup_ns;
    uint64_t request_ns;
    uint64_t bytes_per_sec;
} lynx_cost_t;

/* A zero shard size queries geometry and produces no wire descriptor. */
static inline lynx_config_t lynx_clay4(uint32_t k, uint64_t shard_bytes) {
    lynx_config_t c = {LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_AUTO, 0, k, 4, 0, shard_bytes};
    return c;
}
static inline lynx_config_t lynx_shared6(uint32_t k, uint64_t shard_bytes) {
    lynx_config_t c = {LYNX_PROFILE_SHARED16_R6, LYNX_LAYOUT_AUTO, 0, k, 6, 0, shard_bytes};
    return c;
}
static inline lynx_config_t lynx_flat6(uint32_t k, uint64_t shard_bytes) {
    lynx_config_t c = {LYNX_PROFILE_FLAT64_R6, LYNX_LAYOUT_AUTO, 0, k, 6, 0, shard_bytes};
    return c;
}
static inline lynx_config_t lynx_wide16(uint64_t shard_bytes) {
    lynx_config_t c = {LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_AUTO, 0, 64, 16, 0, shard_bytes};
    return c;
}
static inline lynx_config_t lynx_wide16_diagonal(uint64_t shard_bytes) {
    lynx_config_t c = {LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_DIAGONAL_MDS, 0, 64, 16, 0, shard_bytes};
    return c;
}
static inline lynx_config_t lynx_lrc(lynx_profile_t profile, uint32_t k, uint32_t l,
                                    uint32_t r, uint64_t shard_bytes) {
    lynx_config_t c = {profile, LYNX_LAYOUT_AUTO, 0, k, r, l, shard_bytes};
    return c;
}
static inline lynx_config_t lynx_lrc_interleaved(lynx_profile_t profile, uint32_t k, uint32_t l,
                                                uint32_t r, uint64_t shard_bytes) {
    lynx_config_t c = {profile, LYNX_LAYOUT_CIRCULAR_INTERLEAVED, 0, k, r, l, shard_bytes};
    return c;
}

/* Circular group-interleaved ring bijection for balanced (k % l == 0) MR-LRCs.
 * Maps logical shard index [0 .. k+l+r) <-> physical circular ring slot [0 .. k+l+r)
 * so every circular burst of length l + r touches all l local groups (excess + erased_globals <= r),
 * making every circular burst of length <= l + r MR-recoverable. */
static inline uint32_t lynx_lrc_logical_to_ring_slot(
    uint32_t k, uint32_t l, uint32_t r, uint32_t logical_node) {
    if (l == 0u || r == 0u || k < l || k > LYNX_MAX_NODES || l > LYNX_MAX_NODES || r > LYNX_MAX_NODES) {
        return UINT32_MAX;
    }
    const uint32_t n = k + l + r;
    if ((k % l) != 0u || n > LYNX_MAX_NODES || logical_node >= n) {
        return UINT32_MAX;
    }
    if (logical_node < k) {
        const uint32_t g_data = k / l;
        const uint32_t g      = logical_node / g_data;
        const uint32_t pos    = logical_node % g_data;
        return pos * l + g;
    }
    return logical_node;
}

static inline uint32_t lynx_lrc_ring_slot_to_logical(
    uint32_t k, uint32_t l, uint32_t r, uint32_t ring_slot) {
    if (l == 0u || r == 0u || k < l || k > LYNX_MAX_NODES || l > LYNX_MAX_NODES || r > LYNX_MAX_NODES) {
        return UINT32_MAX;
    }
    const uint32_t n = k + l + r;
    if ((k % l) != 0u || n > LYNX_MAX_NODES || ring_slot >= n) {
        return UINT32_MAX;
    }
    if (ring_slot < k) {
        const uint32_t g_data = k / l;
        const uint32_t g      = ring_slot % l;
        const uint32_t pos    = ring_slot / l;
        return g * g_data + pos;
    }
    return ring_slot;
}

/* Involutory (self-inverse), role-preserving Flat-T16 (64+16) stripe phase rotation
 * b' = b ^ (a * (stripe_id & 15)) over GF(16) (x^4 + x + 1 = 0x13), where data bank
 * a = 1 + (node >> 4) in {1..4} and parity bank a = 0 (64..79 unchanged).
 * Across any 16-stripe cycle, every pair of physical disks collides in <= 1 stripe,
 * achieving the minimax worst-pair cycle mean of (15*16.75 + 60.625)/16 = 19.4921875 S. */
static inline uint32_t lynx_flat_t16_logical_to_physical_slot(
    uint32_t logical_node, uint64_t stripe_id) {
    if (logical_node >= 80u) return UINT32_MAX;
    if (logical_node >= 64u) return logical_node;
    uint32_t a = 1u + (logical_node >> 4u);
    uint32_t p = 0u;
    for (uint32_t bit = 0u; bit < 4u; ++bit) {
        if (((stripe_id >> bit) & 1ULL) != 0ULL) p ^= a;
        a <<= 1u;
        if ((a & 16u) != 0u) a ^= 0x13u;
    }
    return (logical_node & 0x30u) | ((logical_node & 15u) ^ (p & 15u));
}

static inline uint32_t lynx_flat_t16_physical_to_logical_slot(
    uint32_t physical_slot, uint64_t stripe_id) {
    return lynx_flat_t16_logical_to_physical_slot(physical_slot, stripe_id);
}

/* Diagonal-MDS 4 KiB physical <-> logical sector bijection for Flat-T16 (64+16, LYNX_LAYOUT_DIAGONAL_MDS).
 * Requires total_sectors >= 16 and (total_sectors % 16) == 0 (L = total_sectors / 16 sectors per plane).
 * External node in [0..63] has data bank a = 1 + (node >> 4) in {1..4}, group g = node & 15;
 * external node in [64..79] has parity bank a = 0, group g = node - 64.
 * Maps logical (plane t in [0..15], within-plane sector u in [0..L)) <-> physical sector in [0..total_sectors):
 *   phys = (t ^ g) * L + ((u + floor(a * L / 5)) % L). */
static inline uint64_t lynx_flat_t16_diagonal_logical_to_physical_sector(
    uint32_t node, uint64_t total_sectors, uint32_t logical_plane, uint64_t plane_sector) {
    if (node >= 80u || logical_plane >= 16u || total_sectors < 16ULL || (total_sectors & 15ULL) != 0ULL) {
        return UINT64_MAX;
    }
    const uint64_t l_sec = total_sectors >> 4u;
    if (plane_sector >= l_sec) return UINT64_MAX;
    const uint64_t a = (node < 64u) ? (UINT64_C(1) + (node >> 4u)) : UINT64_C(0);
    const uint32_t g = (node < 64u) ? (node & 15u) : (node - 64u);
    const uint64_t delta = (a * l_sec) / UINT64_C(5);
    const uint64_t slot = logical_plane ^ g;
    const uint64_t rem = (plane_sector + delta >= l_sec)
                             ? (plane_sector + delta - l_sec)
                             : (plane_sector + delta);
    return slot * l_sec + rem;
}

static inline uint32_t lynx_flat_t16_diagonal_physical_to_logical_sector(
    uint32_t node, uint64_t total_sectors, uint64_t physical_sector, uint64_t *out_plane_sector) {
    if (node >= 80u || total_sectors < 16ULL || (total_sectors & 15ULL) != 0ULL ||
        physical_sector >= total_sectors) {
        return UINT32_MAX;
    }
    const uint64_t l_sec = total_sectors >> 4u;
    const uint64_t a = (node < 64u) ? (UINT64_C(1) + (node >> 4u)) : UINT64_C(0);
    const uint32_t g = (node < 64u) ? (node & 15u) : (node - 64u);
    const uint64_t delta = (a * l_sec) / UINT64_C(5);
    const uint64_t slot64 = physical_sector / l_sec;
    const uint64_t r = physical_sector % l_sec;
    uint32_t slot = 0u;
    for (uint32_t b = 0u; b < 4u; ++b) {
        if (((slot64 >> b) & UINT64_C(1)) != UINT64_C(0)) slot |= (1u << b);
    }
    if (out_plane_sector != NULL) {
        *out_plane_sector = (r >= delta) ? (r - delta) : (r + l_sec - delta);
    }
    return slot ^ g;
}

typedef struct lynx_plane_extent_t {
    uint64_t offset;
    uint64_t length;
    uint32_t component; /* Flat64 component 0 (six planes) or 1 (four planes) */
    uint32_t repair_group;
} lynx_plane_extent_t;

typedef struct lynx_io_policy_t {
    uint32_t policy; /* NULL or EXACT uses base alignment 1; region offset_align still applies */
    uint32_t sector_bytes; /* DEVICE defaults to 4096, capped by shard alignment */
    uint32_t max_extents_per_helper;
    uint32_t reserved;
    uint64_t max_overread_bytes;
    uint64_t max_read_bytes;
    const lynx_region_t *regions;
    size_t region_count;
    const lynx_range_t *resident;
    size_t resident_count;
    const lynx_cost_t *helper_price;
    size_t helper_price_count;
} lynx_io_policy_t;

/* Repair planner request.
 * Note on objective & lynx_io_policy_t::helper_price:
 *   - LYNX_CODE_LRC (300/311/312) runs general cost/latency/fanout subset
 *     optimization over helper_price (MIN_COST, MIN_TIME, MIN_FANOUT, MIN_BYTES).
 *   - CLAY_SHARED16 (101) compares Pair16 (16 helpers) vs LYNX_FULL (18 helpers)
 *     on 2 losses (selecting Pair16 under both MIN_BYTES and MIN_FANOUT when uncached).
 *   - SHARED16_R6 (105), FLAT64_R6 (106), and TRANSPOSE_FLAT_T16 (230) use
 *     algebraically fixed sub-shard plane schedules independent of helper_price. */
typedef struct lynx_repair_request_t {
    lynx_mask_t unavailable;
    lynx_mask_t wanted; /* nonempty subset of unavailable */
    lynx_mask_t slow;
    LynxRepairMode method;
    uint32_t objective; /* zero defaults to LYNX_MIN_BYTES */
    uint32_t trust; /* zero defaults to LYNX_TRUST_INPUTS */
    uint32_t max_helpers; /* zero means uncapped */
} lynx_repair_request_t;

typedef struct lynx_repair_sizes_t {
    size_t storage_bytes;
    size_t scratch_bytes;
} lynx_repair_sizes_t;

typedef struct lynx_source_t {
    uint32_t kind;      /* LYNX_READ / LYNX_RESIDENT */
    uint32_t node;
    uint32_t region;
    uint32_t mem_align;
    uint64_t off;
    uint64_t len;
} lynx_source_t;

/* Arrays are borrowed from the schedule. Node lists correspond one-to-one
 * with the source and output slots. A node may have several source extents. */
typedef struct lynx_schedule_info_t {
    uint32_t             objective;
    LynxOperation        op;
    LynxRepairMode       method;
    uint32_t             helper_count;
    uint32_t             read_count;
    uint32_t             max_helpers;
    lynx_mask_t          helpers;

    uint64_t             logical_bytes;
    uint64_t             cached_bytes;
    uint64_t             physical_bytes;
    uint64_t             overread_bytes;
    uint64_t             output_bytes;
    uint64_t             max_helper_bytes;

    uint32_t             max_helper_extents;
    uint32_t             trust;

    const lynx_region_t *regions;
    size_t               region_count;

    const lynx_range_t  *exact;
    size_t               exact_count;

    const lynx_source_t *sources;
    size_t               source_count;

    const lynx_piece_t  *map;
    size_t               map_count;

    const lynx_range_t  *outputs;
    size_t               output_count;

    const uint32_t      *source_nodes;
    const uint32_t      *output_nodes;
    lynx_hash_t          wire_hash;
    lynx_hash_t          recipe_hash;
    lynx_hash_t          binding_hash;
} lynx_schedule_info_t;

typedef struct lynx_flat_io_t {
    LynxSlotSpace space;
    uint32_t reserved;
    const lynx_hash_t *binding;
    const void *src_data;
    size_t src_bytes;
    const lynx_piece_t *input_pieces;
    size_t input_piece_count;
    void *dst_data;
    size_t dst_bytes;
    const lynx_piece_t *output_pieces;
    size_t output_piece_count;
} lynx_flat_io_t;

typedef struct lynx_leaf_t {
    uint64_t    generation;
    lynx_hash_t digest;
} lynx_leaf_t;

typedef struct lynx_integrity_t {
    uint32_t           reserved;
    LynxIntegrityScheme scheme;
    uint64_t           stripe_id;
    uint64_t           generation;
    lynx_hash_t        expected_digest;
    const lynx_leaf_t *leaves;
    size_t             leaf_count;
} lynx_integrity_t;

/* Zero permits only known erasures. LYNX_EC_MAX_RADIUS selects the full
 * guaranteed BDD radius. Profile 230 supports one unknown error when
 * erased is empty. AUTH_PMDS requires a trusted stripe digest. */
typedef struct lynx_ec_request_t {
    LynxEcMode mode;
    uint32_t error_budget;
    lynx_mask_t erased;
} lynx_ec_request_t;

typedef struct lynx_ec_result_t {
    uint32_t    reserved;
    LynxEcMode  mode;
    uint32_t    errors;
    uint32_t    erasures;
    uint32_t    rank;
    uint32_t    authenticated;
    lynx_mask_t error_nodes;
    lynx_mask_t erased_nodes;
} lynx_ec_result_t;

typedef struct lynx_diag_t {
    LynxResult status;
} lynx_diag_t;

typedef void (LYNX_CALL *LynxTaskFn)(
    void    *arg,
    uint32_t worker,
    size_t   begin,
    size_t   end);

typedef void (LYNX_CALL *LynxParallelForFn)(
    void      *ctx,
    uint32_t   workers,
    size_t     count,
    LynxTaskFn task,
    void      *arg);

/*
 * Synchronous execution environment.
 *   - `parallel_for == NULL` selects serial execution and REQUIRES `workers == 1`.
 *   - A supplied `parallel_for` callback MUST partition `[0, count)` exactly
 *     once, invoke `task` with worker IDs in `[0, workers)` without concurrent
 *     reuse of the same worker ID, join every task before returning, never throw
 *     across C boundaries, and retain no task arguments after return.
 */
typedef struct lynx_exec_t {
    uint32_t                reserved;
    uint32_t                workers;
    lynx_rw_t               workspace;
    LynxParallelForFn       parallel_for;
    void                   *ctx;
    const lynx_integrity_t *auth;
    lynx_diag_t            *diag;
} lynx_exec_t;


typedef struct lynx_need_t {
    size_t alignment;
    size_t workspace_bytes;
    size_t staging_bytes;
} lynx_need_t;

typedef struct lynx_job_t {
    uint32_t           reserved;
    uint32_t           flags;
    const lynx_in_t   *in;
    const lynx_out_t  *out;
    const lynx_exec_t *exec;
} lynx_job_t;

LYNX_STATIC_ASSERT(sizeof(lynx_wire_t) == 64, "wire descriptor size");
LYNX_STATIC_ASSERT(sizeof(lynx_wire_header_t) == 64, "wire header size");
LYNX_STATIC_ASSERT(sizeof(lynx_hash_t) == 32, "digest size");
LYNX_STATIC_ASSERT(sizeof(lynx_mask_t) == 32, "node mask size");

LYNX_API uint32_t    LYNX_CALL lynx_abi_version(void);
LYNX_API const char *LYNX_CALL lynx_result_string(LynxResult result);
LYNX_API lynx_isa_t  LYNX_CALL lynx_detected_isa(void);
LYNX_API void       *LYNX_CALL lynx_alloc_aligned(size_t bytes);
LYNX_API void        LYNX_CALL lynx_free_aligned(void *ptr);
LYNX_API LynxResult  LYNX_CALL lynx_wire_pack(
    const lynx_wire_header_t *hdr,
    lynx_wire_t   *out_wire);
LYNX_API LynxResult  LYNX_CALL lynx_wire_unpack(
    const lynx_wire_t *wire,
    lynx_wire_header_t           *out_hdr);
LYNX_API LynxResult  LYNX_CALL lynx_recommend_profile(
    const lynx_config_t   *requested,
    const lynx_workload_t *workload,
    lynx_config_t         *out_cfg);

LYNX_API LynxResult LYNX_CALL lynx_describe(const lynx_config_t *cfg, lynx_isa_t isa, lynx_info_t *out);
LYNX_API LynxResult LYNX_CALL lynx_inspect_wire(const lynx_wire_t *wire, lynx_isa_t isa, lynx_info_t *out);
/* For a resolved profile, pad to b * ceil(max(requested_bytes, m) / b).
 * (m = min_shard_bytes, b = shard_multiple), in bytes:
 * 101 (1024,1024), 105 (2048,2048), 106 (4096,512), 230 (1024,1024; DIAGONAL_MDS 65536,65536),
 * 300, 311 and 312 (64,64). For 106, subpacket_bytes is gcd(L6,L4), not b.
 * This query does not modify the config or pad the caller's buffers. */
LYNX_API LynxResult LYNX_CALL lynx_round_shard_bytes(
    const lynx_config_t *cfg, uint64_t requested_bytes, uint64_t *out_rounded_bytes);

LYNX_API LynxResult LYNX_CALL lynx_plan_create(const lynx_config_t *cfg, lynx_isa_t isa, lynx_plan_t **out);
LYNX_API LynxResult LYNX_CALL lynx_plan_from_wire(const lynx_wire_t *wire, lynx_isa_t isa, lynx_plan_t **out);
LYNX_API LynxResult LYNX_CALL lynx_plan_init(
    const lynx_config_t *cfg, lynx_isa_t isa, void *arena, size_t arena_bytes, lynx_plan_t **out);
LYNX_API LynxResult LYNX_CALL lynx_plan_init_from_wire(
    const lynx_wire_t *wire, lynx_isa_t isa, void *arena, size_t arena_bytes, lynx_plan_t **out);
LYNX_API void        LYNX_CALL lynx_plan_destroy(lynx_plan_t *plan);
LYNX_API LynxResult  LYNX_CALL lynx_plan_info(
    const lynx_plan_t *plan,
    lynx_info_t    *out_info);
LYNX_API LynxResult  LYNX_CALL lynx_node_info(
    const lynx_plan_t   *plan,
    uint32_t          node_index,
    lynx_node_info_t *out_info);
LYNX_API LynxResult LYNX_CALL lynx_plane_info(
    const lynx_plan_t *plan, uint32_t node, uint32_t logical_plane, lynx_plane_extent_t *out);

/* The size query gives a conservative bound. Scratch can be recycled as
 * soon as preparation returns. Rebinding preserves the logical recipe. */
LYNX_API LynxResult LYNX_CALL lynx_repair_sizes(
    const lynx_plan_t *plan, const lynx_repair_request_t *req,
    const lynx_io_policy_t *io, lynx_repair_sizes_t *out);
LYNX_API LynxResult LYNX_CALL lynx_prepare_repair(
    const lynx_plan_t *plan, const lynx_repair_request_t *req, const lynx_io_policy_t *io,
    void *storage, size_t storage_bytes, void *scratch, size_t scratch_bytes, lynx_schedule_t **out);
LYNX_API LynxResult LYNX_CALL lynx_schedule_create(
    const lynx_plan_t *plan, const lynx_repair_request_t *req,
    const lynx_io_policy_t *io, lynx_schedule_t **out);
LYNX_API LynxResult LYNX_CALL lynx_rebind_sizes(
    const lynx_plan_t *plan, const lynx_schedule_t *schedule,
    const lynx_io_policy_t *io, lynx_repair_sizes_t *out);
LYNX_API LynxResult LYNX_CALL lynx_rebind_io(
    const lynx_plan_t *plan, const lynx_schedule_t *schedule, const lynx_io_policy_t *io,
    void *storage, size_t storage_bytes, void *scratch, size_t scratch_bytes, lynx_schedule_t **out);
LYNX_API LynxResult  LYNX_CALL lynx_schedule_info(
    const lynx_schedule_t *schedule,
    lynx_schedule_info_t       *out_info);
LYNX_API void        LYNX_CALL lynx_schedule_destroy(lynx_schedule_t *schedule);

/* Count all buffer and piece descriptors across views. Direct shards and
 * views without pieces may pass zero. */
LYNX_API LynxResult  LYNX_CALL lynx_requirements(
    const lynx_plan_t       *plan,
    LynxOperation         op,
    const lynx_schedule_t *schedule,
    const lynx_ec_request_t      *ec,
    uint32_t              workers,
    size_t                descriptors,
    lynx_need_t          *out_need);

/* Direct operations use the explicit workspace. A NULL exec selects one
 * worker. Otherwise workers, callback, authentication and diag come from exec.
 * Data and parity arrays have k and n-k entries. Other shard arrays have n. */
LYNX_API LynxResult LYNX_CALL lynx_encode_shards(
    const lynx_plan_t *plan, const void *const *data_shards, void *const *parity_shards,
    void *workspace, size_t workspace_bytes, const lynx_exec_t *exec);
LYNX_API LynxResult LYNX_CALL lynx_verify_shards(
    const lynx_plan_t *plan, const void *const *shards,
    void *workspace, size_t workspace_bytes, const lynx_exec_t *exec);
LYNX_API LynxResult LYNX_CALL lynx_recover_erasures(
    const lynx_plan_t *plan, lynx_mask_t erased, void *const *shards,
    void *workspace, size_t workspace_bytes, const lynx_exec_t *exec);
LYNX_API LynxResult LYNX_CALL lynx_correct_errors(
    const lynx_plan_t *plan, const lynx_ec_request_t *req, void *const *shards,
    void *workspace, size_t workspace_bytes, lynx_ec_result_t *out_result, const lynx_exec_t *exec);
LYNX_API LynxResult LYNX_CALL lynx_repair_flat(
    const lynx_plan_t *plan, const lynx_schedule_t *schedule, const lynx_flat_io_t *io,
    void *workspace, size_t workspace_bytes, const lynx_exec_t *exec);

/* Segmented views take their workspace from exec. EXACT_SLOTS refers to
 * schedule.exact and SOURCE_SLOTS requires the matching binding_hash. */
LYNX_API LynxResult LYNX_CALL lynx_encode(
    const lynx_plan_t    *plan,
    const lynx_in_t   *in,
    const lynx_out_t  *out,
    const lynx_exec_t *exec);
LYNX_API LynxResult LYNX_CALL lynx_verify(
    const lynx_plan_t    *plan,
    const lynx_in_t   *in,
    const lynx_exec_t *exec);
LYNX_API LynxResult LYNX_CALL lynx_repair_from_slices(
    const lynx_plan_t       *plan,
    const lynx_schedule_t *schedule,
    const lynx_in_t      *in,
    const lynx_out_t     *out,
    const lynx_exec_t    *exec);
LYNX_API LynxResult LYNX_CALL lynx_repair_batch(
    const lynx_plan_t         *plan,
    const lynx_schedule_t   *schedule,
    const lynx_job_t *const *jobs,
    size_t                  count,
    LynxResult             *out_statuses);
LYNX_API LynxResult LYNX_CALL lynx_locate(
    const lynx_plan_t      *plan,
    const lynx_ec_request_t     *ec,
    const lynx_in_t     *in,
    lynx_ec_result_t *out_report,
    const lynx_exec_t   *exec);
LYNX_API LynxResult LYNX_CALL lynx_correct_views(
    const lynx_plan_t      *plan,
    const lynx_ec_request_t     *ec,
    const lynx_out_t    *nodes,
    lynx_ec_result_t *out_report,
    const lynx_exec_t   *exec);
LYNX_API LynxResult LYNX_CALL lynx_digest(
    const lynx_plan_t     *plan,
    const lynx_in_t    *in,
    uint64_t            stripe_id,
    uint64_t            generation,
    const lynx_range_t *leaf,
    lynx_hash_t        *out_hash,
    const lynx_exec_t  *exec);
LYNX_API LynxResult LYNX_CALL lynx_xor_diff(
    const void *old_data,
    const void *new_data,
    void       *diff,
    size_t      bytes);

#undef LYNX_STATIC_ASSERT
#ifdef __cplusplus
}
#endif
#endif /* LYNX_H */
