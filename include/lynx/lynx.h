/*
 * lynx.h — C11 Public ABI for Lynx v1.0.0
 *
 * Profile-agnostic, zero-hidden-allocation, placement-constructed C11 ABI
 * (C++20 extern "C" clean, -fshort-enums immune, -Wpadded clean on LP64,
 * LLP64, i386 ILP32, ARMv7 ILP32, and AArch64).
 *
 * ABI Invariants:
 *   1. Fixed-width ABI fields only: NO bare C `enum` types in public structs.
 *      All enum-valued fields use explicit int32_t / uint32_t / uint64_t types.
 *   2. Zero implicit struct padding: every struct has zero internal or trailing
 *      padding across LP64, LLP64, i386 ILP32, and ARMv7 ILP32 (-Wpadded clean).
 *   3. Extensible records begin with `uint32_t struct_size`; fixed-stride array
 *      elements (lynx_range_t, lynx_piece_t, lynx_region_t, lynx_cost_t,
 *      lynx_source_t, lynx_leaf_t, lynx_frame_t, lynx_epoch_t, lynx_packet_id_t)
 *      are immutable ABI records.
 *   4. Persistent 64-byte wire descriptors (`lynx_wire_descriptor_t`) and
 *      distributed `LXRP` recipes are canonical little-endian byte sequences —
 *      never raw host-memory struct dumps.
 *   5. Zero hidden heap allocations: all plans, schedules, build scratch,
 *      execution workspaces, and accumulators live in caller-supplied 64-byte
 *      aligned arenas. Destroyers run in-place and never free caller memory.
 *   6. Uniform (ptr, count/bytes) ABI rule:
 *        - Any non-zero count or byte length with a NULL pointer MUST return
 *          LYNX_INVALID_ARGUMENT.
 *        - Raw byte spans (lynx_ro_t, lynx_rw_t, lynx_xor_diff) with bytes == 0
 *          accept NULL or non-NULL (e.g. Rust NonNull::dangling()) without
 *          dereferencing.
 *        - Optional / mode-selecting tables (targets/target_count,
 *          pieces/piece_count, regions/region_count, resident/resident_count,
 *          costs/cost_count, leaves/leaf_count) require strict pairing:
 *          (ptr == NULL) != (count == 0) MUST return LYNX_INVALID_ARGUMENT.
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
#else
#define LYNX_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* ========================================================================== */
/* Version, Capacity, Magic & Domain-Separator Constants                      */
/* ========================================================================== */

#define LYNX_VERSION_MAJOR            1u
#define LYNX_VERSION_MINOR            0u
#define LYNX_VERSION_PATCH            0u

/*
 * Upper 16 bits = ABI major (1), lower 16 bits = ABI minor (0).
 * Legacy migration note: supersedes ARCHITECTURE.md's monolithic LYNX_API_VERSION
 * with independent ABI, wire descriptor, and LXRP recipe versions.
 */
#define LYNX_ABI_VERSION              0x00010000u
#define LYNX_WIRE_VERSION             1u
#define LYNX_RECIPE_VERSION           1u

#define LYNX_WIRE_DESCRIPTOR_BYTES    64u
#define LYNX_RECIPE_HEADER_BYTES      48u
#define LYNX_HASH_BYTES               32u
#define LYNX_OBJECT_ID_BYTES          16u
#define LYNX_ALIGNMENT                64u
#define LYNX_GRANULARITY              64u
#define LYNX_MAX_NODES                256u

/* Canonical 4-byte ASCII magic prefixes (exact 4 bytes, no NUL on wire). */
#define LYNX_WIRE_MAGIC               "LYNX"
#define LYNX_WIRE_MAGIC_BYTES         4u
#define LYNX_RECIPE_MAGIC             "LXRP"
#define LYNX_RECIPE_MAGIC_BYTES       4u

/*
 * Integrity domain separators:
 * Each C string literal includes EXACTLY ONE terminating NUL ('\0') byte,
 * matching SHA256("LYNX-STRIPE-V1\0" || ...) [15 bytes] and
 * SHA256("LYNX-LEAF-V1\0" || ...) [13 bytes].
 */
#define LYNX_STRIPE_DIGEST_DOMAIN       "LYNX-STRIPE-V1"
#define LYNX_STRIPE_DIGEST_DOMAIN_BYTES 15u
#define LYNX_LEAF_DIGEST_DOMAIN         "LYNX-LEAF-V1"
#define LYNX_LEAF_DIGEST_DOMAIN_BYTES   13u

/* Sentinel uint32_t indices (distinct roles across pieces, slots, and DAGs). */
#define LYNX_NONE                     UINT32_MAX
#define LYNX_ZERO                     UINT32_MAX
#define LYNX_ROOT                     UINT32_MAX

/* Canonical 64-byte wire descriptor byte offsets (<4s4H5IQ6I, little-endian). */
#define LYNX_WIRE_OFF_MAGIC            0x00u /* 4B: "LYNX"                    */
#define LYNX_WIRE_OFF_WIRE_VERSION     0x04u /* 2B: uint16 LE                 */
#define LYNX_WIRE_OFF_FAMILY           0x06u /* 2B: uint16 LE (LynxCode)      */
#define LYNX_WIRE_OFF_PROFILE          0x08u /* 2B: uint16 LE (LynxProfile)   */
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

/* Canonical 48-byte LXRP distributed recipe header byte offsets (little-endian). */
#define LYNX_RECIPE_OFF_MAGIC          0x00u /* 4B: "LXRP"                    */
#define LYNX_RECIPE_OFF_VERSION        0x04u /* 2B: uint16 LE                 */
#define LYNX_RECIPE_OFF_FLAGS          0x06u /* 2B: uint16 LE (must be 0)     */
#define LYNX_RECIPE_OFF_TOTAL_BYTES    0x08u /* 4B: uint32 LE                 */
#define LYNX_RECIPE_OFF_RESERVED       0x0Cu /* 4B: uint32 LE (must be 0)     */
#define LYNX_RECIPE_OFF_WIRE_HASH      0x10u /* 32B: SHA-256 of wire desc     */

/* ========================================================================== */
/* Fixed-Width ABI Scalar Types (-fshort-enums Immune)                        */
/* ========================================================================== */

typedef int32_t  LynxResult;

typedef uint32_t LynxCode;
typedef uint32_t LynxProfile;
typedef uint32_t LynxLayout;
typedef uint32_t LynxCpuIsa;
typedef uint32_t LynxOperation;
typedef uint32_t LynxIoPolicy;
typedef uint32_t LynxRepairMode;
typedef uint32_t LynxScrubMode;
typedef uint32_t LynxRoute;
typedef uint32_t LynxEcMode;
typedef uint32_t LynxIntegrityScheme;
typedef uint32_t LynxBuildMode;
typedef uint32_t LynxSlotSpace;
typedef uint32_t LynxScrubCoverage;
typedef uint32_t LynxScrubVerdict;

/* ========================================================================== */
/* Result & Status Codes (0 = Success, < 0 = Error, > 0 = Reserved Non-Fatal) */
/* ========================================================================== */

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
    LYNX_ABI_MISMATCH              = -21,
    LYNX_AUTH_REQUIRED             = -22,
    LYNX_BYZANTINE_HELPER_DETECTED = -23,
    LYNX_STALE                     = -24,
    LYNX_DUPLICATE                 = -25,
    LYNX_BAD_STATE                 = -26,
    LYNX_BAD_RECIPE                = -27,
    LYNX_AMBIGUOUS                 = -28,
    LYNX_SEARCH_LIMIT              = -29
};

/* ========================================================================== */
/* Canonical Frozen Wire Registry (Code Families, Profiles, Layouts, ISAs)    */
/* ========================================================================== */

/* Code families (LynxCode). */
enum {
    LYNX_CODE_CLAY       = 1,
    LYNX_CODE_CLAY_MSR   = 1, /* Frozen Clay coupled-layer MSR alias */
    LYNX_CODE_WIDE       = 2, /* Cyclic MDS & flat wide transposed array codes (incl. 230) */
    LYNX_CODE_CYCLIC_MDS = 2, /* Frozen Cyclic MDS alias */
    LYNX_CODE_LRC        = 3, /* Locally Repairable Codes (scalar alpha = 1 & shifted alpha = 4) */
    LYNX_CODE_RACK       = 4  /* Reserved hierarchical rack-aware family (TIER-B) */
};

/*
 * Canonical Profile Registry (LynxProfile).
 *
 * Creation-only selectors (MUST be rejected in stored 64-byte descriptors):
 *   0   = LYNX_PROFILE_AUTO       (alias LYNX_AUTO)
 *   200 = LYNX_CYCLIC_GROUPED_DFT (alias LYNX_GROUPED_DFT)
 *   210 = LYNX_CYCLIC_F2_EXP5     (alias LYNX_F2_EXP5)
 *
 * 4 Active Orthogonal Production Profiles on main:
 *   101 = LYNX_PROFILE_CLAY_SHARED16          (alias LYNX_CLAY_SHARED16; alpha=16 MSR)
 *   230 = LYNX_PROFILE_TRANSPOSE_FLAT_T16     (64+16, alpha=16, E_16=GF(256^16))
 *   300 = LYNX_PROFILE_LRC_MR_SUMRANK         (aliases LYNX_LRC_MR_SUMRANK, LYNX_MR_LRC)
 *   301 = LYNX_PROFILE_LRC_CAUCHY_OPT         (aliases LYNX_LRC_CAUCHY_OPT_DIST, LYNX_CAUCHY_LRC)
 *
 * Archived Arena / Research Profile IDs (preserved on archive/lynx-29-arena;
 * reserved in enum and return LYNX_UNSUPPORTED on main):
 *   100 = LYNX_PROFILE_CLAY_STANDARD, 200..202 = GROUPED_DFT / DFT_G3 / DFT_G4,
 *   210..213 = F2_EXP5 / F2_255 / F2_257 / F2_4369,
 *   305 = LRC_1BYTE_H3_CERTIFIED, 308 = LRC_1BYTE_H4_ORBIT, 309 = LRC_1BYTE_H4_SHIFT4
 *
 * Reserved TIER-B / Future Persistent Profile IDs (return LYNX_UNSUPPORTED in
 * v1.0; kept collision-free so LRC Frontier and v1.1+ profiles append cleanly):
 *   102 = CLAY_DATA_ONLY, 103 = CLAY_SHARED9, 104 = CLAY_FOLDED16 (retired)
 *   203..204 = XOR8_G4/G5, 205 = PIGGYBACK4
 *   220..225 = BINARY4096, BINARY5000, O17, MUTABLE19, BINARY_O17, MONO_SHIFT
 *   231 = LYNX_PROFILE_TRANSPOSE_RACK_T8 (Rack T8, pending relay ABI)
 *   232 = PERM_ARRAY_A16
 *   302..304 = MR_TOWER32, MR_NORMALIZED, MR_MIXED
 *   306 = LRC_VECTOR_HITCHHIKER, 307 = LRC_CAUCHY_GF16_TWISTED (retired; never reuse)
 *   310 = LRC_1BYTE_H2_HALF_SHIFT (TIER-B default), 311..319 = Reserved for LRC Frontier Part 2
 *   400..401 = HYBRID_RACK, RACK_8X10
 */
enum {
    /* Creation-only selectors (rejected in stored descriptors). */
    LYNX_AUTO                          = 0,
    LYNX_PROFILE_AUTO                  = 0,
    LYNX_CYCLIC_GROUPED_DFT            = 200,
    LYNX_GROUPED_DFT                   = 200,
    LYNX_CYCLIC_F2_EXP5                = 210,
    LYNX_F2_EXP5                       = 210,

    /* TIER-A Family 1: Clay Coupled-Layer MSR (2 active persistent IDs). */
    LYNX_PROFILE_CLAY_STANDARD         = 100,
    LYNX_CLAY_MSR                      = 100,
    LYNX_CLAY_SHARED16                 = 101,
    LYNX_PROFILE_CLAY_SHARED16         = 101,
    LYNX_PROFILE_SHARED16_R6           = 105,
    LYNX_SHARED16_R6                   = 105,
    LYNX_PROFILE_FLAT64_R6             = 106,
    LYNX_FLAT64_R6                     = 106,

    /* TIER-A Family 2: Wide-Stripe Cyclic & Transposed Array MDS (6 active IDs). */
    LYNX_PROFILE_CYCLIC_DFT_G3         = 201,
    LYNX_DFT_G3                        = 201,
    LYNX_PROFILE_CYCLIC_DFT_G4         = 202,
    LYNX_DFT_G4                        = 202,
    LYNX_PROFILE_CYCLIC_F2_255         = 211,
    LYNX_F2_255                        = 211,
    LYNX_PROFILE_CYCLIC_F2_257         = 212,
    LYNX_F2_257                        = 212,
    LYNX_PROFILE_CYCLIC_F2_4369        = 213,
    LYNX_F2_4369                       = 213,
    LYNX_PROFILE_TRANSPOSE_FLAT_T16    = 230, /* Family 2 wide transposed array (ratified A0) */
    LYNX_TRANSPOSE_FLAT_T16            = 230,

    /* Family 3: Locally Repairable Codes (300 & 301 active; 305/308/309 archived). */
    LYNX_PROFILE_LRC_MR_SUMRANK        = 300,
    LYNX_LRC_MR_SUMRANK                = 300,
    LYNX_MR_LRC                        = 300,
    LYNX_PROFILE_LRC_CAUCHY_OPT        = 301,
    LYNX_PROFILE_LRC_CAUCHY_OPT_DIST   = 301,
    LYNX_LRC_CAUCHY_OPT_DIST           = 301,
    LYNX_CAUCHY_LRC                    = 301,
    LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED = 305,
    LYNX_LRC_1BYTE_H3                  = 305,
    LYNX_PROFILE_LRC_1BYTE_H4_ORBIT    = 308,
    LYNX_LRC_1BYTE_H4_ORBIT            = 308,
    LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4   = 309,
    LYNX_LRC_1BYTE_H4_SHIFT4           = 309,

    /* Reserved TIER-B persistent IDs (MUST return LYNX_UNSUPPORTED in v1.0). */
    LYNX_PROFILE_CLAY_DATA_ONLY        = 102,
    LYNX_CLAY_DATA_ONLY                = 102,
    LYNX_PROFILE_CLAY_SHARED9          = 103,
    LYNX_CLAY_SHARED9                  = 103,
    LYNX_PROFILE_CLAY_FOLDED16         = 104,
    LYNX_CLAY_FOLDED16                 = 104,
    LYNX_PROFILE_XOR8_G4               = 203,
    LYNX_XOR8_G4                       = 203,
    LYNX_PROFILE_XOR8_G5               = 204,
    LYNX_XOR8_G5                       = 204,
    LYNX_PROFILE_PIGGYBACK4            = 205,
    LYNX_PIGGYBACK4                    = 205,
    LYNX_PROFILE_BINARY4096            = 220,
    LYNX_BINARY4096                    = 220,
    LYNX_PROFILE_BINARY5000            = 221,
    LYNX_BINARY5000                    = 221,
    LYNX_PROFILE_O17                   = 222,
    LYNX_O17                           = 222,
    LYNX_PROFILE_MUTABLE19             = 223,
    LYNX_MUTABLE19                     = 223,
    LYNX_PROFILE_BINARY_O17            = 224,
    LYNX_BINARY_O17                    = 224,
    LYNX_PROFILE_MONO_SHIFT            = 225,
    LYNX_MONO_SHIFT                    = 225,
    LYNX_PROFILE_TRANSPOSE_RACK_T8     = 231,
    LYNX_TRANSPOSE_RACK_T8             = 231,
    LYNX_PROFILE_PERM_ARRAY_A16        = 232,
    LYNX_PERM_ARRAY_A16                = 232,
    LYNX_PROFILE_MR_TOWER32            = 302,
    LYNX_MR_TOWER32                    = 302,
    LYNX_PROFILE_MR_NORMALIZED         = 303,
    LYNX_MR_NORMALIZED                 = 303,
    LYNX_PROFILE_MR_MIXED              = 304,
    LYNX_MR_MIXED                      = 304,
    LYNX_PROFILE_LRC_VECTOR_HITCHHIKER = 306,
    LYNX_LRC_VECTOR_HITCHHIKER         = 306,
    LYNX_PROFILE_LRC_CAUCHY_GF16_TWISTED = 307, /* Retired; never reuse ID 307 */
    LYNX_LRC_CAUCHY_GF16_TWISTED       = 307,
    LYNX_PROFILE_LRC_CAUCHY_GF16_TWIST = 307, /* Short compatibility alias */
    LYNX_PROFILE_LRC_1BYTE_H2_HALF_SHIFT = 310, /* TIER-B default */
    LYNX_LRC_1BYTE_H2_HALF_SHIFT       = 310,
    LYNX_PROFILE_HYBRID_RACK           = 400,
    LYNX_HYBRID_RACK                   = 400,
    LYNX_PROFILE_RACK_8X10             = 401,
    LYNX_RACK_8X10                     = 401
};

/*
 * Canonical Subpacket Storage Layouts (LynxLayout).
 * Active v1.0 IDs: 0..7 (0 = selector only, 1..7 = persistent layouts).
 * Note: layout 6 (LYNX_HELPER_MINIMAX) requires full immutable permutation
 * table check-in before wire vector freeze.
 * Reserved TIER-B IDs: 8 = TILED_CUBE, 9 = WIDE_EQUALITY, 10 = G2_XOR.
 */
enum {
    LYNX_LAYOUT_AUTO           = 0,
    LYNX_LAYOUT_LINEAR         = 1,
    LYNX_LINEAR                = 1,
    LYNX_LAYOUT_BALANCED       = 2, /* Clay C4/C5 quaternary Gray permutation */
    LYNX_BALANCED              = 2,
    LYNX_LAYOUT_HOT_GROUP      = 3, /* Clay single-extent priority group */
    LYNX_HOT_GROUP             = 3,
    LYNX_LAYOUT_SECTOR_AWARE   = 4, /* Clay 4 KiB 2x2 block-packed layout */
    LYNX_SECTOR_AWARE          = 4,
    LYNX_LAYOUT_GRAY_BUCKET    = 5, /* Active GROUPED_DFT <=1..2 extent layout */
    LYNX_GRAY_BUCKET           = 5,
    LYNX_HELPER_MINIMAX        = 6, /* Minimax helper extent permutation */
    LYNX_LAYOUT_HELPER_MINIMAX = 6,
    LYNX_SHARED_ROTATE         = 7, /* Active SHARED16 2-run rotate+odd-swap */
    LYNX_LAYOUT_SHARED_ROTATE  = 7,

    /* Reserved TIER-B layouts (return LYNX_UNSUPPORTED in v1.0). */
    LYNX_LAYOUT_TILED_CUBE     = 8,
    LYNX_TILED_CUBE            = 8,
    LYNX_LAYOUT_WIDE_EQUALITY  = 9,
    LYNX_WIDE_EQUALITY         = 9,
    LYNX_LAYOUT_G2_XOR         = 10,
    LYNX_G2_XOR                = 10
};

/* CPU ISA Selection (LynxCpuIsa). */
enum {
    LYNX_ISA_AUTO        = 0,
    LYNX_ISA_SCALAR      = 1,
    LYNX_SCALAR          = 1,
    LYNX_ISA_SSSE3       = 2,
    LYNX_SSSE3           = 2,
    LYNX_ISA_AVX2        = 3,
    LYNX_AVX2            = 3,
    LYNX_ISA_AVX2_GFNI   = 4,
    LYNX_AVX2_GFNI       = 4,
    LYNX_ISA_AVX512      = 5,
    LYNX_AVX512          = 5,
    LYNX_ISA_AVX512_GFNI = 6,
    LYNX_AVX512_GFNI     = 6,
    LYNX_ISA_NEON        = 7,
    LYNX_NEON            = 7
};

/* ========================================================================== */
/* Capability Bitmask (64-bit UINT64_C macros avoid C11 int enum overflow)    */
/* ========================================================================== */

#define LYNX_CAP_MDS          (UINT64_C(1) << 0)  /* Exact MDS erasure tolerance */
#define LYNX_CAP_MR           (UINT64_C(1) << 1)  /* Maximally Recoverable / PMDS */
#define LYNX_CAP_PMDS         LYNX_CAP_MR         /* Alias for PMDS LRC profiles */
#define LYNX_CAP_RANGE        (UINT64_C(1) << 2)  /* Sub-shard degraded range read */
#define LYNX_CAP_TILE         (UINT64_C(1) << 3)  /* Bounded-memory tiled encode */
#define LYNX_CAP_DELTA        (UINT64_C(1) << 4)  /* Parity-delta update support */
#define LYNX_CAP_SAME_OFFSET  (UINT64_C(1) << 5)  /* Scalar alpha=1 same-offset delta */
#define LYNX_CAP_WITNESS      (UINT64_C(1) << 6)  /* Partial-repair witness check */
#define LYNX_CAP_MK           (UINT64_C(1) << 7)  /* Authenticated collaborative MK */
#define LYNX_CAP_PROJECT      (UINT64_C(1) << 8)  /* Helper-side linear projection */
#define LYNX_CAP_REDUCE       (UINT64_C(1) << 9)  /* In-rack / tree relay reduction */
#define LYNX_CAP_RACK_LOSS    (UINT64_C(1) << 10) /* Certified full-rack failure tolerance */
#define LYNX_CAP_BDD          (UINT64_C(1) << 11) /* Full-radius bounded-distance decode */
#define LYNX_CAP_SCRUB        (UINT64_C(1) << 12) /* Partial / full scrub verification */
#define LYNX_CAP_AUTH_PMDS    (UINT64_C(1) << 13) /* Authenticated PMDS MITM + Gen-MK */
#define LYNX_CAP_LEAVES       (UINT64_C(1) << 14) /* LYNX-LEAF-V1 partial authentication */
#define LYNX_CAP_FLEX         (UINT64_C(1) << 15) /* Flexible helper-count scheduling */

/* ========================================================================== */
/* Operation, Workload, I/O, Repair, Update, Scrub, EC & Distributed Enums    */
/* ========================================================================== */

/* Operation classes for lynx_requirements() and lynx_io_info_t.op (LynxOperation). */
enum {
    LYNX_OP_ENCODE         = 1,
    LYNX_OP_REPAIR         = 2,
    LYNX_OP_UPDATE         = 3,
    LYNX_OP_UPDATE_DELTA   = 3,  /* Frozen ARCHITECTURE.md alias */
    LYNX_OP_SCRUB          = 4,
    LYNX_OP_SCRUB_SLICE    = 4,  /* Frozen ARCHITECTURE.md alias */
    LYNX_OP_VERIFY         = 5,
    LYNX_OP_VERIFY_FULL    = 5,  /* Frozen ARCHITECTURE.md alias */
    LYNX_OP_LOCATE         = 6,
    LYNX_OP_LOCATE_ERRORS  = 6,  /* Frozen ARCHITECTURE.md alias */
    LYNX_OP_CORRECT        = 7,
    LYNX_OP_CORRECT_ERRORS = 7,  /* Frozen ARCHITECTURE.md alias */
    LYNX_OP_TILE           = 8,
    LYNX_OP_PROJECT        = 9,
    LYNX_OP_REDUCE         = 10,
    LYNX_OP_ACCUMULATE     = 11,
    LYNX_OP_FINALIZE       = 12,
    LYNX_OP_DIGEST         = 13,
    LYNX_OP_PRIVATE        = 14
};

/* Cold-path recommendation workload classes (lynx_workload_t.workload). */
enum {
    LYNX_OBJECT  = 1,
    LYNX_MUTABLE = 2,
    LYNX_ARCHIVE = 3,
    LYNX_RACK    = 4
};

/* Node roles (lynx_node_info_t.kind). */
enum {
    LYNX_DATA   = 1,
    LYNX_LOCAL  = 2,
    LYNX_GLOBAL = 3
};

/* Buffer view slot space (lynx_in_t.space, LynxSlotSpace). */
enum {
    LYNX_EXACT_SLOTS  = 0,
    LYNX_SOURCE_SLOTS = 1
};

/* Physical I/O coalescing policy (lynx_io_limits_t.policy, LynxIoPolicy). */
enum {
    LYNX_IO_EXACT                         = 0,
    LYNX_IO_MIN_BYTES                     = 1,
    LYNX_IO_MIN_BYTES_UNDER_REQUEST_LIMIT = 1, /* Frozen ARCHITECTURE.md alias */
    LYNX_IO_MIN_REQUESTS                  = 2,
    LYNX_IO_MIN_ESTIMATED_TIME            = 3
};

/* Logical range role (lynx_range_t.role). */
enum {
    LYNX_STORED     = 0,
    LYNX_NEW_DATA   = 1,
    LYNX_DATA_XOR   = 2,
    LYNX_PARITY_XOR = 3,
    LYNX_FRAME      = 4
};

/* Physical source kind (lynx_source_t.kind). */
enum {
    LYNX_READ     = 1,
    LYNX_RESIDENT = 2,
    LYNX_SUPPLIED = 3
};

/*
 * Repair schedule method (lynx_repair_request_t.method, LynxRepairMode).
 * Legacy migration note: ARCHITECTURE.md's LYNX_REPAIR_RANGE (3) is superseded
 * by explicit `targets`/`target_count`, and LYNX_REPAIR_MIN_FANOUT (5) is
 * superseded by `objective = LYNX_MIN_FANOUT` (IDs 3 and 5 intentionally unused).
 */
enum {
    LYNX_REPAIR_AUTO   = 0,
    LYNX_SINGLE        = 1,
    LYNX_REPAIR_SINGLE = 1, /* Frozen ARCHITECTURE.md alias */
    LYNX_PAIR          = 2,
    LYNX_REPAIR_PAIR   = 2, /* Frozen ARCHITECTURE.md alias */
    LYNX_FULL          = 4,
    LYNX_REPAIR_FULL   = 4, /* Frozen ARCHITECTURE.md alias */
    LYNX_LOCAL_GROUP   = 6,
    LYNX_PROJECTED     = 7,
    LYNX_MULTI         = 8
};

/* Repair planner optimization objective (lynx_repair_request_t.objective). */
enum {
    LYNX_MIN_COST   = 1,
    LYNX_MIN_FANOUT = 2,
    LYNX_MIN_TIME   = 3,
    LYNX_MIN_BYTES  = 4
};

/* Repair input trust policy (lynx_repair_request_t.trust). */
enum {
    LYNX_TRUST_INPUTS   = 1,
    LYNX_REQUIRE_LEAVES = 2
};

/*
 * Repair schedule request constraint flags (lynx_repair_request_t.flags).
 * Distinct from LynxRoute (LYNX_DIRECT / LYNX_STAR / LYNX_TREE / ...):
 *   - LYNX_WHOLE_HELPERS: constrain schedule to whole-shard helper reads.
 *   - LYNX_EQUAL_PACKED:  constrain schedule to uniform per-helper packed lengths
 *                         (required by stock Ceph Squid/Tentacle ECUtil::decode).
 */
enum {
    LYNX_WITNESS       = 1,
    LYNX_WHOLE_HELPERS = 2,
    LYNX_EQUAL_PACKED  = 4
};

/* Partial-repair witness kind (lynx_io_info_t.witness_kind, lynx_diag_t.witness_kind). */
enum {
    LYNX_NO_WITNESS  = 0,
    LYNX_EXTRA_PLANE = 1,
    LYNX_UNUSED_ROW  = 2
};

/* Repair transport / reduction topology route (lynx_repair_request_t.route, LynxRoute). */
enum {
    LYNX_DIRECT    = 0,
    LYNX_STAR      = 1,
    LYNX_TREE      = 2,
    LYNX_PIPE      = 3,
    LYNX_RACK_TREE = 4
};

/* Update input presentation (lynx_update_request_t.input). */
enum {
    LYNX_OLD_NEW   = 1, /* Caller provides stored old bytes + new data bytes */
    LYNX_PREXOR    = 2, /* Caller provides pre-XORed data delta bytes */
    LYNX_RECOMPUTE = 3  /* Full dependency closure for replacement parity (with LYNX_REPLACE only) */
};

/* Separated parity-delta output mode (lynx_update_request_t.result). */
enum {
    LYNX_EMIT    = 1, /* Emit PARITY_XOR delta slices for remote parity nodes */
    LYNX_APPLY   = 2, /* Apply delta in-place onto STORED parity (exact alias allowed) */
    LYNX_REPLACE = 3  /* Write complete replacement STORED parity into disjoint CoW buffer */
};

/* Scrub mode (lynx_scrub_request_t.mode, LynxScrubMode). */
enum {
    LYNX_SCRUB_TARGET      = 1,
    LYNX_SCRUB_TARGET_NODE = 1, /* Frozen ARCHITECTURE.md alias */
    LYNX_SCRUB_PLANE       = 2,
    LYNX_SCRUB_LOCAL       = 3,
    LYNX_SCRUB_LOCAL_GROUP = 3, /* Frozen ARCHITECTURE.md alias */
    LYNX_SCRUB_ROW         = 4,
    LYNX_SCRUB_CHECK_ROW   = 4, /* Frozen ARCHITECTURE.md alias */
    LYNX_SCRUB_DIGIT       = 5,
    LYNX_SCRUB_FULL        = 6
};

/* Schedule construction mode (lynx_build_t.mode, LynxBuildMode). */
enum {
    LYNX_BOUND   = 0, /* Query safe upper bounds (no arenas required) */
    LYNX_MEASURE = 1, /* Compute exact storage_bytes using caller scratch */
    LYNX_BUILD   = 2  /* Construct immutable schedule in caller storage */
};

/* Integrity digest scheme (lynx_integrity_t.scheme, LynxIntegrityScheme). */
enum {
    LYNX_STRIPE_SHA256 = 1, /* Full-stripe "LYNX-STRIPE-V1\0" SHA-256 */
    LYNX_LEAF_SHA256   = 2  /* Partial-repair "LYNX-LEAF-V1\0" SHA-256 leaves */
};

/*
 * Silent-corruption decoding mode (lynx_ec_t.mode, LynxEcMode).
 * Legacy migration note: LYNX_EC_AUTH_PMDS supersedes LYNX_EC_ALLOW_BEYOND_RADIUS_PMDS.
 *
 * Normative Mode / Scheme Acceptance Matrix (lynx_locate / lynx_correct):
 *   - LYNX_EC_BOUNDED_DISTANCE: guaranteed unique decode within 2e + s <= d - 1.
 *     Whenever `exec->auth != NULL` is supplied, full digest verification is
 *     STILL MANDATORY even when syndrome == 0 (returning LYNX_INTEGRITY_FAILURE
 *     on mismatch).
 *   - LYNX_EC_AUTH_MK (TIER-B beyond-radius collaborative/spectral MK):
 *     Requires e + s <= R - 1 AND mandatory `exec->auth != NULL` carrying a
 *     trusted current full-stripe commitment (`scheme == LYNX_STRIPE_SHA256`;
 *     target leaves alone are NOT sufficient). Missing or wrong-scheme auth
 *     MUST be rejected with LYNX_AUTH_REQUIRED BEFORE reading payload bytes.
 *     Full parity equations, unchanged survivors, and full-stripe SHA-256 VTC
 *     verification are MANDATORY even when syndrome == 0 (LYNX_INTEGRITY_FAILURE
 *     on mismatch).
 *   - LYNX_EC_AUTH_PMDS (TIER-A authenticated scalar-PMDS MITM + Gen-MK for
 *     profiles 300/305; 18-probe e = 3 authentication on profile 308 is a
 *     proposed extension pending explicit ratification and is NOT advertised
 *     in LYNX_CAP_AUTH_PMDS until ratified): Requires mandatory
 *     `exec->auth != NULL` carrying a trusted, current full-stripe commitment
 *     (`scheme == LYNX_STRIPE_SHA256`, `"LYNX-STRIPE-V1\0"` domain; partial
 *     `"LYNX-LEAF-V1\0"` leaves alone are NOT sufficient — missing or
 *     wrong-scheme auth MUST return LYNX_AUTH_REQUIRED BEFORE reading payload
 *     bytes). Requires unconditional support budget Delta(I) <= h - 1;
 *     distinguishes MITM (exact low-degree solver; does NOT require full
 *     error-row rank) from Generalized MK (requires full error-row rank == e);
 *     when s > 0, additionally applies erasure projection and union-support
 *     budgeting. Full-lane syndrome replay, unchanged-survivor verification,
 *     full parity re-encode, and full-stripe SHA-256 VTC verification are
 *     MANDATORY on every acceptance path (including syndrome == 0) BEFORE
 *     mutating any caller buffer (LYNX_INTEGRITY_FAILURE on mismatch with zero
 *     caller bytes modified).
 */
enum {
    LYNX_EC_BOUNDED_DISTANCE = 0,
    LYNX_EC_AUTH_MK          = 1,
    LYNX_EC_AUTH_PMDS        = 2
};

/* Machine-readable scrub coverage model (lynx_scrub_result_t.coverage_model). */
enum {
    LYNX_FULL_STRIPE                  = 1, /* All stripe bytes & equations verified */
    LYNX_PARTIAL_SLICE_BEST_EFFORT    = 2, /* Partial slice: blind spots in possibly_blind */
    LYNX_LOCAL_GROUP_EXACT            = 3, /* Exact check within a single LRC local group */
    LYNX_TARGET_EXACT_IF_HELPERS_GOOD = 4  /* Exact for target assuming clean helpers */
};

/* Machine-readable scrub verdict (lynx_scrub_result_t.verdict). */
enum {
    LYNX_PASS = 1,
    LYNX_FAIL = 2
};

/* Distributed computation DAG frame kind (lynx_frame_t.kind). */
enum {
    LYNX_FORWARD = 1,
    LYNX_PROJECT = 2,
    LYNX_REDUCE  = 3
};

/* ========================================================================== */
/* Opaque Placement-Constructed Handles                                       */
/* ========================================================================== */

typedef struct LynxPlan      LynxPlan;
typedef struct lynx_io_plan  lynx_io_plan_t;
typedef lynx_io_plan_t       lynx_repair_plan_t;
typedef lynx_io_plan_t       lynx_scrub_plan_t;
typedef lynx_io_plan_t       lynx_delta_plan_t;
typedef struct lynx_accum    lynx_accum_t;

/* ========================================================================== */
/* Fixed-Stride Value Types & Canonical Wire / LXRP Header Descriptors        */
/* ========================================================================== */

/*
 * Canonical 64-byte opaque little-endian wire descriptor (align 1).
 * NEVER raw-cast `lynx_wire_descriptor_t *` <-> `lynx_wire_header_t *`
 * (align `_Alignof(uint64_t)`): doing so is strict-aliasing and alignment
 * undefined behavior. Always convert via lynx_wire_pack() / lynx_wire_unpack().
 */
typedef struct lynx_wire_descriptor_t {
    uint8_t bytes[LYNX_WIRE_DESCRIPTOR_BYTES];
} lynx_wire_descriptor_t;

/*
 * Unpacked host-endian representation of the 64-byte wire descriptor matching
 * canonical little-endian packing `<4s4H5IQ6I`. Use lynx_wire_pack() /
 * lynx_wire_unpack() rather than raw pointer casts or struct dumps.
 */
typedef struct lynx_wire_header_t {
    uint8_t  magic[LYNX_WIRE_MAGIC_BYTES]; /* "LYNX" */
    uint16_t wire_version;                 /* LYNX_WIRE_VERSION (1) */
    uint16_t family;                       /* LynxCode (1..4) */
    uint16_t profile;                      /* Explicit resolved LynxProfile */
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

/*
 * Unpacked host-endian representation of the 48-byte LXRP recipe prefix.
 * Provisional draft refinement (flags, reserved, widths) to be ratified
 * alongside full canonical LXRP payload serialization rules.
 */
typedef struct lynx_recipe_header_t {
    uint8_t  magic[LYNX_RECIPE_MAGIC_BYTES]; /* "LXRP" */
    uint16_t recipe_version;                 /* LYNX_RECIPE_VERSION (1) */
    uint16_t flags;                          /* Must be 0 in v1 */
    uint32_t total_bytes;                    /* Canonical serialized length */
    uint32_t reserved;                       /* Must be 0 in v1 */
    uint8_t  wire_hash[LYNX_HASH_BYTES];     /* SHA-256 of bound wire desc */
} lynx_recipe_header_t;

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

/* Immutable fixed-stride logical byte range (24 B). */
typedef struct lynx_range_t {
    uint32_t node;
    uint32_t role;
    uint64_t off;
    uint64_t len;
} lynx_range_t;

/*
 * Immutable fixed-stride many-to-many interval piece mapping (32 B).
 * Maps logical `slot[slot_off : slot_off + len]` <-> `buffer[buffer_off : buffer_off + len]`.
 *   - In `lynx_io_info_t.map`: maps exact logical slots -> physical source slots.
 *   - In `lynx_in_t.pieces` / `lynx_out_t.pieces`: maps operation slots -> caller memory buffers.
 * Every required slot MUST have exact complete coverage (holes, duplicate
 * coverage, out-of-bounds indices, and arithmetic overflow MUST be rejected).
 * `buffer == LYNX_ZERO` is PERMITTED ONLY IN INPUT PIECES to represent
 * explicitly known-zero symbols (never silently inferred from failed reads).
 * Pointer-free integer record safe for Go cgo, Rust FFI, and io_uring scatter/gather.
 */
typedef struct lynx_piece_t {
    uint32_t slot;
    uint32_t buffer;
    uint64_t slot_off;
    uint64_t buffer_off;
    uint64_t len;
} lynx_piece_t;

/*
 * Segmented read-only input view (48 B LP64 / 28 B ILP32).
 *   - `pieces == NULL && piece_count == 0`: direct 1:1 buffer-to-slot mode.
 *     Mismatched `(pieces == NULL) != (piece_count == 0)` -> LYNX_INVALID_ARGUMENT.
 *   - `space == LYNX_EXACT_SLOTS`: `binding` MUST be NULL.
 *   - `space == LYNX_SOURCE_SLOTS`: `binding` MUST point to a `lynx_hash_t`
 *     captured BY VALUE from `lynx_io_info_t.binding_hash` AT READ SUBMISSION
 *     TIME (fetching the current schedule hash immediately before decode defeats
 *     stale-binding detection) and compared against the schedule at execution.
 */
typedef struct lynx_in_t {
    uint32_t            struct_size;
    LynxSlotSpace       space;
    const lynx_ro_t    *buffers;
    size_t              count;
    const lynx_piece_t *pieces;
    size_t              piece_count;
    const lynx_hash_t  *binding; /* NULL for EXACT_SLOTS; submission-time hash for SOURCE_SLOTS */
} lynx_in_t;

/* Segmented writable output view (40 B LP64 / 24 B ILP32). */
typedef struct lynx_out_t {
    uint32_t            struct_size;
    uint32_t            flags;
    const lynx_rw_t    *buffers;
    size_t              count;
    const lynx_piece_t *pieces;
    size_t              piece_count;
} lynx_out_t;

/* ========================================================================== */
/* Codec Configuration, Discovery & Node Introspection Records                */
/* ========================================================================== */

/* Codec geometry & profile configuration (40 B). */
typedef struct lynx_config_t {
    uint32_t    struct_size;
    LynxCode    family;
    LynxProfile profile;
    LynxLayout  layout;
    uint32_t    layout_parameter;
    uint32_t    k;
    uint32_t    r;
    uint32_t    l;
    uint64_t    shard_bytes; /* 0 allowed for size-agnostic lynx_describe() */
} lynx_config_t;

/* Cold-path recommendation policy hints (40 B). */
typedef struct lynx_workload_t {
    uint32_t struct_size;
    uint32_t workload;
    uint32_t sector_bytes;
    uint32_t min_distance;
    uint64_t require_caps;
    uint64_t typical_get;
    uint64_t typical_write;
} lynx_workload_t;

/*
 * Resolved plan geometry, shard alignment grid, capabilities, and wire hash
 * (160 B invariant across LP64, LLP64, i386 ILP32, ARMv7 ILP32, and AArch64).
 *
 * `plan_bytes` is deliberately fixed as `uint64_t` in Lynx v1.0.0 so
 * `lynx_info_t` keeps an identical zero-padding 160-byte layout (`plan_bytes@56`,
 * `wire@64`, `wire_hash@128`) across all 32-bit and 64-bit ABIs without
 * platform-specific `#if` padding hacks. `lynx_describe()` / `lynx_plan_create()`
 * still reject plans whose size exceeds host `SIZE_MAX`.
 */
typedef struct lynx_info_t {
    uint32_t               struct_size;
    uint32_t               n;
    uint32_t               alpha;
    uint32_t               symbol_bytes;
    uint32_t               distance;
    LynxCpuIsa             isa;
    uint64_t               caps;
    uint64_t               subpacket_bytes; /* S / alpha for uniform profiles; gcd(L6, L4) subpacket quantum for heterogeneous FLAT64_R6 */
    uint64_t               min_shard_bytes; /* Algebraic floor; bound shards satisfy S >= min_shard_bytes AND S % shard_multiple == 0 */
    uint64_t               shard_multiple;  /* Required divisibility grid (first bindable S = ceil(min/mult) * mult) */
    uint64_t               plan_bytes;
    lynx_wire_descriptor_t wire;
    lynx_hash_t            wire_hash;
} lynx_info_t;

/* Per-node topology & asymmetric capability descriptor (32 B). */
typedef struct lynx_node_info_t {
    uint32_t struct_size;
    uint32_t kind;
    uint32_t local_group;
    uint32_t rack_group;
    uint32_t repair_group;
    uint32_t position;
    uint64_t caps;
} lynx_node_info_t;

/* ========================================================================== */
/* Three-Level Physical I/O Planning, O_DIRECT Regions & Request Records      */
/* ========================================================================== */

/*
 * Caller-authorized backing device region for outward-rounded O_DIRECT I/O (64 B).
 * Maps node interval [node_off, node_off + len) -> device interval starting at
 * `base`. Outward sector rounding MUST stay strictly inside [lo, hi); the planner
 * fails explicitly with LYNX_IO_BUDGET_EXCEEDED / LYNX_BAD_SLICE if unavailable
 * and NEVER silently clamps to device size.
 */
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

/* Per-rack / per-helper cost & timing model parameters (40 B). */
typedef struct lynx_cost_t {
    uint32_t rack;
    uint32_t reserved;
    uint64_t price;
    uint64_t setup_ns;
    uint64_t request_ns;
    uint64_t bytes_per_sec;
} lynx_cost_t;

/* Physical I/O limits, authorized regions, resident ranges & costs (112 B LP64 / 88 B ILP32). */
typedef struct lynx_io_limits_t {
    uint32_t             struct_size;
    LynxIoPolicy         policy;
    uint32_t             sector_bytes;
    uint32_t             max_extents_per_helper;
    uint32_t             max_extents;
    uint32_t             reserved;
    uint64_t             max_transfer;
    uint64_t             max_gap;
    uint64_t             overread_budget;
    uint64_t             max_read;
    uint64_t             max_helper_read;
    const lynx_region_t *regions;
    size_t               region_count;
    const lynx_range_t  *resident;
    size_t               resident_count;
    const lynx_cost_t   *costs;
    size_t               cost_count;
} lynx_io_limits_t;

/* Repair / degraded-range-read planning request (160 B LP64 / 152 B ILP32). */
typedef struct lynx_repair_request_t {
    uint32_t            struct_size;
    LynxRepairMode      method;
    uint32_t            objective;
    uint32_t            flags;       /* LYNX_WITNESS | LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED */
    lynx_mask_t         unavailable; /* Hard exclusions (missing/unusable) */
    lynx_mask_t         slow;        /* Soft exclusion preferences */
    lynx_mask_t         wanted;      /* Nonempty subset of unavailable */
    uint32_t            max_helpers; /* 0 = no additional helper cap */
    uint32_t            trust;       /* LYNX_TRUST_INPUTS / LYNX_REQUIRE_LEAVES */
    uint32_t            leaf_bytes;  /* Leaf granularity for LYNX_REQUIRE_LEAVES */
    LynxRoute           route;       /* LYNX_DIRECT / LYNX_STAR / LYNX_TREE / ... */
    uint32_t            target_rack;
    uint32_t            packet_bytes;
    uint64_t            slow_penalty;
    const lynx_range_t *targets;     /* NULL = full wanted shards */
    size_t              target_count;
} lynx_repair_request_t;

/* Multi-change parity-delta update planning request (64 B LP64 / 56 B ILP32). */
typedef struct lynx_update_request_t {
    uint32_t            struct_size;
    uint32_t            input;  /* LYNX_OLD_NEW / LYNX_PREXOR / LYNX_RECOMPUTE */
    uint32_t            result; /* LYNX_EMIT / LYNX_APPLY / LYNX_REPLACE */
    uint32_t            flags;
    const lynx_range_t *changes;
    size_t              change_count;
    lynx_mask_t         parity; /* Empty mask = all affected parity nodes */
} lynx_update_request_t;

/* Partial or full scrub planning request (40 B). */
typedef struct lynx_scrub_request_t {
    uint32_t      struct_size;
    LynxScrubMode mode;
    uint32_t      index;
    uint32_t      value;
    uint32_t      first_plane;
    uint32_t      plane_count;
    uint64_t      lane_off;
    uint64_t      lane_len;
} lynx_scrub_request_t;

/* Tiled / range-encode planning request (72 B LP64 / 64 B ILP32). */
typedef struct lynx_tile_t {
    uint32_t            struct_size;
    uint32_t            flags;
    uint64_t            lane_off;
    uint64_t            lane_len;
    lynx_mask_t         parity;
    const lynx_range_t *targets;
    size_t              target_count;
} lynx_tile_t;

/* Request-specific schedule construction sizing & placement record (64 B LP64 / 36 B ILP32). */
typedef struct lynx_build_t {
    uint32_t        struct_size;
    LynxBuildMode   mode;          /* LYNX_BOUND / LYNX_MEASURE / LYNX_BUILD */
    lynx_rw_t       storage;       /* Persistent 64B-aligned schedule arena */
    lynx_rw_t       scratch;       /* Temporary 64B-aligned build scratch */
    size_t          storage_bytes; /* Output: required/used storage bytes */
    size_t          scratch_bytes; /* Output: required/used build scratch bytes */
    lynx_io_plan_t *plan;          /* Output: published only on LYNX_BUILD success */
} lynx_build_t;

/* Physical read / resident / supplied source slot descriptor (32 B). */
typedef struct lynx_source_t {
    uint32_t kind;      /* LYNX_READ / LYNX_RESIDENT / LYNX_SUPPLIED */
    uint32_t node;
    uint32_t region;
    uint32_t mem_align;
    uint64_t off;
    uint64_t len;
} lynx_source_t;

/*
 * Complete three-level schedule introspection record (328 B LP64 / 288 B ILP32).
 * Exposes exact ranges, physical/resident/supplied sources, many-to-many piece
 * mapping (`map` / `map_count`), outputs, accounting metrics, and canonical
 * {wire_hash, recipe_hash, binding_hash} identities.
 */
typedef struct lynx_io_info_t {
    uint32_t             struct_size;
    LynxOperation        op;
    LynxRepairMode       method;
    uint32_t             flags;
    uint32_t             helper_count;
    uint32_t             read_count;
    lynx_mask_t          helpers;

    uint64_t             logical_bytes;
    uint64_t             cached_bytes;
    uint64_t             physical_bytes;
    uint64_t             overread_bytes;
    uint64_t             output_bytes;
    uint64_t             network_bytes;
    uint64_t             cross_rack_bytes;
    uint64_t             root_ingress;
    uint64_t             max_helper_bytes;

    uint32_t             max_helper_extents;
    uint32_t             witness_kind;
    uint32_t             trust;
    uint32_t             leaf_bytes;
    LynxRoute            route;
    uint32_t             frame;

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

    lynx_hash_t          wire_hash;
    lynx_hash_t          recipe_hash;
    lynx_hash_t          binding_hash;
} lynx_io_info_t;

/* ========================================================================== */
/* Integrity, Silent-Corruption Correction, Scrub & Diagnostic Records        */
/* ========================================================================== */

/* Immutable partial-repair integrity leaf descriptor (40 B). */
typedef struct lynx_leaf_t {
    uint64_t    generation;
    lynx_hash_t digest;
} lynx_leaf_t;

/*
 * Cryptographic integrity manifest binding (72 B LP64 / 64 B ILP32).
 *   - `LYNX_STRIPE_SHA256`: trusted, current full-stripe commitment
 *     ("LYNX-STRIPE-V1\0"); `leaves` MUST be NULL and `leaf_count == 0`.
 *     Mandatory for LYNX_EC_AUTH_PMDS and LYNX_EC_AUTH_MK (missing or
 *     wrong-scheme auth MUST return LYNX_AUTH_REQUIRED before reading payload
 *     bytes); requires full-lane syndrome replay, unchanged-survivor
 *     verification, full parity re-encode, and full-stripe SHA-256 verification
 *     before mutating any caller buffer on every acceptance path, including
 *     when syndrome == 0 (and whenever supplied in LYNX_EC_BOUNDED_DISTANCE /
 *     lynx_verify).
 *   - `LYNX_LEAF_SHA256`: partial-repair target leaves ("LYNX-LEAF-V1\0") in
 *     canonical (node, offset) order (`(leaves == NULL) != (leaf_count == 0)`
 *     -> LYNX_INVALID_ARGUMENT). Sufficient for LYNX_REQUIRE_LEAVES repair,
 *     NOT sufficient by itself for full-stripe authenticated MK/PMDS.
 */
typedef struct lynx_integrity_t {
    uint32_t           struct_size;
    LynxIntegrityScheme scheme; /* LYNX_STRIPE_SHA256 / LYNX_LEAF_SHA256 */
    uint64_t           stripe_id;
    uint64_t           generation;
    lynx_hash_t        expected_digest;
    const lynx_leaf_t *leaves;
    size_t             leaf_count;
} lynx_integrity_t;

/* Shared error-location / error-correction parameters (48 B). */
typedef struct lynx_ec_t {
    uint32_t    struct_size;
    LynxEcMode  mode;
    uint32_t    max_errors;
    uint32_t    flags;
    lynx_mask_t erased;
} lynx_ec_t;

/* Silent-corruption location / correction report (88 B). */
typedef struct lynx_error_report_t {
    uint32_t    struct_size;
    LynxEcMode  mode;
    uint32_t    errors;
    uint32_t    erasures;
    uint32_t    rank;
    uint32_t    authenticated;
    lynx_mask_t error_nodes;
    lynx_mask_t erased_nodes;
} lynx_error_report_t;

/* Machine-readable scrub coverage & verdict record (104 B). */
typedef struct lynx_scrub_result_t {
    uint32_t          struct_size;
    LynxScrubCoverage coverage_model;
    LynxScrubVerdict  verdict;
    LynxScrubMode     mode;
    uint32_t          index;
    uint32_t          value;
    uint64_t          tested_bytes;
    uint64_t          equations;
    lynx_mask_t       read_nodes;
    lynx_mask_t       possibly_blind;
} lynx_scrub_result_t;

/* Opt-in failure / witness diagnostic record (72 B). */
typedef struct lynx_diag_t {
    uint32_t     struct_size;
    uint32_t     witness_kind;
    LynxResult   status;
    uint32_t     first_frame;
    lynx_mask_t  suspects;
    lynx_range_t first_failure;
} lynx_diag_t;

/* ========================================================================== */
/* Synchronous Caller-Owned Execution Context & Sizing Records                */
/* ========================================================================== */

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
 * Synchronous execution environment (56 B LP64 / 32 B ILP32).
 *   - `parallel_for == NULL` selects serial execution and REQUIRES `workers == 1`.
 *   - A supplied `parallel_for` callback MUST partition `[0, count)` exactly
 *     once, invoke `task` with worker IDs in `[0, workers)` without concurrent
 *     reuse of the same worker ID, join every task before returning, never throw
 *     across C boundaries, and retain no task arguments after return.
 */
typedef struct lynx_exec_t {
    uint32_t                struct_size;
    uint32_t                workers;
    lynx_rw_t               workspace;
    LynxParallelForFn       parallel_for;
    void                   *ctx;
    const lynx_integrity_t *auth;
    lynx_diag_t            *diag;
} lynx_exec_t;

/* Execution workspace & accumulator state sizing output (32 B LP64 / 20 B ILP32). */
typedef struct lynx_need_t {
    uint32_t struct_size;
    uint32_t alignment;
    size_t   workspace_bytes; /* Includes staging_bytes */
    size_t   staging_bytes;
    size_t   state_bytes;     /* Separate persistent accumulator arena size */
} lynx_need_t;

/* Multi-stripe batch job descriptor (32 B LP64 / 20 B ILP32). */
typedef struct lynx_job_t {
    uint32_t           struct_size;
    uint32_t           flags;
    const lynx_in_t   *in;
    const lynx_out_t  *out;
    const lynx_exec_t *exec;
} lynx_job_t;

/* ========================================================================== */
/* Distributed Repair Computation DAG & Packet Identity Records (LXRP)        */
/* ========================================================================== */

/* Immutable DAG frame descriptor (56 B). */
typedef struct lynx_frame_t {
    uint32_t from;
    uint32_t to;
    uint32_t kind; /* LYNX_FORWARD / LYNX_PROJECT / LYNX_REDUCE */
    uint32_t basis;
    uint32_t transform;
    uint32_t stream;
    uint32_t packet;
    uint32_t reserved;
    uint64_t bit_offset;
    uint64_t valid_bits;
    uint32_t first_parent;
    uint32_t parent_count;
} lynx_frame_t;

/* Read-only DAG introspection view (40 B LP64 / 24 B ILP32). */
typedef struct lynx_graph_t {
    uint32_t            struct_size;
    uint32_t            version;
    const lynx_frame_t *frames;
    size_t              frame_count;
    const uint32_t     *parents;
    size_t              parent_count;
} lynx_graph_t;

/* Immutable repair attempt epoch identifier (40 B). */
typedef struct lynx_epoch_t {
    uint8_t  object[LYNX_OBJECT_ID_BYTES];
    uint64_t stripe_id;
    uint64_t generation;
    uint64_t attempt;
} lynx_epoch_t;

/* Immutable distributed packet identity (80 B). */
typedef struct lynx_packet_id_t {
    lynx_hash_t  recipe_hash;
    lynx_epoch_t epoch;
    uint32_t     frame;
    uint32_t     reserved;
} lynx_packet_id_t;

/* ========================================================================== */
/* Mandatory Compile-Time ABI Invariants (Embedded Directly in lynx.h)        */
/* ========================================================================== */

LYNX_STATIC_ASSERT(sizeof(LynxResult) == 4,              "LynxResult must be 4B");
LYNX_STATIC_ASSERT(sizeof(LynxCode) == 4,                "LynxCode must be 4B");
LYNX_STATIC_ASSERT(sizeof(LynxProfile) == 4,             "LynxProfile must be 4B");
LYNX_STATIC_ASSERT(sizeof(LynxLayout) == 4,              "LynxLayout must be 4B");
LYNX_STATIC_ASSERT(sizeof(LynxCpuIsa) == 4,              "LynxCpuIsa must be 4B");
LYNX_STATIC_ASSERT(sizeof(LynxOperation) == 4,           "LynxOperation must be 4B");
LYNX_STATIC_ASSERT(sizeof(LynxIoPolicy) == 4,            "LynxIoPolicy must be 4B");
LYNX_STATIC_ASSERT(sizeof(LynxRepairMode) == 4,          "LynxRepairMode must be 4B");
LYNX_STATIC_ASSERT(sizeof(LynxScrubMode) == 4,           "LynxScrubMode must be 4B");
LYNX_STATIC_ASSERT(sizeof(LynxRoute) == 4,               "LynxRoute must be 4B");
LYNX_STATIC_ASSERT(sizeof(LynxEcMode) == 4,              "LynxEcMode must be 4B");
LYNX_STATIC_ASSERT(sizeof(lynx_wire_descriptor_t) == 64, "wire descriptor must be 64B");
LYNX_STATIC_ASSERT(sizeof(lynx_wire_header_t) == 64,     "wire header must be 64B");
LYNX_STATIC_ASSERT(sizeof(lynx_recipe_header_t) == 48,   "LXRP header must be 48B");
LYNX_STATIC_ASSERT(sizeof(lynx_hash_t) == 32,            "hash must be 32B");
LYNX_STATIC_ASSERT(sizeof(lynx_mask_t) == 32,            "mask must be 32B");
LYNX_STATIC_ASSERT(sizeof(lynx_range_t) == 24,           "range must be 24B");
LYNX_STATIC_ASSERT(offsetof(lynx_range_t, off) == 8,     "range.off must be at +8");
LYNX_STATIC_ASSERT(sizeof(lynx_piece_t) == 32,           "piece must be 32B");
LYNX_STATIC_ASSERT(offsetof(lynx_piece_t, len) == 24,    "piece.len must be at +24");
LYNX_STATIC_ASSERT(sizeof(lynx_info_t) == 160,           "info must be 160B");
LYNX_STATIC_ASSERT(sizeof(lynx_region_t) == 64,          "region must be 64B");
LYNX_STATIC_ASSERT(sizeof(lynx_leaf_t) == 40,            "leaf must be 40B");
LYNX_STATIC_ASSERT(sizeof(lynx_frame_t) == 56,           "frame must be 56B");
LYNX_STATIC_ASSERT(sizeof(lynx_packet_id_t) == 80,       "packet_id must be 80B");
LYNX_STATIC_ASSERT(sizeof(LYNX_STRIPE_DIGEST_DOMAIN) == LYNX_STRIPE_DIGEST_DOMAIN_BYTES,
                   "stripe digest domain must include exact 1 NUL byte");
LYNX_STATIC_ASSERT(sizeof(LYNX_LEAF_DIGEST_DOMAIN) == LYNX_LEAF_DIGEST_DOMAIN_BYTES,
                   "leaf digest domain must include exact 1 NUL byte");

/* ========================================================================== */
/* Lifecycle, Discovery, Wire Packing & Sizing Support                        */
/* ========================================================================== */

LYNX_API uint32_t    LYNX_CALL lynx_abi_version(void);
LYNX_API const char *LYNX_CALL lynx_result_string(LynxResult result);
LYNX_API LynxCpuIsa  LYNX_CALL lynx_detected_isa(void);

/* Cold-path 64-byte aligned arena convenience allocators (never used internally). */
LYNX_API void       *LYNX_CALL lynx_alloc_aligned(size_t bytes);
LYNX_API void        LYNX_CALL lynx_free_aligned(void *ptr);

/* Canonical little-endian wire descriptor pack/unpack (<4s4H5IQ6I). */
LYNX_API LynxResult  LYNX_CALL lynx_wire_pack(
    const lynx_wire_header_t *hdr,
    lynx_wire_descriptor_t   *out_wire);

LYNX_API LynxResult  LYNX_CALL lynx_wire_unpack(
    const lynx_wire_descriptor_t *wire,
    lynx_wire_header_t           *out_hdr);

LYNX_API LynxResult  LYNX_CALL lynx_inspect_wire(
    const lynx_wire_descriptor_t *wire,
    lynx_config_t                *out_cfg);

LYNX_API LynxResult  LYNX_CALL lynx_recommend_profile(
    const lynx_config_t   *requested,
    const lynx_workload_t *workload,
    lynx_config_t         *out_cfg);

/*
 * Exactly one of `cfg` or `wire` MUST be non-NULL.
 * Populates {symbol_bytes, min_shard_bytes, shard_multiple, plan_bytes, caps,
 * wire, wire_hash}. `cfg->shard_bytes == 0` is permitted for geometry queries.
 */
LYNX_API LynxResult  LYNX_CALL lynx_describe(
    const lynx_config_t          *cfg,
    const lynx_wire_descriptor_t *wire,
    LynxCpuIsa                    isa,
    lynx_info_t                  *out_info);

LYNX_API LynxResult  LYNX_CALL lynx_plan_info(
    const LynxPlan *plan,
    lynx_info_t    *out_info);

LYNX_API LynxResult  LYNX_CALL lynx_node_info(
    const LynxPlan   *plan,
    uint32_t          node_index,
    lynx_node_info_t *out_info);

LYNX_API LynxResult  LYNX_CALL lynx_plane_slot(
    const LynxPlan *plan,
    uint32_t        node_index,
    uint32_t        logical_plane,
    uint32_t       *out_physical_slot);

/* In-place destroyers (NULL-safe; NEVER free caller-supplied arenas). */
LYNX_API void        LYNX_CALL lynx_plan_destroy(LynxPlan *plan);

LYNX_API LynxResult  LYNX_CALL lynx_io_plan_info(
    const lynx_io_plan_t *schedule,
    lynx_io_info_t       *out_info);

LYNX_API void        LYNX_CALL lynx_io_plan_destroy(lynx_io_plan_t *schedule);

/*
 * Execution workspace & accumulator state sizing (caller-owned zero-malloc).
 * `descriptors` MUST be the total count of buffer and piece entries across all
 * execution views (`in->count + in->piece_count + out->count + out->piece_count`),
 * bounding preflight traversal and overlap-validation scratch.
 */
LYNX_API LynxResult  LYNX_CALL lynx_requirements(
    const LynxPlan       *plan,
    LynxOperation         op,
    const lynx_io_plan_t *schedule,
    const lynx_ec_t      *ec,
    uint32_t              workers,
    size_t                descriptors,
    lynx_need_t          *out_need);

/* ========================================================================== */
/* Layer 1 Core: The 10-Function Ordinary Workflow                            */
/* ========================================================================== */

/* 1. Placement-construct an immutable codec plan in caller-owned 64B arena. */
LYNX_API LynxResult LYNX_CALL lynx_plan_create(
    const lynx_config_t          *cfg,
    const lynx_wire_descriptor_t *wire,
    LynxCpuIsa                    isa,
    void                         *plan_storage,
    size_t                        plan_storage_bytes,
    LynxPlan                    **out_plan);

/* 2. Systematic full-stripe encode (whole-shard or segmented scatter/gather). */
LYNX_API LynxResult LYNX_CALL lynx_encode(
    const LynxPlan    *plan,
    const lynx_in_t   *in,
    const lynx_out_t  *out,
    const lynx_exec_t *exec);

/* 3. Plan repair / degraded-range-read schedule (LYNX_BOUND/MEASURE/BUILD). */
LYNX_API LynxResult LYNX_CALL lynx_plan_repair(
    const LynxPlan              *plan,
    const lynx_repair_request_t *request,
    const lynx_io_limits_t      *limits,
    lynx_build_t                *build);

/* 4. Primary transactional slice-planned repair (destination untouched on error). */
LYNX_API LynxResult LYNX_CALL lynx_repair_from_slices(
    const LynxPlan       *plan,
    const lynx_io_plan_t *schedule,
    const lynx_in_t      *in,
    const lynx_out_t     *out,
    const lynx_exec_t    *exec);

/* 5. Plan separated parity-delta update (LYNX_EMIT / LYNX_APPLY / LYNX_REPLACE). */
LYNX_API LynxResult LYNX_CALL lynx_plan_update(
    const LynxPlan              *plan,
    const lynx_update_request_t *request,
    const lynx_io_limits_t      *limits,
    lynx_build_t                *build);

/* 6. Execute parity-delta emission, in-place application, or CoW replacement. */
LYNX_API LynxResult LYNX_CALL lynx_update_delta(
    const LynxPlan       *plan,
    const lynx_io_plan_t *schedule,
    const lynx_in_t      *in,
    const lynx_out_t     *out,
    const lynx_exec_t    *exec);

/* 7. Plan partial or full scrub schedule. */
LYNX_API LynxResult LYNX_CALL lynx_plan_scrub(
    const LynxPlan             *plan,
    const lynx_scrub_request_t *request,
    const lynx_io_limits_t     *limits,
    lynx_build_t               *build);

/* 8. Execute scrub returning explicit coverage_model, verdict & possibly_blind. */
LYNX_API LynxResult LYNX_CALL lynx_scrub(
    const LynxPlan       *plan,
    const lynx_io_plan_t *schedule,
    const lynx_in_t      *in,
    lynx_scrub_result_t  *out_result,
    const lynx_exec_t    *exec);

/* 9. Full-stripe equation + optional cryptographic integrity verification. */
LYNX_API LynxResult LYNX_CALL lynx_verify(
    const LynxPlan    *plan,
    const lynx_in_t   *in,
    const lynx_exec_t *exec);

/* 10. Transactional in-place silent-corruption & erasure healing (VTC pipeline). */
LYNX_API LynxResult LYNX_CALL lynx_correct(
    const LynxPlan      *plan,
    const lynx_ec_t     *ec,
    const lynx_out_t    *nodes,
    lynx_error_report_t *out_report,
    const lynx_exec_t   *exec);

/* ========================================================================== */
/* Layer 2 Extended: Range Encode, Degraded Read, CoW, Delta XOR, Batch, Flat */
/* ========================================================================== */

LYNX_API LynxResult LYNX_CALL lynx_plan_encode_range(
    const LynxPlan         *plan,
    const lynx_tile_t      *tile,
    const lynx_io_limits_t *limits,
    lynx_build_t           *build);

/*
 * Rebind an existing schedule to new physical I/O limits/regions while
 * preserving the mathematical recipe, exact inputs/outputs, and helper set
 * (produces a new physical mapping and `binding_hash`).
 */
LYNX_API LynxResult LYNX_CALL lynx_rebind_io(
    const LynxPlan         *plan,
    const lynx_io_plan_t   *schedule,
    const lynx_io_limits_t *limits,
    lynx_build_t           *build);

LYNX_API LynxResult LYNX_CALL lynx_encode_range(
    const LynxPlan       *plan,
    const lynx_io_plan_t *schedule,
    const lynx_in_t      *in,
    const lynx_out_t     *out,
    const lynx_exec_t    *exec);

LYNX_API LynxResult LYNX_CALL lynx_degraded_read_range(
    const LynxPlan       *plan,
    const lynx_io_plan_t *schedule,
    const lynx_in_t      *in,
    const lynx_out_t     *out,
    const lynx_exec_t    *exec);

/* Zero-copy unpublished scratch destination repair (caller publishes on OK). */
LYNX_API LynxResult LYNX_CALL lynx_repair_private(
    const LynxPlan       *plan,
    const lynx_io_plan_t *schedule,
    const lynx_in_t      *in,
    const lynx_out_t     *scratch_pages,
    const lynx_exec_t    *exec);

/* Pure XOR diff helper (`diff == old_data` exact alias permitted). */
LYNX_API LynxResult LYNX_CALL lynx_xor_diff(
    const void *old_data,
    const void *new_data,
    void       *diff,
    size_t      bytes);

/* Read-only silent-corruption location (erased input slots may be NULL). */
LYNX_API LynxResult LYNX_CALL lynx_locate(
    const LynxPlan      *plan,
    const lynx_ec_t     *ec,
    const lynx_in_t     *in,
    lynx_error_report_t *out_report,
    const lynx_exec_t   *exec);

/* Domain-separated SHA-256 digest (leaf == NULL -> STRIPE-V1; else LEAF-V1). */
LYNX_API LynxResult LYNX_CALL lynx_digest(
    const LynxPlan     *plan,
    const lynx_in_t    *in,
    uint64_t            stripe_id,
    uint64_t            generation,
    const lynx_range_t *leaf,
    lynx_hash_t        *out_hash,
    const lynx_exec_t  *exec);

/* Independent multi-stripe batch execution sharing one immutable schedule. */
LYNX_API LynxResult LYNX_CALL lynx_repair_batch(
    const LynxPlan         *plan,
    const lynx_io_plan_t   *schedule,
    const lynx_job_t *const *jobs,
    size_t                  count,
    LynxResult             *out_statuses);

/*
 * Flat, pointer-free-table Go / cgo-safe repair entry point.
 * All pointer-bearing structs are constructed on the C stack; `input_pieces`
 * and `output_pieces` use `buffer == 0` referencing `src_data` / `dst_data`.
 * Leaf-authentication pairing contract:
 *   - `leaves == NULL && leaf_count == 0`: runs without leaf manifest (`auth = NULL`).
 *   - `leaves != NULL && leaf_count > 0`: binds a `LYNX_LEAF_SHA256`
 *     `lynx_integrity_t` using `(stripe_id, generation, leaves, leaf_count)`.
 *   - `(leaves == NULL) != (leaf_count == 0)`: MUST return LYNX_INVALID_ARGUMENT.
 */
LYNX_API LynxResult LYNX_CALL lynx_repair_flat(
    const LynxPlan       *plan,
    const lynx_io_plan_t *schedule,
    LynxSlotSpace         space,
    const lynx_hash_t    *binding,
    const void           *src_data,
    size_t                src_bytes,
    const lynx_piece_t   *input_pieces,
    size_t                input_piece_count,
    void                 *dst_data,
    size_t                dst_bytes,
    const lynx_piece_t   *output_pieces,
    size_t                output_piece_count,
    void                 *workspace,
    size_t                workspace_bytes,
    uint64_t              stripe_id,
    uint64_t              generation,
    const lynx_leaf_t    *leaves,
    size_t                leaf_count,
    lynx_diag_t          *out_diag);

/* ========================================================================== */
/* Layer 2 Extended: Distributed Repair & LXRP Framing (v1.0 Extension Point) */
/* ========================================================================== */

/*
 * Serialize an immutable schedule into canonical little-endian LXRP bytes.
 * Sizing & capacity contract (`out_written` MUST be non-NULL):
 *   - Query mode: `out_buf == NULL && out_cap == 0` writes exact required byte
 *     length to `*out_written` and returns LYNX_SUCCESS.
 *   - Invalid buffer: `out_buf == NULL && out_cap > 0` returns
 *     LYNX_INVALID_ARGUMENT without modifying `*out_written`.
 *   - Insufficient capacity: `out_buf != NULL && out_cap < required` writes
 *     `*out_written = required` and returns LYNX_STORAGE_TOO_SMALL.
 */
LYNX_API LynxResult LYNX_CALL lynx_recipe_export(
    const lynx_io_plan_t *schedule,
    void                 *out_buf,
    size_t                out_cap,
    size_t               *out_written);

LYNX_API LynxResult LYNX_CALL lynx_recipe_import(
    const LynxPlan *plan,
    const void     *recipe_buf,
    size_t          recipe_bytes,
    lynx_build_t   *build);

LYNX_API LynxResult LYNX_CALL lynx_graph(
    const lynx_io_plan_t *schedule,
    lynx_graph_t         *out_graph);

LYNX_API LynxResult LYNX_CALL lynx_helper_plan(
    const LynxPlan         *plan,
    const lynx_io_plan_t   *schedule,
    uint32_t                frame_index,
    const lynx_io_limits_t *limits,
    lynx_build_t           *build);

LYNX_API LynxResult LYNX_CALL lynx_helper_project(
    const LynxPlan       *plan,
    const lynx_io_plan_t *schedule,
    const lynx_in_t      *in,
    const lynx_out_t     *out,
    const lynx_exec_t    *exec);

LYNX_API LynxResult LYNX_CALL lynx_rack_aggregate(
    const LynxPlan         *plan,
    const lynx_io_plan_t   *schedule,
    const lynx_packet_id_t *result_id,
    const lynx_packet_id_t *parent_ids,
    size_t                  parent_count,
    const lynx_in_t        *in,
    const lynx_out_t       *out,
    const lynx_exec_t      *exec);

LYNX_API LynxResult LYNX_CALL lynx_repair_begin(
    const LynxPlan       *plan,
    const lynx_io_plan_t *schedule,
    const lynx_epoch_t   *epoch,
    void                 *state_storage,
    size_t                state_bytes,
    lynx_accum_t        **out_accum);

LYNX_API LynxResult LYNX_CALL lynx_repair_accumulate(
    lynx_accum_t           *accum,
    const lynx_packet_id_t *packet_id,
    const lynx_in_t        *in,
    const lynx_exec_t      *exec);

LYNX_API LynxResult LYNX_CALL lynx_repair_finalize(
    lynx_accum_t      *accum,
    const lynx_out_t  *out,
    const lynx_exec_t *exec);

/* In-place destroyer (NULL-safe; NEVER frees caller-supplied state arena). */
LYNX_API void       LYNX_CALL lynx_repair_destroy(lynx_accum_t *accum);

#undef LYNX_STATIC_ASSERT

#ifdef __cplusplus
}
#endif

#endif /* LYNX_H */
