/*
 * test_abi_layout.c — Exhaustive C11 Static Layout, Zero-Padding,
 * Enum/Macro Uniqueness, Signature Pin & Cross-ABI Verification for lynx.h.
 *
 * Self-contained: compiles cleanly in both hosted C11 and freestanding C11
 * (LP64, LLP64, i386 ILP32, ARMv7 ILP32) under:
 *   -std=c11 -Wall -Wextra -Wpedantic -Werror -Wconversion -Wshadow -Wpadded
 *   (both with and without -fshort-enums).
 */

#include "lynx/lynx.h"
#include "lynx/lynx.h" /* Double-inclusion guard check */

/* ========================================================================== */
/* 1. Platform ABI Detection & Pointer-Width Constants                        */
/* ========================================================================== */

#define P_SZ  (sizeof(void *))
#define Z_SZ  (sizeof(size_t))
#define PZ_SZ (P_SZ + Z_SZ)

#define A_U1  ((size_t)1u)
#define A_U32 (_Alignof(uint32_t))
#define A_U64 (_Alignof(uint64_t))
#define A_PTR (_Alignof(void *))
#define A_MAX(a, b) (((a) > (b)) ? (a) : (b))

_Static_assert(P_SZ == 4u || P_SZ == 8u, "Expected 32-bit or 64-bit pointers");
_Static_assert(P_SZ == Z_SZ, "Expected sizeof(size_t) == sizeof(void*)");

/* ========================================================================== */
/* 2. Version, Magic, Sentinel & Domain-Separator Contracts                   */
/* ========================================================================== */

_Static_assert(LYNX_VERSION_MAJOR == 1u && LYNX_VERSION_MINOR == 0u && LYNX_VERSION_PATCH == 0u,
               "v1.0.0 version mismatch");
_Static_assert(LYNX_ABI_VERSION == 0x00010000u, "ABI version mismatch");
_Static_assert((LYNX_ABI_VERSION >> 16u) == 1u && (LYNX_ABI_VERSION & 0xFFFFu) == 0u,
               "ABI version major/minor packing mismatch");
_Static_assert(LYNX_WIRE_VERSION == 1u, "wire version must be 1");
_Static_assert(LYNX_RECIPE_VERSION == 1u, "recipe version must be 1");
_Static_assert(LYNX_WIRE_DESCRIPTOR_BYTES == 64u, "wire descriptor must be 64B");
_Static_assert(LYNX_RECIPE_HEADER_BYTES == 48u, "LXRP header must be 48B");
_Static_assert(LYNX_HASH_BYTES == 32u, "hash must be 32B");
_Static_assert(LYNX_OBJECT_ID_BYTES == 16u, "object id must be 16B");
_Static_assert(LYNX_ALIGNMENT == 64u && LYNX_GRANULARITY == 64u, "64B alignment/granularity");
_Static_assert(LYNX_MAX_NODES == 256u, "256-node capacity");
_Static_assert(sizeof(LYNX_WIRE_MAGIC) == LYNX_WIRE_MAGIC_BYTES + 1u, "LYNX magic length");
_Static_assert(sizeof(LYNX_RECIPE_MAGIC) == LYNX_RECIPE_MAGIC_BYTES + 1u, "LXRP magic length");
_Static_assert(sizeof(LYNX_STRIPE_DIGEST_DOMAIN) == 15u && LYNX_STRIPE_DIGEST_DOMAIN_BYTES == 15u,
               "LYNX-STRIPE-V1 + exact 1 NUL byte");
_Static_assert(sizeof(LYNX_LEAF_DIGEST_DOMAIN) == 13u && LYNX_LEAF_DIGEST_DOMAIN_BYTES == 13u,
               "LYNX-LEAF-V1 + exact 1 NUL byte");
_Static_assert(LYNX_NONE == UINT32_MAX && LYNX_ZERO == UINT32_MAX && LYNX_ROOT == UINT32_MAX,
               "sentinel values");

/* ========================================================================== */
/* 3. Fixed-Width Scalar Typedefs (Strict C11 _Generic Exact-Type Pins)       */
/* ========================================================================== */

#define CHECK_EXACT_I32(T)                                                     \
    _Static_assert(sizeof(T) == 4u && _Generic((T)0, int32_t: 1, default: 0),  \
                   #T " must be exact int32_t")
#define CHECK_EXACT_U32(T)                                                     \
    _Static_assert(sizeof(T) == 4u && _Generic((T)0, uint32_t: 1, default: 0), \
                   #T " must be exact uint32_t")

CHECK_EXACT_I32(LynxResult);
CHECK_EXACT_U32(LynxCode);
CHECK_EXACT_U32(LynxProfile);
CHECK_EXACT_U32(LynxLayout);
CHECK_EXACT_U32(LynxCpuIsa);
CHECK_EXACT_U32(LynxOperation);
CHECK_EXACT_U32(LynxIoPolicy);
CHECK_EXACT_U32(LynxRepairMode);
CHECK_EXACT_U32(LynxScrubMode);
CHECK_EXACT_U32(LynxRoute);
CHECK_EXACT_U32(LynxEcMode);
CHECK_EXACT_U32(LynxIntegrityScheme);
CHECK_EXACT_U32(LynxBuildMode);
CHECK_EXACT_U32(LynxSlotSpace);
CHECK_EXACT_U32(LynxScrubCoverage);
CHECK_EXACT_U32(LynxScrubVerdict);

/* ========================================================================== */
/* 4. Exhaustive Numeric Registry, Alias & Individual Bitmask Value Pins      */
/* ========================================================================== */

/* All 30 LynxResult status codes pinned individually. */
_Static_assert(LYNX_SUCCESS                   ==   0, "res 0");
_Static_assert(LYNX_INVALID_ARGUMENT          ==  -1, "res -1");
_Static_assert(LYNX_INVALID_SIZE              ==  -2, "res -2");
_Static_assert(LYNX_BAD_ALIGNMENT             ==  -3, "res -3");
_Static_assert(LYNX_INVALID_GEOMETRY          ==  -4, "res -4");
_Static_assert(LYNX_UNSUPPORTED               ==  -5, "res -5");
_Static_assert(LYNX_PLATFORM_UNSUPPORTED      ==  -6, "res -6");
_Static_assert(LYNX_NOT_INITIALIZED           ==  -7, "res -7");
_Static_assert(LYNX_WORKSPACE_TOO_SMALL       ==  -8, "res -8");
_Static_assert(LYNX_STORAGE_TOO_SMALL         ==  -9, "res -9");
_Static_assert(LYNX_NEED_MORE_DATA            == -10, "res -10");
_Static_assert(LYNX_DATA_CORRUPTED            == -11, "res -11");
_Static_assert(LYNX_UNCORRECTABLE             == -12, "res -12");
_Static_assert(LYNX_OVERLAP                   == -13, "res -13");
_Static_assert(LYNX_OVERFLOW                  == -14, "res -14");
_Static_assert(LYNX_BAD_SLICE                 == -15, "res -15");
_Static_assert(LYNX_IO_BUDGET_EXCEEDED        == -16, "res -16");
_Static_assert(LYNX_WIRE_MISMATCH             == -17, "res -17");
_Static_assert(LYNX_INTEGRITY_FAILURE         == -18, "res -18");
_Static_assert(LYNX_OUT_OF_MEMORY             == -19, "res -19");
_Static_assert(LYNX_INTERNAL_ERROR            == -20, "res -20");
_Static_assert(LYNX_ABI_MISMATCH              == -21, "res -21");
_Static_assert(LYNX_AUTH_REQUIRED             == -22, "res -22");
_Static_assert(LYNX_BYZANTINE_HELPER_DETECTED == -23, "res -23");
_Static_assert(LYNX_STALE                     == -24, "res -24");
_Static_assert(LYNX_DUPLICATE                 == -25, "res -25");
_Static_assert(LYNX_BAD_STATE                 == -26, "res -26");
_Static_assert(LYNX_BAD_RECIPE                == -27, "res -27");
_Static_assert(LYNX_AMBIGUOUS                 == -28, "res -28");
_Static_assert(LYNX_SEARCH_LIMIT              == -29, "res -29");

/* Code families. */
_Static_assert(LYNX_CODE_CLAY == 1 && LYNX_CODE_CLAY_MSR == 1, "code clay");
_Static_assert(LYNX_CODE_WIDE == 2 && LYNX_CODE_CYCLIC_MDS == 2, "code wide");
_Static_assert(LYNX_CODE_LRC == 3 && LYNX_CODE_RACK == 4, "code lrc/rack");

/* Selectors + 13 TIER-A profiles + 22 TIER-B reserved profiles & aliases. */
_Static_assert(LYNX_PROFILE_AUTO == 0 && LYNX_AUTO == 0, "auto selector");
_Static_assert(LYNX_PROFILE_CLAY_STANDARD == 100 && LYNX_CLAY_MSR == 100, "profile 100");
_Static_assert(LYNX_CLAY_SHARED16 == 101 && LYNX_PROFILE_CLAY_SHARED16 == 101, "profile 101");
_Static_assert(LYNX_PROFILE_CLAY_DATA_ONLY == 102 && LYNX_CLAY_DATA_ONLY == 102, "profile 102");
_Static_assert(LYNX_PROFILE_CLAY_SHARED9 == 103 && LYNX_CLAY_SHARED9 == 103, "profile 103");
_Static_assert(LYNX_PROFILE_CLAY_FOLDED16 == 104 && LYNX_CLAY_FOLDED16 == 104, "profile 104");
_Static_assert(LYNX_CYCLIC_GROUPED_DFT == 200 && LYNX_GROUPED_DFT == 200, "selector 200");
_Static_assert(LYNX_PROFILE_CYCLIC_DFT_G3 == 201 && LYNX_DFT_G3 == 201, "profile 201");
_Static_assert(LYNX_PROFILE_CYCLIC_DFT_G4 == 202 && LYNX_DFT_G4 == 202, "profile 202");
_Static_assert(LYNX_PROFILE_XOR8_G4 == 203 && LYNX_XOR8_G4 == 203, "profile 203");
_Static_assert(LYNX_PROFILE_XOR8_G5 == 204 && LYNX_XOR8_G5 == 204, "profile 204");
_Static_assert(LYNX_PROFILE_PIGGYBACK4 == 205 && LYNX_PIGGYBACK4 == 205, "profile 205");
_Static_assert(LYNX_CYCLIC_F2_EXP5 == 210 && LYNX_F2_EXP5 == 210, "selector 210");
_Static_assert(LYNX_PROFILE_CYCLIC_F2_255 == 211 && LYNX_F2_255 == 211, "profile 211");
_Static_assert(LYNX_PROFILE_CYCLIC_F2_257 == 212 && LYNX_F2_257 == 212, "profile 212");
_Static_assert(LYNX_PROFILE_CYCLIC_F2_4369 == 213 && LYNX_F2_4369 == 213, "profile 213");
_Static_assert(LYNX_PROFILE_BINARY4096 == 220 && LYNX_BINARY4096 == 220, "profile 220");
_Static_assert(LYNX_PROFILE_BINARY5000 == 221 && LYNX_BINARY5000 == 221, "profile 221");
_Static_assert(LYNX_PROFILE_O17 == 222 && LYNX_O17 == 222, "profile 222");
_Static_assert(LYNX_PROFILE_MUTABLE19 == 223 && LYNX_MUTABLE19 == 223, "profile 223");
_Static_assert(LYNX_PROFILE_BINARY_O17 == 224 && LYNX_BINARY_O17 == 224, "profile 224");
_Static_assert(LYNX_PROFILE_MONO_SHIFT == 225 && LYNX_MONO_SHIFT == 225, "profile 225");
_Static_assert(LYNX_PROFILE_TRANSPOSE_FLAT_T16 == 230 && LYNX_TRANSPOSE_FLAT_T16 == 230, "profile 230");
_Static_assert(LYNX_PROFILE_TRANSPOSE_RACK_T8 == 231 && LYNX_TRANSPOSE_RACK_T8 == 231, "profile 231");
_Static_assert(LYNX_PROFILE_PERM_ARRAY_A16 == 232 && LYNX_PERM_ARRAY_A16 == 232, "profile 232");
_Static_assert(LYNX_LRC_MR_SUMRANK == 300 && LYNX_MR_LRC == 300, "profile 300");
_Static_assert(LYNX_PROFILE_LRC_CAUCHY_OPT == 301 && LYNX_PROFILE_LRC_CAUCHY_OPT_DIST == 301 && LYNX_LRC_CAUCHY_OPT_DIST == 301 && LYNX_CAUCHY_LRC == 301, "profile 301");
_Static_assert(LYNX_PROFILE_MR_TOWER32 == 302 && LYNX_MR_TOWER32 == 302, "profile 302");
_Static_assert(LYNX_PROFILE_MR_NORMALIZED == 303 && LYNX_MR_NORMALIZED == 303, "profile 303");
_Static_assert(LYNX_PROFILE_MR_MIXED == 304 && LYNX_MR_MIXED == 304, "profile 304");
_Static_assert(LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED == 305 && LYNX_LRC_1BYTE_H3 == 305, "profile 305");
_Static_assert(LYNX_PROFILE_LRC_VECTOR_HITCHHIKER == 306 && LYNX_LRC_VECTOR_HITCHHIKER == 306, "profile 306");
_Static_assert(LYNX_PROFILE_LRC_CAUCHY_GF16_TWISTED == 307 &&
               LYNX_LRC_CAUCHY_GF16_TWISTED == 307 &&
               LYNX_PROFILE_LRC_CAUCHY_GF16_TWIST == 307, "profile 307");
_Static_assert(LYNX_PROFILE_LRC_1BYTE_H4_ORBIT == 308 &&
               LYNX_LRC_1BYTE_H4_ORBIT == 308, "profile 308");
_Static_assert(LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4 == 309 &&
               LYNX_LRC_1BYTE_H4_SHIFT4 == 309, "profile 309");
_Static_assert(LYNX_PROFILE_LRC_1BYTE_H2_HALF_SHIFT == 310 &&
               LYNX_LRC_1BYTE_H2_HALF_SHIFT == 310, "profile 310");
_Static_assert(LYNX_PROFILE_HYBRID_RACK == 400 && LYNX_HYBRID_RACK == 400, "profile 400");
_Static_assert(LYNX_PROFILE_RACK_8X10 == 401 && LYNX_RACK_8X10 == 401, "profile 401");

/* Layouts 0..10. */
_Static_assert(LYNX_LAYOUT_AUTO == 0, "layout 0");
_Static_assert(LYNX_LAYOUT_LINEAR == 1 && LYNX_LINEAR == 1, "layout 1");
_Static_assert(LYNX_LAYOUT_BALANCED == 2 && LYNX_BALANCED == 2, "layout 2");
_Static_assert(LYNX_LAYOUT_HOT_GROUP == 3 && LYNX_HOT_GROUP == 3, "layout 3");
_Static_assert(LYNX_LAYOUT_SECTOR_AWARE == 4 && LYNX_SECTOR_AWARE == 4, "layout 4");
_Static_assert(LYNX_LAYOUT_GRAY_BUCKET == 5 && LYNX_GRAY_BUCKET == 5, "layout 5");
_Static_assert(LYNX_HELPER_MINIMAX == 6 && LYNX_LAYOUT_HELPER_MINIMAX == 6, "layout 6");
_Static_assert(LYNX_SHARED_ROTATE == 7 && LYNX_LAYOUT_SHARED_ROTATE == 7, "layout 7");
_Static_assert(LYNX_LAYOUT_TILED_CUBE == 8 && LYNX_TILED_CUBE == 8, "layout 8");
_Static_assert(LYNX_LAYOUT_WIDE_EQUALITY == 9 && LYNX_WIDE_EQUALITY == 9, "layout 9");
_Static_assert(LYNX_LAYOUT_G2_XOR == 10 && LYNX_G2_XOR == 10, "layout 10");

/* CPU ISAs 0..7 + short aliases. */
_Static_assert(LYNX_ISA_AUTO == 0, "isa 0");
_Static_assert(LYNX_ISA_SCALAR == 1 && LYNX_SCALAR == 1, "isa 1");
_Static_assert(LYNX_ISA_SSSE3 == 2 && LYNX_SSSE3 == 2, "isa 2");
_Static_assert(LYNX_ISA_AVX2 == 3 && LYNX_AVX2 == 3, "isa 3");
_Static_assert(LYNX_ISA_AVX2_GFNI == 4 && LYNX_AVX2_GFNI == 4, "isa 4");
_Static_assert(LYNX_ISA_AVX512 == 5 && LYNX_AVX512 == 5, "isa 5");
_Static_assert(LYNX_ISA_AVX512_GFNI == 6 && LYNX_AVX512_GFNI == 6, "isa 6");
_Static_assert(LYNX_ISA_NEON == 7 && LYNX_NEON == 7, "isa 7");

/* Individual capability single-bit value pins (no swaps or zero-aliasing possible). */
_Static_assert(LYNX_CAP_MDS         == (UINT64_C(1) << 0),  "cap bit 0");
_Static_assert(LYNX_CAP_MR          == (UINT64_C(1) << 1),  "cap bit 1");
_Static_assert(LYNX_CAP_PMDS        == LYNX_CAP_MR,         "PMDS alias for MR");
_Static_assert(LYNX_CAP_RANGE       == (UINT64_C(1) << 2),  "cap bit 2");
_Static_assert(LYNX_CAP_TILE        == (UINT64_C(1) << 3),  "cap bit 3");
_Static_assert(LYNX_CAP_DELTA       == (UINT64_C(1) << 4),  "cap bit 4");
_Static_assert(LYNX_CAP_SAME_OFFSET == (UINT64_C(1) << 5),  "cap bit 5");
_Static_assert(LYNX_CAP_WITNESS     == (UINT64_C(1) << 6),  "cap bit 6");
_Static_assert(LYNX_CAP_MK          == (UINT64_C(1) << 7),  "cap bit 7");
_Static_assert(LYNX_CAP_PROJECT     == (UINT64_C(1) << 8),  "cap bit 8");
_Static_assert(LYNX_CAP_REDUCE      == (UINT64_C(1) << 9),  "cap bit 9");
_Static_assert(LYNX_CAP_RACK_LOSS   == (UINT64_C(1) << 10), "cap bit 10");
_Static_assert(LYNX_CAP_BDD         == (UINT64_C(1) << 11), "cap bit 11");
_Static_assert(LYNX_CAP_SCRUB       == (UINT64_C(1) << 12), "cap bit 12");
_Static_assert(LYNX_CAP_AUTH_PMDS   == (UINT64_C(1) << 13), "cap bit 13");
_Static_assert(LYNX_CAP_LEAVES      == (UINT64_C(1) << 14), "cap bit 14");
_Static_assert(LYNX_CAP_FLEX        == (UINT64_C(1) << 15), "cap bit 15");

/* Operations, policies, repair, update, scrub, route, EC & distributed enums pinned individually. */
_Static_assert(LYNX_OP_ENCODE == 1 && LYNX_OP_REPAIR == 2, "ops 1..2");
_Static_assert(LYNX_OP_UPDATE == 3 && LYNX_OP_UPDATE_DELTA == 3, "op 3");
_Static_assert(LYNX_OP_SCRUB == 4 && LYNX_OP_SCRUB_SLICE == 4, "op 4");
_Static_assert(LYNX_OP_VERIFY == 5 && LYNX_OP_VERIFY_FULL == 5, "op 5");
_Static_assert(LYNX_OP_LOCATE == 6 && LYNX_OP_LOCATE_ERRORS == 6, "op 6");
_Static_assert(LYNX_OP_CORRECT == 7 && LYNX_OP_CORRECT_ERRORS == 7, "op 7");
_Static_assert(LYNX_OP_TILE == 8 && LYNX_OP_PROJECT == 9 && LYNX_OP_REDUCE == 10, "ops 8..10");
_Static_assert(LYNX_OP_ACCUMULATE == 11 && LYNX_OP_FINALIZE == 12 &&
               LYNX_OP_DIGEST == 13 && LYNX_OP_PRIVATE == 14, "ops 11..14");

_Static_assert(LYNX_OBJECT == 1 && LYNX_MUTABLE == 2 && LYNX_ARCHIVE == 3 && LYNX_RACK == 4, "workloads");
_Static_assert(LYNX_DATA == 1 && LYNX_LOCAL == 2 && LYNX_GLOBAL == 3, "node kinds");
_Static_assert(LYNX_EXACT_SLOTS == 0 && LYNX_SOURCE_SLOTS == 1, "slot spaces");
_Static_assert(LYNX_IO_EXACT == 0 && LYNX_IO_MIN_BYTES == 1 &&
               LYNX_IO_MIN_BYTES_UNDER_REQUEST_LIMIT == 1 &&
               LYNX_IO_MIN_REQUESTS == 2 && LYNX_IO_MIN_ESTIMATED_TIME == 3, "io policies");
_Static_assert(LYNX_STORED == 0 && LYNX_NEW_DATA == 1 && LYNX_DATA_XOR == 2 &&
               LYNX_PARITY_XOR == 3 && LYNX_FRAME == 4, "range roles");
_Static_assert(LYNX_READ == 1 && LYNX_RESIDENT == 2 && LYNX_SUPPLIED == 3, "source kinds");
_Static_assert(LYNX_REPAIR_AUTO == 0 && LYNX_SINGLE == 1 && LYNX_REPAIR_SINGLE == 1 &&
               LYNX_PAIR == 2 && LYNX_REPAIR_PAIR == 2 && LYNX_FULL == 4 &&
               LYNX_REPAIR_FULL == 4 && LYNX_LOCAL_GROUP == 6 && LYNX_PROJECTED == 7 &&
               LYNX_MULTI == 8, "repair methods");
_Static_assert(LYNX_MIN_COST == 1 && LYNX_MIN_FANOUT == 2 &&
               LYNX_MIN_TIME == 3 && LYNX_MIN_BYTES == 4, "objectives");
_Static_assert(LYNX_TRUST_INPUTS == 1 && LYNX_REQUIRE_LEAVES == 2, "trust policies");
_Static_assert(LYNX_WITNESS == 1 && LYNX_WHOLE_HELPERS == 2 && LYNX_EQUAL_PACKED == 4, "req flags");
_Static_assert(LYNX_NO_WITNESS == 0 && LYNX_EXTRA_PLANE == 1 && LYNX_UNUSED_ROW == 2, "witness kinds");
_Static_assert(LYNX_DIRECT == 0 && LYNX_STAR == 1 && LYNX_TREE == 2 &&
               LYNX_PIPE == 3 && LYNX_RACK_TREE == 4, "routes");
_Static_assert(LYNX_OLD_NEW == 1 && LYNX_PREXOR == 2 && LYNX_RECOMPUTE == 3, "update inputs");
_Static_assert(LYNX_EMIT == 1 && LYNX_APPLY == 2 && LYNX_REPLACE == 3, "update results");
_Static_assert(LYNX_SCRUB_TARGET == 1 && LYNX_SCRUB_TARGET_NODE == 1 &&
               LYNX_SCRUB_PLANE == 2 && LYNX_SCRUB_LOCAL == 3 && LYNX_SCRUB_LOCAL_GROUP == 3 &&
               LYNX_SCRUB_ROW == 4 && LYNX_SCRUB_CHECK_ROW == 4 &&
               LYNX_SCRUB_DIGIT == 5 && LYNX_SCRUB_FULL == 6, "scrub modes");
_Static_assert(LYNX_BOUND == 0 && LYNX_MEASURE == 1 && LYNX_BUILD == 2, "build modes");
_Static_assert(LYNX_STRIPE_SHA256 == 1 && LYNX_LEAF_SHA256 == 2, "integrity schemes");
_Static_assert(LYNX_EC_BOUNDED_DISTANCE == 0 && LYNX_EC_AUTH_MK == 1 && LYNX_EC_AUTH_PMDS == 2, "ec modes");
_Static_assert(LYNX_FULL_STRIPE == 1 && LYNX_PARTIAL_SLICE_BEST_EFFORT == 2 &&
               LYNX_LOCAL_GROUP_EXACT == 3 && LYNX_TARGET_EXACT_IF_HELPERS_GOOD == 4, "scrub coverage");
_Static_assert(LYNX_PASS == 1 && LYNX_FAIL == 2, "scrub verdicts");
_Static_assert(LYNX_FORWARD == 1 && LYNX_PROJECT == 2 && LYNX_REDUCE == 3, "frame kinds");

/* ========================================================================== */
/* 5. Exhaustive Struct Sizes, Offsets & Zero-Implicit-Padding Proofs (38/38) */
/* ========================================================================== */

#define CHECK_FIELD_CONTIG(T, f_prev, f_next)                                  \
    _Static_assert(offsetof(T, f_next) ==                                      \
                       offsetof(T, f_prev) + sizeof(((T *)0)->f_prev),         \
                   #T "." #f_next " has unexpected padding after " #f_prev)

#define CHECK_STRUCT_END(T, f_last, expected_size)                             \
    _Static_assert(offsetof(T, f_last) + sizeof(((T *)0)->f_last) == sizeof(T),\
                   #T " has trailing implicit padding");                       \
    _Static_assert(sizeof(T) == (expected_size),                               \
                   #T " unexpected sizeof")

/* 1. lynx_wire_descriptor_t (64 B) */
_Static_assert(sizeof(lynx_wire_descriptor_t) == 64u && _Alignof(lynx_wire_descriptor_t) == 1u,
               "lynx_wire_descriptor_t");

/* 2. lynx_wire_header_t (64 B, exact <4s4H5IQ6I byte offsets) */
_Static_assert(offsetof(lynx_wire_header_t, magic)            == LYNX_WIRE_OFF_MAGIC,            "wire.magic");
_Static_assert(offsetof(lynx_wire_header_t, wire_version)     == LYNX_WIRE_OFF_WIRE_VERSION,     "wire.ver");
_Static_assert(offsetof(lynx_wire_header_t, family)           == LYNX_WIRE_OFF_FAMILY,           "wire.family");
_Static_assert(offsetof(lynx_wire_header_t, profile)          == LYNX_WIRE_OFF_PROFILE,          "wire.profile");
_Static_assert(offsetof(lynx_wire_header_t, layout)           == LYNX_WIRE_OFF_LAYOUT,           "wire.layout");
_Static_assert(offsetof(lynx_wire_header_t, layout_parameter) == LYNX_WIRE_OFF_LAYOUT_PARAMETER, "wire.lparam");
_Static_assert(offsetof(lynx_wire_header_t, k)                == LYNX_WIRE_OFF_K,                "wire.k");
_Static_assert(offsetof(lynx_wire_header_t, r)                == LYNX_WIRE_OFF_R,                "wire.r");
_Static_assert(offsetof(lynx_wire_header_t, l)                == LYNX_WIRE_OFF_L,                "wire.l");
_Static_assert(offsetof(lynx_wire_header_t, alpha)            == LYNX_WIRE_OFF_ALPHA,            "wire.alpha");
_Static_assert(offsetof(lynx_wire_header_t, shard_bytes)      == LYNX_WIRE_OFF_SHARD_BYTES,      "wire.S");
_Static_assert(offsetof(lynx_wire_header_t, field_tag)        == LYNX_WIRE_OFF_FIELD_TAG,        "wire.field");
_Static_assert(offsetof(lynx_wire_header_t, ring_param)       == LYNX_WIRE_OFF_RING_PARAM,       "wire.ring");
_Static_assert(offsetof(lynx_wire_header_t, generator_tag)    == LYNX_WIRE_OFF_GENERATOR_TAG,    "wire.gen");
_Static_assert(offsetof(lynx_wire_header_t, group_tag)        == LYNX_WIRE_OFF_GROUP_TAG,        "wire.group");
_Static_assert(offsetof(lynx_wire_header_t, reserved0)        == LYNX_WIRE_OFF_RESERVED0,        "wire.res0");
_Static_assert(offsetof(lynx_wire_header_t, reserved1)        == LYNX_WIRE_OFF_RESERVED1,        "wire.res1");
CHECK_STRUCT_END(lynx_wire_header_t, reserved1, 64u);

/* 3. lynx_recipe_header_t (48 B, exact LXRP offsets) */
_Static_assert(offsetof(lynx_recipe_header_t, magic)          == LYNX_RECIPE_OFF_MAGIC,       "rx.magic");
_Static_assert(offsetof(lynx_recipe_header_t, recipe_version) == LYNX_RECIPE_OFF_VERSION,     "rx.ver");
_Static_assert(offsetof(lynx_recipe_header_t, flags)          == LYNX_RECIPE_OFF_FLAGS,       "rx.flags");
_Static_assert(offsetof(lynx_recipe_header_t, total_bytes)    == LYNX_RECIPE_OFF_TOTAL_BYTES, "rx.total");
_Static_assert(offsetof(lynx_recipe_header_t, reserved)       == LYNX_RECIPE_OFF_RESERVED,    "rx.res");
_Static_assert(offsetof(lynx_recipe_header_t, wire_hash)      == LYNX_RECIPE_OFF_WIRE_HASH,   "rx.whash");
CHECK_STRUCT_END(lynx_recipe_header_t, wire_hash, 48u);

/* 4-5. lynx_hash_t (32 B), lynx_mask_t (32 B) */
_Static_assert(sizeof(lynx_hash_t) == 32u && _Alignof(lynx_hash_t) == 1u, "lynx_hash_t");
_Static_assert(sizeof(lynx_mask_t) == 32u && _Alignof(lynx_mask_t) == _Alignof(uint64_t), "lynx_mask_t");

/* 6-7. lynx_ro_t, lynx_rw_t (16 B LP64 / 8 B ILP32) */
CHECK_FIELD_CONTIG(lynx_ro_t, data, bytes);
CHECK_STRUCT_END(lynx_ro_t, bytes, PZ_SZ);
CHECK_FIELD_CONTIG(lynx_rw_t, data, bytes);
CHECK_STRUCT_END(lynx_rw_t, bytes, PZ_SZ);

/* 8. lynx_range_t (24 B) */
CHECK_FIELD_CONTIG(lynx_range_t, node, role);
CHECK_FIELD_CONTIG(lynx_range_t, role, off);
CHECK_FIELD_CONTIG(lynx_range_t, off, len);
CHECK_STRUCT_END(lynx_range_t, len, 24u);

/* 9. lynx_piece_t (32 B) */
CHECK_FIELD_CONTIG(lynx_piece_t, slot, buffer);
CHECK_FIELD_CONTIG(lynx_piece_t, buffer, slot_off);
CHECK_FIELD_CONTIG(lynx_piece_t, slot_off, buffer_off);
CHECK_FIELD_CONTIG(lynx_piece_t, buffer_off, len);
CHECK_STRUCT_END(lynx_piece_t, len, 32u);

/* 10. lynx_in_t (48 B LP64 / 28 B ILP32) */
CHECK_FIELD_CONTIG(lynx_in_t, struct_size, space);
CHECK_FIELD_CONTIG(lynx_in_t, space, buffers);
CHECK_FIELD_CONTIG(lynx_in_t, buffers, count);
CHECK_FIELD_CONTIG(lynx_in_t, count, pieces);
CHECK_FIELD_CONTIG(lynx_in_t, pieces, piece_count);
CHECK_FIELD_CONTIG(lynx_in_t, piece_count, binding);
CHECK_STRUCT_END(lynx_in_t, binding, 8u + 2u * PZ_SZ + P_SZ);

/* 11. lynx_out_t (40 B LP64 / 24 B ILP32) */
CHECK_FIELD_CONTIG(lynx_out_t, struct_size, flags);
CHECK_FIELD_CONTIG(lynx_out_t, flags, buffers);
CHECK_FIELD_CONTIG(lynx_out_t, buffers, count);
CHECK_FIELD_CONTIG(lynx_out_t, count, pieces);
CHECK_FIELD_CONTIG(lynx_out_t, pieces, piece_count);
CHECK_STRUCT_END(lynx_out_t, piece_count, 8u + 2u * PZ_SZ);

/* 12. lynx_config_t (40 B) */
CHECK_FIELD_CONTIG(lynx_config_t, struct_size, family);
CHECK_FIELD_CONTIG(lynx_config_t, family, profile);
CHECK_FIELD_CONTIG(lynx_config_t, profile, layout);
CHECK_FIELD_CONTIG(lynx_config_t, layout, layout_parameter);
CHECK_FIELD_CONTIG(lynx_config_t, layout_parameter, k);
CHECK_FIELD_CONTIG(lynx_config_t, k, r);
CHECK_FIELD_CONTIG(lynx_config_t, r, l);
CHECK_FIELD_CONTIG(lynx_config_t, l, shard_bytes);
CHECK_STRUCT_END(lynx_config_t, shard_bytes, 40u);

/* 13. lynx_workload_t (40 B) */
CHECK_FIELD_CONTIG(lynx_workload_t, struct_size, workload);
CHECK_FIELD_CONTIG(lynx_workload_t, workload, sector_bytes);
CHECK_FIELD_CONTIG(lynx_workload_t, sector_bytes, min_distance);
CHECK_FIELD_CONTIG(lynx_workload_t, min_distance, require_caps);
CHECK_FIELD_CONTIG(lynx_workload_t, require_caps, typical_get);
CHECK_FIELD_CONTIG(lynx_workload_t, typical_get, typical_write);
CHECK_STRUCT_END(lynx_workload_t, typical_write, 40u);

/* 14. lynx_info_t (160 B invariant across LP64, LLP64, i386, ARMv7) */
CHECK_FIELD_CONTIG(lynx_info_t, struct_size, n);
CHECK_FIELD_CONTIG(lynx_info_t, n, alpha);
CHECK_FIELD_CONTIG(lynx_info_t, alpha, symbol_bytes);
CHECK_FIELD_CONTIG(lynx_info_t, symbol_bytes, distance);
CHECK_FIELD_CONTIG(lynx_info_t, distance, isa);
CHECK_FIELD_CONTIG(lynx_info_t, isa, caps);
CHECK_FIELD_CONTIG(lynx_info_t, caps, subpacket_bytes);
CHECK_FIELD_CONTIG(lynx_info_t, subpacket_bytes, min_shard_bytes);
CHECK_FIELD_CONTIG(lynx_info_t, min_shard_bytes, shard_multiple);
CHECK_FIELD_CONTIG(lynx_info_t, shard_multiple, plan_bytes);
_Static_assert(_Generic(((lynx_info_t){0}).plan_bytes, uint64_t: 1, default: 0),
               "lynx_info_t.plan_bytes must be ratified uint64_t");
_Static_assert(offsetof(lynx_info_t, plan_bytes) == 56u, "info.plan_bytes@56");
_Static_assert(offsetof(lynx_info_t, wire) == 64u,       "info.wire@64");
_Static_assert(offsetof(lynx_info_t, wire_hash) == 128u, "info.wire_hash@128");
CHECK_FIELD_CONTIG(lynx_info_t, plan_bytes, wire);
CHECK_FIELD_CONTIG(lynx_info_t, wire, wire_hash);
CHECK_STRUCT_END(lynx_info_t, wire_hash, 160u);

/* 15. lynx_node_info_t (32 B) */
CHECK_FIELD_CONTIG(lynx_node_info_t, struct_size, kind);
CHECK_FIELD_CONTIG(lynx_node_info_t, kind, local_group);
CHECK_FIELD_CONTIG(lynx_node_info_t, local_group, rack_group);
CHECK_FIELD_CONTIG(lynx_node_info_t, rack_group, repair_group);
CHECK_FIELD_CONTIG(lynx_node_info_t, repair_group, position);
CHECK_FIELD_CONTIG(lynx_node_info_t, position, caps);
CHECK_STRUCT_END(lynx_node_info_t, caps, 32u);

/* 16. lynx_region_t (64 B) */
CHECK_FIELD_CONTIG(lynx_region_t, node, device);
CHECK_FIELD_CONTIG(lynx_region_t, device, offset_align);
CHECK_FIELD_CONTIG(lynx_region_t, offset_align, mem_align);
CHECK_FIELD_CONTIG(lynx_region_t, mem_align, node_off);
CHECK_FIELD_CONTIG(lynx_region_t, node_off, len);
CHECK_FIELD_CONTIG(lynx_region_t, len, base);
CHECK_FIELD_CONTIG(lynx_region_t, base, lo);
CHECK_FIELD_CONTIG(lynx_region_t, lo, hi);
CHECK_FIELD_CONTIG(lynx_region_t, hi, max_transfer);
CHECK_STRUCT_END(lynx_region_t, max_transfer, 64u);

/* 17. lynx_cost_t (40 B) */
CHECK_FIELD_CONTIG(lynx_cost_t, rack, reserved);
CHECK_FIELD_CONTIG(lynx_cost_t, reserved, price);
CHECK_FIELD_CONTIG(lynx_cost_t, price, setup_ns);
CHECK_FIELD_CONTIG(lynx_cost_t, setup_ns, request_ns);
CHECK_FIELD_CONTIG(lynx_cost_t, request_ns, bytes_per_sec);
CHECK_STRUCT_END(lynx_cost_t, bytes_per_sec, 40u);

/* 18. lynx_io_limits_t (112 B LP64 / 88 B ILP32) */
CHECK_FIELD_CONTIG(lynx_io_limits_t, struct_size, policy);
CHECK_FIELD_CONTIG(lynx_io_limits_t, policy, sector_bytes);
CHECK_FIELD_CONTIG(lynx_io_limits_t, sector_bytes, max_extents_per_helper);
CHECK_FIELD_CONTIG(lynx_io_limits_t, max_extents_per_helper, max_extents);
CHECK_FIELD_CONTIG(lynx_io_limits_t, max_extents, reserved);
CHECK_FIELD_CONTIG(lynx_io_limits_t, reserved, max_transfer);
CHECK_FIELD_CONTIG(lynx_io_limits_t, max_transfer, max_gap);
CHECK_FIELD_CONTIG(lynx_io_limits_t, max_gap, overread_budget);
CHECK_FIELD_CONTIG(lynx_io_limits_t, overread_budget, max_read);
CHECK_FIELD_CONTIG(lynx_io_limits_t, max_read, max_helper_read);
CHECK_FIELD_CONTIG(lynx_io_limits_t, max_helper_read, regions);
CHECK_FIELD_CONTIG(lynx_io_limits_t, regions, region_count);
CHECK_FIELD_CONTIG(lynx_io_limits_t, region_count, resident);
CHECK_FIELD_CONTIG(lynx_io_limits_t, resident, resident_count);
CHECK_FIELD_CONTIG(lynx_io_limits_t, resident_count, costs);
CHECK_FIELD_CONTIG(lynx_io_limits_t, costs, cost_count);
CHECK_STRUCT_END(lynx_io_limits_t, cost_count, 64u + 3u * PZ_SZ);

/* 19. lynx_repair_request_t (160 B LP64 / 152 B ILP32) */
CHECK_FIELD_CONTIG(lynx_repair_request_t, struct_size, method);
CHECK_FIELD_CONTIG(lynx_repair_request_t, method, objective);
CHECK_FIELD_CONTIG(lynx_repair_request_t, objective, flags);
CHECK_FIELD_CONTIG(lynx_repair_request_t, flags, unavailable);
CHECK_FIELD_CONTIG(lynx_repair_request_t, unavailable, slow);
CHECK_FIELD_CONTIG(lynx_repair_request_t, slow, wanted);
CHECK_FIELD_CONTIG(lynx_repair_request_t, wanted, max_helpers);
CHECK_FIELD_CONTIG(lynx_repair_request_t, max_helpers, trust);
CHECK_FIELD_CONTIG(lynx_repair_request_t, trust, leaf_bytes);
CHECK_FIELD_CONTIG(lynx_repair_request_t, leaf_bytes, route);
CHECK_FIELD_CONTIG(lynx_repair_request_t, route, target_rack);
CHECK_FIELD_CONTIG(lynx_repair_request_t, target_rack, packet_bytes);
CHECK_FIELD_CONTIG(lynx_repair_request_t, packet_bytes, slow_penalty);
CHECK_FIELD_CONTIG(lynx_repair_request_t, slow_penalty, targets);
CHECK_FIELD_CONTIG(lynx_repair_request_t, targets, target_count);
CHECK_STRUCT_END(lynx_repair_request_t, target_count, 144u + PZ_SZ);

/* 20. lynx_update_request_t (64 B LP64 / 56 B ILP32) */
CHECK_FIELD_CONTIG(lynx_update_request_t, struct_size, input);
CHECK_FIELD_CONTIG(lynx_update_request_t, input, result);
CHECK_FIELD_CONTIG(lynx_update_request_t, result, flags);
CHECK_FIELD_CONTIG(lynx_update_request_t, flags, changes);
CHECK_FIELD_CONTIG(lynx_update_request_t, changes, change_count);
CHECK_FIELD_CONTIG(lynx_update_request_t, change_count, parity);
CHECK_STRUCT_END(lynx_update_request_t, parity, 48u + PZ_SZ);

/* 21. lynx_scrub_request_t (40 B) */
CHECK_FIELD_CONTIG(lynx_scrub_request_t, struct_size, mode);
CHECK_FIELD_CONTIG(lynx_scrub_request_t, mode, index);
CHECK_FIELD_CONTIG(lynx_scrub_request_t, index, value);
CHECK_FIELD_CONTIG(lynx_scrub_request_t, value, first_plane);
CHECK_FIELD_CONTIG(lynx_scrub_request_t, first_plane, plane_count);
CHECK_FIELD_CONTIG(lynx_scrub_request_t, plane_count, lane_off);
CHECK_FIELD_CONTIG(lynx_scrub_request_t, lane_off, lane_len);
CHECK_STRUCT_END(lynx_scrub_request_t, lane_len, 40u);

/* 22. lynx_tile_t (72 B LP64 / 64 B ILP32) */
CHECK_FIELD_CONTIG(lynx_tile_t, struct_size, flags);
CHECK_FIELD_CONTIG(lynx_tile_t, flags, lane_off);
CHECK_FIELD_CONTIG(lynx_tile_t, lane_off, lane_len);
CHECK_FIELD_CONTIG(lynx_tile_t, lane_len, parity);
CHECK_FIELD_CONTIG(lynx_tile_t, parity, targets);
CHECK_FIELD_CONTIG(lynx_tile_t, targets, target_count);
CHECK_STRUCT_END(lynx_tile_t, target_count, 56u + PZ_SZ);

/* 23. lynx_build_t (64 B LP64 / 36 B ILP32) */
CHECK_FIELD_CONTIG(lynx_build_t, struct_size, mode);
CHECK_FIELD_CONTIG(lynx_build_t, mode, storage);
CHECK_FIELD_CONTIG(lynx_build_t, storage, scratch);
CHECK_FIELD_CONTIG(lynx_build_t, scratch, storage_bytes);
CHECK_FIELD_CONTIG(lynx_build_t, storage_bytes, scratch_bytes);
CHECK_FIELD_CONTIG(lynx_build_t, scratch_bytes, plan);
CHECK_STRUCT_END(lynx_build_t, plan, 8u + 2u * PZ_SZ + 2u * Z_SZ + P_SZ);

/* 24. lynx_source_t (32 B) */
CHECK_FIELD_CONTIG(lynx_source_t, kind, node);
CHECK_FIELD_CONTIG(lynx_source_t, node, region);
CHECK_FIELD_CONTIG(lynx_source_t, region, mem_align);
CHECK_FIELD_CONTIG(lynx_source_t, mem_align, off);
CHECK_FIELD_CONTIG(lynx_source_t, off, len);
CHECK_STRUCT_END(lynx_source_t, len, 32u);

/* 25. lynx_io_info_t (328 B LP64 / 288 B ILP32) */
CHECK_FIELD_CONTIG(lynx_io_info_t, struct_size, op);
CHECK_FIELD_CONTIG(lynx_io_info_t, op, method);
CHECK_FIELD_CONTIG(lynx_io_info_t, method, flags);
CHECK_FIELD_CONTIG(lynx_io_info_t, flags, helper_count);
CHECK_FIELD_CONTIG(lynx_io_info_t, helper_count, read_count);
CHECK_FIELD_CONTIG(lynx_io_info_t, read_count, helpers);
CHECK_FIELD_CONTIG(lynx_io_info_t, helpers, logical_bytes);
CHECK_FIELD_CONTIG(lynx_io_info_t, logical_bytes, cached_bytes);
CHECK_FIELD_CONTIG(lynx_io_info_t, cached_bytes, physical_bytes);
CHECK_FIELD_CONTIG(lynx_io_info_t, physical_bytes, overread_bytes);
CHECK_FIELD_CONTIG(lynx_io_info_t, overread_bytes, output_bytes);
CHECK_FIELD_CONTIG(lynx_io_info_t, output_bytes, network_bytes);
CHECK_FIELD_CONTIG(lynx_io_info_t, network_bytes, cross_rack_bytes);
CHECK_FIELD_CONTIG(lynx_io_info_t, cross_rack_bytes, root_ingress);
CHECK_FIELD_CONTIG(lynx_io_info_t, root_ingress, max_helper_bytes);
CHECK_FIELD_CONTIG(lynx_io_info_t, max_helper_bytes, max_helper_extents);
CHECK_FIELD_CONTIG(lynx_io_info_t, max_helper_extents, witness_kind);
CHECK_FIELD_CONTIG(lynx_io_info_t, witness_kind, trust);
CHECK_FIELD_CONTIG(lynx_io_info_t, trust, leaf_bytes);
CHECK_FIELD_CONTIG(lynx_io_info_t, leaf_bytes, route);
CHECK_FIELD_CONTIG(lynx_io_info_t, route, frame);
CHECK_FIELD_CONTIG(lynx_io_info_t, frame, regions);
CHECK_FIELD_CONTIG(lynx_io_info_t, regions, region_count);
CHECK_FIELD_CONTIG(lynx_io_info_t, region_count, exact);
CHECK_FIELD_CONTIG(lynx_io_info_t, exact, exact_count);
CHECK_FIELD_CONTIG(lynx_io_info_t, exact_count, sources);
CHECK_FIELD_CONTIG(lynx_io_info_t, sources, source_count);
CHECK_FIELD_CONTIG(lynx_io_info_t, source_count, map);
CHECK_FIELD_CONTIG(lynx_io_info_t, map, map_count);
CHECK_FIELD_CONTIG(lynx_io_info_t, map_count, outputs);
CHECK_FIELD_CONTIG(lynx_io_info_t, outputs, output_count);
CHECK_FIELD_CONTIG(lynx_io_info_t, output_count, wire_hash);
CHECK_FIELD_CONTIG(lynx_io_info_t, wire_hash, recipe_hash);
CHECK_FIELD_CONTIG(lynx_io_info_t, recipe_hash, binding_hash);
CHECK_STRUCT_END(lynx_io_info_t, binding_hash, 248u + 5u * PZ_SZ);

/* 26. lynx_leaf_t (40 B) */
CHECK_FIELD_CONTIG(lynx_leaf_t, generation, digest);
CHECK_STRUCT_END(lynx_leaf_t, digest, 40u);

/* 27. lynx_integrity_t (72 B LP64 / 64 B ILP32) */
CHECK_FIELD_CONTIG(lynx_integrity_t, struct_size, scheme);
CHECK_FIELD_CONTIG(lynx_integrity_t, scheme, stripe_id);
CHECK_FIELD_CONTIG(lynx_integrity_t, stripe_id, generation);
CHECK_FIELD_CONTIG(lynx_integrity_t, generation, expected_digest);
CHECK_FIELD_CONTIG(lynx_integrity_t, expected_digest, leaves);
CHECK_FIELD_CONTIG(lynx_integrity_t, leaves, leaf_count);
CHECK_STRUCT_END(lynx_integrity_t, leaf_count, 56u + PZ_SZ);

/* 28. lynx_ec_t (48 B) */
CHECK_FIELD_CONTIG(lynx_ec_t, struct_size, mode);
CHECK_FIELD_CONTIG(lynx_ec_t, mode, max_errors);
CHECK_FIELD_CONTIG(lynx_ec_t, max_errors, flags);
CHECK_FIELD_CONTIG(lynx_ec_t, flags, erased);
CHECK_STRUCT_END(lynx_ec_t, erased, 48u);

/* 29. lynx_error_report_t (88 B) */
CHECK_FIELD_CONTIG(lynx_error_report_t, struct_size, mode);
CHECK_FIELD_CONTIG(lynx_error_report_t, mode, errors);
CHECK_FIELD_CONTIG(lynx_error_report_t, errors, erasures);
CHECK_FIELD_CONTIG(lynx_error_report_t, erasures, rank);
CHECK_FIELD_CONTIG(lynx_error_report_t, rank, authenticated);
CHECK_FIELD_CONTIG(lynx_error_report_t, authenticated, error_nodes);
CHECK_FIELD_CONTIG(lynx_error_report_t, error_nodes, erased_nodes);
CHECK_STRUCT_END(lynx_error_report_t, erased_nodes, 88u);

/* 30. lynx_scrub_result_t (104 B) */
CHECK_FIELD_CONTIG(lynx_scrub_result_t, struct_size, coverage_model);
CHECK_FIELD_CONTIG(lynx_scrub_result_t, coverage_model, verdict);
CHECK_FIELD_CONTIG(lynx_scrub_result_t, verdict, mode);
CHECK_FIELD_CONTIG(lynx_scrub_result_t, mode, index);
CHECK_FIELD_CONTIG(lynx_scrub_result_t, index, value);
CHECK_FIELD_CONTIG(lynx_scrub_result_t, value, tested_bytes);
CHECK_FIELD_CONTIG(lynx_scrub_result_t, tested_bytes, equations);
CHECK_FIELD_CONTIG(lynx_scrub_result_t, equations, read_nodes);
CHECK_FIELD_CONTIG(lynx_scrub_result_t, read_nodes, possibly_blind);
CHECK_STRUCT_END(lynx_scrub_result_t, possibly_blind, 104u);

/* 31. lynx_diag_t (72 B) */
CHECK_FIELD_CONTIG(lynx_diag_t, struct_size, witness_kind);
CHECK_FIELD_CONTIG(lynx_diag_t, witness_kind, status);
CHECK_FIELD_CONTIG(lynx_diag_t, status, first_frame);
CHECK_FIELD_CONTIG(lynx_diag_t, first_frame, suspects);
CHECK_FIELD_CONTIG(lynx_diag_t, suspects, first_failure);
CHECK_STRUCT_END(lynx_diag_t, first_failure, 72u);

/* 32. lynx_exec_t (56 B LP64 / 32 B ILP32) */
CHECK_FIELD_CONTIG(lynx_exec_t, struct_size, workers);
CHECK_FIELD_CONTIG(lynx_exec_t, workers, workspace);
CHECK_FIELD_CONTIG(lynx_exec_t, workspace, parallel_for);
CHECK_FIELD_CONTIG(lynx_exec_t, parallel_for, ctx);
CHECK_FIELD_CONTIG(lynx_exec_t, ctx, auth);
CHECK_FIELD_CONTIG(lynx_exec_t, auth, diag);
CHECK_STRUCT_END(lynx_exec_t, diag, 8u + PZ_SZ + 4u * P_SZ);

/* 33. lynx_need_t (32 B LP64 / 20 B ILP32) */
CHECK_FIELD_CONTIG(lynx_need_t, struct_size, alignment);
CHECK_FIELD_CONTIG(lynx_need_t, alignment, workspace_bytes);
CHECK_FIELD_CONTIG(lynx_need_t, workspace_bytes, staging_bytes);
CHECK_FIELD_CONTIG(lynx_need_t, staging_bytes, state_bytes);
CHECK_STRUCT_END(lynx_need_t, state_bytes, 8u + 3u * Z_SZ);

/* 34. lynx_job_t (32 B LP64 / 20 B ILP32) */
CHECK_FIELD_CONTIG(lynx_job_t, struct_size, flags);
CHECK_FIELD_CONTIG(lynx_job_t, flags, in);
CHECK_FIELD_CONTIG(lynx_job_t, in, out);
CHECK_FIELD_CONTIG(lynx_job_t, out, exec);
CHECK_STRUCT_END(lynx_job_t, exec, 8u + 3u * P_SZ);

/* 35. lynx_frame_t (56 B) */
CHECK_FIELD_CONTIG(lynx_frame_t, from, to);
CHECK_FIELD_CONTIG(lynx_frame_t, to, kind);
CHECK_FIELD_CONTIG(lynx_frame_t, kind, basis);
CHECK_FIELD_CONTIG(lynx_frame_t, basis, transform);
CHECK_FIELD_CONTIG(lynx_frame_t, transform, stream);
CHECK_FIELD_CONTIG(lynx_frame_t, stream, packet);
CHECK_FIELD_CONTIG(lynx_frame_t, packet, reserved);
CHECK_FIELD_CONTIG(lynx_frame_t, reserved, bit_offset);
CHECK_FIELD_CONTIG(lynx_frame_t, bit_offset, valid_bits);
CHECK_FIELD_CONTIG(lynx_frame_t, valid_bits, first_parent);
CHECK_FIELD_CONTIG(lynx_frame_t, first_parent, parent_count);
CHECK_STRUCT_END(lynx_frame_t, parent_count, 56u);

/* 36. lynx_graph_t (40 B LP64 / 24 B ILP32) */
CHECK_FIELD_CONTIG(lynx_graph_t, struct_size, version);
CHECK_FIELD_CONTIG(lynx_graph_t, version, frames);
CHECK_FIELD_CONTIG(lynx_graph_t, frames, frame_count);
CHECK_FIELD_CONTIG(lynx_graph_t, frame_count, parents);
CHECK_FIELD_CONTIG(lynx_graph_t, parents, parent_count);
CHECK_STRUCT_END(lynx_graph_t, parent_count, 8u + 2u * PZ_SZ);

/* 37. lynx_epoch_t (40 B) & 38. lynx_packet_id_t (80 B) */
CHECK_FIELD_CONTIG(lynx_epoch_t, object, stripe_id);
CHECK_FIELD_CONTIG(lynx_epoch_t, stripe_id, generation);
CHECK_FIELD_CONTIG(lynx_epoch_t, generation, attempt);
CHECK_STRUCT_END(lynx_epoch_t, attempt, 40u);

CHECK_FIELD_CONTIG(lynx_packet_id_t, recipe_hash, epoch);
CHECK_FIELD_CONTIG(lynx_packet_id_t, epoch, frame);
CHECK_FIELD_CONTIG(lynx_packet_id_t, frame, reserved);
CHECK_STRUCT_END(lynx_packet_id_t, reserved, 80u);

/* Exhaustive _Alignof assertions across ALL 38/38 public ABI records. */
_Static_assert(_Alignof(lynx_wire_descriptor_t) == A_U1,               "align 1: wire_descriptor");
_Static_assert(_Alignof(lynx_wire_header_t)     == A_U64,              "align 2: wire_header");
_Static_assert(_Alignof(lynx_recipe_header_t)   == A_U32,              "align 3: recipe_header");
_Static_assert(_Alignof(lynx_hash_t)            == A_U1,               "align 4: hash");
_Static_assert(_Alignof(lynx_mask_t)            == A_U64,              "align 5: mask");
_Static_assert(_Alignof(lynx_ro_t)              == A_PTR,              "align 6: ro");
_Static_assert(_Alignof(lynx_rw_t)              == A_PTR,              "align 7: rw");
_Static_assert(_Alignof(lynx_range_t)           == A_U64,              "align 8: range");
_Static_assert(_Alignof(lynx_piece_t)           == A_U64,              "align 9: piece");
_Static_assert(_Alignof(lynx_in_t)              == A_MAX(A_U32, A_PTR),"align 10: in");
_Static_assert(_Alignof(lynx_out_t)             == A_MAX(A_U32, A_PTR),"align 11: out");
_Static_assert(_Alignof(lynx_config_t)          == A_U64,              "align 12: config");
_Static_assert(_Alignof(lynx_workload_t)        == A_U64,              "align 13: workload");
_Static_assert(_Alignof(lynx_info_t)            == A_U64,              "align 14: info");
_Static_assert(_Alignof(lynx_node_info_t)       == A_U64,              "align 15: node_info");
_Static_assert(_Alignof(lynx_region_t)          == A_U64,              "align 16: region");
_Static_assert(_Alignof(lynx_cost_t)            == A_U64,              "align 17: cost");
_Static_assert(_Alignof(lynx_io_limits_t)       == A_MAX(A_U64, A_PTR),"align 18: io_limits");
_Static_assert(_Alignof(lynx_repair_request_t)  == A_MAX(A_U64, A_PTR),"align 19: repair_request");
_Static_assert(_Alignof(lynx_update_request_t)  == A_MAX(A_U64, A_PTR),"align 20: update_request");
_Static_assert(_Alignof(lynx_scrub_request_t)   == A_U64,              "align 21: scrub_request");
_Static_assert(_Alignof(lynx_tile_t)            == A_MAX(A_U64, A_PTR),"align 22: tile");
_Static_assert(_Alignof(lynx_build_t)           == A_MAX(A_U32, A_PTR),"align 23: build");
_Static_assert(_Alignof(lynx_source_t)          == A_U64,              "align 24: source");
_Static_assert(_Alignof(lynx_io_info_t)         == A_MAX(A_U64, A_PTR),"align 25: io_info");
_Static_assert(_Alignof(lynx_leaf_t)            == A_U64,              "align 26: leaf");
_Static_assert(_Alignof(lynx_integrity_t)       == A_MAX(A_U64, A_PTR),"align 27: integrity");
_Static_assert(_Alignof(lynx_ec_t)              == A_U64,              "align 28: ec");
_Static_assert(_Alignof(lynx_error_report_t)    == A_U64,              "align 29: error_report");
_Static_assert(_Alignof(lynx_scrub_result_t)    == A_U64,              "align 30: scrub_result");
_Static_assert(_Alignof(lynx_diag_t)            == A_U64,              "align 31: diag");
_Static_assert(_Alignof(lynx_exec_t)            == A_MAX(A_U32, A_PTR),"align 32: exec");
_Static_assert(_Alignof(lynx_need_t)            == A_MAX(A_U32, A_PTR),"align 33: need");
_Static_assert(_Alignof(lynx_job_t)             == A_MAX(A_U32, A_PTR),"align 34: job");
_Static_assert(_Alignof(lynx_frame_t)           == A_U64,              "align 35: frame");
_Static_assert(_Alignof(lynx_graph_t)           == A_MAX(A_U32, A_PTR),"align 36: graph");
_Static_assert(_Alignof(lynx_epoch_t)           == A_U64,              "align 37: epoch");
_Static_assert(_Alignof(lynx_packet_id_t)       == A_U64,              "align 38: packet_id");

/* ========================================================================== */
/* 6. Compile-Time Enum Value Uniqueness Proofs (Duplicate case = Hard Error) */
/* ========================================================================== */

static int check_enum_uniqueness(int v) {
    switch (v) {
        case LYNX_SUCCESS:
        case LYNX_INVALID_ARGUMENT:
        case LYNX_INVALID_SIZE:
        case LYNX_BAD_ALIGNMENT:
        case LYNX_INVALID_GEOMETRY:
        case LYNX_UNSUPPORTED:
        case LYNX_PLATFORM_UNSUPPORTED:
        case LYNX_NOT_INITIALIZED:
        case LYNX_WORKSPACE_TOO_SMALL:
        case LYNX_STORAGE_TOO_SMALL:
        case LYNX_NEED_MORE_DATA:
        case LYNX_DATA_CORRUPTED:
        case LYNX_UNCORRECTABLE:
        case LYNX_OVERLAP:
        case LYNX_OVERFLOW:
        case LYNX_BAD_SLICE:
        case LYNX_IO_BUDGET_EXCEEDED:
        case LYNX_WIRE_MISMATCH:
        case LYNX_INTEGRITY_FAILURE:
        case LYNX_OUT_OF_MEMORY:
        case LYNX_INTERNAL_ERROR:
        case LYNX_ABI_MISMATCH:
        case LYNX_AUTH_REQUIRED:
        case LYNX_BYZANTINE_HELPER_DETECTED:
        case LYNX_STALE:
        case LYNX_DUPLICATE:
        case LYNX_BAD_STATE:
        case LYNX_BAD_RECIPE:
        case LYNX_AMBIGUOUS:
        case LYNX_SEARCH_LIMIT:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_CODE_CLAY:
        case LYNX_CODE_WIDE:
        case LYNX_CODE_LRC:
        case LYNX_CODE_RACK:
            break;
        default:
            break;
    }

    /* All 3 selectors + 13 TIER-A profiles + 22 reserved TIER-B IDs must be unique! */
    switch (v) {
        case LYNX_PROFILE_AUTO:
        case LYNX_PROFILE_CLAY_STANDARD:
        case LYNX_CLAY_SHARED16:
        case LYNX_PROFILE_CLAY_DATA_ONLY:
        case LYNX_PROFILE_CLAY_SHARED9:
        case LYNX_PROFILE_CLAY_FOLDED16:
        case LYNX_CYCLIC_GROUPED_DFT:
        case LYNX_PROFILE_CYCLIC_DFT_G3:
        case LYNX_PROFILE_CYCLIC_DFT_G4:
        case LYNX_PROFILE_XOR8_G4:
        case LYNX_PROFILE_XOR8_G5:
        case LYNX_PROFILE_PIGGYBACK4:
        case LYNX_CYCLIC_F2_EXP5:
        case LYNX_PROFILE_CYCLIC_F2_255:
        case LYNX_PROFILE_CYCLIC_F2_257:
        case LYNX_PROFILE_CYCLIC_F2_4369:
        case LYNX_PROFILE_BINARY4096:
        case LYNX_PROFILE_BINARY5000:
        case LYNX_PROFILE_O17:
        case LYNX_PROFILE_MUTABLE19:
        case LYNX_PROFILE_BINARY_O17:
        case LYNX_PROFILE_MONO_SHIFT:
        case LYNX_PROFILE_TRANSPOSE_FLAT_T16:
        case LYNX_PROFILE_TRANSPOSE_RACK_T8:
        case LYNX_PROFILE_PERM_ARRAY_A16:
        case LYNX_LRC_MR_SUMRANK:
        case LYNX_LRC_CAUCHY_OPT_DIST:
        case LYNX_PROFILE_MR_TOWER32:
        case LYNX_PROFILE_MR_NORMALIZED:
        case LYNX_PROFILE_MR_MIXED:
        case LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED:
        case LYNX_PROFILE_LRC_VECTOR_HITCHHIKER:
        case LYNX_PROFILE_LRC_CAUCHY_GF16_TWISTED:
        case LYNX_PROFILE_LRC_1BYTE_H4_ORBIT:
        case LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4:
        case LYNX_PROFILE_LRC_1BYTE_H2_HALF_SHIFT:
        case LYNX_PROFILE_HYBRID_RACK:
        case LYNX_PROFILE_RACK_8X10:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_LAYOUT_AUTO:
        case LYNX_LAYOUT_LINEAR:
        case LYNX_LAYOUT_BALANCED:
        case LYNX_LAYOUT_HOT_GROUP:
        case LYNX_LAYOUT_SECTOR_AWARE:
        case LYNX_LAYOUT_GRAY_BUCKET:
        case LYNX_HELPER_MINIMAX:
        case LYNX_SHARED_ROTATE:
        case LYNX_LAYOUT_TILED_CUBE:
        case LYNX_LAYOUT_WIDE_EQUALITY:
        case LYNX_LAYOUT_G2_XOR:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_ISA_AUTO:
        case LYNX_ISA_SCALAR:
        case LYNX_ISA_SSSE3:
        case LYNX_ISA_AVX2:
        case LYNX_ISA_AVX2_GFNI:
        case LYNX_ISA_AVX512:
        case LYNX_ISA_AVX512_GFNI:
        case LYNX_ISA_NEON:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_OP_ENCODE:
        case LYNX_OP_REPAIR:
        case LYNX_OP_UPDATE:
        case LYNX_OP_SCRUB:
        case LYNX_OP_VERIFY:
        case LYNX_OP_LOCATE:
        case LYNX_OP_CORRECT:
        case LYNX_OP_TILE:
        case LYNX_OP_PROJECT:
        case LYNX_OP_REDUCE:
        case LYNX_OP_ACCUMULATE:
        case LYNX_OP_FINALIZE:
        case LYNX_OP_DIGEST:
        case LYNX_OP_PRIVATE:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_DIRECT:
        case LYNX_STAR:
        case LYNX_TREE:
        case LYNX_PIPE:
        case LYNX_RACK_TREE:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_EC_BOUNDED_DISTANCE:
        case LYNX_EC_AUTH_MK:
        case LYNX_EC_AUTH_PMDS:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_FULL_STRIPE:
        case LYNX_PARTIAL_SLICE_BEST_EFFORT:
        case LYNX_LOCAL_GROUP_EXACT:
        case LYNX_TARGET_EXACT_IF_HELPERS_GOOD:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_PASS:
        case LYNX_FAIL:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_EMIT:
        case LYNX_APPLY:
        case LYNX_REPLACE:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_OLD_NEW:
        case LYNX_PREXOR:
        case LYNX_RECOMPUTE:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_BOUND:
        case LYNX_MEASURE:
        case LYNX_BUILD:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_STRIPE_SHA256:
        case LYNX_LEAF_SHA256:
            break;
        default:
            break;
    }

    switch (v) {
        case LYNX_FORWARD:
        case LYNX_PROJECT:
        case LYNX_REDUCE:
            break;
        default:
            break;
    }

    return v;
}

/* ========================================================================== */
/* 7. Exhaustive C11 _Generic Exact Function-Signature Pins (ALL 47/47 + CBs) */
/* ========================================================================== */

typedef void (LYNX_CALL *pin_task_fn)(void *, uint32_t, size_t, size_t);
typedef void (LYNX_CALL *pin_pfor_fn)(void *, uint32_t, size_t, LynxTaskFn, void *);
_Static_assert(_Generic((LynxTaskFn)0,        pin_task_fn: 1, default: 0), "pin LynxTaskFn");
_Static_assert(_Generic((LynxParallelForFn)0, pin_pfor_fn: 1, default: 0), "pin LynxParallelForFn");

typedef uint32_t    (LYNX_CALL *pin_abi_version_fn)(void);
typedef const char *(LYNX_CALL *pin_result_string_fn)(LynxResult);
typedef LynxCpuIsa  (LYNX_CALL *pin_detected_isa_fn)(void);
typedef void       *(LYNX_CALL *pin_alloc_aligned_fn)(size_t);
typedef void        (LYNX_CALL *pin_free_aligned_fn)(void *);
typedef LynxResult  (LYNX_CALL *pin_wire_pack_fn)(const lynx_wire_header_t *, lynx_wire_descriptor_t *);
typedef LynxResult  (LYNX_CALL *pin_wire_unpack_fn)(const lynx_wire_descriptor_t *, lynx_wire_header_t *);
typedef LynxResult  (LYNX_CALL *pin_inspect_wire_fn)(const lynx_wire_descriptor_t *, lynx_config_t *);
typedef LynxResult  (LYNX_CALL *pin_recommend_fn)(const lynx_config_t *, const lynx_workload_t *, lynx_config_t *);
typedef LynxResult  (LYNX_CALL *pin_describe_fn)(const lynx_config_t *, const lynx_wire_descriptor_t *, LynxCpuIsa, lynx_info_t *);
typedef LynxResult  (LYNX_CALL *pin_plan_info_fn)(const LynxPlan *, lynx_info_t *);
typedef LynxResult  (LYNX_CALL *pin_node_info_fn)(const LynxPlan *, uint32_t, lynx_node_info_t *);
typedef LynxResult  (LYNX_CALL *pin_plane_slot_fn)(const LynxPlan *, uint32_t, uint32_t, uint32_t *);
typedef void        (LYNX_CALL *pin_plan_destroy_fn)(LynxPlan *);
typedef LynxResult  (LYNX_CALL *pin_io_plan_info_fn)(const lynx_io_plan_t *, lynx_io_info_t *);
typedef void        (LYNX_CALL *pin_io_plan_destroy_fn)(lynx_io_plan_t *);
typedef LynxResult  (LYNX_CALL *pin_requirements_fn)(const LynxPlan *, LynxOperation, const lynx_io_plan_t *, const lynx_ec_t *, uint32_t, size_t, lynx_need_t *);
typedef LynxResult  (LYNX_CALL *pin_plan_create_fn)(const lynx_config_t *, const lynx_wire_descriptor_t *, LynxCpuIsa, void *, size_t, LynxPlan **);
typedef LynxResult  (LYNX_CALL *pin_encode_fn)(const LynxPlan *, const lynx_in_t *, const lynx_out_t *, const lynx_exec_t *);
typedef LynxResult  (LYNX_CALL *pin_plan_repair_fn)(const LynxPlan *, const lynx_repair_request_t *, const lynx_io_limits_t *, lynx_build_t *);
typedef LynxResult  (LYNX_CALL *pin_sched_exec_fn)(const LynxPlan *, const lynx_io_plan_t *, const lynx_in_t *, const lynx_out_t *, const lynx_exec_t *);
typedef LynxResult  (LYNX_CALL *pin_plan_update_fn)(const LynxPlan *, const lynx_update_request_t *, const lynx_io_limits_t *, lynx_build_t *);
typedef LynxResult  (LYNX_CALL *pin_plan_scrub_fn)(const LynxPlan *, const lynx_scrub_request_t *, const lynx_io_limits_t *, lynx_build_t *);
typedef LynxResult  (LYNX_CALL *pin_scrub_fn)(const LynxPlan *, const lynx_io_plan_t *, const lynx_in_t *, lynx_scrub_result_t *, const lynx_exec_t *);
typedef LynxResult  (LYNX_CALL *pin_verify_fn)(const LynxPlan *, const lynx_in_t *, const lynx_exec_t *);
typedef LynxResult  (LYNX_CALL *pin_correct_fn)(const LynxPlan *, const lynx_ec_t *, const lynx_out_t *, lynx_error_report_t *, const lynx_exec_t *);
typedef LynxResult  (LYNX_CALL *pin_plan_tile_fn)(const LynxPlan *, const lynx_tile_t *, const lynx_io_limits_t *, lynx_build_t *);
typedef LynxResult  (LYNX_CALL *pin_rebind_io_fn)(const LynxPlan *, const lynx_io_plan_t *, const lynx_io_limits_t *, lynx_build_t *);
typedef LynxResult  (LYNX_CALL *pin_xor_diff_fn)(const void *, const void *, void *, size_t);
typedef LynxResult  (LYNX_CALL *pin_locate_fn)(const LynxPlan *, const lynx_ec_t *, const lynx_in_t *, lynx_error_report_t *, const lynx_exec_t *);
typedef LynxResult  (LYNX_CALL *pin_digest_fn)(const LynxPlan *, const lynx_in_t *, uint64_t, uint64_t, const lynx_range_t *, lynx_hash_t *, const lynx_exec_t *);
typedef LynxResult  (LYNX_CALL *pin_repair_batch_fn)(const LynxPlan *, const lynx_io_plan_t *, const lynx_job_t *const *, size_t, LynxResult *);
typedef LynxResult  (LYNX_CALL *pin_repair_flat_fn)(const LynxPlan *, const lynx_io_plan_t *, LynxSlotSpace, const lynx_hash_t *, const void *, size_t, const lynx_piece_t *, size_t, void *, size_t, const lynx_piece_t *, size_t, void *, size_t, uint64_t, uint64_t, const lynx_leaf_t *, size_t, lynx_diag_t *);
typedef LynxResult  (LYNX_CALL *pin_recipe_export_fn)(const lynx_io_plan_t *, void *, size_t, size_t *);
typedef LynxResult  (LYNX_CALL *pin_recipe_import_fn)(const LynxPlan *, const void *, size_t, lynx_build_t *);
typedef LynxResult  (LYNX_CALL *pin_graph_fn)(const lynx_io_plan_t *, lynx_graph_t *);
typedef LynxResult  (LYNX_CALL *pin_helper_plan_fn)(const LynxPlan *, const lynx_io_plan_t *, uint32_t, const lynx_io_limits_t *, lynx_build_t *);
typedef LynxResult  (LYNX_CALL *pin_rack_agg_fn)(const LynxPlan *, const lynx_io_plan_t *, const lynx_packet_id_t *, const lynx_packet_id_t *, size_t, const lynx_in_t *, const lynx_out_t *, const lynx_exec_t *);
typedef LynxResult  (LYNX_CALL *pin_repair_begin_fn)(const LynxPlan *, const lynx_io_plan_t *, const lynx_epoch_t *, void *, size_t, lynx_accum_t **);
typedef LynxResult  (LYNX_CALL *pin_repair_accum_fn)(lynx_accum_t *, const lynx_packet_id_t *, const lynx_in_t *, const lynx_exec_t *);
typedef LynxResult  (LYNX_CALL *pin_repair_fin_fn)(lynx_accum_t *, const lynx_out_t *, const lynx_exec_t *);
typedef void        (LYNX_CALL *pin_repair_destroy_fn)(lynx_accum_t *);

/* 1..17: Discovery, Wire Packing, Allocator, Lifecycle & Sizing */
_Static_assert(_Generic(&lynx_abi_version,       pin_abi_version_fn:    1, default: 0), "pin 1");
_Static_assert(_Generic(&lynx_result_string,     pin_result_string_fn:  1, default: 0), "pin 2");
_Static_assert(_Generic(&lynx_detected_isa,      pin_detected_isa_fn:   1, default: 0), "pin 3");
_Static_assert(_Generic(&lynx_alloc_aligned,     pin_alloc_aligned_fn:  1, default: 0), "pin 4");
_Static_assert(_Generic(&lynx_free_aligned,      pin_free_aligned_fn:   1, default: 0), "pin 5");
_Static_assert(_Generic(&lynx_wire_pack,         pin_wire_pack_fn:      1, default: 0), "pin 6");
_Static_assert(_Generic(&lynx_wire_unpack,       pin_wire_unpack_fn:    1, default: 0), "pin 7");
_Static_assert(_Generic(&lynx_inspect_wire,      pin_inspect_wire_fn:   1, default: 0), "pin 8");
_Static_assert(_Generic(&lynx_recommend_profile, pin_recommend_fn:      1, default: 0), "pin 9");
_Static_assert(_Generic(&lynx_describe,          pin_describe_fn:       1, default: 0), "pin 10");
_Static_assert(_Generic(&lynx_plan_info,         pin_plan_info_fn:      1, default: 0), "pin 11");
_Static_assert(_Generic(&lynx_node_info,         pin_node_info_fn:      1, default: 0), "pin 12");
_Static_assert(_Generic(&lynx_plane_slot,        pin_plane_slot_fn:     1, default: 0), "pin 13");
_Static_assert(_Generic(&lynx_plan_destroy,      pin_plan_destroy_fn:   1, default: 0), "pin 14");
_Static_assert(_Generic(&lynx_io_plan_info,      pin_io_plan_info_fn:   1, default: 0), "pin 15");
_Static_assert(_Generic(&lynx_io_plan_destroy,   pin_io_plan_destroy_fn:1, default: 0), "pin 16");
_Static_assert(_Generic(&lynx_requirements,      pin_requirements_fn:   1, default: 0), "pin 17");

/* 18..27: Layer 1 Core 10-Function Ordinary Workflow */
_Static_assert(_Generic(&lynx_plan_create,        pin_plan_create_fn:   1, default: 0), "pin 18");
_Static_assert(_Generic(&lynx_encode,             pin_encode_fn:        1, default: 0), "pin 19");
_Static_assert(_Generic(&lynx_plan_repair,        pin_plan_repair_fn:   1, default: 0), "pin 20");
_Static_assert(_Generic(&lynx_repair_from_slices, pin_sched_exec_fn:    1, default: 0), "pin 21");
_Static_assert(_Generic(&lynx_plan_update,        pin_plan_update_fn:   1, default: 0), "pin 22");
_Static_assert(_Generic(&lynx_update_delta,       pin_sched_exec_fn:    1, default: 0), "pin 23");
_Static_assert(_Generic(&lynx_plan_scrub,         pin_plan_scrub_fn:    1, default: 0), "pin 24");
_Static_assert(_Generic(&lynx_scrub,              pin_scrub_fn:         1, default: 0), "pin 25");
_Static_assert(_Generic(&lynx_verify,             pin_verify_fn:        1, default: 0), "pin 26");
_Static_assert(_Generic(&lynx_correct,            pin_correct_fn:       1, default: 0), "pin 27");

/* 28..37: Layer 2 Extended Local Operations */
_Static_assert(_Generic(&lynx_plan_encode_range,   pin_plan_tile_fn:    1, default: 0), "pin 28");
_Static_assert(_Generic(&lynx_rebind_io,           pin_rebind_io_fn:    1, default: 0), "pin 29");
_Static_assert(_Generic(&lynx_encode_range,        pin_sched_exec_fn:   1, default: 0), "pin 30");
_Static_assert(_Generic(&lynx_degraded_read_range, pin_sched_exec_fn:   1, default: 0), "pin 31");
_Static_assert(_Generic(&lynx_repair_private,      pin_sched_exec_fn:   1, default: 0), "pin 32");
_Static_assert(_Generic(&lynx_xor_diff,            pin_xor_diff_fn:     1, default: 0), "pin 33");
_Static_assert(_Generic(&lynx_locate,              pin_locate_fn:       1, default: 0), "pin 34");
_Static_assert(_Generic(&lynx_digest,              pin_digest_fn:       1, default: 0), "pin 35");
_Static_assert(_Generic(&lynx_repair_batch,        pin_repair_batch_fn: 1, default: 0), "pin 36");
_Static_assert(_Generic(&lynx_repair_flat,         pin_repair_flat_fn:  1, default: 0), "pin 37");

/* 38..47: Layer 2 Distributed Repair & LXRP Operations */
_Static_assert(_Generic(&lynx_recipe_export,       pin_recipe_export_fn:  1, default: 0), "pin 38");
_Static_assert(_Generic(&lynx_recipe_import,       pin_recipe_import_fn:  1, default: 0), "pin 39");
_Static_assert(_Generic(&lynx_graph,               pin_graph_fn:          1, default: 0), "pin 40");
_Static_assert(_Generic(&lynx_helper_plan,         pin_helper_plan_fn:    1, default: 0), "pin 41");
_Static_assert(_Generic(&lynx_helper_project,      pin_sched_exec_fn:     1, default: 0), "pin 42");
_Static_assert(_Generic(&lynx_rack_aggregate,      pin_rack_agg_fn:       1, default: 0), "pin 43");
_Static_assert(_Generic(&lynx_repair_begin,        pin_repair_begin_fn:   1, default: 0), "pin 44");
_Static_assert(_Generic(&lynx_repair_accumulate,   pin_repair_accum_fn:   1, default: 0), "pin 45");
_Static_assert(_Generic(&lynx_repair_finalize,     pin_repair_fin_fn:     1, default: 0), "pin 46");
_Static_assert(_Generic(&lynx_repair_destroy,      pin_repair_destroy_fn: 1, default: 0), "pin 47");

/* Reference check_enum_uniqueness to avoid -Wunused-function in -fsyntax-only mode. */
int lynx_abi_layout_probe(int v);
int lynx_abi_layout_probe(int v) {
    return check_enum_uniqueness(v);
}

#if defined(LYNX_ABI_BUILD_MAIN)
#include <stdio.h>
#include <string.h>

static void put_le16(uint8_t *dst, uint16_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8u) & 0xFFu);
}

static void put_le32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8u) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16u) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static void put_le64(uint8_t *dst, uint64_t v) {
    put_le32(dst, (uint32_t)(v & 0xFFFFFFFFu));
    put_le32(dst + 4, (uint32_t)(v >> 32u));
}

static uint16_t get_le16(const uint8_t *src) {
    return (uint16_t)((uint16_t)src[0] | (uint16_t)((uint16_t)src[1] << 8u));
}

static uint32_t get_le32(const uint8_t *src) {
    return ((uint32_t)src[0]) |
           ((uint32_t)src[1] << 8u) |
           ((uint32_t)src[2] << 16u) |
           ((uint32_t)src[3] << 24u);
}

static uint64_t get_le64(const uint8_t *src) {
    return ((uint64_t)get_le32(src)) | (((uint64_t)get_le32(src + 4)) << 32u);
}

static void put_be32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)((v >> 24u) & 0xFFu);
    dst[1] = (uint8_t)((v >> 16u) & 0xFFu);
    dst[2] = (uint8_t)((v >> 8u) & 0xFFu);
    dst[3] = (uint8_t)(v & 0xFFu);
}

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

/* Minimal self-contained FIPS 180-4 SHA-256 (0 padding across LP64/ILP32/ARMv7). */
typedef struct {
    uint32_t h[8];
    uint8_t  buf[64];
    uint64_t total_bytes;
} ref_sha256_t;

static void ref_sha256_init(ref_sha256_t *s) {
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
    s->total_bytes = 0u;
}

static void ref_sha256_block(ref_sha256_t *s, const uint8_t blk[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (size_t i = 0; i < 16u; ++i) {
        w[i] = ((uint32_t)blk[i * 4u] << 24u) |
               ((uint32_t)blk[i * 4u + 1u] << 16u) |
               ((uint32_t)blk[i * 4u + 2u] << 8u) |
               ((uint32_t)blk[i * 4u + 3u]);
    }
    for (size_t i = 16u; i < 64u; ++i) {
        uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (size_t i = 0; i < 64u; ++i) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + k[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void ref_sha256_update(ref_sha256_t *s, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t buf_len = (size_t)(s->total_bytes & 63u);
    s->total_bytes += (uint64_t)len;
    while (len > 0u) {
        size_t take = 64u - buf_len;
        if (take > len) {
            take = len;
        }
        memcpy(s->buf + buf_len, p, take);
        buf_len += take;
        p += take;
        len -= take;
        if (buf_len == 64u) {
            ref_sha256_block(s, s->buf);
            buf_len = 0u;
        }
    }
}

static void ref_sha256_final(ref_sha256_t *s, uint8_t out[32]) {
    uint64_t bits = s->total_bytes * 8u;
    uint8_t pad = 0x80u;
    ref_sha256_update(s, &pad, 1u);
    uint8_t zero = 0u;
    while ((s->total_bytes & 63u) != 56u) {
        ref_sha256_update(s, &zero, 1u);
    }
    uint8_t len_be[8];
    put_be32(len_be, (uint32_t)(bits >> 32u));
    put_be32(len_be + 4, (uint32_t)(bits & 0xFFFFFFFFu));
    ref_sha256_update(s, len_be, 8u);
    for (size_t i = 0; i < 8u; ++i) {
        put_be32(out + i * 4u, s->h[i]);
    }
}

static void ref_wire_pack(const lynx_wire_header_t *h, lynx_wire_descriptor_t *out) {
    memcpy(out->bytes + LYNX_WIRE_OFF_MAGIC, h->magic, LYNX_WIRE_MAGIC_BYTES);
    put_le16(out->bytes + LYNX_WIRE_OFF_WIRE_VERSION,     h->wire_version);
    put_le16(out->bytes + LYNX_WIRE_OFF_FAMILY,           h->family);
    put_le16(out->bytes + LYNX_WIRE_OFF_PROFILE,          h->profile);
    put_le16(out->bytes + LYNX_WIRE_OFF_LAYOUT,           h->layout);
    put_le32(out->bytes + LYNX_WIRE_OFF_LAYOUT_PARAMETER, h->layout_parameter);
    put_le32(out->bytes + LYNX_WIRE_OFF_K,                h->k);
    put_le32(out->bytes + LYNX_WIRE_OFF_R,                h->r);
    put_le32(out->bytes + LYNX_WIRE_OFF_L,                h->l);
    put_le32(out->bytes + LYNX_WIRE_OFF_ALPHA,            h->alpha);
    put_le64(out->bytes + LYNX_WIRE_OFF_SHARD_BYTES,      h->shard_bytes);
    put_le32(out->bytes + LYNX_WIRE_OFF_FIELD_TAG,        h->field_tag);
    put_le32(out->bytes + LYNX_WIRE_OFF_RING_PARAM,       h->ring_param);
    put_le32(out->bytes + LYNX_WIRE_OFF_GENERATOR_TAG,    h->generator_tag);
    put_le32(out->bytes + LYNX_WIRE_OFF_GROUP_TAG,        h->group_tag);
    put_le32(out->bytes + LYNX_WIRE_OFF_RESERVED0,        h->reserved0);
    put_le32(out->bytes + LYNX_WIRE_OFF_RESERVED1,        h->reserved1);
}

static void ref_wire_unpack(const lynx_wire_descriptor_t *w, lynx_wire_header_t *out) {
    memcpy(out->magic, w->bytes + LYNX_WIRE_OFF_MAGIC, LYNX_WIRE_MAGIC_BYTES);
    out->wire_version     = get_le16(w->bytes + LYNX_WIRE_OFF_WIRE_VERSION);
    out->family           = get_le16(w->bytes + LYNX_WIRE_OFF_FAMILY);
    out->profile          = get_le16(w->bytes + LYNX_WIRE_OFF_PROFILE);
    out->layout           = get_le16(w->bytes + LYNX_WIRE_OFF_LAYOUT);
    out->layout_parameter = get_le32(w->bytes + LYNX_WIRE_OFF_LAYOUT_PARAMETER);
    out->k                = get_le32(w->bytes + LYNX_WIRE_OFF_K);
    out->r                = get_le32(w->bytes + LYNX_WIRE_OFF_R);
    out->l                = get_le32(w->bytes + LYNX_WIRE_OFF_L);
    out->alpha            = get_le32(w->bytes + LYNX_WIRE_OFF_ALPHA);
    out->shard_bytes      = get_le64(w->bytes + LYNX_WIRE_OFF_SHARD_BYTES);
    out->field_tag        = get_le32(w->bytes + LYNX_WIRE_OFF_FIELD_TAG);
    out->ring_param       = get_le32(w->bytes + LYNX_WIRE_OFF_RING_PARAM);
    out->generator_tag    = get_le32(w->bytes + LYNX_WIRE_OFF_GENERATOR_TAG);
    out->group_tag        = get_le32(w->bytes + LYNX_WIRE_OFF_GROUP_TAG);
    out->reserved0        = get_le32(w->bytes + LYNX_WIRE_OFF_RESERVED0);
    out->reserved1        = get_le32(w->bytes + LYNX_WIRE_OFF_RESERVED1);
}

static LynxResult ref_wire_validate(const lynx_wire_header_t *h) {
    if (memcmp(h->magic, LYNX_WIRE_MAGIC, LYNX_WIRE_MAGIC_BYTES) != 0 ||
        h->wire_version != LYNX_WIRE_VERSION ||
        h->reserved0 != 0u || h->reserved1 != 0u) {
        return LYNX_WIRE_MISMATCH;
    }
    /* Creation-only selectors MUST be rejected in stored 64B descriptors. */
    if (h->profile == LYNX_PROFILE_AUTO ||
        h->profile == LYNX_CYCLIC_GROUPED_DFT ||
        h->profile == LYNX_CYCLIC_F2_EXP5 ||
        h->layout == LYNX_LAYOUT_AUTO) {
        return LYNX_WIRE_MISMATCH;
    }
    if (h->k == 0u || h->shard_bytes == 0u ||
        (uint64_t)h->k + (uint64_t)h->r + (uint64_t)h->l > LYNX_MAX_NODES) {
        return LYNX_INVALID_GEOMETRY;
    }
    /* Active v1.0 profile tuple + derived-field validation (Clay 10+4 reference). */
    if (h->profile == LYNX_PROFILE_CLAY_STANDARD) {
        if (h->family != LYNX_CODE_CLAY) {
            return LYNX_WIRE_MISMATCH;
        }
        if (h->layout != LYNX_LAYOUT_LINEAR &&
            h->layout != LYNX_LAYOUT_BALANCED &&
            h->layout != LYNX_LAYOUT_HOT_GROUP &&
            h->layout != LYNX_LAYOUT_SECTOR_AWARE &&
            h->layout != LYNX_HELPER_MINIMAX) {
            return LYNX_WIRE_MISMATCH;
        }
        if (h->l != 0u || h->r < 2u) {
            return LYNX_INVALID_GEOMETRY;
        }
        if (h->layout == LYNX_LAYOUT_HOT_GROUP) {
            const uint32_t t = (h->k + h->r + h->r - 1u) / h->r;
            if (h->layout_parameter >= t) {
                return LYNX_WIRE_MISMATCH;
            }
        } else if (h->layout_parameter != 0u) {
            return LYNX_WIRE_MISMATCH;
        }
        if (h->alpha == 0u) {
            return LYNX_WIRE_MISMATCH;
        }
        uint32_t canonical_alpha = h->alpha;
        if (h->k == 10u && h->r == 4u) {
            /* Clay 10+4 (t = 4) does not support SECTOR_AWARE (t = 5 only). */
            if (h->layout == LYNX_LAYOUT_SECTOR_AWARE) {
                return LYNX_WIRE_MISMATCH;
            }
            canonical_alpha = 256u;
            /* Exact canonical derived fields for Clay 10+4 (checked before size grid). */
            if (h->alpha != canonical_alpha || h->field_tag != 0x11Du ||
                h->ring_param != 0u || h->generator_tag != 2u ||
                h->group_tag != 12u) {
                return LYNX_WIRE_MISMATCH;
            }
        }
        if ((h->shard_bytes % (64u * (uint64_t)canonical_alpha)) != 0u) {
            return LYNX_INVALID_SIZE;
        }
        return LYNX_SUCCESS;
    }
    /* Reserved TIER-B / unknown persistent profiles MUST return LYNX_UNSUPPORTED. */
    return LYNX_UNSUPPORTED;
}

static void ref_lxrp_pack(const lynx_recipe_header_t *h, uint8_t out[48]) {
    memcpy(out + LYNX_RECIPE_OFF_MAGIC, h->magic, LYNX_RECIPE_MAGIC_BYTES);
    put_le16(out + LYNX_RECIPE_OFF_VERSION,     h->recipe_version);
    put_le16(out + LYNX_RECIPE_OFF_FLAGS,       h->flags);
    put_le32(out + LYNX_RECIPE_OFF_TOTAL_BYTES, h->total_bytes);
    put_le32(out + LYNX_RECIPE_OFF_RESERVED,    h->reserved);
    memcpy(out + LYNX_RECIPE_OFF_WIRE_HASH, h->wire_hash, LYNX_HASH_BYTES);
}

static void ref_lxrp_unpack(const uint8_t in[48], lynx_recipe_header_t *out) {
    memcpy(out->magic, in + LYNX_RECIPE_OFF_MAGIC, LYNX_RECIPE_MAGIC_BYTES);
    out->recipe_version = get_le16(in + LYNX_RECIPE_OFF_VERSION);
    out->flags          = get_le16(in + LYNX_RECIPE_OFF_FLAGS);
    out->total_bytes    = get_le32(in + LYNX_RECIPE_OFF_TOTAL_BYTES);
    out->reserved       = get_le32(in + LYNX_RECIPE_OFF_RESERVED);
    memcpy(out->wire_hash, in + LYNX_RECIPE_OFF_WIRE_HASH, LYNX_HASH_BYTES);
}

static LynxResult ref_lxrp_validate(const lynx_recipe_header_t *h) {
    if (memcmp(h->magic, LYNX_RECIPE_MAGIC, LYNX_RECIPE_MAGIC_BYTES) != 0 ||
        h->recipe_version != LYNX_RECIPE_VERSION ||
        h->flags != 0u || h->reserved != 0u ||
        h->total_bytes < LYNX_RECIPE_HEADER_BYTES) {
        return LYNX_BAD_RECIPE;
    }
    return LYNX_SUCCESS;
}

int main(void) {
    /* 1. Exact byte-for-byte integrity domain content checks (catches V1->V0). */
    static const uint8_t exp_stripe_dom[15] = {
        'L','Y','N','X','-','S','T','R','I','P','E','-','V','1','\0'
    };
    static const uint8_t exp_leaf_dom[13] = {
        'L','Y','N','X','-','L','E','A','F','-','V','1','\0'
    };
    if (memcmp(LYNX_STRIPE_DIGEST_DOMAIN, exp_stripe_dom, sizeof(exp_stripe_dom)) != 0 ||
        memcmp(LYNX_LEAF_DIGEST_DOMAIN, exp_leaf_dom, sizeof(exp_leaf_dom)) != 0) {
        fprintf(stderr, "FAIL: integrity domain byte content mismatch\n");
        return 1;
    }

    /* 2. Golden Layout-6 & Linear wire fixtures + SHA-256 + unpack round-trip. */
    static const uint8_t golden_clay_l6[64] = {
        0x4cu, 0x59u, 0x4eu, 0x58u, 0x01u, 0x00u, 0x01u, 0x00u,
        0x64u, 0x00u, 0x06u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
        0x0au, 0x00u, 0x00u, 0x00u, 0x04u, 0x00u, 0x00u, 0x00u,
        0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u,
        0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
        0x1du, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
        0x02u, 0x00u, 0x00u, 0x00u, 0x0cu, 0x00u, 0x00u, 0x00u,
        0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u
    };
    static const uint8_t exp_hash_l6[32] = {
        0xf6u,0x22u,0xf5u,0xd8u,0x1du,0x64u,0x96u,0x90u,
        0x6au,0x40u,0x1fu,0x38u,0x70u,0xa4u,0x01u,0xcdu,
        0xecu,0x01u,0x42u,0x77u,0x72u,0xc1u,0xf0u,0xb0u,
        0x30u,0x6bu,0x69u,0x94u,0x83u,0x30u,0x3au,0xa9u
    };
    static const uint8_t exp_hash_lin[32] = {
        0x8bu,0xd8u,0x89u,0xa3u,0xd5u,0x67u,0x27u,0xfbu,
        0xdfu,0xd2u,0xd0u,0xb6u,0x33u,0xbbu,0x53u,0x15u,
        0xcau,0x0bu,0x38u,0x39u,0xfeu,0x58u,0xb9u,0x25u,
        0x0fu,0xd8u,0x6au,0x1au,0xa0u,0x24u,0xb9u,0xc9u
    };
    static const uint8_t exp_hash_leaf[32] = {
        0xa2u,0x07u,0xc0u,0x9fu,0x05u,0x3bu,0x8au,0x89u,
        0xe0u,0x17u,0xfeu,0xb7u,0xd9u,0xb5u,0x10u,0xa4u,
        0x72u,0x30u,0xf3u,0xc9u,0x15u,0xc1u,0x90u,0xebu,
        0xa1u,0xe9u,0x99u,0xc0u,0xb4u,0x6bu,0x67u,0xc7u
    };

    lynx_wire_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, LYNX_WIRE_MAGIC, LYNX_WIRE_MAGIC_BYTES);
    hdr.wire_version     = (uint16_t)LYNX_WIRE_VERSION;
    hdr.family           = (uint16_t)LYNX_CODE_CLAY;
    hdr.profile          = (uint16_t)LYNX_PROFILE_CLAY_STANDARD;
    hdr.layout           = (uint16_t)LYNX_HELPER_MINIMAX;
    hdr.layout_parameter = 0u;
    hdr.k                = 10u;
    hdr.r                = 4u;
    hdr.l                = 0u;
    hdr.alpha            = 256u;
    hdr.shard_bytes      = 1048576u;
    hdr.field_tag        = 0x11Du;
    hdr.ring_param       = 0u;
    hdr.generator_tag    = 2u;
    hdr.group_tag        = 12u;

    lynx_wire_descriptor_t packed;
    ref_wire_pack(&hdr, &packed);
    if (memcmp(packed.bytes, golden_clay_l6, 64u) != 0) {
        fprintf(stderr, "FAIL: golden Layout-6 wire bytes mismatch\n");
        return 2;
    }
    lynx_wire_header_t unpacked;
    ref_wire_unpack(&packed, &unpacked);
    if (memcmp(&hdr, &unpacked, sizeof(hdr)) != 0 || ref_wire_validate(&unpacked) != LYNX_SUCCESS) {
        fprintf(stderr, "FAIL: Layout-6 wire unpack/validate mismatch\n");
        return 3;
    }

    uint8_t digest[32];
    ref_sha256_t sha;
    ref_sha256_init(&sha);
    ref_sha256_update(&sha, packed.bytes, 64u);
    ref_sha256_final(&sha, digest);
    if (memcmp(digest, exp_hash_l6, 32u) != 0) {
        fprintf(stderr, "FAIL: Layout-6 wire SHA-256 mismatch\n");
        return 4;
    }

    /* Linear layout fixture + Zero-4K LYNX-LEAF-V1 golden digest. */
    hdr.layout = (uint16_t)LYNX_LAYOUT_LINEAR;
    ref_wire_pack(&hdr, &packed);
    uint8_t lin_wire_hash[32];
    ref_sha256_init(&sha);
    ref_sha256_update(&sha, packed.bytes, 64u);
    ref_sha256_final(&sha, lin_wire_hash);
    if (memcmp(lin_wire_hash, exp_hash_lin, 32u) != 0) {
        fprintf(stderr, "FAIL: Linear wire SHA-256 mismatch\n");
        return 5;
    }

    uint8_t le_meta[36];
    put_le64(le_meta + 0u,  1u);    /* stripe_id = 1 */
    put_le64(le_meta + 8u,  2u);    /* leaf_version = 2 */
    put_le32(le_meta + 16u, 0u);    /* node_id = 0 */
    put_le64(le_meta + 20u, 0u);    /* offset = 0 */
    put_le64(le_meta + 28u, 4096u); /* length = 4096 */
    static const uint8_t zeros_4k[4096] = {0};
    ref_sha256_init(&sha);
    ref_sha256_update(&sha, LYNX_LEAF_DIGEST_DOMAIN, LYNX_LEAF_DIGEST_DOMAIN_BYTES);
    ref_sha256_update(&sha, lin_wire_hash, 32u);
    ref_sha256_update(&sha, le_meta, sizeof(le_meta));
    ref_sha256_update(&sha, zeros_4k, sizeof(zeros_4k));
    ref_sha256_final(&sha, digest);
    if (memcmp(digest, exp_hash_leaf, 32u) != 0) {
        fprintf(stderr, "FAIL: Zero-4K LYNX-LEAF-V1 golden SHA-256 mismatch\n");
        return 6;
    }

    /* 3. Nonzero layout_parameter + >4 GiB shard_bytes round-trip (on scratch copy). */
    lynx_wire_header_t rt_hdr = hdr;
    rt_hdr.layout_parameter = 0x12345678u;
    rt_hdr.shard_bytes      = UINT64_C(0x0000000500100000);
    ref_wire_pack(&rt_hdr, &packed);
    ref_wire_unpack(&packed, &unpacked);
    if (unpacked.layout_parameter != 0x12345678u ||
        unpacked.shard_bytes != UINT64_C(0x0000000500100000)) {
        fprintf(stderr, "FAIL: high-64 shard_bytes / layout_parameter round-trip\n");
        return 7;
    }

    /* 4. Negative wire validation cases (from canonical hdr: layout_parameter == 0). */
    if (ref_wire_validate(&hdr) != LYNX_SUCCESS) return 28;
    lynx_wire_header_t bad = hdr;
    bad.layout_parameter = 1u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 29;
    bad = hdr; bad.layout = LYNX_LAYOUT_HOT_GROUP; bad.layout_parameter = 4u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 30;
    bad = hdr;
    bad.profile = LYNX_PROFILE_AUTO;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 8;
    bad = hdr; bad.profile = LYNX_CYCLIC_GROUPED_DFT;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 9;
    bad = hdr; bad.profile = LYNX_CYCLIC_F2_EXP5;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 10;
    bad = hdr; bad.layout = LYNX_LAYOUT_AUTO;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 11;
    bad = hdr; bad.reserved0 = 1u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 12;
    bad = hdr; bad.reserved1 = 1u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 13;
    bad = hdr; bad.magic[3] = 'Z';
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 14;
    bad = hdr; bad.wire_version = 2u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 15;
    bad = hdr; bad.shard_bytes = 0u;
    if (ref_wire_validate(&bad) != LYNX_INVALID_GEOMETRY) return 16;
    bad = hdr; bad.k = 200u; bad.r = 60u;
    if (ref_wire_validate(&bad) != LYNX_INVALID_GEOMETRY) return 17;
    /* Tuple compatibility & canonical derived-field mutation checks. */
    bad = hdr; bad.alpha = 0u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 18;
    bad = hdr; bad.alpha = 64u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 19;
    bad = hdr; bad.alpha = 255u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 31;
    bad = hdr; bad.field_tag = 0u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 20;
    bad = hdr; bad.generator_tag = 0u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 21;
    bad = hdr; bad.group_tag = 0u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 22;
    bad = hdr; bad.ring_param = 42u;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 23;
    bad = hdr; bad.family = LYNX_CODE_LRC;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 24;
    bad = hdr; bad.layout = LYNX_LAYOUT_SHARED_ROTATE;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 25;
    bad = hdr; bad.layout = LYNX_LAYOUT_SECTOR_AWARE;
    if (ref_wire_validate(&bad) != LYNX_WIRE_MISMATCH) return 27;
    bad = hdr; bad.profile = LYNX_PROFILE_CLAY_DATA_ONLY;
    if (ref_wire_validate(&bad) != LYNX_UNSUPPORTED) return 26;

    /* 5. LXRP 48-byte prefix golden literal comparison + round-trip + negatives. */
    static const uint8_t golden_lxrp_prefix[48] = {
        'L','X','R','P', 0x01u, 0x00u, 0x00u, 0x00u,
        0xc0u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
        0x8bu,0xd8u,0x89u,0xa3u,0xd5u,0x67u,0x27u,0xfbu,
        0xdfu,0xd2u,0xd0u,0xb6u,0x33u,0xbbu,0x53u,0x15u,
        0xcau,0x0bu,0x38u,0x39u,0xfeu,0x58u,0xb9u,0x25u,
        0x0fu,0xd8u,0x6au,0x1au,0xa0u,0x24u,0xb9u,0xc9u
    };
    lynx_recipe_header_t rxh, rxu;
    memset(&rxh, 0, sizeof(rxh));
    memcpy(rxh.magic, LYNX_RECIPE_MAGIC, LYNX_RECIPE_MAGIC_BYTES);
    rxh.recipe_version = (uint16_t)LYNX_RECIPE_VERSION;
    rxh.flags          = 0u;
    rxh.total_bytes    = 192u;
    rxh.reserved       = 0u;
    memcpy(rxh.wire_hash, lin_wire_hash, 32u);
    uint8_t rxbuf[48];
    ref_lxrp_pack(&rxh, rxbuf);
    if (memcmp(rxbuf, golden_lxrp_prefix, 48u) != 0) {
        fprintf(stderr, "FAIL: LXRP 48B golden literal mismatch\n");
        return 27;
    }
    ref_lxrp_unpack(rxbuf, &rxu);
    if (memcmp(&rxh, &rxu, sizeof(rxh)) != 0 || ref_lxrp_validate(&rxu) != LYNX_SUCCESS) {
        fprintf(stderr, "FAIL: LXRP 48B prefix round-trip\n");
        return 28;
    }
    rxu.flags = 1u;
    if (ref_lxrp_validate(&rxu) != LYNX_BAD_RECIPE) return 29;
    rxu = rxh; rxu.reserved = 1u;
    if (ref_lxrp_validate(&rxu) != LYNX_BAD_RECIPE) return 30;
    rxu = rxh; rxu.total_bytes = 47u;
    if (ref_lxrp_validate(&rxu) != LYNX_BAD_RECIPE) return 31;
    rxu = rxh; rxu.magic[3] = '0';
    if (ref_lxrp_validate(&rxu) != LYNX_BAD_RECIPE) return 32;

    (void)lynx_abi_layout_probe(0);
    printf("test_abi_layout (C11): PASS (ptr=%zuB, 38/38 align+zero-pad, 47/47 fn-pins, 3/3 SHA-256 fixtures, LXRP)\n",
           P_SZ);
    return 0;
}
#endif
