/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_arena.hpp — Unified Anti-Greedy Track D (D0 + D1 + D2) LRC Engine &
 * Optimization Arena for Lynx.
 *
 * Implements ALL 5 active persistent v1.0 LRC profiles (300, 301, 305, 308, 309)
 * side-by-side with ALL Part 1 + Part 2 ARENA-PROMOTE challengers (AS_PACK4_LW,
 * AS_PACK4_RF, FROB16_ONDEMAND, FROB16_ORBIT_SORTED, D32, A32, D64, A64, and
 * research-only SCALAR_64_8_8 comparator) without freezing 311..319 wire IDs.
 *
 * Strictly zero inline function definitions or templates in this header so
 * every library TU emits 0 .text COMDAT groups and 0 WEAK/UNIQUE FUNC symbols
 * even at -O0. Every TU compiles as ISA BASELINE (literal 0 SIMD instructions)
 * and routes bulk arithmetic through frozen A1 KernelTable.
 */

#ifndef LYNX_PROFILES_LRC_ARENA_HPP
#define LYNX_PROFILES_LRC_ARENA_HPP

#include "core/lynx_internal.hpp"
#include "lynx/lynx.h"

#include <cstddef>
#include <cstdint>

namespace lynx_internal {
namespace lrc {

constexpr uint32_t kLrcPlanMagic       = 0x4C524331u; /* "LRC1" */
constexpr uint32_t kFrob16OrbitMagic   = 0x46523136u; /* "FR16" */
constexpr uint32_t kLrcMaxNodes        = 256u;
constexpr uint32_t kLrcMaxGroups       = 254u; /* Matches lynx_wire.cpp wide 300/301 l <= 254/251 */
constexpr uint32_t kLrcMaxGlobalR      = 8u;
constexpr uint32_t kLrcMaxAlpha        = 8u;
constexpr uint32_t kFrob16OrbitCount   = 251895u;

struct Frob16OrbitTable;

/*
 * Unified Track D LRC variant selector:
 *   - 300..309 match active persistent v1.0 wire IDs in <lynx/lynx.h>.
 *   - 1001..1009 are internal ARENA-PROMOTE challengers (wire IDs 311..319
 *     remain intentionally unfrozen pending Cycle 0-2 Arena benchmarks).
 */
enum LrcArenaVariant : uint32_t {
    /* Active persistent v1.0 profiles */
    LRC_VAR_P300_SUMRANK        = 300u, /* LYNX_LRC_MR_SUMRANK (r <= 4, GF8 / GF16) */
    LRC_VAR_P301_CAUCHY         = 301u, /* LYNX_LRC_CAUCHY_OPT_DIST (r <= 4, GF8, d = r + 2) */
    LRC_VAR_P305_H3_CERTIFIED   = 305u, /* LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED (4 locked h=3) */
    LRC_VAR_P308_H4_ORBIT       = 308u, /* LYNX_PROFILE_LRC_1BYTE_H4_ORBIT (16+2+4 13G/80X) */
    LRC_VAR_P309_H4_SHIFT4      = 309u, /* LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4 (16+2+4 alpha=4 28G/82X) */

    /* Side-by-side ARENA-PROMOTE challengers (NOT frozen in 311..319) */
    LRC_VAR_ARENA_AS_PACK4_LW         = 1001u, /* 16+2+4 4-pkt Artin-Schreier G16 (16G/98X, [0,2,1,3]) */
    LRC_VAR_ARENA_AS_PACK4_RF         = 1002u, /* 16+2+4 5-class Simplex lambda=512 (20x7S, 128x12S) */
    LRC_VAR_ARENA_FROB16_ONDEMAND     = 1003u, /* 32+4+4 Kummer (210,144) GF16 direct 4x4 solve (0 B LUT) */
    LRC_VAR_ARENA_FROB16_ORBIT_SORTED = 1004u, /* 32+4+4 Kummer (210,144) 251,895-orbit + C_j transport */
    LRC_VAR_ARENA_D32_TRANSPOSE       = 1005u, /* 32+4+4 D32 Transpose GF(2^64) alpha=4 (14.00S pair) */
    LRC_VAR_ARENA_A32_TRANSPOSE       = 1006u, /* 32+4+4 A32 All-Symbol Transpose GF(2^64) (14.75S pair) */
    LRC_VAR_ARENA_D64_TRANSPOSE       = 1007u, /* 64+8+8 D64 Transpose GF(2^256) alpha=8 (15.00S pair) */
    LRC_VAR_ARENA_A64_TRANSPOSE       = 1008u, /* 64+8+8 A64 All-Symbol Transpose GF(2^256) (15.875S) */
    LRC_VAR_ARENA_SCALAR_64_8_8       = 1009u  /* Research-only 64+8+8 GF(2^32) scalar MR comparator */
};

enum LrcOp : uint32_t {
    LRC_OP_ENCODE        = 1u,
    LRC_OP_VERIFY        = 2u,
    LRC_OP_REPAIR_SUBPKT = 3u,
    LRC_OP_DECODE        = 4u,
    LRC_OP_LOCATE_EC     = 5u
};

/* FROB16 algebraic seed selector (Kummer VK default + Rational V0 & Genus-1 ES comparators). */
enum Frob16SeedKind : uint32_t {
    FROB16_SEED_KUMMER_VK   = 1u, /* Canonical 2-int seed (210, 144), SHA ae2020c7 / 2e5cae19 */
    FROB16_SEED_RATIONAL_V0 = 2u, /* Printed Rational V0/U0 comparator, SHA 1b504e2f / f4bc95ca */
    FROB16_SEED_GENUS1_ES   = 3u  /* Genuine Genus-1 Order-51 ES(0,1), SHA 4192aded / 5b509b7e */
};

/* Compact sorted-key tier for FROB16_ORBIT_SORTED (zero dense +15-23 MiB index!). */
enum Frob16KeyMode : uint32_t {
    FROB16_KEY_5B_PACKED = 5u, /* 251,895 * 5 B keys + 8,060,640 B invs = 9,320,115 B (8.89 MiB) */
    FROB16_KEY_8B_U64    = 8u  /* 251,895 * 8 B keys + 8,060,640 B invs = 10,075,800 B (9.61 MiB) */
};

/*
 * Caller-owned Track D LRC Plan (zero heap allocations, pure POD).
 * External node ordering across ALL 14 variants:
 *   - [0 .. k-1]         : Data disks (contiguous groups G_0 .. G_{l-1})
 *   - [k .. k+l-1]       : Local XOR parity disks L_0 .. L_{l-1}
 *   - [k+l .. k+l+r-1]   : Global parity disks P_0 .. P_{r-1}
 * Note: For all-symbol A32 / A64, P_0 .. P_{r-1} physically participate in
 * local group 0 (covered by L_0), giving 9S single-disk repair on ALL disks.
 */
struct LrcPlan {
    uint32_t        magic;
    LrcArenaVariant variant;
    uint32_t        k;
    uint32_t        l;
    uint32_t        r;
    uint32_t        n;
    uint32_t        alpha;
    uint32_t        symbol_bytes;     /* Base/packed symbol bytes (1, 2, 4, 8, or 32) */
    uint32_t        base_field_bits;  /* 8, 16, or 32 */
    uint32_t        distance;         /* Minimum physical node distance d = r + 2 */
    uint64_t        caps;             /* LYNX_CAP_* flags matching lynx_wire.cpp */
    uint32_t        same_offset;      /* 1 iff alpha == 1 (LYNX_CAP_SAME_OFFSET) */
    uint32_t        is_all_symbol;    /* 1 for A32 / A64 */
    uint32_t        frob16_seed;      /* Frob16SeedKind for FROB16 variants (0 otherwise) */
    uint32_t        group_sizes[kLrcMaxGroups];
    uint32_t        group_starts[kLrcMaxGroups];
    uint32_t        pkt_phys_order[kLrcMaxAlpha]; /* phys_slot -> logical_pkt */
    uint32_t        pkt_to_phys[kLrcMaxAlpha];    /* logical_pkt -> phys_slot */
    lynx_hash_t     wire_hash;
    uint32_t        has_wire_hash;
    uint32_t        reserved;

    /* Precomputed global generator coefficients (row-major [r][k] or [r][n]): */
    uint8_t         c8[4][256];       /* GF(2^8) profiles: 300(h<=2), 301, 305, 308, 309 */
    uint16_t        c16[4][256];      /* GF(2^16) profiles: 300(h>=3/wide), FROB16 */
    uint32_t        c32[8][80];       /* GF(2^32) profiles: D32/A32(16b in u32), D64/A64, SCALAR_64_8_8 */

    /* Sum-Rank 300 metadata for Zero-Search Inverse-Frobenius locator: */
    uint16_t        sr_W[4][4];
    uint16_t        sr_a_class[16];
    uint16_t        sr_raw_b[16][16]; /* [g][slot]: slot 0 = local parity (0), slots 1..k_g = data */

    /* Transpose D32/A32/D64/A64 algebraic metadata (slot 0 = local XOR): */
    uint32_t        tr_d_row[8];
    uint32_t        tr_raw_b[8][10];
    uint32_t        tr_A_cols[8][10][8]; /* [g][slot][j] */

    /* Balanced 4-packet GF(2^16) vector-LRC systematic generator W[22][4][64]:
     * Node indexing inside w16: 0..15 = data, 16..19 = global, 20..21 = local.
     * Logical packet index u in 0..3 -> 64 GF(2^16) coeffs over 16 data * 4 pkts. */
    uint16_t        as4_W[22][4][64];
    uint8_t         as4_cls[22];      /* Class assignment (0..3 or 4) */
    uint8_t         as4_lt[22];       /* Omitted star coordinate per node (4 for LW; cls/0/2 for RF) */
    uint8_t         as4_1rep_nh[22];        /* L9: precomputed single-node helper count (<= 64) */
    uint8_t         as4_1rep_valid[22];     /* 1 iff precomputed single-node matrix is populated */
    uint8_t         as4_1rep_hpkt[22][64];  /* Helper packet indices (ext_nd * 4 + ps) */
    uint16_t        as4_1rep_mat[22][4 * 64]; /* Pre-solved 4 x num_h GF(2^16) repair matrix (-220 us!) */

    /* Caller-owned attached 251,895-orbit table (required for LRC_VAR_ARENA_FROB16_ORBIT_SORTED). */
    const Frob16OrbitTable* frob16_orbit_table;

    /* L8: Pre-validated Frob16 conjugate-pair encoder tables (192 -> 144 GFNI byte muls): */
    uint8_t         frob16_has_conj_pairs;
    uint8_t         frob16_pair_x[16];
    uint8_t         frob16_pair_y[16];
    uint8_t         frob16_c8_b[4][16];
    uint16_t        frob16_c16_pair[4][16];
};

/* Sub-packet repair plan & I/O geometry statistics (None-poisoned contract). */
struct LrcRepairPlan {
    uint32_t erased_count;
    uint32_t erased_nodes[kLrcMaxGroups + kLrcMaxGlobalR];
    uint32_t packets_read;            /* Total logical helper packets read */
    uint32_t remote_packets_read;     /* Cross-group / global packets read */
    uint32_t helper_nodes;            /* Number of distinct surviving helper nodes */
    uint32_t total_extents;           /* Total contiguous physical-slot runs across helpers */
    uint32_t max_helper_extents;      /* Max contiguous physical-slot runs on any single helper */
    uint32_t equal_packed_feasible;   /* 1 iff all participating helpers read equal packet counts */
    uint32_t is_fast_schedule;        /* 1 iff specialized sub-K / local / pair schedule used */
    uint32_t reserved;
    uint8_t  helper_mask[kLrcMaxNodes * kLrcMaxAlpha]; /* [node * alpha + phys_slot] in {0, 1} */
};

/*
 * Caller-owned FROB16 251,895-orbit compressed inverse table (zero malloc!).
 * Storage layout inside caller buffer (64B-aligned sections):
 *   - key_mode == FROB16_KEY_5B_PACKED:
 *       keys_5b[251895 * 5]  (1,259,475 B sorted LE 40-bit masks, padded to 64B = 1,259,520 B)
 *       invs[251895 * 16]    (8,060,640 B uint16_t 4x4 GF(2^16) inverses, 64B-aligned)
 *       logical_bytes = 9,320,115 B (8.89 MiB); frob16_orbit_storage_bytes() = 9,320,224 B (+64B headroom)
 *   - key_mode == FROB16_KEY_8B_U64:
 *       keys_8b[251895]      (2,015,160 B sorted uint64_t masks, padded to 64B = 2,015,168 B)
 *       invs[251895 * 16]    (8,060,640 B uint16_t 4x4 GF(2^16) inverses, 64B-aligned)
 *       logical_bytes = 10,075,800 B (9.61 MiB); frob16_orbit_storage_bytes() = 10,075,872 B (+64B headroom)
 */
struct Frob16OrbitTable {
    uint32_t       magic;
    Frob16SeedKind seed_kind;
    Frob16KeyMode  key_mode;
    uint32_t       orbit_count;       /* Always kFrob16OrbitCount == 251,895 */
    std::size_t    logical_bytes;     /* Exact 9,320,115 (5B) or 10,075,800 (8B) */
    const void*    storage_base;      /* Caller backing storage pointer (for overlap checks) */
    std::size_t    storage_bytes;     /* Caller backing storage byte length */
    const uint8_t* keys_5b;           /* Non-null iff FROB16_KEY_5B_PACKED */
    const uint64_t* keys_8b;          /* Non-null iff FROB16_KEY_8B_U64 */
    const uint16_t* invs;             /* [orbit_idx * 16 + r * 4 + c] (row-chord inverse B^{-1}) */
    uint16_t       chart[4][9][4];    /* X[g][slot][j], slot 0 = local XOR (0,0,0,0) */
};

/* ========================================================================== */
/* Plan Initialization & Workspace Sizing                                     */
/* ========================================================================== */

LynxResult lrc_plan_init(
    LrcArenaVariant    variant,
    uint32_t           k,
    uint32_t           l,
    uint32_t           r,
    const lynx_hash_t* wire_hash,
    LrcPlan*           out_plan) noexcept;

/* Overload allowing explicit FROB16 seed selection (VK / V0 / ES comparators). */
LynxResult lrc_plan_init_frob16(
    LrcArenaVariant    variant,
    Frob16SeedKind     seed_kind,
    const lynx_hash_t* wire_hash,
    LrcPlan*           out_plan) noexcept;

/*
 * Attach a built caller-owned Frob16OrbitTable to a FROB16 plan (mandatory before
 * calling lrc_repair_subpackets / lrc_decode_erased on LRC_VAR_ARENA_FROB16_ORBIT_SORTED;
 * variant 1004 never silently falls back to on-demand Gauss-Jordan).
 */
LynxResult lrc_plan_attach_frob16_orbit_table(
    LrcPlan*                plan,
    const Frob16OrbitTable* table) noexcept;

/* Compact 32 B LRC geometry descriptor for zero-stack-bloat workspace queries. */
struct LrcGeometry {
    LrcArenaVariant variant;
    uint32_t        k;
    uint32_t        l;
    uint32_t        r;
    uint32_t        n;
    uint32_t        alpha;
    uint32_t        symbol_bytes;
    uint32_t        base_field_bits;
};
static_assert(sizeof(LrcGeometry) == 32u, "LrcGeometry must be exactly 32 bytes");

/*
 * Conservative caller workspace upper bound required for `op` at `shard_bytes`
 * (includes 64B alignment headroom; returns 0 on invalid plan, invalid size, or overflow).
 */
std::size_t lrc_workspace_bytes_geom(
    const LrcGeometry& geom,
    LrcOp              op,
    std::size_t        shard_bytes) noexcept;

std::size_t lrc_workspace_bytes_mt_geom(
    const LrcGeometry& geom,
    LrcOp              op,
    std::size_t        shard_bytes,
    uint32_t           workers) noexcept;

std::size_t lrc_workspace_bytes(
    const LrcPlan* plan,
    LrcOp          op,
    std::size_t    shard_bytes) noexcept;

std::size_t lrc_workspace_bytes_mt(
    const LrcPlan* plan,
    LrcOp          op,
    std::size_t    shard_bytes,
    uint32_t       workers) noexcept;

/* ========================================================================== */
/* Core Encode, Verify, Sub-Packet Repair & Multi-Loss Decode (7-ISA Routed)  */
/* ========================================================================== */

/*
 * Full-stripe systematic encode.
 * `data_shards[0..k-1]`, `local_parities[0..l-1]`, `global_parities[0..r-1]`
 * each span `shard_bytes` bytes. All outputs must be pairwise disjoint and
 * disjoint from all inputs and workspace (zero mutation on error).
 * `kt == nullptr` selects `active_kernel_table()`.
 */
LynxResult lrc_encode(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Full physical (l + h) x N parity verification across `all_shards[0..n-1]`.
 * Returns LYNX_SUCCESS iff every local and global parity check holds across
 * every byte of the stripe, or LYNX_INTEGRITY_FAILURE on any mismatch.
 */
LynxResult lrc_verify(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Compute exact sub-packet repair schedule and I/O volume metrics for
 * `erased_nodes[0..erased_count-1]` (in external node indices 0..n-1).
 * For unrecoverable patterns (e.g. violating PMDS topology or singular 301),
 * returns LYNX_UNCORRECTABLE with zero mutation of `*out_repair_plan`.
 */
LynxResult lrc_plan_repair(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_repair_plan) noexcept;

/*
 * None-poisoned sub-packet repair & general multi-loss recovery:
 *   `helper_packets[node * alpha + phys_slot]` points to `shard_bytes / alpha`
 *   bytes for every requested helper packet (where `helper_mask[...] == 1`),
 *   and MAY be nullptr for EVERY unrequested packet and EVERY erased node!
 *   Missing any required helper packet returns LYNX_NEED_MORE_DATA with zero
 *   mutation of `out_recovered`.
 */
LynxResult lrc_repair_subpackets(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Whole-shard multi-loss erasure decode convenience wrapper.
 * `in_shards[e]` for erased nodes `e` may be nullptr; `out_recovered[i]`
 * receives the recovered shard for `erased_nodes[i]`.
 */
LynxResult lrc_decode_erased(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/* Caller-scheduled strip-parallel execution via lynx_exec_t::parallel_for (0 alloc, 1T bit-exact). */
LynxResult lrc_encode_mt(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult lrc_verify_mt(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult lrc_repair_subpackets_mt(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult lrc_decode_erased_mt(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/* ========================================================================== */
/* FROB16 251,895-Orbit Compact Sorted Table & Canonical C_j Transport        */
/* ========================================================================== */

/* Exact 64B-aligned caller storage bytes required to build a Frob16OrbitTable. */
std::size_t frob16_orbit_storage_bytes(Frob16KeyMode key_mode) noexcept;

/* Temporary scratch bytes required during frob16_orbit_table_build(). */
std::size_t frob16_orbit_build_scratch_bytes() noexcept;

/*
 * Construct all 251,895 canonical Frobenius orbit representatives & 4x4 GF(2^16)
 * inverses into caller-owned `storage` (zero heap allocations).
 * `out_rep_inv_sha256` (optional, nullable) receives the SHA-256 of the
 * canonical representative inverse stream (matches 2e5cae19... for VK,
 * f4bc95ca... for V0, 5b509b7e... for ES).
 */
LynxResult frob16_orbit_table_build(
    Frob16SeedKind   seed_kind,
    Frob16KeyMode    key_mode,
    void*            storage,
    std::size_t      storage_bytes,
    void*            scratch,
    std::size_t      scratch_bytes,
    Frob16OrbitTable* out_table,
    lynx_hash_t*     out_rep_inv_sha256) noexcept;

/*
 * Lookup & transport the exact 4x4 row-chord inverse B'^{-1} for ANY reduced
 * cost-4 erasure mask (40-bit mask: 4 groups * 9 bits + 4 global bits, where
 * bit (9*g + s) marks slot s in group g [slot 0 = local XOR, 1..8 = data]
 * and bit (36 + j) marks global parity j), applying BOTH cyclic global-row
 * shift L_j AND canonical minimum-slot-pivot + column-reordering matrix C_j!
 */
LynxResult frob16_orbit_lookup_inverse(
    const Frob16OrbitTable* table,
    uint64_t                erased_mask_40bit,
    uint16_t                out_row_inv[4][4],
    uint32_t*               out_frob_shift,
    bool*                   out_pivot_changed) noexcept;

/*
 * Full stripe erasure decode for FROB16_ORBIT_SORTED using a built
 * Frob16OrbitTable (canonical C_j orbit transport + A1 KernelTable gf16_matvec).
 */
LynxResult lrc_decode_erased_frob16_orbit(
    const LrcPlan*          plan,
    const Frob16OrbitTable* table,
    const KernelTable*      kt,
    const uint32_t*         erased_nodes,
    uint32_t                erased_count,
    const uint8_t* const*   in_shards,
    uint8_t* const*         out_recovered,
    std::size_t             shard_bytes,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept;

/* ========================================================================== */
/* Mandatory E-15 Security Gate: Physical (l+h) x N Silent-EC & Atomic VTC    */
/* ========================================================================== */

/*
 * Full physical (l + h) x N silent-corruption locate & atomic Verify-Then-Commit
 * heal (supports all 5 active v1.0 profiles 300, 301, 305, 308, 309 plus FROB16 BDD):
 *   - Enforces integrity::validate_ec_auth_preread(ec->mode, auth) BEFORE
 *     inspecting out_report or touching any payload byte.
 *   - Under LYNX_EC_BOUNDED_DISTANCE: strictly enforces 2e + s <= d - 1;
 *     whenever auth != nullptr, requires plan->has_wire_hash != 0 and verifies
 *     full-stripe "LYNX-STRIPE-V1\0" SHA-256 EVEN when syndrome == 0!
 *   - Under LYNX_EC_AUTH_PMDS: requires (plan->caps & LYNX_CAP_AUTH_PMDS) != 0
 *     (active profiles 300 & 305 only; rejects 301, withheld 308, and unratified
 *     challengers with LYNX_UNSUPPORTED), plan->has_wire_hash != 0, and
 *     LYNX_STRIPE_SHA256 (leaves == NULL && leaf_count == 0); supports
 *     authenticated e <= 2, mixed (e <= 3, s > 0) and full-rank Generalized MK
 *     (e <= 8) within Delta(I) <= h - 1, pure-global parity healing (e <= h),
 *     and beyond-radius PMDS locators (Zero-Search Inverse-Frobenius e = 3, 4 on
 *     300 32+4+4; 49/49 cross-group e = 2 on 300 12+2+2; complete cross-group,
 *     zero-agg, and same-group e = 3 on 305/300) with projected-first basis
 *     extraction, Vandermonde probing, and digest disambiguation!
 *   - out_report->rank records the number of solved/active physical nodes (e + s).
 *   - On ANY failure, leaves caller_shards and out_report 100% UNTOUCHED.
 */
struct LrcLocateStats {
    uint32_t full_solves;
    uint32_t sha_calls;
    uint32_t rejected_cache_hits;
};

LynxResult lrc_locate_and_correct(
    const LrcPlan*          plan,
    const KernelTable*      kt,
    const lynx_ec_t*        ec,
    const lynx_integrity_t* auth,
    const uint32_t*         erased_nodes,
    uint32_t                erased_count,
    const lynx_rw_t*        caller_shards,
    std::size_t             shard_bytes,
    lynx_error_report_t*    out_report,
    bool                    apply_correction,
    void*                   workspace,
    std::size_t             workspace_bytes,
    LrcLocateStats*         out_stats = nullptr) noexcept;

/*
 * Research / proposed-extension 18-probe e <= 3 authenticated locator for
 * profile 308 (16+2+4 1-byte orbit; 972/972 cross-group e=3 supports).
 * Strictly gated by validate_ec_auth_preread(LYNX_EC_AUTH_PMDS, auth) AND
 * full-stripe "LYNX-STRIPE-V1\0" VTC commit (zero mutations on auth failure
 * or weight-4 pure-data silent-miscorrection trap!).
 */
LynxResult lrc_p308_auth_locate_e3(
    const LrcPlan*          plan,
    const KernelTable*      kt,
    const lynx_integrity_t* auth,
    const lynx_rw_t*        caller_shards,
    std::size_t             shard_bytes,
    lynx_error_report_t*    out_report,
    bool                    apply_correction,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept;

/*
 * Compute physical sector-write counts across every unit data impulse for a plan.
 * `paired_2b_sectors` selects paired 2-byte GF(2^16) symbols vs split byte-plane
 * impulses on AS_PACK4_LW / AS_PACK4_RF (ignored for scalar & Transpose plans).
 */
LynxResult lrc_measure_write_histogram(
    const LrcPlan* plan,
    bool           paired_2b_sectors,
    uint32_t       out_hist[32],
    uint32_t*      out_max_writes) noexcept;

} // namespace lrc
} // namespace lynx_internal

#endif /* LYNX_PROFILES_LRC_ARENA_HPP */
