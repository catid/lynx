/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_arena.hpp — Track D Production MR-LRC Engine Interface (Profiles 300, 311 & 312).
 */

#ifndef LYNX_PROFILES_LRC_ARENA_HPP
#define LYNX_PROFILES_LRC_ARENA_HPP

#include "core/lynx_internal.hpp"

#include <cstddef>
#include <cstdint>

namespace lynx_internal {
namespace lrc {

constexpr uint32_t kLrcPlanMagic  = 0x4C524331u; /* "LRC1" */
constexpr uint32_t kLrcMaxNodes   = 256u;
constexpr uint32_t kLrcMaxGroups  = 254u; /* Matches lynx_wire.cpp wide 300 l <= 254 */
constexpr uint32_t kLrcMaxGlobalR = 8u;
constexpr uint32_t kLrcMaxAlpha   = 8u;

enum LrcArenaVariant : uint32_t {
    LRC_VAR_P300_SUMRANK = 300u, /* LYNX_PROFILE_LRC_MR_SUMRANK (r <= 4, GF8 / GF16) */
    LRC_VAR_P311_MR2_GF8 = 311u, /* LYNX_PROFILE_LRC_MR2_GF8 (l=2, r<=3, k<=20 GF(2^8) Subfield Cubic MR-LRC) */
    LRC_VAR_P312_MR3_GF8 = 312u  /* LYNX_PROFILE_LRC_MR3_GF8 (l=3, r<=3, k<=21 GF(2^8) Coset-Tagged Cubic MR-LRC) */
};

enum LrcOp : uint32_t {
    LRC_OP_ENCODE        = 1u,
    LRC_OP_VERIFY        = 2u,
    LRC_OP_REPAIR_SUBPKT = 3u,
    LRC_OP_DECODE        = 4u,
    LRC_OP_LOCATE_EC     = 5u
};

struct LrcPlan {
    uint32_t        magic;
    LrcArenaVariant variant;
    uint32_t        k;
    uint32_t        l;
    uint32_t        r;
    uint32_t        n;
    uint32_t        alpha;
    uint32_t        symbol_bytes;     /* 1 (GF8) or 2 (GF16) */
    uint32_t        base_field_bits;  /* 8 or 16 */
    uint32_t        distance;         /* Minimum physical node distance d = r + 2 */
    uint64_t        caps;             /* LYNX_CAP_* flags matching lynx_wire.cpp */
    uint32_t        same_offset;      /* 1 iff alpha == 1 (LYNX_CAP_SAME_OFFSET) */
    uint32_t        is_all_symbol;    /* 0 for 300 / 311 / 312 */
    // Each local group has at least one data node, and r >= 1.
    // Thus 2*l + 1 <= n <= 256. Keep the full plan in the 4096-byte API arena.
    static constexpr uint32_t kGroupCapacity = (kLrcMaxNodes - 1u) / 2u;
    uint32_t        group_sizes[kGroupCapacity];
    uint32_t        group_starts[kGroupCapacity];
    uint32_t        pkt_phys_order[kLrcMaxAlpha];
    uint32_t        pkt_to_phys[kLrcMaxAlpha];
    lynx_hash_t     wire_hash;
    uint32_t        has_wire_hash;
    uint32_t        reserved;

    /* Precomputed global generator coefficients (row-major [r][k]): */
    union {
        uint8_t     c8[4][256];       /* GF(2^8) profiles: 300(h<=2, q<=16), 311, 312 */
        uint16_t    c16[4][256];      /* GF(2^16) profiles: 300(h>=3 or wide q=256) */
    };

    /* Sum-Rank 300 metadata for Zero-Search Inverse-Frobenius locator: */
    uint16_t        sr_W[4][4];
    uint16_t        sr_a_class[16];
    uint16_t        sr_raw_b[16][16]; /* [g][slot]: slot 0 = local parity (0), slots 1..k_g = data */
};

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
// The 16+2+4 worker overload keeps four globals live across both groups.
void gf8_lrc_fused_encode_avx512_gfni(
    const LrcPlan& plan, const uint8_t* const* data, uint8_t* const* locals,
    uint8_t* const* globals, std::size_t bytes) noexcept;
// Callers supply complete 256-byte blocks. A null syndrome table selects verify.
bool syndromes_avx512_gfni(const LrcPlan& plan, const uint8_t* const* shards,
                           std::size_t bytes, uint8_t* const* syndromes) noexcept;
#endif

struct LrcRepairPlan {
    uint32_t erased_count;
    uint32_t erased_nodes[kLrcMaxGroups + kLrcMaxGlobalR];
    uint32_t packets_read;
    uint32_t remote_packets_read;
    uint32_t helper_nodes;
    uint32_t total_extents;
    uint32_t max_helper_extents;
    uint32_t equal_packed_feasible;
    uint32_t is_fast_schedule;
    uint32_t reserved;
    uint8_t  helper_mask[kLrcMaxNodes * kLrcMaxAlpha];
};

LynxResult plan_subset(const LrcPlan* plan, const uint32_t* unavailable, uint32_t losses,
                       const uint32_t* wanted, uint32_t count, uint16_t* matrix,
                       void* coefficients, LrcRepairPlan* repair) noexcept;

LynxResult plan_subset_cost_aware(
    const LrcPlan*     plan,
    const uint32_t*    unavailable,
    uint32_t           losses,
    const uint32_t*    wanted,
    uint32_t           count,
    uint32_t           objective,
    uint32_t           max_helpers,
    bool               force_local,
    lynx_mask_t        slow_mask,
    lynx_mask_t        resident_mask,
    const lynx_cost_t* costs,
    std::size_t        cost_count,
    uint64_t           shard_bytes,
    uint64_t*          scratch_costs,
    uint16_t*          matrix,
    void*              coefficients,
    LrcRepairPlan*     repair) noexcept;

LynxResult repair_subset(const KernelTable& kt, uint32_t width, const void* matrix, uint32_t rows,
                         const uint8_t* const* inputs, uint32_t cols, uint8_t* const* outputs,
                         size_t bytes, const lynx_exec_t* exec) noexcept;

LynxResult lrc_plan_init(
    LrcArenaVariant    variant,
    uint32_t           k,
    uint32_t           l,
    uint32_t           r,
    const lynx_hash_t* wire_hash,
    LrcPlan*           out_plan) noexcept;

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

LynxResult lrc_encode(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult lrc_verify(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult lrc_plan_repair(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_repair_plan) noexcept;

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

struct LrcLocateStats {
    uint32_t full_solves;
    uint32_t sha_calls;
    uint32_t rejected_cache_hits;
};

LynxResult lrc_locate_and_correct(
    const LrcPlan*          plan,
    const KernelTable*      kt,
    const lynx_ec_request_t*        ec,
    const lynx_integrity_t* auth,
    const uint32_t*         erased_nodes,
    uint32_t                erased_count,
    const lynx_rw_t*        caller_shards,
    std::size_t             shard_bytes,
    lynx_ec_result_t*    out_report,
    bool                    apply_correction,
    void*                   workspace,
    std::size_t             workspace_bytes,
    LrcLocateStats*         out_stats = nullptr,
    const lynx_exec_t*      exec = nullptr,
    lynx_ro_t*              digest_views = nullptr) noexcept;

LynxResult lrc_measure_write_histogram(
    const LrcPlan* plan,
    bool           paired_2b_sectors,
    uint32_t       out_hist[32],
    uint32_t*      out_max_writes) noexcept;

} // namespace lrc
} // namespace lynx_internal

#endif /* LYNX_PROFILES_LRC_ARENA_HPP */
