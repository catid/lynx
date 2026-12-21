/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_reference.hpp — Clean portable C++20 scalar reference engine for:
 *   - Profile 100 (LYNX_PROFILE_CLAY_STANDARD / LYNX_CLAY_MSR)
 *   - Profile 101 (LYNX_PROFILE_CLAY_SHARED16, Vandermonde H_{r,i} = i^r, c = 0x07, d(g) = g % 2)
 *
 * Strictly zero SIMD, zero heap allocations (caller-owned workspace), zero
 * exceptions/RTTI, zero .init_array, zero COMDAT/WEAK FUNC symbols, and
 * strict zero-mutation-on-error transaction discipline.
 */

#ifndef LYNX_PROFILES_CLAY_REFERENCE_HPP
#define LYNX_PROFILES_CLAY_REFERENCE_HPP

#include "profiles/clay/clay_layouts.hpp"

#include <cstddef>
#include <cstdint>

enum { LYNX_OLD_NEW = 1, LYNX_PREXOR = 2, LYNX_RECOMPUTE = 3 };
enum { LYNX_EMIT = 1, LYNX_APPLY = 2, LYNX_REPLACE = 3 };

namespace lynx_clay {

inline constexpr uint32_t kClayPlanMagic = 0x434C5931u; /* "CLY1" */

enum ClayOp : uint32_t {
    CLAY_OP_ENCODE        = 1u,
    CLAY_OP_REPAIR_SINGLE = 2u,
    CLAY_OP_DECODE_MULTI  = 3u,
    CLAY_OP_UPDATE        = 4u,
    CLAY_OP_VERIFY        = 5u,
    CLAY_OP_CORRECT       = 6u
};

/*
 * Compact placement-constructible plan (fits easily inside Lynx's 4096-byte
 * plan_bytes arena; pure POD, zero dynamic resources).
 */
struct ClayPlan {
    uint32_t     magic;
    uint32_t     flags;
    ClayGeometry geom;
    uint32_t     dim_stride[kClayMaxT]; /* q^g for Profile 100; 4^(g & 1) for Profile 101 */
    uint8_t      h_sys[kClayMaxR][kClayMaxMotherN]; /* Systematic [C | I_R] */
    uint8_t      v_raw[kClayMaxR][kClayMaxMotherN]; /* Raw check: [C | I_R] (100), Vandermonde i^r (101) */
};

static_assert(sizeof(ClayPlan) <= 1024u, "ClayPlan must remain compact (< 1 KiB)");

/* Single-node repair I/O plan summary across all surviving helpers. */
struct ClaySingleRepairPlan {
    uint32_t          failed_node;
    uint32_t          total_logical_subpackets;
    uint32_t          total_runs;
    uint32_t          max_helper_runs;
    uint64_t          total_sectors;
    uint64_t          max_helper_sectors;
    ClayHelperExtents helpers[kClayMaxMotherN];
};

/* Single subpacket update item (in stored physical slot coordinates). */
struct ClayUpdateItem {
    uint32_t       data_node;   /* External data node index in [0, K) */
    uint32_t       phys_slot;   /* Physical subpacket slot in [0, alpha) */
    const uint8_t* old_or_xor;  /* LYNX_OLD_NEW: old data; LYNX_PREXOR: pre-XORed delta */
    const uint8_t* new_data;    /* LYNX_OLD_NEW: new data; LYNX_PREXOR: must be NULL */
};

/* Parity fan-out summary for delta/recompute updates. */
struct ClayUpdateStats {
    uint32_t affected_parity_subpackets;
    uint32_t affected_per_parity[kClayMaxR];
};

/* Initialize a ClayPlan from a Lynx configuration (zero mutation on error). */
LynxResult clay_plan_init(
    const lynx_config_t* cfg,
    ClayPlan*            out_plan) noexcept;

/*
 * Exact caller workspace bytes required for `op` (0 if `plan` is invalid).
 * Includes internal 64-byte alignment slack so callers may pass `workspace`
 * with arbitrary byte alignment (zero UB even on odd-aligned caller buffers).
 */
std::size_t clay_workspace_bytes(
    const ClayPlan* plan,
    ClayOp          op) noexcept;

/*
 * Systematic full-stripe encode (3-stage coupled reference) operating directly
 * on stored physical-layout buffers.
 *
 * `data_shards[0..K-1]` and `parity_shards[0..R-1]` each span `alpha * subpacket_bytes`.
 * If `plan->geom.shard_bytes != 0`, `subpacket_bytes` MUST equal `plan->geom.subpacket_bytes`.
 */
LynxResult clay_encode(
    const ClayPlan*       plan,
    const uint8_t* const* data_shards,
    uint8_t* const*       parity_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Zero-B_D LSB-first fused encoder with pre-folded virtual shortened columns
 * (Profile 100 and Profile 101; zero B_D scratch buffer, bit-exact parity vs
 * `clay_encode`).
 */
LynxResult clay_encode_fused_zero_bd(
    const ClayPlan*       plan,
    const uint8_t* const* data_shards,
    uint8_t* const*       parity_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Plan single-node minimum-bandwidth repair for `failed_node in [0, K + R)`,
 * reporting exact logical subpackets, layout-specific run counts, and device
 * sector counts across all surviving helpers.
 */
LynxResult clay_plan_single_repair(
    const ClayPlan*       plan,
    uint32_t              failed_node,
    std::size_t           subpacket_bytes,
    std::size_t           sector_bytes,
    ClaySingleRepairPlan* out_repair_plan,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Fill `out_phys_slot_mask[0..alpha-1]` with 1 for physical slots required from
 * `helper_node` when repairing `failed_node`, and 0 for unrequested slots.
 */
LynxResult clay_single_repair_helper_mask(
    const ClayPlan* plan,
    uint32_t        failed_node,
    uint32_t        helper_node,
    uint8_t*        out_phys_slot_mask,
    std::size_t     mask_cap,
    void*           workspace,
    std::size_t     workspace_bytes) noexcept;

/*
 * Minimum-bandwidth single-node repair from per-subpacket pointers:
 *   `helper_subpackets[node * alpha + phys_slot]` points to that subpacket's
 *   `subpacket_bytes` payload.
 *
 * Every unrequested subpacket and every slot of `failed_node` MAY be NULL
 * (strictly never dereferenced). Any missing requested subpacket returns
 * `LYNX_NEED_MORE_DATA` with zero mutation of `out_repaired_shard`.
 */
LynxResult clay_repair_single_subpackets(
    const ClayPlan*       plan,
    uint32_t              failed_node,
    const uint8_t* const* helper_subpackets,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/* Convenience wrapper for contiguous whole-shard input pointers (`shards[failed_node]` may be NULL). */
LynxResult clay_repair_single(
    const ClayPlan*       plan,
    uint32_t              failed_node,
    const uint8_t* const* shards,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Arbitrary multi-node MDS erasure decode for `1 <= num_erased <= R`
 * simultaneous data and/or parity erasures:
 *   - Profile 100: score-ordered Clay MDS solver incorporating P0-FIX-2.
 *   - Profile 101: exact 64 x 16|E| GF(256) left-inverse solver.
 *
 * `in_shards[e]` for erased `e` may be NULL; `out_recovered[i]` receives the
 * reconstructed shard for `erased_nodes[i]`. Zero mutation on error.
 */
LynxResult clay_decode_erased(
    const ClayPlan*       plan,
    const uint32_t*       erased_nodes,
    uint32_t              num_erased,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Compute exact affected parity physical-slot bitmask (`out_parity_phys_mask[p * alpha + slot]`)
 * and fan-out counts for a batch of modified data `(data_node, phys_slot)` entries.
 */
LynxResult clay_plan_update_affected(
    const ClayPlan*  plan,
    const uint32_t*  data_nodes,
    const uint32_t*  phys_slots,
    std::size_t      item_count,
    uint8_t*         out_parity_phys_mask,
    std::size_t      mask_cap,
    ClayUpdateStats* out_stats,
    void*            workspace,
    std::size_t      workspace_bytes) noexcept;

/*
 * Parity-delta update for `input_mode in {LYNX_OLD_NEW, LYNX_PREXOR}` and
 * `result_mode in {LYNX_EMIT, LYNX_APPLY, LYNX_REPLACE}`:
 *   - `LYNX_RECOMPUTE` is rejected here with LYNX_INVALID_ARGUMENT (use `clay_update_recompute`).
 *   - `LYNX_EMIT`: `old_parity_shards` may be NULL; `out_parity_shards` receives pure XOR deltas
 *     (zeroed on unaffected slots; strictly disjoint from all inputs).
 *   - `LYNX_APPLY`: `old_parity_shards` required; exact alias `out_parity_shards[p] == old_parity_shards[p]`
 *     permitted; partial overlap rejected with LYNX_OVERLAP.
 *   - `LYNX_REPLACE`: `old_parity_shards` required; `out_parity_shards` MUST be strictly disjoint CoW
 *     buffers receiving complete updated parity shards.
 *
 * Zero mutation of `out_parity_shards` on any error.
 */
LynxResult clay_update_delta(
    const ClayPlan*       plan,
    uint32_t              input_mode,
    uint32_t              result_mode,
    const ClayUpdateItem* items,
    std::size_t           item_count,
    const uint8_t* const* old_parity_shards,
    uint8_t* const*       out_parity_shards,
    std::size_t           subpacket_bytes,
    ClayUpdateStats*      out_stats,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Recompute update (`LYNX_RECOMPUTE` with `result_mode == LYNX_REPLACE` ONLY):
 * recomputes affected parity subpackets from the minimal dependency closure of
 * `new_data_shards` and copies unaffected parity subpackets from `old_parity_shards`
 * into strictly disjoint CoW `out_parity_shards`.
 *
 * Rejects `result_mode != LYNX_REPLACE` with LYNX_INVALID_ARGUMENT and rejects
 * any overlap with LYNX_OVERLAP, with strict zero mutation on error.
 */
LynxResult clay_update_recompute(
    const ClayPlan*       plan,
    uint32_t              result_mode,
    const uint32_t*       modified_data_nodes,
    const uint32_t*       modified_phys_slots,
    std::size_t           item_count,
    const uint8_t* const* new_data_shards,
    const uint8_t* const* old_parity_shards,
    uint8_t* const*       out_parity_shards,
    std::size_t           subpacket_bytes,
    ClayUpdateStats*      out_stats,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/* Full-stripe parity-check verification across all planes and byte lanes. */
LynxResult clay_verify(
    const ClayPlan*       plan,
    const uint8_t* const* all_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Complete bounded-distance silent-corruption locator & atomic Verify-Then-Commit
 * corrector (`2e + s <= R`) for BOTH Profile 100 and Profile 101:
 *   - `shards[0..n_real-1]` holds writable shard buffers for all nodes (erased
 *     slots are reconstructed in-place only after full-stripe verification passes).
 *   - Writes located silent-error node indices (sorted ascending, excluding
 *     `erased_nodes`) to `out_error_nodes` (up to `R / 2` entries) and count to
 *     `*out_num_errors`.
 *   - Strictly ZERO bytes of `shards` are mutated if uncorrectable or on error.
 */
LynxResult clay_locate_and_correct_bdd(
    const ClayPlan* plan,
    const uint32_t* erased_nodes,
    uint32_t        num_erased,
    uint8_t* const* shards,
    std::size_t     subpacket_bytes,
    uint32_t*       out_error_nodes,
    uint32_t*       out_num_errors,
    void*           workspace,
    std::size_t     workspace_bytes) noexcept;

/*
 * Exact 64 x 64 GF(256) MDS minor nonsingularity checker for SHARED16
 * (`k in {6, 10, 12, 16, 20}`, arbitrary `coupling_c`, all-node vs data-only,
 * Vandermonde i^r vs normalized Cauchy wire-binding check).
 */
LynxResult clay_shared16_check_minor(
    uint32_t       k,
    uint8_t        coupling_c,
    bool           data_only,
    bool           use_norm_cauchy,
    const uint32_t erased[4],
    bool*          out_nonsingular) noexcept;

} // namespace lynx_clay

#endif /* LYNX_PROFILES_CLAY_REFERENCE_HPP */
