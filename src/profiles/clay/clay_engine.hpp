/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_engine.hpp — High-Performance 7-ISA SIMD + A2 Coalescer + A3 VTC
 * Engine for Clay Standard (Profile 100) and Clay SHARED16 (Profile 101).
 *
 * Strictly zero inline function definitions or templates in this header so
 * every library TU emits 0 .text COMDAT groups and 0 WEAK/UNIQUE FUNC symbols
 * even at -O0. Strictly zero hidden heap allocations (caller-owned workspaces).
 */

#ifndef LYNX_PROFILES_CLAY_ENGINE_HPP
#define LYNX_PROFILES_CLAY_ENGINE_HPP

#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "io/lynx_io_coalescer.hpp"
#include "profiles/clay/clay_kernels.hpp"
#include "profiles/clay/clay_reference.hpp"

#include <cstddef>
#include <cstdint>

namespace lynx_clay {

inline constexpr uint32_t kClayEngineMagic      = 0x43454731u; /* "CEG1" */
inline constexpr uint32_t kClayShared16PrepMagic = 0x43313031u; /* "C101" */

enum ClayEngineOp : uint32_t {
    CLAY_ENGINE_OP_ENCODE                = 1u,
    CLAY_ENGINE_OP_PLAN_REPAIR           = 2u,
    CLAY_ENGINE_OP_REPAIR_SINGLE         = 3u,
    CLAY_ENGINE_OP_REPAIR_FROM_COALESCED = 4u,
    CLAY_ENGINE_OP_DECODE                = 5u,
    CLAY_ENGINE_OP_VERIFY                = 6u,
    CLAY_ENGINE_OP_DECODE_VTC            = 7u
};

// Both supported layouts live in immutable static tables. These references
// stay valid when a plan is copied into the caller's arena.
struct LayoutMaps {
    const uint16_t* node_l2p[kClayMaxMotherN];
    const uint16_t* node_p2l[kClayMaxMotherN];
    // Physical slots required by each failed (axis, digit) from each helper.
    uint16_t repair_slots[2][kClayMaxR][kClayMaxMotherN];
};

/*
 * Placement-constructible, zero-heap Clay SIMD engine plan (fits inside
 * Lynx's 4096-byte plan_bytes arena). Holds validated Clay geometry, canonical
 * wire_hash for A3 integrity binding, and resolved 7-ISA dispatch tables.
 */
struct ClayEnginePlan {
    uint32_t                          magic;
    uint32_t                          strip_bytes; /* Cache-blocked strip width */
    ClayPlan                          base;        /* Validated Clay geometry & matrices */
    lynx_hash_t                       wire_hash;   /* Canonical wire descriptor SHA-256 */
    lynx_isa_t                        isa;         /* Resolved concrete ISA (never AUTO) */
    uint32_t                          reserved0;
    const lynx_internal::KernelTable* kt;
    const ClayKernelTable*            ckt;
    LayoutMaps                        maps;
    uint8_t                           dual[kClayMaxMotherN / 4u][kClayMaxR][kClayMaxMotherN];
};

static_assert(sizeof(ClayEnginePlan) <= 2048u, "ClayEnginePlan must fit comfortably inside 4 KiB plan arena");

/* Request descriptor for A2 coalesced repair planning. */
struct ClayRepairPlanRequest {
    const uint32_t*         erased_nodes;    /* 1 <= num_erased <= R distinct nodes in [0, n_real) */
    uint32_t                num_erased;
    uint32_t                request_flags;   /* LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED */
    std::size_t             subpacket_bytes; /* Must match bound plan->base.geom.subpacket_bytes if bound */
    const lynx_io_limits_t* limits;          /* Nullable; defaults to 4 KiB LYNX_IO_MIN_BYTES */
    const uint32_t*         node_racks;      /* Optional [node_rack_count] map: node -> rack */
    std::size_t             node_rack_count; /* Must be 0 iff node_racks == nullptr */
};

/*
 * Initialize a ClayEnginePlan for Profile 100 or Profile 101 on `isa`
 * (LYNX_ISA_AUTO selects the active host ISA; unsupported ISAs fail with
 * LYNX_PLATFORM_UNSUPPORTED). Zero mutation of `out_plan` on error.
 */
LynxResult clay_engine_init(
    const lynx_config_t* cfg,
    lynx_isa_t           isa,
    ClayEnginePlan*      out_plan) noexcept;

/*
 * Conservative required caller workspace upper bound for `op` (0 if `plan` or
 * args are invalid). Includes 64-byte upward alignment slack so callers may
 * pass arbitrarily aligned (including odd-aligned) workspace pointers without
 * UB.
 *   - ENCODE / REPAIR_SINGLE / DECODE / VERIFY: `aux_param` ignored (pass 0).
 *   - PLAN_REPAIR: `aux_param` = `max_split_sources` (0 = A2 default; assumes 0
 *     resident/region entries; use `clay_engine_plan_repair_workspace_bytes` when
 *     supplying custom `limits`).
 *   - REPAIR_FROM_COALESCED: `aux_param` = `max_stitched_bytes` (assumes no
 *     target VTC staging; use `clay_engine_coalesced_repair_workspace_bytes` for
 *     sizing with target VTC / large `exact_count`).
 *   - DECODE_VTC: `aux_param` = `shard_bytes * num_erased` (guaranteed equal to
 *     `clay_engine_decode_vtc_workspace_bytes(plan, subpacket_bytes, num_erased)`).
 */
std::size_t clay_engine_workspace_bytes(
    const ClayEnginePlan* plan,
    ClayEngineOp          op,
    std::size_t           aux_param) noexcept;

std::size_t clay_engine_plan_repair_workspace_bytes(
    const ClayEnginePlan*   plan,
    const lynx_io_limits_t* limits,
    std::size_t             max_split_sources) noexcept;

std::size_t clay_engine_coalesced_repair_workspace_bytes(
    const ClayEnginePlan* plan,
    std::size_t           subpacket_bytes,
    uint32_t              num_erased,
    std::size_t           exact_count,
    std::size_t           max_stitched_bytes,
    bool                  with_target_vtc) noexcept;

std::size_t clay_engine_decode_vtc_workspace_bytes(
    const ClayEnginePlan* plan,
    std::size_t           subpacket_bytes,
    uint32_t              num_erased) noexcept;

/*
 * 7-ISA cache-blocked zero-B_D fiber-fused full-stripe encoder (Profile 100
 * and SHARED16 101 across all layouts 1, 2, 3, 4, 6, 7). Bit-exact vs B0
 * reference; 1.0x DRAM data read (L1-resident strip fiber; diagonal slots are
 * read once from DRAM and reused from L1 across the R parity rows), 1.0x
 * parity writes, zero full B_D scratch.
 */
LynxResult clay_engine_encode(
    const ClayEnginePlan* plan,
    const uint8_t* const* data_shards,
    uint8_t* const*       parity_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Emit exact maximal contiguous logical repair ranges (using Layout-6 minimax
 * tables, SECTOR_AWARE 2x2 packing, SHARED_ROTATE, C4/C5, HOT_GROUP, LINEAR)
 * and coalesce them through frozen A2 `lynx_internal::io::coalesce_io_ranges()`
 * into 4 KiB-aligned physical/resident sources and many-to-many piece maps.
 */
LynxResult clay_engine_plan_repair(
    const ClayEnginePlan*               plan,
    const ClayRepairPlanRequest*        req,
    void*                               workspace,
    std::size_t                         workspace_bytes,
    lynx_internal::io::CoalesceOutputs* out_io) noexcept;

/*
 * Strictly opt-in LYNX_PAIR 16-helper two-node repair planner for Profile 101
 * (LYNX_PROFILE_CLAY_SHARED16, 16+4, LYNX_LAYOUT_SHARED_ROTATE). Returns LYNX_UNSUPPORTED on
 * any other Clay geometry/layout without mutating ClayRepairPlanRequest.
 */
LynxResult clay_engine_plan_pair16_repair(
    const ClayEnginePlan*               plan,
    const ClayRepairPlanRequest*        req,
    void*                               workspace,
    std::size_t                         workspace_bytes,
    lynx_internal::io::CoalesceOutputs* out_io,
    uint64_t                           slow_bits = 0u) noexcept;

/*
 * 7-ISA cache-blocked minimum-bandwidth single-node repair from per-subpacket
 * helper pointers (`helper_subpackets[node * alpha + phys_slot]`). Every
 * unrequested subpacket and every slot of `failed_node` MAY be nullptr
 * (strictly never dereferenced). Zero mutation of `out_repaired_shard` on error.
 */
LynxResult clay_engine_repair_single(
    const ClayEnginePlan* plan,
    uint32_t              failed_node,
    const uint8_t* const* helper_subpackets,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/* Convenience wrapper for contiguous whole-shard input pointers (`shards[failed_node]` may be NULL). */
LynxResult clay_engine_repair_single_shards(
    const ClayEnginePlan* plan,
    uint32_t              failed_node,
    const uint8_t* const* shards,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * Reconstruct 1..R erased shards directly from frozen A2 `CoalesceOutputs` and
 * caller-read 4 KiB-aligned `source_buffers[0..source_buffer_count)`:
 *   - Zero-copy views for single-piece exact ranges; automatic workspace
 *     stitching for `max_transfer`-split ranges and `LYNX_ZERO` pieces.
 *   - Optional A3 `"LYNX-LEAF-V1\0"` helper authentication (`helper_auth != NULL`):
 *     verified BEFORE decode; rejects any 1-bit helper corruption with
 *     LYNX_INTEGRITY_FAILURE and zero mutation of `out_recovered`.
 *   - Optional A3 `"LYNX-LEAF-V1\0"` Verify-Then-Commit target commit
 *     (`target_auth != NULL`): decodes into workspace staging buffers and calls
 *     `verify_and_commit_leaves()` BEFORE touching `out_recovered` (literal 0
 *     caller bytes mutated on any 1-bit flip!). Target leaves in `target_auth`
 *     MUST be in ascending erased-node canonical order. Note: `target_auth`
 *     authenticates only the reconstructed target shards (when `num_erased < R`,
 *     corruption in an unused surviving parity helper is not detected by
 *     `target_auth` alone; pass `helper_auth` to authenticate every mapped
 *     helper range before decode).
 */
LynxResult clay_engine_repair_from_coalesced(
    const ClayEnginePlan*                     plan,
    const uint32_t*                           erased_nodes,
    uint32_t                                  num_erased,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    std::size_t                               source_buffer_count,
    uint8_t* const*                           out_recovered,
    std::size_t                               subpacket_bytes,
    const lynx_integrity_t*                   helper_auth,
    const lynx_integrity_t*                   target_auth,
    void*                                     workspace,
    std::size_t                               workspace_bytes) noexcept;

/*
 * 7-ISA cache-blocked multi-node MDS erasure decode (`1 <= num_erased <= R`):
 *   - Profile 100: score-ordered Clay MDS solver with P0-FIX-2 (L2-resident
 *     erased-only B staging + vectorized Cauchy block inversion).
 *   - Profile 101 (SHARED16): precomputed 16|E| x 64 left-inverse + dual 7-ISA
 *     SIMD matvec directly into `out_recovered`.
 * Zero mutation of `out_recovered` on any error.
 */
LynxResult clay_engine_decode(
    const ClayEnginePlan* plan,
    const uint32_t*       erased_nodes,
    uint32_t              num_erased,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

/*
 * 7-ISA vectorized full-stripe syndrome check + optional A3 `"LYNX-STRIPE-V2\0"`
 * SHA-256 verification (mandatory even when syndrome == 0 when `auth != NULL`).
 */
LynxResult clay_engine_verify_stripe(
    const ClayEnginePlan*   plan,
    const uint8_t* const*   all_shards,
    std::size_t             subpacket_bytes,
    const lynx_integrity_t* auth,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept;

/*
 * Atomic A3 Verify-Then-Commit full-stripe erasure decode & verification:
 *   1. Calls `validate_ec_auth_preread(ec_mode, auth)` BEFORE reading payloads
 *      (missing or wrong-scheme PMDS auth returns LYNX_AUTH_REQUIRED).
 *   2. Rejects authenticated beyond-radius modes with LYNX_UNSUPPORTED.
 *   3. Stages reconstructed erased shards in caller workspace (0 caller writes).
 *   4. Invokes `lynx_internal::integrity::verify_and_commit_stripe()` with a
 *      7-ISA vectorized Clay full-stripe parity replay callback AND mandatory
 *      `"LYNX-STRIPE-V2\0"` SHA-256 verification (even when syndrome == 0 when
 *      `auth != NULL`).
 *   5. Atomically commits reconstructed shards into `caller_shards` ONLY after
 *      every parity, survivor, and cryptographic check succeeds (literal 0
 *      bytes of `caller_shards` mutated on any failure).
 */
LynxResult clay_engine_decode_vtc(
    const ClayEnginePlan*   plan,
    LynxEcMode              ec_mode,
    const lynx_integrity_t* auth,
    const uint32_t*         erased_nodes,
    uint32_t                num_erased,
    const lynx_rw_t*        caller_shards,
    std::size_t             subpacket_bytes,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept;

/* ========================================================================== */
/* Caller-Scheduled Strip-Parallel Execution (lynx_exec_t::parallel_for)      */
/* ========================================================================== */

std::size_t clay_engine_workspace_bytes_mt(
    const ClayEnginePlan* plan,
    ClayEngineOp          op,
    std::size_t           subpacket_bytes,
    std::size_t           aux_param,
    uint32_t              workers) noexcept;

std::size_t clay_engine_coalesced_repair_workspace_bytes_mt(
    const ClayEnginePlan* plan,
    std::size_t           subpacket_bytes,
    uint32_t              num_erased,
    std::size_t           exact_count,
    std::size_t           max_stitched_bytes,
    bool                  with_target_vtc,
    uint32_t              workers) noexcept;

LynxResult clay_engine_encode_mt(
    const ClayEnginePlan* plan,
    const uint8_t* const* data_shards,
    uint8_t* const*       parity_shards,
    std::size_t           subpacket_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult clay_engine_repair_single_mt(
    const ClayEnginePlan* plan,
    uint32_t              failed_node,
    const uint8_t* const* helper_subpackets,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

std::size_t clay_engine_prepared_io_plan_bytes(
    const ClayEnginePlan* plan,
    uint32_t              num_erased) noexcept;

LynxResult clay_engine_prepare_io_plan(
    const ClayEnginePlan*                     plan,
    const uint32_t*                           erased_nodes,
    uint32_t                                  num_erased,
    std::size_t                               subpacket_bytes,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    void*                                     out_prepared,
    std::size_t                               out_prepared_cap) noexcept;

LynxResult clay_engine_repair_from_coalesced_mt(
    const ClayEnginePlan*                     plan,
    const uint32_t*                           erased_nodes,
    uint32_t                                  num_erased,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    std::size_t                               source_buffer_count,
    uint8_t* const*                           out_recovered,
    std::size_t                               subpacket_bytes,
    const lynx_integrity_t*                   helper_auth,
    const lynx_integrity_t*                   target_auth,
    const lynx_exec_t*                        exec,
    void*                                     workspace,
    std::size_t                               workspace_bytes,
    bool                                      in_is_source_slots = true,
    const void*                               prepared_io_plan   = nullptr,
    bool                                      allow_pair16       = false) noexcept;

LynxResult clay_engine_decode_mt(
    const ClayEnginePlan* plan,
    const uint32_t*       erased_nodes,
    uint32_t              num_erased,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           subpacket_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult clay_engine_verify_stripe_mt(
    const ClayEnginePlan*   plan,
    const uint8_t* const*   all_shards,
    std::size_t             subpacket_bytes,
    const lynx_integrity_t* auth,
    const lynx_exec_t*      exec,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept;

} // namespace lynx_clay

#endif /* LYNX_PROFILES_CLAY_ENGINE_HPP */
