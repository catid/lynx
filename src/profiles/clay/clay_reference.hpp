/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_reference.hpp — Minimal portable C++20 scalar Clay SHARED16 (Profile 101)
 * plan geometry & bounded-distance silent-error locator/corrector (`2e + s <= R`).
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
    uint32_t     dim_stride[kClayMaxT]; /* 4^(g & 1) for Profile 101 */
    uint8_t      h_sys[kClayMaxR][kClayMaxMotherN]; /* Systematic [C | I_R] */
    uint8_t      v_raw[kClayMaxR][kClayMaxMotherN]; /* Vandermonde i^r (101) */
};

static_assert(sizeof(ClayPlan) <= 1024u, "ClayPlan must remain compact (< 1 KiB)");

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
 * Complete bounded-distance silent-corruption locator & atomic Verify-Then-Commit
 * corrector (`2e + s <= R`) for Profile 101 (SHARED16):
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

} // namespace lynx_clay

#endif /* LYNX_PROFILES_CLAY_REFERENCE_HPP */
