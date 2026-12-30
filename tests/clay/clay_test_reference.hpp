/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_test_reference.hpp — Test-only scalar reference oracles for Clay SHARED16
 * differential testing (moved out of production liblynx in Round 3 LX-DEAD-01).
 */

#ifndef LYNX_TESTS_CLAY_TEST_REFERENCE_HPP
#define LYNX_TESTS_CLAY_TEST_REFERENCE_HPP

#include "profiles/clay/clay_reference.hpp"

enum { LYNX_OLD_NEW = 1, LYNX_PREXOR = 2, LYNX_RECOMPUTE = 3 };
enum { LYNX_EMIT = 1, LYNX_APPLY = 2, LYNX_REPLACE = 3 };

namespace lynx_clay {

struct ClaySingleRepairPlan {
    uint32_t          failed_node;
    uint32_t          total_logical_subpackets;
    uint32_t          total_runs;
    uint32_t          max_helper_runs;
    uint64_t          total_sectors;
    uint64_t          max_helper_sectors;
    ClayHelperExtents helpers[kClayMaxMotherN];
};

struct ClayUpdateItem {
    uint32_t       data_node;
    uint32_t       phys_slot;
    const uint8_t* old_or_xor;
    const uint8_t* new_data;
};

struct ClayUpdateStats {
    uint32_t affected_parity_subpackets;
    uint32_t affected_per_parity[kClayMaxR];
};

LynxResult clay_encode(
    const ClayPlan*       plan,
    const uint8_t* const* data_shards,
    uint8_t* const*       parity_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult clay_encode_fused_zero_bd(
    const ClayPlan*       plan,
    const uint8_t* const* data_shards,
    uint8_t* const*       parity_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult clay_plan_single_repair(
    const ClayPlan*       plan,
    uint32_t              failed_node,
    std::size_t           subpacket_bytes,
    std::size_t           sector_bytes,
    ClaySingleRepairPlan* out_repair_plan,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult clay_single_repair_helper_mask(
    const ClayPlan* plan,
    uint32_t        failed_node,
    uint32_t        helper_node,
    uint8_t*        out_phys_mask,
    std::size_t     mask_len,
    void*           workspace,
    std::size_t     workspace_bytes) noexcept;

LynxResult clay_repair_single_subpackets(
    const ClayPlan*       plan,
    uint32_t              failed_node,
    const uint8_t* const* helper_subpackets,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult clay_repair_single(
    const ClayPlan*       plan,
    uint32_t              failed_node,
    const uint8_t* const* surviving_shards,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult clay_decode_erased(
    const ClayPlan*       plan,
    const uint32_t*       erased_nodes,
    uint32_t              num_erased,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult clay_plan_update_affected(
    const ClayPlan*  plan,
    const uint32_t*  data_nodes,
    const uint32_t*  phys_slots,
    std::size_t      item_count,
    uint8_t*         out_parity_phys_mask,
    std::size_t      mask_stride,
    ClayUpdateStats* out_stats,
    void*            workspace,
    std::size_t      workspace_bytes) noexcept;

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

LynxResult clay_verify(
    const ClayPlan*       plan,
    const uint8_t* const* all_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept;

LynxResult clay_shared16_check_minor(
    uint32_t       k,
    uint8_t        coupling_c,
    bool           data_only,
    bool           use_norm_cauchy,
    const uint32_t erased[4],
    bool*          out_nonsingular) noexcept;

} // namespace lynx_clay

#endif /* LYNX_TESTS_CLAY_TEST_REFERENCE_HPP */
