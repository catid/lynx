/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_internal.hpp — Private Track D field, linear algebra, and engine helpers
 * for active MR-LRC profiles 300 (MR Sum-Rank), 311 (MR2 GF8) and 312 (MR3 GF8).
 */

#ifndef LYNX_PROFILES_LRC_INTERNAL_HPP
#define LYNX_PROFILES_LRC_INTERNAL_HPP

#include "profiles/lrc/lrc_arena.hpp"

namespace lynx_internal {
namespace lrc {

uint16_t field_mul(uint16_t a, uint16_t b, uint32_t bits) noexcept;
uint16_t field_inv(uint16_t a, uint32_t bits) noexcept;
uint16_t h_entry(const LrcPlan* plan, uint32_t row, uint32_t node) noexcept;

uint8_t  gf8_mul_s(uint8_t a, uint8_t b) noexcept;
uint8_t  gf8_inv_s(uint8_t a) noexcept;
uint8_t  gf8_pow_s(uint8_t a, uint32_t e) noexcept;

uint16_t gf16_mul_s(uint16_t a, uint16_t b) noexcept;
uint16_t gf16_inv_s(uint16_t a) noexcept;
uint16_t gf16_pow_s(uint16_t a, uint32_t e) noexcept;

bool mat_inv_gf8(uint8_t* mat, uint8_t* inv_out, std::size_t n) noexcept;
bool mat_inv_gf16(uint16_t* mat, uint16_t* inv_out, std::size_t n) noexcept;

bool        span_valid(const void* ptr, std::size_t len) noexcept;
bool        spans_overlap(const void* a, std::size_t la, const void* b, std::size_t lb) noexcept;
uint8_t*    align_up_64(void* ptr, std::size_t bytes, std::size_t* out_avail) noexcept;
std::size_t round_up_64(std::size_t n) noexcept;

bool     lrc_plan_valid(const LrcPlan* plan) noexcept;
uint32_t node_group_of(const LrcPlan* plan, uint32_t ext_node) noexcept;
uint32_t node_local_slot_of(const LrcPlan* plan, uint32_t ext_node) noexcept;
uint32_t group_slot_to_ext(const LrcPlan* plan, uint32_t g, uint32_t slot) noexcept;
uint32_t count_phys_runs(const LrcPlan* plan, const uint8_t* node_phys_mask) noexcept;

const KernelTable& resolve_kt(const KernelTable* kt) noexcept;

LynxResult init_active_plan(
    LrcArenaVariant variant,
    uint32_t        k,
    uint32_t        l,
    uint32_t        r,
    LrcPlan*        plan) noexcept;

LynxResult encode_active(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_cap,
    bool                  worker = false) noexcept;

LynxResult verify_active(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_cap) noexcept;

LynxResult verify_active_ec(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_cap) noexcept;

LynxResult plan_repair_active(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_rp) noexcept;

LynxResult plan_repair_active_mask(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    uint8_t*        out_helper_mask,
    uint32_t        mask_cap,
    uint8_t*        out_glob_helper_mask) noexcept;

LynxResult repair_active_subpackets_compact(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    uint8_t               glob_helper_mask,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_cap) noexcept;

LynxResult repair_active_subpackets(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_cap) noexcept;

} // namespace lrc
} // namespace lynx_internal

#endif /* LYNX_PROFILES_LRC_INTERNAL_HPP */
