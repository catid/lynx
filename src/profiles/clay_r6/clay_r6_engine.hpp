/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_engine.hpp — 7-ISA Zero-Spill + A2 Coalescer + A3 VTC Engine for
 * Lynx r = 6 Exact-MDS Regenerating Profiles:
 *   - Profile 105: LYNX_PROFILE_SHARED16_R6 (All-Node Shared16-r6-Tz, alpha=16, k in [6,18])
 *   - Profile 106: LYNX_PROFILE_FLAT64_R6   (XorSym-Flat6+Flat4, alpha=6+4, k in [6,24])
 *
 * Strictly zero inline function definitions or templates in this header so
 * every library TU emits 0 .text COMDAT groups and 0 WEAK/UNIQUE FUNC symbols.
 */

#ifndef LYNX_CLAY_R6_ENGINE_HPP
#define LYNX_CLAY_R6_ENGINE_HPP

#include "io/lynx_io_coalescer.hpp"
#include "lynx/lynx.h"
#include "profiles/clay_r6/clay_r6_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace lynx_clay_r6 {

constexpr uint32_t kClayR6MaxK       = 24u;
constexpr uint32_t kClayR6Parity     = 6u;
constexpr uint32_t kClayR6MaxN       = 30u;
constexpr uint32_t kClayR6MaxMotherN = 24u;
constexpr uint32_t kClayR6PlanMagic  = 0x43523650u;

enum ClayR6EngineOp : uint32_t {
    CLAY_R6_OP_ENCODE        = 1u,
    CLAY_R6_OP_PLAN_REPAIR   = 2u,
    CLAY_R6_OP_REPAIR_SINGLE = 3u,
    CLAY_R6_OP_REPAIR_PAIR   = 4u,
    CLAY_R6_OP_DECODE        = 5u,
    CLAY_R6_OP_VERIFY        = 6u,
    CLAY_R6_OP_CORRECT_BDD   = 7u
};

struct ClayR6EnginePlan {
    uint32_t                 magic;
    lynx_profile_t              profile;
    LynxLayout               layout;
    lynx_isa_t               isa;
    uint32_t                 k;
    uint32_t                 r;
    uint32_t                 n;
    uint32_t                 alpha;
    uint32_t                 symbol_bytes;
    uint32_t                 t_groups;
    uint32_t                 n_mother;
    uint32_t                 k0_mother;
    uint64_t                 shard_bytes;
    uint64_t                 L16;
    uint64_t                 L6;
    uint64_t                 L4;
    uint8_t                  a0_6;
    uint8_t                  a0_4;
    uint8_t                  inv_a0_6;
    uint8_t                  inv_a0_4;
    uint8_t                  pad0[4];
    lynx_hash_t              wire_hash;
    const ClayR6KernelTable* kt;
    uint8_t                  G[6][24];
    uint8_t                  V_sys[6][30];
    uint8_t                  l2p[kClayR6MaxN][16];
    uint8_t                  p2l[kClayR6MaxN][16];
};

static_assert(sizeof(ClayR6EnginePlan) <= 4096u,
              "ClayR6EnginePlan must fit comfortably inside caller plan arena");

struct ClayR6RepairPlanRequest {
    const uint32_t*         erased_nodes;
    uint32_t                num_erased;
    uint32_t                request_flags;
    LynxRepairMode          method;
    uint32_t                reserved0;
    lynx_mask_t             slow_mask;
    const lynx_io_limits_t* limits;
};

bool is_clay_r6_profile(lynx_profile_t profile) noexcept;

void clay_r6_split_flat64_sizes(
    uint64_t  shard_bytes,
    uint64_t* out_L6,
    uint64_t* out_L4) noexcept;

uint32_t clay_r6_external_to_mother(
    const ClayR6EnginePlan* plan,
    uint32_t                ext_node) noexcept;

void slot_off_len(
    const ClayR6EnginePlan* plan,
    uint32_t                ps,
    uint64_t*               out_off,
    uint64_t*               out_len) noexcept;

LynxResult clay_r6_plane_slot(
    const ClayR6EnginePlan* plan,
    uint32_t                ext_node,
    uint32_t                logical_plane,
    uint32_t*               out_phys_slot) noexcept;

std::size_t clay_r6_max_raw_ranges(
    const ClayR6EnginePlan* plan) noexcept;

LynxResult clay_r6_engine_init(
    const lynx_config_t* cfg,
    lynx_isa_t           isa,
    const lynx_hash_t&   wire_hash,
    ClayR6EnginePlan*    out_plan) noexcept;

std::size_t clay_r6_engine_workspace_bytes(
    const ClayR6EnginePlan* plan,
    ClayR6EngineOp          op,
    uint32_t                num_erased,
    uint32_t                workers) noexcept;

std::size_t clay_r6_engine_plan_repair_workspace_bytes(
    const ClayR6EnginePlan* plan,
    const lynx_io_limits_t* limits,
    std::size_t             max_split_sources) noexcept;

std::size_t clay_r6_engine_coalesced_repair_workspace_bytes(
    const ClayR6EnginePlan* plan,
    uint32_t                num_erased,
    bool                    with_target_auth,
    uint32_t                workers) noexcept;

std::size_t clay_r6_engine_prepared_io_plan_bytes(
    const ClayR6EnginePlan* plan,
    uint32_t                num_erased) noexcept;

std::size_t clay_r6_engine_prepare_io_plan_scratch_bytes(
    const ClayR6EnginePlan* plan,
    uint32_t                num_erased) noexcept;

LynxResult clay_r6_engine_prepare_io_plan(
    const ClayR6EnginePlan*                   plan,
    const uint32_t*                           erased_nodes,
    uint32_t                                  num_erased,
    const lynx_internal::io::CoalesceOutputs* coalesced,
    void*                                     scratch,
    std::size_t                               scratch_bytes,
    void*                                     out_prepared,
    std::size_t                               out_prepared_bytes) noexcept;

LynxResult clay_r6_engine_encode_mt(
    const ClayR6EnginePlan* plan,
    const uint8_t* const*   data_shards,
    uint8_t* const*         parity_shards,
    const lynx_exec_t*      exec,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept;

LynxResult clay_r6_engine_plan_repair(
    const ClayR6EnginePlan*               plan,
    const ClayR6RepairPlanRequest*        req,
    void*                                 scratch,
    std::size_t                           scratch_bytes,
    lynx_internal::io::CoalesceOutputs*   out_coalesced,
    LynxRepairMode*                       out_resolved_method) noexcept;

LynxResult clay_r6_engine_repair_from_coalesced_mt(
    const ClayR6EnginePlan*                   plan,
    const uint32_t*                           erased_nodes,
    uint32_t                                  num_erased,
    const lynx_internal::io::CoalesceOutputs* coalesced,
    const lynx_ro_t*                          source_buffers,
    std::size_t                               source_buffer_count,
    bool                                      in_is_source_slots,
    const void*                               prepared_io_plan,
    uint8_t* const*                           target_outputs,
    const lynx_integrity_t*                   target_auth,
    const lynx_exec_t*                        exec,
    void*                                     workspace,
    std::size_t                               workspace_bytes) noexcept;

LynxResult clay_r6_engine_decode_mt(
    const ClayR6EnginePlan* plan,
    const uint32_t*         erased_nodes,
    uint32_t                num_erased,
    const uint8_t* const*   surviving_shards,
    uint8_t* const*         reconstructed_out,
    const lynx_exec_t*      exec,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept;

LynxResult clay_r6_engine_verify_stripe_mt(
    const ClayR6EnginePlan* plan,
    const uint8_t* const*   all_shards,
    const lynx_integrity_t* auth,
    const lynx_exec_t*      exec,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept;

constexpr uint32_t kTripleCoverCount = 300u;
uint32_t clay_r6_triple_cover(uint32_t n, uint32_t trial) noexcept;

LynxResult clay_r6_engine_locate_and_correct_bdd(
    const ClayR6EnginePlan* plan,
    const uint32_t*         erased_nodes,
    uint32_t                num_erased,
    uint8_t* const*         shards,
    uint32_t*               out_error_nodes,
    uint32_t*               out_num_errors,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept;

} // namespace lynx_clay_r6

#endif /* LYNX_CLAY_R6_ENGINE_HPP */
