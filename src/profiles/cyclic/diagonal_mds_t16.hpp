// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Diagonal MDS coordinates (LYNX_LAYOUT_DIAGONAL_MDS = 9) on existing Profile 230
// (LYNX_PROFILE_TRANSPOSE_FLAT_T16, 64+16):
//   pi_{a,g}(t, u) = (t ^ g) * L + ((u + floor(a * L / 5)) mod L)
// over 4 KiB physical sectors (L = subpacket_bytes / 4096 >= 1).
//
// Strictly zero inline function definitions and zero templates (0 COMDAT/weak FUNC).

#ifndef LYNX_PROFILES_CYCLIC_DIAGONAL_MDS_T16_HPP
#define LYNX_PROFILES_CYCLIC_DIAGONAL_MDS_T16_HPP

#include <stddef.h>
#include <stdint.h>

#include "cyclic_simd_internal.hpp"

namespace lynx {
namespace cyclic {
namespace detail {

constexpr uint32_t kT16DiagBurstPrepMagic   = 0x54313644u; // "T16D"
constexpr uint32_t kT16DiagBurstProvenance  = 0x44313650u; // "D16P"
constexpr size_t   kT16DiagSectorBytes      = 4096u;
constexpr size_t   kT16DiagMinShardBytes    = 65536u;

struct T16DiagLanePlan {
    uint8_t  active;            // 1 if >= 1 wanted sector is erased in this lane
    uint8_t  d;                 // missing data diagonals in [0..16]
    uint8_t  kc;                // coupled parity rows in R_s in [0..16]
    uint8_t  p_miss_wanted_cnt; // wanted missing parity diagonals in [0..16]

    uint16_t miss_b_mask[5];    // bitmask of missing slot b in [0..15] per bank a in [0..4]
    uint8_t  amiss_a[16];       // bank a in [1..4] of j-th missing data diagonal
    uint8_t  amiss_b[16];       // slot b in [0..15] of j-th missing data diagonal
    uint8_t  R_s[16];           // d chosen surviving parity labels
    uint8_t  p_miss_wanted[16]; // wanted missing parity labels

    uint8_t  r0;                // coupled row index when kc == 1
    uint8_t  c0;                // coupled label R_s[r0] when kc == 1
    uint8_t  q;                 // trace weight when kc == 1
    uint8_t  pad0;

    uint8_t  alpha_gamma[16];   // (1 + gamma^2 q^2)^{-1} in gamma-power basis (kc == 1)
    uint8_t  crows[16];         // coupled row indices in [0..d-1] (kc >= 2)
    uint8_t  W[256];            // d x d inverse Cauchy matrix C^{-1}
    uint8_t  Q[256];            // kc x kc Schur coupling matrix (kc >= 2)
};

struct alignas(64) T16DiagPreparedBurstPlan {
    uint32_t magic;
    uint32_t num_lanes;
    uint32_t total_sectors;
    uint32_t active_lanes;
    uint32_t output_count;
    uint32_t max_kc;
    uint64_t shard_bytes;
    uint64_t output_bytes;
    // Followed immediately in arena by `T16DiagLanePlan lanes[num_lanes]`.
};

size_t t16_diag_phys_byte_off(
    uint32_t ext_node,
    size_t   subpacket_bytes,
    uint32_t logical_plane,
    size_t   logical_byte_off) noexcept;

void t16_diag_pack_shard_tile(
    uint32_t       ext_node,
    const uint8_t* src_shard,
    uint8_t*       dst_tile,
    size_t         full_sub_bytes,
    size_t         sub_off,
    size_t         cur_sub_len) noexcept;

void t16_diag_unpack_shard_tile(
    uint32_t       ext_node,
    const uint8_t* src_tile,
    uint8_t*       dst_shard,
    size_t         full_sub_bytes,
    size_t         sub_off,
    size_t         cur_sub_len) noexcept;

uint16_t t16_diag_logical_to_phys_plane_mask(
    uint32_t ext_node,
    uint16_t logical_mask) noexcept;

LynxResult t16_diag_encode_simd(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             data_shards,
    uint8_t* const*                   parity_shards,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes) noexcept;

LynxResult t16_diag_verify_simd(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             shards,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes) noexcept;

size_t t16_diag_repair_extra_ws_bytes() noexcept;
size_t t16_diag_decode_extra_ws_bytes() noexcept;

LynxResult t16_diag_repair_subk_planes(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint32_t*                   targets_ext,
    uint32_t                          target_count,
    const uint8_t* const              logical_helper_planes[kT16N][kT16Alpha],
    uint8_t* const*                   target_outs,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes,
    uint32_t*                         out_planes_read) noexcept;

LynxResult t16_diag_decode_erasures_staged(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             shards,
    const uint32_t*                   erasure_pos_ext,
    uint32_t                          erasure_count,
    size_t                            subpacket_bytes,
    uint8_t* const*                   staged_outs,
    void*                             ws,
    size_t                            ws_bytes,
    bool                              skip_final_verify) noexcept;

LynxResult t16_diag_locate_and_heal_one(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             shards,
    size_t                            subpacket_bytes,
    uint8_t*                          staged_out,
    void*                             ws,
    size_t                            ws_bytes,
    uint32_t*                         out_err_node) noexcept;

bool t16_diag_has_unavailable_resident(
    const lynx_mask_t&      unavailable,
    uint32_t                n_nodes,
    const lynx_io_limits_t* limits) noexcept;

LynxResult t16_diag_burst_bounds(
    uint64_t                shard_bytes,
    const lynx_io_limits_t* limits,
    size_t*                 out_max_raw_exact,
    size_t*                 out_max_outputs,
    size_t*                 out_prep_bytes,
    size_t*                 out_plan_scratch_bytes) noexcept;

LynxResult t16_diag_plan_burst_repair(
    const FlatT16Plan&      plan,
    uint64_t                shard_bytes,
    const lynx_mask_t&      unavailable,
    const lynx_mask_t&      wanted,
    const lynx_io_limits_t* limits,
    void*                   scratch,
    size_t                  scratch_bytes,
    lynx_range_t*           out_raw_exact,
    size_t                  raw_exact_cap,
    size_t*                 out_raw_exact_count,
    lynx_range_t*           out_outputs,
    size_t                  outputs_cap,
    size_t*                 out_output_count,
    lynx_io_limits_t*       out_coalesce_limits,
    lynx_range_t*           out_filtered_resident,
    size_t*                 out_filtered_resident_count,
    void*                   out_prep,
    size_t                  prep_bytes) noexcept;

LynxResult t16_diag_burst_exec_workspace_bytes(
    uint64_t    shard_bytes,
    const void* prep_raw,
    size_t      prep_bytes,
    size_t      exact_count,
    uint32_t    workers,
    size_t*     out_ws_bytes) noexcept;

LynxResult t16_diag_execute_burst_repair_mt(
    const FlatT16Plan&                        plan,
    const lynx_internal::KernelTable&         kt,
    const void*                               prep_raw,
    size_t                                    prep_bytes,
    const lynx_internal::io::CoalesceOutputs* co_view,
    const lynx_ro_t*                          in_ro,
    size_t                                    in_count,
    const lynx_range_t*                       outputs,
    size_t                                    output_count,
    uint8_t* const*                           out_ptrs,
    const lynx_exec_t*                        exec,
    void*                                     ws,
    size_t                                    ws_bytes) noexcept;

} // namespace detail
} // namespace cyclic
} // namespace lynx

#endif // LYNX_PROFILES_CYCLIC_DIAGONAL_MDS_T16_HPP
