// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Internal cross-TU SIMD backend declarations for Track C1..C2
// (cyclic_simd_dft.cpp, cyclic_simd_f2.cpp, cyclic_simd_t16.cpp, cyclic_engine.cpp).
//
// Strictly zero inline function definitions and zero templates (0 COMDAT/weak FUNC).

#ifndef LYNX_PROFILES_CYCLIC_CYCLIC_SIMD_INTERNAL_HPP
#define LYNX_PROFILES_CYCLIC_CYCLIC_SIMD_INTERNAL_HPP

#include <stddef.h>
#include <stdint.h>

#include "cyclic_engine.hpp"

namespace lynx {
namespace cyclic {
namespace detail {

// Overflow-safe size helpers (implemented out-of-line in cyclic_engine.cpp).
bool checked_add_sz(size_t a, size_t b, size_t* out) noexcept;
bool checked_mul_sz(size_t a, size_t b, size_t* out) noexcept;
bool checked_align64_sz(size_t n, size_t* out) noexcept;
bool addr_span_valid(const void* ptr, size_t bytes) noexcept;

// ============================================================================
// 1. Grouped-DFT (201 G3 / 202 G4) 7-ISA SIMD Backend (cyclic_simd_dft.cpp)
// ============================================================================
size_t dft_simd_encode_ws_bytes(const DftPlan& plan) noexcept;
size_t dft_simd_verify_ws_bytes(const DftPlan& plan) noexcept;
size_t dft_simd_repair_ws_bytes(const DftPlan& plan) noexcept;
size_t dft_simd_decode_ws_bytes(const DftPlan& plan) noexcept;

LynxResult dft_encode_simd(const DftPlan&                    plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             data_shards,
                           uint8_t* const*                   parity_shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept;

LynxResult dft_verify_simd(const DftPlan&                    plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept;

struct DftHelperSpan {
    const uint8_t* ptr[2];
    uint16_t       start_phys[2];
    uint16_t       count[2];
    uint8_t        span_count;
};

LynxResult dft_repair_single_spans_simd(const DftPlan&                    plan,
                                        const lynx_internal::KernelTable& kt,
                                        uint32_t                          target,
                                        const DftHelperSpan*              helper_spans,
                                        uint8_t*                          target_out,
                                        size_t                            subpacket_bytes,
                                        bool                              verify_row15_witness,
                                        uint64_t*                         out_subpackets_read) noexcept;

LynxResult dft_repair_single_subpackets_simd(const DftPlan&                    plan,
                                             const lynx_internal::KernelTable& kt,
                                             uint32_t                          target,
                                             const uint8_t* const* const*      helper_subpkts,
                                             uint8_t*                          target_out,
                                             size_t                            subpacket_bytes,
                                             bool                              verify_row15_witness,
                                             uint64_t*                         out_subpackets_read) noexcept;

LynxResult dft_repair_single_simd(const DftPlan&                    plan,
                                  const lynx_internal::KernelTable& kt,
                                  uint32_t                          target,
                                  const uint8_t* const*             shards,
                                  uint8_t*                          target_out,
                                  size_t                            subpacket_bytes,
                                  bool                              verify_row15_witness,
                                  uint64_t*                         out_subpackets_read) noexcept;

// Reconstruct erased shards into `staged_outs[0..erasure_count-1]` (NEVER mutates `shards`).
// When `skip_final_verify` is false, always runs full-stripe parity verification (including at
// `erasure_count == plan.r`). When `skip_final_verify` is true, caller MUST immediately run
// full-lane parity replay (e.g. via A3 `verify_and_commit_stripe`) before committing any bytes.
LynxResult dft_decode_erasures_staged_simd(const DftPlan&                    plan,
                                           const lynx_internal::KernelTable& kt,
                                           const uint8_t* const*             shards,
                                           const uint32_t*                   erasure_pos,
                                           uint32_t                          erasure_count,
                                           size_t                            subpacket_bytes,
                                           uint8_t* const*                   staged_outs,
                                           void*                             ws,
                                           size_t                            ws_bytes,
                                           bool                              skip_final_verify) noexcept;

// Full-radius BDD into caller-staged buffers `staged_outs[0..union_count-1]`.
// Outputs `out_union_pos[0..*out_union_count-1]` (erasures first, then real errors)
// and `out_err_pos[0..*out_err_count-1]` without mutating `shards`.
LynxResult dft_decode_bdd_staged_simd(const DftPlan&                    plan,
                                      const lynx_internal::KernelTable& kt,
                                      const uint8_t* const*             shards,
                                      const uint32_t*                   erasure_pos,
                                      uint32_t                          erasure_count,
                                      size_t                            subpacket_bytes,
                                      uint8_t* const*                   staged_pool,
                                      uint32_t*                         out_union_pos,
                                      uint32_t*                         out_union_count,
                                      uint32_t*                         out_err_pos,
                                      uint32_t*                         out_err_count,
                                      void*                             ws,
                                      size_t                            ws_bytes) noexcept;

// ============================================================================
// 2. Cyclotomic F2 (211..213) + 5,683-mul DFT-257 Backend (cyclic_simd_f2.cpp)
// ============================================================================
size_t f2_simd_encode_ws_bytes(const F2Plan& plan) noexcept;
size_t f2_simd_verify_ws_bytes(const F2Plan& plan) noexcept;
size_t f2_simd_repair_ws_bytes(const F2Plan& plan) noexcept;
size_t f2_simd_decode_ws_bytes(const F2Plan& plan) noexcept;

LynxResult f2_encode_simd(const F2Plan&                     plan,
                          const lynx_internal::KernelTable& kt,
                          const uint8_t* const*             data_shards,
                          uint8_t* const*                   parity_shards,
                          size_t                            subpacket_bytes,
                          void*                             ws,
                          size_t                            ws_bytes) noexcept;

LynxResult f2_verify_simd(const F2Plan&                     plan,
                          const lynx_internal::KernelTable& kt,
                          const uint8_t* const*             shards,
                          size_t                            subpacket_bytes,
                          void*                             ws,
                          size_t                            ws_bytes) noexcept;

LynxResult f2_repair_single_subpackets_simd(const F2Plan&                     plan,
                                            const lynx_internal::KernelTable& kt,
                                            uint32_t                          target,
                                            const uint8_t* const* const*      helper_subpkts,
                                            uint8_t*                          target_out,
                                            size_t                            subpacket_bytes,
                                            void*                             ws,
                                            size_t                            ws_bytes,
                                            uint64_t*                         out_subpackets_read,
                                            const uint8_t* const*             whole_shards = nullptr) noexcept;

LynxResult f2_repair_single_simd(const F2Plan&                     plan,
                                 const lynx_internal::KernelTable& kt,
                                 uint32_t                          target,
                                 const uint8_t* const*             shards,
                                 uint8_t*                          target_out,
                                 size_t                            subpacket_bytes,
                                 void*                             ws,
                                 size_t                            ws_bytes,
                                 uint64_t*                         out_subpackets_read) noexcept;

LynxResult f2_decode_erasures_staged_simd(const F2Plan&                     plan,
                                          const lynx_internal::KernelTable& kt,
                                          const uint8_t* const*             shards,
                                          const uint32_t*                   erasure_pos,
                                          uint32_t                          erasure_count,
                                          size_t                            subpacket_bytes,
                                          uint8_t* const*                   staged_outs,
                                          void*                             ws,
                                          size_t                            ws_bytes,
                                          bool                              skip_final_verify) noexcept;

LynxResult f2_decode_bdd_staged_simd(const F2Plan&                     plan,
                                     const lynx_internal::KernelTable& kt,
                                     const uint8_t* const*             shards,
                                     const uint32_t*                   erasure_pos,
                                     uint32_t                          erasure_count,
                                     size_t                            subpacket_bytes,
                                     uint8_t* const*                   staged_pool,
                                     uint32_t*                         out_union_pos,
                                     uint32_t*                         out_union_count,
                                     uint32_t*                         out_err_pos,
                                     uint32_t*                         out_err_count,
                                     void*                             ws,
                                     size_t                            ws_bytes) noexcept;

// ============================================================================
// 3. Flat Transposed-Parity T16 (230) 7-ISA SIMD Backend (cyclic_simd_t16.cpp)
// ============================================================================
size_t t16_simd_encode_ws_bytes() noexcept;
size_t t16_simd_verify_ws_bytes() noexcept;
size_t t16_simd_repair_ws_bytes() noexcept;
size_t t16_simd_decode_ws_bytes() noexcept;

LynxResult t16_encode_simd(const FlatT16Plan&                plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             data_shards,
                           uint8_t* const*                   parity_shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept;

LynxResult t16_verify_simd(const FlatT16Plan&                plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept;

LynxResult t16_repair_single_planes_simd(const FlatT16Plan&                plan,
                                         const lynx_internal::KernelTable& kt,
                                         uint32_t                          target_ext,
                                         const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                         uint8_t*                          target_out,
                                         size_t                            subpacket_bytes,
                                         void*                             ws,
                                         size_t                            ws_bytes,
                                         uint32_t*                         out_planes_read) noexcept;

LynxResult t16_repair_two_cross_group_planes_simd(const FlatT16Plan&                plan,
                                                  const lynx_internal::KernelTable& kt,
                                                  uint32_t                          target1_ext,
                                                  uint32_t                          target2_ext,
                                                  const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                                  uint8_t*                          target1_out,
                                                  uint8_t*                          target2_out,
                                                  size_t                            subpacket_bytes,
                                                  void*                             ws,
                                                  size_t                            ws_bytes,
                                                  uint32_t*                         out_planes_read) noexcept;

LynxResult t16_repair_two_same_group_planes_simd(const FlatT16Plan&                plan,
                                                 const lynx_internal::KernelTable& kt,
                                                 uint32_t                          target1_ext,
                                                 uint32_t                          target2_ext,
                                                 const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                                 uint8_t*                          target1_out,
                                                 uint8_t*                          target2_out,
                                                 size_t                            subpacket_bytes,
                                                 void*                             ws,
                                                 size_t                            ws_bytes,
                                                 uint32_t*                         out_planes_read) noexcept;

LynxResult t16_decode_erasures_staged_simd(const FlatT16Plan&                plan,
                                           const lynx_internal::KernelTable& kt,
                                           const uint8_t* const*             shards,
                                           const uint32_t*                   erasure_pos_ext,
                                           uint32_t                          erasure_count,
                                           size_t                            subpacket_bytes,
                                           uint8_t* const*                   staged_outs,
                                           void*                             ws,
                                           size_t                            ws_bytes,
                                           bool                              skip_final_verify,
                                           bool*                             out_has_preverified_parity = nullptr,
                                           LynxResult*                       out_preverified_parity_rc  = nullptr) noexcept;

} // namespace detail
} // namespace cyclic
} // namespace lynx

#endif // LYNX_PROFILES_CYCLIC_CYCLIC_SIMD_INTERNAL_HPP
