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

// Immutable precomputed Y-CAT [D, P] block-reduced T16 erasure decode plan (<= 128 KiB POD).
// Can be built once before parallel_for in MT decode/repair (+0 B workspace growth).
struct T16CrossPlan {
    uint8_t q1[256];
    uint8_t q2[256];
    uint8_t q4[256];
    uint8_t q8[256];
    uint8_t a0[256];
    uint8_t a1[256];
    uint8_t a2[256];
    uint8_t ri[256];
};

struct alignas(64) T16ErasureDecodePlan {
    uint32_t e;
    uint32_t m;
    uint32_t m1;     // |J|: selected active groups with surviving parity
    uint32_t m2;     // |P|: affected groups whose parity node is erased
    uint32_t m3;     // |H|: unselected affected groups with surviving parity (moved to Q_E)
    uint32_t q_cnt;  // 16 - e residual parity check rows
    uint8_t  dd_mode;      // 0: m1==0, 1: m1==1, 2: B_DD^2 == c*I, 3: general m1 x m1 recurrence
    uint8_t  pd_mode;      // 0: m1==0||m2==0, 1: m1==1, 2: B_DD^2 == c*I, 3: Cross projected PD
    uint8_t  dd_scalar_c;  // scalar c when B_DD^2 == c * I_{m1}
    uint8_t  distinct_groups; // 1 iff m == e

    uint8_t  is_erased_alg[kT16N];
    uint32_t E_alg[kT16R];
    uint32_t G_E[kT16Alpha];      // [J_0..J_{m1-1}, P_0..P_{m2-1}, H_0..H_{m3-1}]
    int32_t  g_to_idx[kT16Alpha]; // 0..m-1 or -1
    uint32_t R_E[kT16R];          // [J, P, idle parity rows]
    uint32_t Q_E[kT16R];          // {0..15} \ R_E (includes H and unused idle rows)
    uint32_t u_gidx[kT16R];       // g_to_idx[E_alg[u] % 16]
    uint32_t hi_to_u[kT16Alpha];  // valid when m == e

    uint32_t ge_surv_peers[kT16Alpha][5];
    uint32_t ge_surv_cnt[kT16Alpha];
    uint32_t ge_erased_u[kT16Alpha][5];
    uint32_t ge_erased_cnt[kT16Alpha];

    uint8_t V_RE_inv[256]; // e x e
    uint8_t V_inv_m[256];  // e x (m1 + m2) (first m1 + m2 cols of V_RE_inv)
    uint8_t V_QE[256];     // q_cnt x e
    uint8_t B_DD[256];     // m1 x m1
    uint8_t B_PD[256];     // m2 x m1
    uint8_t B_HD[256];     // m3 x m1

    uint8_t dd_inv16[256];        // (1 + B_DD[0]*gamma)^-1 when m1 == 1
    uint8_t pd_inv16[256];        // (1 + B_DD[0]*gamma^2)^-1 when m1 == 1 && m2 > 0
    uint8_t dd_inv_1_c2_g4[256];  // (1 + c^2 * gamma^4)^-1 when dd_mode == 2 && c > 1
    uint8_t pd_inv_1_c_g4[256];   // (1 + c * gamma^4)^-1 when pd_mode == 2 && c > 1

    uint8_t      m_inv[65536]; // (m1^2) x (m1^2) when dd_mode == 3
    T16CrossPlan pd_cross;     // immutable Cross PD operator when pd_mode == 3
};

static_assert(sizeof(T16ErasureDecodePlan) <= 131072u,
              "T16ErasureDecodePlan must fit within <= 128 KiB reserved workspace slot");

bool build_norm_recurrence_inv_11d(const lynx_internal::KernelTable& kt,
                                   uint32_t                          dim,
                                   const uint8_t*                    B,
                                   uint8_t*                          m_inv,
                                   void*                             setup_tmp,
                                   size_t                            setup_tmp_bytes) noexcept;

bool build_gamma_recurrence_inv_ref_11d(const FlatT16Plan&                plan,
                                        const lynx_internal::KernelTable& kt,
                                        uint32_t                          dim,
                                        const uint8_t*                    B,
                                        uint8_t*                          m_inv,
                                        void*                             setup_tmp,
                                        size_t                            setup_tmp_bytes) noexcept;

bool build_t16_erasure_decode_plan(const FlatT16Plan&                plan,
                                   const lynx_internal::KernelTable& kt,
                                   const uint32_t*                   erasure_pos_ext,
                                   uint32_t                          erasure_count,
                                   T16ErasureDecodePlan*             out_plan,
                                   void*                             setup_tmp,
                                   size_t                            setup_tmp_bytes,
                                   bool                              allow_idle_rows = true) noexcept;

LynxResult t16_repair_distinct_groups_planes_simd(const FlatT16Plan&                plan,
                                                  const lynx_internal::KernelTable& kt,
                                                  const uint32_t*                   targets_ext,
                                                  uint32_t                          target_count,
                                                  const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                                  uint8_t* const*                   target_outs,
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
                                           LynxResult*                       out_preverified_parity_rc  = nullptr,
                                           const T16ErasureDecodePlan*       pre_plan                   = nullptr) noexcept;

} // namespace detail
} // namespace cyclic
} // namespace lynx

#endif // LYNX_PROFILES_CYCLIC_CYCLIC_SIMD_INTERNAL_HPP
