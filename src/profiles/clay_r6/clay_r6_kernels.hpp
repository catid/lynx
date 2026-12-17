/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_kernels.hpp — Per-ISA Isolated Kernel Dispatch Table for Lynx r = 6
 * Exact-MDS Regenerating Profiles:
 *   - Profile 105: LYNX_PROFILE_SHARED16_R6 (All-Node Shared16-r6-Tz, alpha=16, k in [6,18])
 *   - Profile 106: LYNX_PROFILE_FLAT64_R6   (XorSym-Flat6+Flat4, alpha=6+4, k in [6,24])
 *
 * Strictly zero inline function definitions or templates in this header so
 * every library TU emits 0 .text COMDAT groups and 0 WEAK/UNIQUE FUNC symbols.
 */

#ifndef LYNX_CLAY_R6_KERNELS_HPP
#define LYNX_CLAY_R6_KERNELS_HPP

#include "lynx/lynx.h"

#include <cstddef>
#include <cstdint>

namespace lynx_clay_r6 {

/*
 * Pre-ordered 7-multiply XOR-Symmetric 10 -> 2 row-pair descriptor:
 *   - P_ord[0..9] are 5 (x, y) pairs ordered so:
 *       pair 0 has h_0 == 1
 *       pairs 1, 2 have h_1 == h_2 == lam
 *       pairs 3, 4 have h_3 == h_4 == (lam ^ 1)
 *   - a_ord[0..4] are the 5 GF(2^8) diagonal entries R[r0, c_{2j}].
 */
struct ClayR6XorSymPairOrd {
    uint8_t a_ord[5];
    uint8_t lam;
    uint8_t pad[2];
};

struct ClayR6KernelTable {
    LynxCpuIsa isa;

    /* 20-multiply canonical 10 -> 6 XOR-Symmetric Consecutive Vandermonde (P@10..15). */
    void (*xorsym_20mul_10to6)(
        const uint8_t* const srcs[10],
        uint8_t* const       dsts[6],
        std::size_t          bytes,
        bool                 stream_out) noexcept;

    /* 7-multiply general 10 -> 2 pre-ordered XOR-Symmetric row-pair evaluator. */
    void (*xorsym_pair_10in)(
        const uint8_t* const       p_ord[10],
        uint8_t*                   out_u,
        uint8_t*                   out_v,
        std::size_t                bytes,
        const ClayR6XorSymPairOrd* desc,
        bool                       accumulate,
        bool                       stream_out) noexcept;

    /* Accumulator-resident 1..3 output rows x cols GF(2^8) (0x11D) matrix-vector multiply. */
    void (*matvec_3rows)(
        const uint8_t* const* srcs,
        std::size_t           cols,
        uint8_t*              dst0,
        uint8_t*              dst1,
        uint8_t*              dst2,
        std::size_t           rows_active,
        const uint8_t*        c0,
        const uint8_t*        c1,
        const uint8_t*        c2,
        std::size_t           bytes,
        bool                  accumulate,
        bool                  stream_out) noexcept;

    /* E_2 = GF(2^8)[z]/(z^2 + z + a0) 128 B [64B lo][64B hi] sum(1..3) * z ^ base -> dst. */
    void (*flat_e2_twist_add)(
        const uint8_t* d0,
        const uint8_t* d1,
        const uint8_t* d2,
        const uint8_t* base_src,
        uint8_t*       dst,
        uint8_t        a0,
        std::size_t    bytes,
        bool           stream_out) noexcept;

    /* E_4 = GF(2^8)[u]/(u^4 + u^3 + u^2 + c0) 256 B [4 x 64B] sum(1..6) * u ^ base -> dst. */
    void (*flat_e4_twist_add)(
        const uint8_t* const* srcs,
        std::size_t           src_count,
        const uint8_t*        base_src,
        uint8_t*              dst,
        uint8_t               c0,
        std::size_t           bytes,
        bool                  stream_out) noexcept;

    /* E_2 128 B [64B lo][64B hi] general 2x2 GF(2^8) linear map (+ optional base XOR). */
    void (*e2_lincomb_128)(
        const uint8_t* src,
        const uint8_t* base_xor,
        uint8_t*       dst,
        uint8_t        m00,
        uint8_t        m01,
        uint8_t        m10,
        uint8_t        m11,
        std::size_t    bytes,
        bool           stream_out) noexcept;

    /* E_4 256 B [4 x 64B] off-diagonal 1-loss peel: dst = u^{-1} * (rhs ^ g_pf * diag_f). */
    void (*e4_inv_u_peel)(
        const uint8_t* rhs,
        const uint8_t* diag_f,
        uint8_t*       dst,
        uint8_t        g_pf,
        uint8_t        inv_c0,
        std::size_t    bytes,
        bool           stream_out) noexcept;

    /* Half-Multiply E_2 involutory pairwise coupling T_z on 128 B [64B lo][64B hi] blocks. */
    void (*shared16_couple_tz)(
        const uint8_t* sa,
        const uint8_t* sb,
        uint8_t*       da,
        uint8_t*       db,
        uint8_t        a0,
        std::size_t    bytes) noexcept;

    /* Half-Multiply E_2 mixed data/virtual + parity peel on 128 B [64B lo][64B hi] blocks. */
    void (*shared16_peel_mixed_tz)(
        const uint8_t* d_known,
        const uint8_t* b_par_known,
        uint8_t*       a_par_out,
        uint8_t*       b_dat_out,
        uint8_t        inv_a0,
        std::size_t    bytes,
        bool           stream_par) noexcept;
};

const ClayR6KernelTable* clay_r6_kernel_table_for_isa(LynxCpuIsa isa) noexcept;
const ClayR6KernelTable& active_clay_r6_kernel_table() noexcept;

#define LYNX_DECLARE_CLAY_R6_ISA_KERNELS(SUFFIX)                                \
    void clay_r6_xorsym_20mul_10to6_##SUFFIX(                                   \
        const uint8_t* const srcs[10],                                          \
        uint8_t* const       dsts[6],                                           \
        std::size_t          bytes,                                             \
        bool                 stream_out) noexcept;                              \
    void clay_r6_xorsym_pair_10in_##SUFFIX(                                     \
        const uint8_t* const       p_ord[10],                                   \
        uint8_t*                   out_u,                                       \
        uint8_t*                   out_v,                                       \
        std::size_t                bytes,                                       \
        const ClayR6XorSymPairOrd* desc,                                        \
        bool                       accumulate,                                  \
        bool                       stream_out) noexcept;                        \
    void clay_r6_matvec_3rows_##SUFFIX(                                         \
        const uint8_t* const* srcs,                                             \
        std::size_t           cols,                                             \
        uint8_t*              dst0,                                             \
        uint8_t*              dst1,                                             \
        uint8_t*              dst2,                                             \
        std::size_t           rows_active,                                      \
        const uint8_t*        c0,                                               \
        const uint8_t*        c1,                                               \
        const uint8_t*        c2,                                               \
        std::size_t           bytes,                                            \
        bool                  accumulate,                                       \
        bool                  stream_out) noexcept;                             \
    void clay_r6_flat_e2_twist_add_##SUFFIX(                                    \
        const uint8_t* d0,                                                      \
        const uint8_t* d1,                                                      \
        const uint8_t* d2,                                                      \
        const uint8_t* base_src,                                                \
        uint8_t*       dst,                                                     \
        uint8_t        a0,                                                      \
        std::size_t    bytes,                                                   \
        bool           stream_out) noexcept;                                    \
    void clay_r6_flat_e4_twist_add_##SUFFIX(                                    \
        const uint8_t* const* srcs,                                             \
        std::size_t           src_count,                                        \
        const uint8_t*        base_src,                                         \
        uint8_t*              dst,                                              \
        uint8_t               c0,                                               \
        std::size_t           bytes,                                            \
        bool                  stream_out) noexcept;                             \
    void clay_r6_e2_lincomb_128_##SUFFIX(                                       \
        const uint8_t* src,                                                     \
        const uint8_t* base_xor,                                                \
        uint8_t*       dst,                                                     \
        uint8_t        m00,                                                     \
        uint8_t        m01,                                                     \
        uint8_t        m10,                                                     \
        uint8_t        m11,                                                     \
        std::size_t    bytes,                                                   \
        bool           stream_out) noexcept;                                    \
    void clay_r6_e4_inv_u_peel_##SUFFIX(                                        \
        const uint8_t* rhs,                                                     \
        const uint8_t* diag_f,                                                  \
        uint8_t*       dst,                                                     \
        uint8_t        g_pf,                                                    \
        uint8_t        inv_c0,                                                  \
        std::size_t    bytes,                                                   \
        bool           stream_out) noexcept;                                    \
    void clay_r6_shared16_couple_tz_##SUFFIX(                                   \
        const uint8_t* sa,                                                      \
        const uint8_t* sb,                                                      \
        uint8_t*       da,                                                      \
        uint8_t*       db,                                                      \
        uint8_t        a0,                                                      \
        std::size_t    bytes) noexcept;                                         \
    void clay_r6_shared16_peel_mixed_tz_##SUFFIX(                               \
        const uint8_t* d_known,                                                 \
        const uint8_t* b_par_known,                                             \
        uint8_t*       a_par_out,                                               \
        uint8_t*       b_dat_out,                                               \
        uint8_t        inv_a0,                                                  \
        std::size_t    bytes,                                                   \
        bool           stream_par) noexcept

LYNX_DECLARE_CLAY_R6_ISA_KERNELS(scalar);

#if defined(LYNX_HAS_SSSE3_KERNELS)
LYNX_DECLARE_CLAY_R6_ISA_KERNELS(ssse3);
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
LYNX_DECLARE_CLAY_R6_ISA_KERNELS(avx2);
#endif

#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
LYNX_DECLARE_CLAY_R6_ISA_KERNELS(avx2_gfni);
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
LYNX_DECLARE_CLAY_R6_ISA_KERNELS(avx512);
#endif

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
LYNX_DECLARE_CLAY_R6_ISA_KERNELS(avx512_gfni);
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
LYNX_DECLARE_CLAY_R6_ISA_KERNELS(neon);
#endif

#undef LYNX_DECLARE_CLAY_R6_ISA_KERNELS

} // namespace lynx_clay_r6

#endif /* LYNX_CLAY_R6_KERNELS_HPP */
