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

/* Per-worker L1D-resident scratch size (40 KiB <= 48 KiB Zen 5 L1D) for 10+6 SHARED16_R6 row-sweep. */
constexpr std::size_t kClayR6Shared16Enc10ScratchBytes = 40960u;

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

/*
 * Pre-classified E_2 = GF(2^8)[z]/(z^2 + z + a0) coefficient on 128 B [64B lo][64B hi] blocks:
 *   kind == 0: zero       (0 muls, 0 XORs)
 *   kind == 1: identity   (0 muls: lo ^= xl; hi ^= xh)
 *   kind == 2: GF8 scalar (2 muls: lo ^= c0*xl; hi ^= c0*xh)
 *   kind == 3: E_2 Karatsuba (2..3 muls: p = c0*xl; t = c1*xh; q = c2*(xl^xh); lo ^= p^t; hi ^= p^q)
 */
struct ClayR6E2Coeff {
    uint8_t c0;
    uint8_t c1;
    uint8_t c2;
    uint8_t kind;
};

/*
 * Fused 8-step L1D-carry descriptor for 10+6 SHARED16_R6 Class-A (24 same-group)
 * 2-loss repairs (272 GFNI per 2,048 shard bytes, 0 ZMM spills, 1 trailing sfence).
 */
struct ClayR6Pair10Step {
    const uint8_t* src[10];
    const uint8_t* mate[10];
    uint8_t*       carry[10];
    uint8_t*       dst[5];
    const uint8_t* sib[2];
    uint8_t*       cross;
};

struct ClayR6Pair10Job {
    ClayR6Pair10Step steps[8];
    const uint64_t*  kmat;
    std::size_t      tile_bytes;
    std::size_t      pitch;
};

/*
 * Fused zero-spill AVX-512+GFNI 2-loss repair descriptor for 10+6 FLAT64_R6
 * XOR-symmetric pairs {2m, 2m+1} (m in 0..4) across both Flat6 (alpha=6) and Flat4 (alpha=4).
 */
struct ClayR6FlatRep2Pair10Job {
    const uint8_t*  data_q0[8];
    const uint8_t*  data_q1[8];
    const uint8_t*  par_q0[6];
    const uint8_t*  par_q1[6];
    const uint8_t*  sib1_off[4][2];
    const uint8_t*  sib2_off[4][2];
    uint8_t*        dst1[6];
    uint8_t*        dst2[6];
    const uint64_t* kmat;
    uint8_t       (*scratch)[1024];
    uint32_t        alpha;
    uint32_t        pair_m;
    uint32_t        sc;
    uint32_t        pad;
};

/*
 * Universal factored coupled-plane + quartet-projected 2x4 E_2 DAG step & job
 * descriptors for SHARED16_R6 2-loss repair across all k in [6, 18] (2,080 pairs).
 */
enum ClayR6Rep2StepOp : uint8_t {
    CLAY_R6_PSTEP_COUPLE_U2C   = 1u,
    CLAY_R6_PSTEP_COUPLE_C2U   = 2u,
    CLAY_R6_PSTEP_PEEL_OFFDIAG = 3u,
    CLAY_R6_PSTEP_PEEL_CROSS   = 4u,
    CLAY_R6_PSTEP_PLANE_MDS    = 5u,
    CLAY_R6_PSTEP_E2_2X4       = 6u,
    CLAY_R6_PSTEP_EXT_COPY     = 7u
};

constexpr uint16_t kClayR6Rep2SlotTempBase = 512u;
constexpr uint16_t kClayR6Rep2SlotOut1Base = 1536u;
constexpr uint16_t kClayR6Rep2SlotOut2Base = 1552u;
constexpr uint16_t kClayR6Rep2SlotZero     = 2047u;
constexpr uint16_t kClayR6Rep2SlotNone     = 0xFFFFu;

struct ClayR6Rep2XorSym6x10 {
    uint8_t             rp_in[3][10];
    uint8_t             perm_out[6];
    ClayR6XorSymPairOrd pairs[3];
};

struct ClayR6Rep2DagStep {
    uint8_t       op;
    uint8_t       nrows;
    uint8_t       ncols;
    uint8_t       use_xorsym;
    uint8_t       xs_mask;
    uint8_t       xs_idx;
    uint16_t      in_a;
    uint16_t      in_b;
    uint16_t      out_a;
    uint16_t      out_b;
    uint16_t      pad_u16;
    uint16_t      mds_in[18];
    uint16_t      mds_out[6];
    uint16_t      xs_pair_out[6];
    uint32_t      mat_off;
    ClayR6E2Coeff e2_2x4[2][4];
};

struct ClayR6Rep2DagJob {
    const uint8_t* const*       rd_base;
    uint8_t*                    dst1;
    uint8_t*                    dst2;
    uint8_t*                    strip_pool;
    uint8_t*                    zero_strip;
    uint8_t*                    discard_strip;
    std::size_t                 L16;
    std::size_t                 strip_bytes;
    const ClayR6Rep2DagStep*    steps;
    uint32_t                    num_steps;
    uint32_t                    k0;
    const ClayR6Rep2XorSym6x10* xs_pool;
    const uint8_t*              mds_coeff_pool;
    const uint8_t**             ins_scratch;
    const uint8_t**             p_ord_scratch;
    uint8_t**                   outs_scratch;
    uint8_t                     a0;
    uint8_t                     inv_a0;
    uint8_t                     pad[6];
};

struct ClayR6KernelTable {
    uint32_t   isa;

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

    /*
     * Accumulator-resident 1..3 output rows x cols GF(2^8) (0x11D) matrix-vector multiply
     * using 2-Vec paired-register LUT sharing (128 B AVX-512, 64 B AVX2, 32 B SSSE3/NEON;
     * 256 B 4-Vec on AVX-512+GFNI to preserve cold-DRAM ROB/MLP).
     *
     * Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
     * Correspondence with Jeff Reid
     */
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

    /* E_2 128 B [64B lo][64B hi] 1..4 output rows x cols Karatsuba matrix-vector multiply. */
    void (*e2_lincomb_128)(
        const uint8_t* const* srcs,
        std::size_t           cols,
        uint8_t*              dst0,
        uint8_t*              dst1,
        uint8_t*              dst2,
        uint8_t*              dst3,
        std::size_t           rows_active,
        const ClayR6E2Coeff*  row0,
        const ClayR6E2Coeff*  row1,
        const ClayR6E2Coeff*  row2,
        const ClayR6E2Coeff*  row3,
        std::size_t           bytes,
        bool                  accumulate,
        bool                  stream_out) noexcept;

    /* E_2 128 B [64B lo][64B hi] off-diagonal 1/2-loss peel: dst = z^{-1} * (rhs ^ g0*diag0 ^ g1*diag1). */
    void (*e2_inv_z_peel)(
        const uint8_t* rhs,
        const uint8_t* diag0,
        const uint8_t* diag1,
        uint8_t*       dst,
        uint8_t        g0,
        uint8_t        g1,
        uint8_t        inv_a0,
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

    /* Half-Multiply E_2 involutory pairwise coupling T_z on 128 B [64B lo][64B hi] blocks (db nullable). */
    void (*shared16_couple_tz)(
        const uint8_t* sa,
        const uint8_t* sb,
        uint8_t*       da,
        uint8_t*       db,
        uint8_t        a0,
        std::size_t    bytes,
        bool           stream_out) noexcept;

    /* Half-Multiply E_2 mixed data/virtual + parity peel on 128 B [64B lo][64B hi] blocks. */
    void (*shared16_peel_mixed_tz)(
        const uint8_t* d_known,
        const uint8_t* b_par_known,
        uint8_t*       a_par_out,
        uint8_t*       b_dat_out,
        uint8_t        inv_a0,
        std::size_t    bytes,
        bool           stream_par) noexcept;

    /* Half-Multiply E_2 off-diagonal 1-loss peel on 128 B [64B lo][64B hi] blocks (u_peer nullable). */
    void (*shared16_peel_offdiag_tz)(
        const uint8_t* c_known,
        const uint8_t* u_peer,
        uint8_t*       dst,
        uint8_t        inv_a0,
        std::size_t    bytes,
        bool           stream_out) noexcept;

    /* Cache-aware / non-temporal streaming copy (with _mm_sfence() when stream_out emits NT stores). */
    void (*copy_stream)(
        uint8_t*       dst,
        const uint8_t* src,
        std::size_t    block_bytes,
        std::size_t    block_count,
        std::size_t    dst_stride,
        bool           stream_out) noexcept;
};

/*
 * Augmented Self-Reciprocal RS (ASR-RS, r = 6) 3-constant encoder over GF(2^8) 0x11D
 * for scalar, AVX2_GFNI, AVX-512 and NEON. SSSE3 and AVX2 use the two-vector matvec.
 *   g_5(x) = x^5 + 206 x^4 + 230 x^3 + 230 x^2 + 206 x + 1, P_5 = C_5(alpha^3 = 0x08).
 *
 * Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
 * Correspondence with Jeff Reid
 */
using ClayR6AsrRsEncodeFn = void (*)(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t* const*       dsts,
    std::size_t           rows_out,
    const uint8_t*        G_mat,
    std::size_t           bytes,
    bool                  accumulate,
    bool                  stream_out) noexcept;

const ClayR6KernelTable* clay_r6_kernel_table_for_isa(lynx_isa_t isa) noexcept;
const ClayR6KernelTable& active_clay_r6_kernel_table() noexcept;
ClayR6AsrRsEncodeFn clay_r6_asr_rs_for_isa(lynx_isa_t isa) noexcept;

void clay_r6_xorsym_20mul_10to6_scalar(const uint8_t* const srcs[10], uint8_t* const dsts[6], std::size_t bytes, bool stream_out) noexcept;
void clay_r6_xorsym_pair_10in_scalar(const uint8_t* const p_ord[10], uint8_t* out_u, uint8_t* out_v, std::size_t bytes, const ClayR6XorSymPairOrd* desc, bool accumulate, bool stream_out) noexcept;
void clay_r6_matvec_3rows_scalar(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, std::size_t rows_active, const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_asr_rs_encode_scalar(const uint8_t* const* srcs, std::size_t cols, uint8_t* const* dsts, std::size_t rows_out, const uint8_t* G_mat, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_flat_e2_twist_add_scalar(const uint8_t* d0, const uint8_t* d1, const uint8_t* d2, const uint8_t* base_src, uint8_t* dst, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_flat_e4_twist_add_scalar(const uint8_t* const* srcs, std::size_t src_count, const uint8_t* base_src, uint8_t* dst, uint8_t c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e2_lincomb_128_scalar(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3, std::size_t rows_active, const ClayR6E2Coeff* row0, const ClayR6E2Coeff* row1, const ClayR6E2Coeff* row2, const ClayR6E2Coeff* row3, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_e2_inv_z_peel_scalar(const uint8_t* rhs, const uint8_t* diag0, const uint8_t* diag1, uint8_t* dst, uint8_t g0, uint8_t g1, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e4_inv_u_peel_scalar(const uint8_t* rhs, const uint8_t* diag_f, uint8_t* dst, uint8_t g_pf, uint8_t inv_c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_couple_tz_scalar(const uint8_t* sa, const uint8_t* sb, uint8_t* da, uint8_t* db, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_peel_mixed_tz_scalar(const uint8_t* d_known, const uint8_t* b_par_known, uint8_t* a_par_out, uint8_t* b_dat_out, uint8_t inv_a0, std::size_t bytes, bool stream_par) noexcept;
void clay_r6_shared16_peel_offdiag_tz_scalar(const uint8_t* c_known, const uint8_t* u_peer, uint8_t* dst, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_copy_stream_scalar(uint8_t* dst, const uint8_t* src, std::size_t block_bytes, std::size_t block_count, std::size_t dst_stride, bool stream_out) noexcept;

#if defined(__x86_64__) || defined(_M_X64)
void clay_r6_xorsym_20mul_10to6_ssse3(const uint8_t* const srcs[10], uint8_t* const dsts[6], std::size_t bytes, bool stream_out) noexcept;
void clay_r6_xorsym_pair_10in_ssse3(const uint8_t* const p_ord[10], uint8_t* out_u, uint8_t* out_v, std::size_t bytes, const ClayR6XorSymPairOrd* desc, bool accumulate, bool stream_out) noexcept;
void clay_r6_matvec_3rows_ssse3(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, std::size_t rows_active, const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_flat_e2_twist_add_ssse3(const uint8_t* d0, const uint8_t* d1, const uint8_t* d2, const uint8_t* base_src, uint8_t* dst, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_flat_e4_twist_add_ssse3(const uint8_t* const* srcs, std::size_t src_count, const uint8_t* base_src, uint8_t* dst, uint8_t c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e2_lincomb_128_ssse3(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3, std::size_t rows_active, const ClayR6E2Coeff* row0, const ClayR6E2Coeff* row1, const ClayR6E2Coeff* row2, const ClayR6E2Coeff* row3, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_e2_inv_z_peel_ssse3(const uint8_t* rhs, const uint8_t* diag0, const uint8_t* diag1, uint8_t* dst, uint8_t g0, uint8_t g1, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e4_inv_u_peel_ssse3(const uint8_t* rhs, const uint8_t* diag_f, uint8_t* dst, uint8_t g_pf, uint8_t inv_c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_couple_tz_ssse3(const uint8_t* sa, const uint8_t* sb, uint8_t* da, uint8_t* db, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_peel_mixed_tz_ssse3(const uint8_t* d_known, const uint8_t* b_par_known, uint8_t* a_par_out, uint8_t* b_dat_out, uint8_t inv_a0, std::size_t bytes, bool stream_par) noexcept;
void clay_r6_shared16_peel_offdiag_tz_ssse3(const uint8_t* c_known, const uint8_t* u_peer, uint8_t* dst, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_copy_stream_ssse3(uint8_t* dst, const uint8_t* src, std::size_t block_bytes, std::size_t block_count, std::size_t dst_stride, bool stream_out) noexcept;
#endif

#if defined(__x86_64__) || defined(_M_X64)
void clay_r6_xorsym_20mul_10to6_avx2(const uint8_t* const srcs[10], uint8_t* const dsts[6], std::size_t bytes, bool stream_out) noexcept;
void clay_r6_xorsym_pair_10in_avx2(const uint8_t* const p_ord[10], uint8_t* out_u, uint8_t* out_v, std::size_t bytes, const ClayR6XorSymPairOrd* desc, bool accumulate, bool stream_out) noexcept;
void clay_r6_matvec_3rows_avx2(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, std::size_t rows_active, const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_flat_e2_twist_add_avx2(const uint8_t* d0, const uint8_t* d1, const uint8_t* d2, const uint8_t* base_src, uint8_t* dst, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_flat_e4_twist_add_avx2(const uint8_t* const* srcs, std::size_t src_count, const uint8_t* base_src, uint8_t* dst, uint8_t c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e2_lincomb_128_avx2(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3, std::size_t rows_active, const ClayR6E2Coeff* row0, const ClayR6E2Coeff* row1, const ClayR6E2Coeff* row2, const ClayR6E2Coeff* row3, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_e2_inv_z_peel_avx2(const uint8_t* rhs, const uint8_t* diag0, const uint8_t* diag1, uint8_t* dst, uint8_t g0, uint8_t g1, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e4_inv_u_peel_avx2(const uint8_t* rhs, const uint8_t* diag_f, uint8_t* dst, uint8_t g_pf, uint8_t inv_c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_couple_tz_avx2(const uint8_t* sa, const uint8_t* sb, uint8_t* da, uint8_t* db, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_peel_mixed_tz_avx2(const uint8_t* d_known, const uint8_t* b_par_known, uint8_t* a_par_out, uint8_t* b_dat_out, uint8_t inv_a0, std::size_t bytes, bool stream_par) noexcept;
void clay_r6_shared16_peel_offdiag_tz_avx2(const uint8_t* c_known, const uint8_t* u_peer, uint8_t* dst, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_copy_stream_avx2(uint8_t* dst, const uint8_t* src, std::size_t block_bytes, std::size_t block_count, std::size_t dst_stride, bool stream_out) noexcept;
#endif

#if defined(__x86_64__) || defined(_M_X64)
decltype(clay_r6_asr_rs_encode_scalar) clay_r6_asr_rs_encode_avx2_gfni;
void clay_r6_xorsym_20mul_10to6_avx2_gfni(const uint8_t* const srcs[10], uint8_t* const dsts[6], std::size_t bytes, bool stream_out) noexcept;
void clay_r6_xorsym_pair_10in_avx2_gfni(const uint8_t* const p_ord[10], uint8_t* out_u, uint8_t* out_v, std::size_t bytes, const ClayR6XorSymPairOrd* desc, bool accumulate, bool stream_out) noexcept;
void clay_r6_matvec_3rows_avx2_gfni(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, std::size_t rows_active, const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_flat_e2_twist_add_avx2_gfni(const uint8_t* d0, const uint8_t* d1, const uint8_t* d2, const uint8_t* base_src, uint8_t* dst, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_flat_e4_twist_add_avx2_gfni(const uint8_t* const* srcs, std::size_t src_count, const uint8_t* base_src, uint8_t* dst, uint8_t c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e2_lincomb_128_avx2_gfni(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3, std::size_t rows_active, const ClayR6E2Coeff* row0, const ClayR6E2Coeff* row1, const ClayR6E2Coeff* row2, const ClayR6E2Coeff* row3, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_e2_inv_z_peel_avx2_gfni(const uint8_t* rhs, const uint8_t* diag0, const uint8_t* diag1, uint8_t* dst, uint8_t g0, uint8_t g1, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e4_inv_u_peel_avx2_gfni(const uint8_t* rhs, const uint8_t* diag_f, uint8_t* dst, uint8_t g_pf, uint8_t inv_c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_couple_tz_avx2_gfni(const uint8_t* sa, const uint8_t* sb, uint8_t* da, uint8_t* db, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_peel_mixed_tz_avx2_gfni(const uint8_t* d_known, const uint8_t* b_par_known, uint8_t* a_par_out, uint8_t* b_dat_out, uint8_t inv_a0, std::size_t bytes, bool stream_par) noexcept;
void clay_r6_shared16_peel_offdiag_tz_avx2_gfni(const uint8_t* c_known, const uint8_t* u_peer, uint8_t* dst, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_copy_stream_avx2_gfni(uint8_t* dst, const uint8_t* src, std::size_t block_bytes, std::size_t block_count, std::size_t dst_stride, bool stream_out) noexcept;
#endif

#if defined(__x86_64__) || defined(_M_X64)
void clay_r6_xorsym_20mul_10to6_avx512(const uint8_t* const srcs[10], uint8_t* const dsts[6], std::size_t bytes, bool stream_out) noexcept;
void clay_r6_xorsym_pair_10in_avx512(const uint8_t* const p_ord[10], uint8_t* out_u, uint8_t* out_v, std::size_t bytes, const ClayR6XorSymPairOrd* desc, bool accumulate, bool stream_out) noexcept;
void clay_r6_matvec_3rows_avx512(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, std::size_t rows_active, const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_asr_rs_encode_avx512(const uint8_t* const* srcs, std::size_t cols, uint8_t* const* dsts, std::size_t rows_out, const uint8_t* G_mat, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_flat_e2_twist_add_avx512(const uint8_t* d0, const uint8_t* d1, const uint8_t* d2, const uint8_t* base_src, uint8_t* dst, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_flat_e4_twist_add_avx512(const uint8_t* const* srcs, std::size_t src_count, const uint8_t* base_src, uint8_t* dst, uint8_t c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e2_lincomb_128_avx512(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3, std::size_t rows_active, const ClayR6E2Coeff* row0, const ClayR6E2Coeff* row1, const ClayR6E2Coeff* row2, const ClayR6E2Coeff* row3, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_e2_inv_z_peel_avx512(const uint8_t* rhs, const uint8_t* diag0, const uint8_t* diag1, uint8_t* dst, uint8_t g0, uint8_t g1, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e4_inv_u_peel_avx512(const uint8_t* rhs, const uint8_t* diag_f, uint8_t* dst, uint8_t g_pf, uint8_t inv_c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_couple_tz_avx512(const uint8_t* sa, const uint8_t* sb, uint8_t* da, uint8_t* db, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_peel_mixed_tz_avx512(const uint8_t* d_known, const uint8_t* b_par_known, uint8_t* a_par_out, uint8_t* b_dat_out, uint8_t inv_a0, std::size_t bytes, bool stream_par) noexcept;
void clay_r6_shared16_peel_offdiag_tz_avx512(const uint8_t* c_known, const uint8_t* u_peer, uint8_t* dst, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_copy_stream_avx512(uint8_t* dst, const uint8_t* src, std::size_t block_bytes, std::size_t block_count, std::size_t dst_stride, bool stream_out) noexcept;
#endif

#if defined(__x86_64__) || defined(_M_X64)
void clay_r6_xorsym_20mul_10to6_avx512_gfni(const uint8_t* const srcs[10], uint8_t* const dsts[6], std::size_t bytes, bool stream_out) noexcept;
void clay_r6_xorsym_pair_10in_avx512_gfni(const uint8_t* const p_ord[10], uint8_t* out_u, uint8_t* out_v, std::size_t bytes, const ClayR6XorSymPairOrd* desc, bool accumulate, bool stream_out) noexcept;
void clay_r6_matvec_3rows_avx512_gfni(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, std::size_t rows_active, const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_asr_rs_flat24_mt_avx512_gfni(
    const uint8_t* const* srcs, uint8_t* const* dsts, std::size_t bytes) noexcept;
void clay_r6_asr_rs_encode_avx512_gfni(const uint8_t* const* srcs, std::size_t cols, uint8_t* const* dsts, std::size_t rows_out, const uint8_t* G_mat, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_flat_e2_twist_add_avx512_gfni(const uint8_t* d0, const uint8_t* d1, const uint8_t* d2, const uint8_t* base_src, uint8_t* dst, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_flat_e4_twist_add_avx512_gfni(const uint8_t* const* srcs, std::size_t src_count, const uint8_t* base_src, uint8_t* dst, uint8_t c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e2_lincomb_128_avx512_gfni(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3, std::size_t rows_active, const ClayR6E2Coeff* row0, const ClayR6E2Coeff* row1, const ClayR6E2Coeff* row2, const ClayR6E2Coeff* row3, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_e2_inv_z_peel_avx512_gfni(const uint8_t* rhs, const uint8_t* diag0, const uint8_t* diag1, uint8_t* dst, uint8_t g0, uint8_t g1, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e4_inv_u_peel_avx512_gfni(const uint8_t* rhs, const uint8_t* diag_f, uint8_t* dst, uint8_t g_pf, uint8_t inv_c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_couple_tz_avx512_gfni(const uint8_t* sa, const uint8_t* sb, uint8_t* da, uint8_t* db, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_peel_mixed_tz_avx512_gfni(const uint8_t* d_known, const uint8_t* b_par_known, uint8_t* a_par_out, uint8_t* b_dat_out, uint8_t inv_a0, std::size_t bytes, bool stream_par) noexcept;
void clay_r6_shared16_peel_offdiag_tz_avx512_gfni(const uint8_t* c_known, const uint8_t* u_peer, uint8_t* dst, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_copy_stream_avx512_gfni(uint8_t* dst, const uint8_t* src, std::size_t block_bytes, std::size_t block_count, std::size_t dst_stride, bool stream_out) noexcept;
void clay_r6_shared16_pair10_avx512_gfni(const ClayR6Pair10Job* job, std::size_t begin, std::size_t end, bool stream_out) noexcept;
void clay_r6_shared16_rep2_dag_avx512_gfni(const ClayR6Rep2DagJob* job, std::size_t begin, std::size_t end, bool stream_out) noexcept;
void clay_r6_flat64_rep2_pair10_avx512_gfni(const ClayR6FlatRep2Pair10Job* job, std::size_t begin, std::size_t end, bool stream_out) noexcept;
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
void clay_r6_xorsym_20mul_10to6_neon(const uint8_t* const srcs[10], uint8_t* const dsts[6], std::size_t bytes, bool stream_out) noexcept;
void clay_r6_xorsym_pair_10in_neon(const uint8_t* const p_ord[10], uint8_t* out_u, uint8_t* out_v, std::size_t bytes, const ClayR6XorSymPairOrd* desc, bool accumulate, bool stream_out) noexcept;
void clay_r6_matvec_3rows_neon(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, std::size_t rows_active, const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_asr_rs_encode_neon(const uint8_t* const* srcs, std::size_t cols, uint8_t* const* dsts, std::size_t rows_out, const uint8_t* G_mat, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_flat_e2_twist_add_neon(const uint8_t* d0, const uint8_t* d1, const uint8_t* d2, const uint8_t* base_src, uint8_t* dst, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_flat_e4_twist_add_neon(const uint8_t* const* srcs, std::size_t src_count, const uint8_t* base_src, uint8_t* dst, uint8_t c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e2_lincomb_128_neon(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3, std::size_t rows_active, const ClayR6E2Coeff* row0, const ClayR6E2Coeff* row1, const ClayR6E2Coeff* row2, const ClayR6E2Coeff* row3, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_e2_inv_z_peel_neon(const uint8_t* rhs, const uint8_t* diag0, const uint8_t* diag1, uint8_t* dst, uint8_t g0, uint8_t g1, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e4_inv_u_peel_neon(const uint8_t* rhs, const uint8_t* diag_f, uint8_t* dst, uint8_t g_pf, uint8_t inv_c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_couple_tz_neon(const uint8_t* sa, const uint8_t* sb, uint8_t* da, uint8_t* db, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_peel_mixed_tz_neon(const uint8_t* d_known, const uint8_t* b_par_known, uint8_t* a_par_out, uint8_t* b_dat_out, uint8_t inv_a0, std::size_t bytes, bool stream_par) noexcept;
void clay_r6_shared16_peel_offdiag_tz_neon(const uint8_t* c_known, const uint8_t* u_peer, uint8_t* dst, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_copy_stream_neon(uint8_t* dst, const uint8_t* src, std::size_t block_bytes, std::size_t block_count, std::size_t dst_stride, bool stream_out) noexcept;
#endif

#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
void clay_r6_xorsym_20mul_10to6_wasm_simd128(const uint8_t* const srcs[10], uint8_t* const dsts[6], std::size_t bytes, bool stream_out) noexcept;
void clay_r6_xorsym_pair_10in_wasm_simd128(const uint8_t* const p_ord[10], uint8_t* out_u, uint8_t* out_v, std::size_t bytes, const ClayR6XorSymPairOrd* desc, bool accumulate, bool stream_out) noexcept;
void clay_r6_matvec_3rows_wasm_simd128(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, std::size_t rows_active, const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_asr_rs_encode_wasm_simd128(const uint8_t* const* srcs, std::size_t cols, uint8_t* const* dsts, std::size_t rows_out, const uint8_t* G_mat, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_flat_e2_twist_add_wasm_simd128(const uint8_t* d0, const uint8_t* d1, const uint8_t* d2, const uint8_t* base_src, uint8_t* dst, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_flat_e4_twist_add_wasm_simd128(const uint8_t* const* srcs, std::size_t src_count, const uint8_t* base_src, uint8_t* dst, uint8_t c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e2_lincomb_128_wasm_simd128(const uint8_t* const* srcs, std::size_t cols, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3, std::size_t rows_active, const ClayR6E2Coeff* row0, const ClayR6E2Coeff* row1, const ClayR6E2Coeff* row2, const ClayR6E2Coeff* row3, std::size_t bytes, bool accumulate, bool stream_out) noexcept;
void clay_r6_e2_inv_z_peel_wasm_simd128(const uint8_t* rhs, const uint8_t* diag0, const uint8_t* diag1, uint8_t* dst, uint8_t g0, uint8_t g1, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_e4_inv_u_peel_wasm_simd128(const uint8_t* rhs, const uint8_t* diag_f, uint8_t* dst, uint8_t g_pf, uint8_t inv_c0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_couple_tz_wasm_simd128(const uint8_t* sa, const uint8_t* sb, uint8_t* da, uint8_t* db, uint8_t a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_shared16_peel_mixed_tz_wasm_simd128(const uint8_t* d_known, const uint8_t* b_par_known, uint8_t* a_par_out, uint8_t* b_dat_out, uint8_t inv_a0, std::size_t bytes, bool stream_par) noexcept;
void clay_r6_shared16_peel_offdiag_tz_wasm_simd128(const uint8_t* c_known, const uint8_t* u_peer, uint8_t* dst, uint8_t inv_a0, std::size_t bytes, bool stream_out) noexcept;
void clay_r6_copy_stream_wasm_simd128(uint8_t* dst, const uint8_t* src, std::size_t block_bytes, std::size_t block_count, std::size_t dst_stride, bool stream_out) noexcept;
#endif

} // namespace lynx_clay_r6

#endif // LYNX_CLAY_R6_KERNELS_HPP
