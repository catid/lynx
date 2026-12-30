/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels.hpp — 7-ISA Fused Coupled-Pair & 2-Way Linear-Combination
 * Kernels for Clay Standard (100) and Clay SHARED16 (101).
 *
 * Pure declarations & POD types (no inline function bodies or templates in
 * headers so -O0 builds emit 0 .text COMDAT groups and 0 WEAK FUNC symbols).
 */

#ifndef LYNX_PROFILES_CLAY_KERNELS_HPP
#define LYNX_PROFILES_CLAY_KERNELS_HPP

#include "lynx/lynx.h"

#include <cstddef>
#include <cstdint>

namespace lynx_clay {

/*
 * Involutory Clay coupled-pair transform T_c over GF(2^8) (RS poly 0x11D):
 *   d     = a ^ b
 *   u     = c * d
 *   out_a = a ^ u
 *   out_b = b ^ u
 *
 * Aliasing contract (identical across all 7 ISAs):
 *   - Supports exact in-place (`out_a == a && out_b == b`) and exact swap
 *     (`out_a == b && out_b == a`) aliasing. Partial non-identical overlap
 *     between outputs and inputs is prohibited (undefined behavior).
 *   - `out_a` and `out_b` MUST be pairwise disjoint (unless `bytes == 0`).
 *   - Arbitrary unaligned pointers and arbitrary byte lengths (incl. 0) supported.
 */
using clay_couple_pair_fn = void (*)(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept;

/*
 * Single-sided Clay coupling primitive over GF(2^8) (RS poly 0x11D):
 *   out = a ^ c * (a ^ b) = (1 ^ c) * a ^ c * b
 *
 * Aliasing contract:
 *   - Exact same-pointer aliasing (`out == a` or `out == b`) is permitted;
 *     partial non-identical overlap between `out` and `a`/`b` is prohibited.
 *   - Arbitrary unaligned pointers and arbitrary byte lengths (incl. 0) supported.
 */
using clay_couple_one_fn = void (*)(
    uint8_t*       out,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept;

/*
 * Single-pass 2-input GF(2^8) linear combination (1.0x output write):
 *   out = c0 * src0 ^ c1 * src1
 *
 * Aliasing & sparse-zero contract:
 *   - Exact same-pointer aliasing (`out == src0` or `out == src1`) is permitted;
 *     partial non-identical overlap between `out` and `src0`/`src1` is prohibited.
 *   - If `c0 == 0`, `src0` is never dereferenced (may be nullptr).
 *   - If `c1 == 0`, `src1` is never dereferenced (may be nullptr).
 *   - Arbitrary unaligned pointers and arbitrary byte lengths (incl. 0) supported.
 */
using clay_lincomb2_fn = void (*)(
    uint8_t*       out,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept;

/*
 * Fused full-group Stage 1 + Stage 2 Clay encoder descriptor (q == 4):
 * processes all alpha/4 fibers of one data group in a single leaf call with
 * zero intermediate fiber_buf memory traffic and interleaved B_P[(z*4+r)*len].
 * Precondition: b_par (alpha * 4 * len bytes) must be disjoint from all
 * active data_ptrs[] / subpkt_ptrs[][], l2p_ptrs[], and plane_map spans.
 */
struct ClayEncodeGroupQ4Args {
    const uint8_t*        data_ptrs[4];
    const uint8_t* const* subpkt_ptrs[4];
    const uint16_t*       l2p_ptrs[4];
    const uint16_t*       plane_map;
    uint8_t*              b_par;
    std::size_t           subpacket_bytes;
    std::size_t           subpkt_off;
    std::size_t           len;
    uint32_t              alpha;
    uint32_t              dim_stride;
    uint8_t               h_grp[4][4];
    uint8_t               h_grp_c[4][4];
    uint8_t               h_grp_c1[4][4];
    uint8_t               slot_perm[4];
    uint8_t               coupling_c;
    uint8_t               real_cnt;
    uint8_t               accumulate;
    uint8_t               reserved0;
    uint32_t              fiber_begin; /* 0 = start at fiber 0 */
    uint32_t              fiber_end;   /* 0 = process through alpha / 4 */
    uint8_t*              tile_scratch; /* Optional >= 3072B 32B/64B-aligned 12x256B scratch */
};

using clay_encode_group_q4_fn = void (*)(const ClayEncodeGroupQ4Args* args) noexcept;

/*
 * Fused full-group Stage 3 Clay parity uncoupler descriptor (q == 4):
 * reads interleaved B_P[(z*4+r)*len] and writes directly into parity_ptrs[0..3].
 * Precondition: parity_ptrs[0..3] must be pairwise disjoint and disjoint from
 * b_par and l2p_ptrs[0..3] over their full accessed spans.
 */
struct ClayUncoupleParityQ4Args {
    uint8_t*        parity_ptrs[4];
    const uint16_t* l2p_ptrs[4];
    const uint8_t*  b_par;
    std::size_t     subpacket_bytes;
    std::size_t     len;
    uint32_t        alpha;
    uint32_t        dim_stride;
    uint8_t         coupling_c;
    uint8_t         use_nt_stores;
    uint8_t         reserved[2]; /* [0] bit0: compact_bp, bit2: defer sfence */
    uint8_t         row_scale[4]; /* {0,0,0,0} or {1,1,1,1} = identity; else pre-uncouple row norm */
    uint32_t        fiber_begin;  /* 0 = start at fiber 0 */
    uint32_t        fiber_end;    /* 0 = process through alpha / 4 */
};

/*
 * Fused same-axis multi-group Stage 1+2 (+ optional Stage 3 uncouple or zero-syndrome
 * verify) descriptor (q == 4): pairs up to 3 groups sharing (alpha, dim_stride, len)
 * in registers / L1d so intermediate b_par traffic drops 32S -> 8S (total 52S -> 28S).
 */
struct ClayEncodeFusedPairQ4Args {
    const ClayEncodeGroupQ4Args*    grps[3];
    uint32_t                        n_grps;
    const ClayUncoupleParityQ4Args* uncouple;
    uint32_t*                       verify_nonzero;
};

using clay_encode_fused_pair_q4_fn = void (*)(const ClayEncodeFusedPairQ4Args* args) noexcept;

using clay_uncouple_parity_q4_fn = void (*)(const ClayUncoupleParityQ4Args* args) noexcept;

/*
 * Batched fused couple_one + 1..4-row GF(2^8) matvec descriptor:
 *   uncouple_mode == 0: write acc[0..n_rows-1] directly to out_ptrs[0..n_rows-1]
 *   uncouple_mode == 1: single-node repair output uncouple (n_rows == 4):
 *                       out[uf] = acc[uf];
 *                       out[j]  = inv_c * acc[j] ^ (peer[j] ? inv_c_c1 * peer[j] : 0)
 *   uncouple_mode == 2: verify-only OR-reduce into *out_nonzero (0 output writes)
 *   uncouple_mode == 3: Stage-2 repair output uncouple from precomputed
 *                       bf[0..3] in single_ptrs[0..3] (n_rows == 4, same formula
 *                       as mode 1, reserved[0] != 0 enables aligned NT stores)
 * Precondition: for modes 0/1/3, active out_ptrs[0..n_rows-1] must be pairwise
 * disjoint and disjoint from all single_ptrs[], pair_a[], pair_b[], peer_ptrs[],
 * weight arrays, and jobs[] over their accessed spans.
 */
struct ClayCoupleMatvecR4Args {
    const uint8_t* const* single_ptrs;
    const uint8_t*        single_w;
    std::size_t           n_single;
    const uint8_t* const* pair_a;
    const uint8_t* const* pair_b;
    const uint8_t*        pair_w;
    std::size_t           n_pair;
    uint8_t*              out_ptrs[4];
    const uint8_t*        peer_ptrs[4];
    uint32_t              n_rows;
    uint8_t               coupling_c;
    uint8_t               uncouple_mode;
    uint8_t               uf_slot;
    uint8_t               inv_c;
    uint8_t               inv_c_c1;
    uint8_t               reserved[3];
    uint32_t*             out_nonzero;
    std::size_t           len;
};

using clay_couple_matvec_r4_batch_fn = void (*)(
    const ClayCoupleMatvecR4Args* jobs,
    std::size_t                   job_count) noexcept;

/*
 * Batched compacted sparse 1..4-row GF(2^8) matvec tile (SHARED16 left_inv):
 *   out_ptrs[r][i] = XOR_{c=0..n_cols-1} col_w[c*4 + r] * col_ptrs[c][i].
 * Precondition: active out_ptrs[0..n_rows-1] must be pairwise disjoint and
 * disjoint from all col_ptrs[0..n_cols-1], col_w, and tiles[] over their spans.
 */
struct ClaySparse4RowTile {
    const uint8_t* const* col_ptrs;
    const uint8_t*        col_w;
    uint8_t*              out_ptrs[4];
    std::size_t           n_cols;
    uint32_t              n_rows;
    uint32_t              reserved;
};

using clay_sparse_matvec_4row_batch_fn = void (*)(
    const ClaySparse4RowTile* tiles,
    std::size_t               tile_count,
    std::size_t               len) noexcept;

struct ClayUncouplePairQ4Args {
    uint8_t*        out0;
    uint8_t*        out1;
    const uint16_t* l2p0;
    const uint16_t* l2p1;
    const uint8_t*  b_par;
    std::size_t     subpacket_bytes;
    std::size_t     len;
    uint32_t        alpha;
    uint32_t        dim_stride;
    uint32_t        fiber_begin; /* 0 = start at fiber 0 */
    uint32_t        fiber_end;   /* 0 = process through alpha / 4 */
    uint8_t         e0;
    uint8_t         e1;
    uint8_t         s0;
    uint8_t         s1;
    uint8_t         coupling_c;
    uint8_t         inv_c1;
    uint8_t         has_kfold;   /* 0 = full 4x4 (5 muls/fiber), 1 = canonical 2-par (13 muls/fiber) */
    uint8_t         reserved0;
    uint8_t         k00;
    uint8_t         k01;
    uint8_t         k10;
    uint8_t         k11;
};

using clay_uncouple_pair_q4_fn = void (*)(const ClayUncouplePairQ4Args* args) noexcept;

struct ClayKernelTable {
    uint32_t                         isa;
    clay_couple_pair_fn              couple_pair;
    clay_couple_one_fn               couple_one;
    clay_lincomb2_fn                 lincomb2;
    clay_encode_group_q4_fn          encode_group_q4;
    clay_uncouple_parity_q4_fn       uncouple_parity_q4;
    clay_uncouple_pair_q4_fn         uncouple_pair_q4;
    clay_encode_fused_pair_q4_fn     encode_fused_pair_q4;
    clay_couple_matvec_r4_batch_fn   couple_matvec_r4_batch;
    clay_sparse_matvec_4row_batch_fn sparse_matvec_4row_batch;
};

/* Strictly baseline runtime dispatcher (src/profiles/clay/clay_kernels_dispatch.cpp). */
const ClayKernelTable& active_clay_kernel_table() noexcept;
const ClayKernelTable* clay_kernel_table_for_isa(lynx_isa_t isa) noexcept;

#define LYNX_DECLARE_CLAY_KERNELS(suffix)                                      \
    void clay_couple_pair_##suffix(                                            \
        uint8_t* out_a, uint8_t* out_b,                                        \
        const uint8_t* a, const uint8_t* b,                                    \
        uint8_t c, std::size_t bytes) noexcept;                                \
    void clay_couple_one_##suffix(                                             \
        uint8_t* out, const uint8_t* a, const uint8_t* b,                      \
        uint8_t c, std::size_t bytes) noexcept;                                \
    void clay_lincomb2_##suffix(                                               \
        uint8_t* out,                                                          \
        const uint8_t* src0, uint8_t c0,                                       \
        const uint8_t* src1, uint8_t c1,                                       \
        std::size_t bytes) noexcept;                                           \
    void clay_encode_group_q4_##suffix(                                        \
        const ClayEncodeGroupQ4Args* args) noexcept;                           \
    void clay_uncouple_parity_q4_##suffix(                                     \
        const ClayUncoupleParityQ4Args* args) noexcept;                        \
    void clay_uncouple_pair_q4_##suffix(                                       \
        const ClayUncouplePairQ4Args* args) noexcept;                          \
    void clay_encode_fused_pair_q4_##suffix(                                   \
        const ClayEncodeFusedPairQ4Args* args) noexcept;                       \
    void clay_couple_matvec_r4_batch_##suffix(                                 \
        const ClayCoupleMatvecR4Args* jobs,                                    \
        std::size_t job_count) noexcept;                                       \
    void clay_sparse_matvec_4row_batch_##suffix(                               \
        const ClaySparse4RowTile* tiles,                                       \
        std::size_t tile_count,                                                \
        std::size_t len) noexcept

LYNX_DECLARE_CLAY_KERNELS(scalar);

#if defined(LYNX_HAS_SSSE3_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(ssse3);
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(avx2);
#endif

#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(avx2_gfni);
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(avx512);
#endif

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(avx512_gfni);
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(neon);
#endif

#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(wasm_simd128);
#endif

#undef LYNX_DECLARE_CLAY_KERNELS

} // namespace lynx_clay

#endif /* LYNX_PROFILES_CLAY_KERNELS_HPP */
