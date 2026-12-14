/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_avx512.cpp — Isolated x86-64 AVX-512 (F+BW+VL) Clay Kernels.
 * Uses strictly AVX-512F/BW/VL (masked xtime + vpshufb + vpternlogd);
 * 0 GFNI, 0 PCLMUL, 0 VBMI/VBMI2/CD/DQ/FMA/F16C, 0 %zmm spills.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include <cstring>
#include <immintrin.h>

namespace lynx_clay {

namespace {

inline __mmask64 avx512_tail_mask(std::size_t rem) noexcept {
    /* Caller guarantees 1 <= rem <= 63. */
    return static_cast<__mmask64>((UINT64_C(1) << rem) - UINT64_C(1));
}

inline __m512i avx512_xtime_vec512(__m512i d, __m512i zero, __m512i poly) noexcept {
    const __m512i   sh  = _mm512_add_epi8(d, d);
    const __mmask64 hi  = _mm512_cmpgt_epi8_mask(zero, d);
    const __m512i   red = _mm512_maskz_mov_epi8(hi, poly);
    return _mm512_xor_si512(sh, red);
}

inline __m512i avx512_load_lo512(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(
        reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[c]));
    return _mm512_broadcast_i32x4(t);
}

inline __m512i avx512_load_hi512(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(
        reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[c]));
    return _mm512_broadcast_i32x4(t);
}

inline __m512i avx512_mul_vec512(
    __m512i x,
    __m512i lo_tbl,
    __m512i hi_tbl,
    __m512i mask_0f) noexcept {
    const __m512i lo = _mm512_and_si512(x, mask_0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    return _mm512_xor_si512(
        _mm512_shuffle_epi8(lo_tbl, lo),
        _mm512_shuffle_epi8(hi_tbl, hi));
}

inline __m512i avx512_muladd_vec512(
    __m512i acc,
    __m512i x,
    __m512i lo_tbl,
    __m512i hi_tbl,
    __m512i mask_0f) noexcept {
    const __m512i lo = _mm512_and_si512(x, mask_0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    return _mm512_ternarylogic_epi32(
        acc,
        _mm512_shuffle_epi8(lo_tbl, lo),
        _mm512_shuffle_epi8(hi_tbl, hi),
        0x96);
}

inline void avx512_scale_one(
    uint8_t*       out,
    const uint8_t* src,
    uint8_t        c,
    std::size_t    bytes) noexcept {
    if (c == 0u) {
        std::memset(out, 0, bytes);
        return;
    }
    if (c == 1u) {
        if (out != src) {
            std::memmove(out, src, bytes);
        }
        return;
    }
    if (c == 0x02u) {
        const __m512i zero = _mm512_setzero_si512();
        const __m512i poly = _mm512_set1_epi8(0x1B);
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i vx = _mm512_loadu_si512(src + i);
            _mm512_storeu_si512(out + i, avx512_xtime_vec512(vx, zero, poly));
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_tail_mask(bytes - i);
            const __m512i   vx = _mm512_maskz_loadu_epi8(m, src + i);
            _mm512_mask_storeu_epi8(out + i, m, avx512_xtime_vec512(vx, zero, poly));
        }
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo_tbl  = avx512_load_lo512(c);
    const __m512i hi_tbl  = avx512_load_hi512(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i vx = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(out + i, avx512_mul_vec512(vx, lo_tbl, hi_tbl, mask_0f));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_tail_mask(bytes - i);
        const __m512i   vx = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(out + i, m, avx512_mul_vec512(vx, lo_tbl, hi_tbl, mask_0f));
    }
}

} // namespace

LYNX_NOINLINE void clay_couple_pair_avx512(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (c == 0x00u) {
        if (out_a == a && out_b == b) {
            return;
        }
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i va = _mm512_loadu_si512(a + i);
            const __m512i vb = _mm512_loadu_si512(b + i);
            _mm512_storeu_si512(out_a + i, va);
            _mm512_storeu_si512(out_b + i, vb);
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_tail_mask(bytes - i);
            const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
            const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
            _mm512_mask_storeu_epi8(out_a + i, m, va);
            _mm512_mask_storeu_epi8(out_b + i, m, vb);
        }
        return;
    }
    if (c == 0x01u) {
        if (out_a == b && out_b == a) {
            return;
        }
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i va = _mm512_loadu_si512(a + i);
            const __m512i vb = _mm512_loadu_si512(b + i);
            _mm512_storeu_si512(out_a + i, vb);
            _mm512_storeu_si512(out_b + i, va);
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_tail_mask(bytes - i);
            const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
            const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
            _mm512_mask_storeu_epi8(out_a + i, m, vb);
            _mm512_mask_storeu_epi8(out_b + i, m, va);
        }
        return;
    }
    if (c == 0x02u) {
        const __m512i zero = _mm512_setzero_si512();
        const __m512i poly = _mm512_set1_epi8(0x1B);
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i va = _mm512_loadu_si512(a + i);
            const __m512i vb = _mm512_loadu_si512(b + i);
            const __m512i u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            _mm512_storeu_si512(out_a + i, _mm512_xor_si512(va, u));
            _mm512_storeu_si512(out_b + i, _mm512_xor_si512(vb, u));
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_tail_mask(bytes - i);
            const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
            const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
            const __m512i   u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            _mm512_mask_storeu_epi8(out_a + i, m, _mm512_xor_si512(va, u));
            _mm512_mask_storeu_epi8(out_b + i, m, _mm512_xor_si512(vb, u));
        }
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo_tbl  = avx512_load_lo512(c);
    const __m512i hi_tbl  = avx512_load_hi512(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        const __m512i u  = avx512_mul_vec512(_mm512_xor_si512(va, vb), lo_tbl, hi_tbl, mask_0f);
        _mm512_storeu_si512(out_a + i, _mm512_xor_si512(va, u));
        _mm512_storeu_si512(out_b + i, _mm512_xor_si512(vb, u));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_tail_mask(bytes - i);
        const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
        const __m512i   u  = avx512_mul_vec512(_mm512_xor_si512(va, vb), lo_tbl, hi_tbl, mask_0f);
        _mm512_mask_storeu_epi8(out_a + i, m, _mm512_xor_si512(va, u));
        _mm512_mask_storeu_epi8(out_b + i, m, _mm512_xor_si512(vb, u));
    }
}

LYNX_NOINLINE void clay_couple_one_avx512(
    uint8_t*       out,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (c == 0x00u) {
        if (out != a) {
            std::memmove(out, a, bytes);
        }
        return;
    }
    if (c == 0x01u) {
        if (out != b) {
            std::memmove(out, b, bytes);
        }
        return;
    }
    if (c == 0x02u) {
        const __m512i zero = _mm512_setzero_si512();
        const __m512i poly = _mm512_set1_epi8(0x1B);
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i va = _mm512_loadu_si512(a + i);
            const __m512i vb = _mm512_loadu_si512(b + i);
            const __m512i u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            _mm512_storeu_si512(out + i, _mm512_xor_si512(va, u));
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_tail_mask(bytes - i);
            const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
            const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
            const __m512i   u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            _mm512_mask_storeu_epi8(out + i, m, _mm512_xor_si512(va, u));
        }
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo_tbl  = avx512_load_lo512(c);
    const __m512i hi_tbl  = avx512_load_hi512(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        const __m512i d  = _mm512_xor_si512(va, vb);
        _mm512_storeu_si512(out + i, avx512_muladd_vec512(va, d, lo_tbl, hi_tbl, mask_0f));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_tail_mask(bytes - i);
        const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
        const __m512i   d  = _mm512_xor_si512(va, vb);
        _mm512_mask_storeu_epi8(out + i, m, avx512_muladd_vec512(va, d, lo_tbl, hi_tbl, mask_0f));
    }
}

LYNX_NOINLINE void clay_lincomb2_avx512(
    uint8_t*       out,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (c0 == 0u) {
        avx512_scale_one(out, src1, c1, bytes);
        return;
    }
    if (c1 == 0u) {
        avx512_scale_one(out, src0, c0, bytes);
        return;
    }
    if (c0 == 1u && c1 == 1u) {
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i v0 = _mm512_loadu_si512(src0 + i);
            const __m512i v1 = _mm512_loadu_si512(src1 + i);
            _mm512_storeu_si512(out + i, _mm512_xor_si512(v0, v1));
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_tail_mask(bytes - i);
            const __m512i   v0 = _mm512_maskz_loadu_epi8(m, src0 + i);
            const __m512i   v1 = _mm512_maskz_loadu_epi8(m, src1 + i);
            _mm512_mask_storeu_epi8(out + i, m, _mm512_xor_si512(v0, v1));
        }
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo0     = avx512_load_lo512(c0);
    const __m512i hi0     = avx512_load_hi512(c0);
    const __m512i lo1     = avx512_load_lo512(c1);
    const __m512i hi1     = avx512_load_hi512(c1);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i x0 = _mm512_loadu_si512(src0 + i);
        const __m512i x1 = _mm512_loadu_si512(src1 + i);
        const __m512i p0 = avx512_mul_vec512(x0, lo0, hi0, mask_0f);
        _mm512_storeu_si512(out + i, avx512_muladd_vec512(p0, x1, lo1, hi1, mask_0f));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_tail_mask(bytes - i);
        const __m512i   x0 = _mm512_maskz_loadu_epi8(m, src0 + i);
        const __m512i   x1 = _mm512_maskz_loadu_epi8(m, src1 + i);
        const __m512i   p0 = avx512_mul_vec512(x0, lo0, hi0, mask_0f);
        _mm512_mask_storeu_epi8(out + i, m, avx512_muladd_vec512(p0, x1, lo1, hi1, mask_0f));
    }
}

namespace {

inline __m512i avx512_load_chunk(const uint8_t* p, std::size_t off, std::size_t mb) noexcept {
    if (mb == 64u) {
        return _mm512_loadu_si512(p + off);
    }
    return _mm512_maskz_loadu_epi8(avx512_tail_mask(mb), p + off);
}

inline void avx512_store_chunk(uint8_t* p, std::size_t off, std::size_t mb, __m512i v) noexcept {
    if (mb == 64u) {
        _mm512_storeu_si512(p + off, v);
    } else {
        _mm512_mask_storeu_epi8(p + off, avx512_tail_mask(mb), v);
    }
}

template <bool kFull64>
inline __m512i avx512_ld_vec(const uint8_t* p, std::size_t off, __mmask64 mask) noexcept {
    if constexpr (kFull64) {
        (void)mask;
        return _mm512_loadu_si512(p + off);
    } else {
        return _mm512_maskz_loadu_epi8(mask, p + off);
    }
}

template <bool kFull64>
inline void avx512_st_vec(uint8_t* p, std::size_t off, __mmask64 mask, __m512i v) noexcept {
    if constexpr (kFull64) {
        (void)mask;
        _mm512_storeu_si512(p + off, v);
    } else {
        _mm512_mask_storeu_epi8(p + off, mask, v);
    }
}

inline __m512i avx512_muladd_nibs(
    __m512i acc,
    __m512i x,
    __m512i x_lo,
    __m512i x_hi,
    uint8_t w) noexcept {
    if (w == 0u) {
        return acc;
    }
    if (w == 1u) {
        return _mm512_xor_si512(acc, x);
    }
    return _mm512_ternarylogic_epi32(
        acc,
        _mm512_shuffle_epi8(avx512_load_lo512(w), x_lo),
        _mm512_shuffle_epi8(avx512_load_hi512(w), x_hi),
        0x96);
}

inline const uint8_t* avx512_resolve_src(
    const ClayEncodeGroupQ4Args* args,
    uint32_t j,
    uint32_t z_sub) noexcept {
    const uint32_t z_orig = (args->plane_map != nullptr)
                                ? static_cast<uint32_t>(args->plane_map[z_sub])
                                : z_sub;
    const uint32_t pslot = static_cast<uint32_t>(args->l2p_ptrs[j][z_orig]);
    if (args->data_ptrs[j] != nullptr) {
        return args->data_ptrs[j] + static_cast<std::size_t>(pslot) * args->subpacket_bytes;
    }
    return args->subpkt_ptrs[j][pslot] + args->subpkt_off;
}

inline void avx512_acc_vec_r4(
    __m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3,
    __m512i x,
    uint8_t w0, uint8_t w1, uint8_t w2, uint8_t w3,
    __m512i mask_0f) noexcept {
    const __m512i x_lo = _mm512_and_si512(x, mask_0f);
    const __m512i x_hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    a0 = avx512_muladd_nibs(a0, x, x_lo, x_hi, w0);
    a1 = avx512_muladd_nibs(a1, x, x_lo, x_hi, w1);
    a2 = avx512_muladd_nibs(a2, x, x_lo, x_hi, w2);
    a3 = avx512_muladd_nibs(a3, x, x_lo, x_hi, w3);
}

/* Branchless dense PSHUFB mul-add for encode_plane_q (exact for all w in 0..255, 0 CFG diamonds -> 0 Clang/GCC ZMM spills!). */
inline __m512i avx512_muladd_nibs_dense(
    __m512i acc,
    __m512i x_lo,
    __m512i x_hi,
    uint8_t w) noexcept {
    return _mm512_ternarylogic_epi32(
        acc,
        _mm512_shuffle_epi8(avx512_load_lo512(w), x_lo),
        _mm512_shuffle_epi8(avx512_load_hi512(w), x_hi),
        0x96);
}

inline void avx512_acc_vec_r4_dense(
    __m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3,
    __m512i x,
    uint8_t w0, uint8_t w1, uint8_t w2, uint8_t w3,
    __m512i mask_0f) noexcept {
    const __m512i x_lo = _mm512_and_si512(x, mask_0f);
    const __m512i x_hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    a0 = avx512_muladd_nibs_dense(a0, x_lo, x_hi, w0);
    a1 = avx512_muladd_nibs_dense(a1, x_lo, x_hi, w1);
    a2 = avx512_muladd_nibs_dense(a2, x_lo, x_hi, w2);
    a3 = avx512_muladd_nibs_dense(a3, x_lo, x_hi, w3);
}

template <bool kFull64, bool kAccum, bool kAllRows>
inline void avx512_encode_plane_q(
    uint8_t*       bp_q,
    std::size_t    len,
    std::size_t    i,
    __mmask64      mask,
    __m512i        v0,
    __m512i        v1,
    __m512i        v2,
    __m512i        v3,
    uint32_t       row_mask,
    const uint8_t  h_grp[4][4],
    __m512i        mask_0f) noexcept {
    const __m512i z = _mm512_setzero_si512();
    if constexpr (kAllRows) {
        (void)row_mask;
        const std::size_t o0 = i, o1 = len + i, o2 = 2u * len + i, o3 = 3u * len + i;
        __m512i a0 = z, a1 = z, a2 = z, a3 = z;
        avx512_acc_vec_r4_dense(a0, a1, a2, a3, v0, h_grp[0][0], h_grp[1][0], h_grp[2][0], h_grp[3][0], mask_0f);
        avx512_acc_vec_r4_dense(a0, a1, a2, a3, v1, h_grp[0][1], h_grp[1][1], h_grp[2][1], h_grp[3][1], mask_0f);
        avx512_acc_vec_r4_dense(a0, a1, a2, a3, v2, h_grp[0][2], h_grp[1][2], h_grp[2][2], h_grp[3][2], mask_0f);
        avx512_acc_vec_r4_dense(a0, a1, a2, a3, v3, h_grp[0][3], h_grp[1][3], h_grp[2][3], h_grp[3][3], mask_0f);
        if constexpr (kAccum) {
            a0 = _mm512_xor_si512(a0, avx512_ld_vec<kFull64>(bp_q, o0, mask));
            a1 = _mm512_xor_si512(a1, avx512_ld_vec<kFull64>(bp_q, o1, mask));
            a2 = _mm512_xor_si512(a2, avx512_ld_vec<kFull64>(bp_q, o2, mask));
            a3 = _mm512_xor_si512(a3, avx512_ld_vec<kFull64>(bp_q, o3, mask));
        }
        avx512_st_vec<kFull64>(bp_q, o0, mask, a0);
        avx512_st_vec<kFull64>(bp_q, o1, mask, a1);
        avx512_st_vec<kFull64>(bp_q, o2, mask, a2);
        avx512_st_vec<kFull64>(bp_q, o3, mask, a3);
        return;
    } else {
        const __m512i v0_lo = _mm512_and_si512(v0, mask_0f);
        const __m512i v0_hi = _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask_0f);
        const __m512i v1_lo = _mm512_and_si512(v1, mask_0f);
        const __m512i v1_hi = _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask_0f);
        const __m512i v2_lo = _mm512_and_si512(v2, mask_0f);
        const __m512i v2_hi = _mm512_and_si512(_mm512_srli_epi16(v2, 4), mask_0f);
        const __m512i v3_lo = _mm512_and_si512(v3, mask_0f);
        const __m512i v3_hi = _mm512_and_si512(_mm512_srli_epi16(v3, 4), mask_0f);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t r = 0u; r < 4u; ++r) {
            const std::size_t roff = static_cast<std::size_t>(r) * len + i;
            if (((row_mask >> r) & 1u) == 0u) {
                if constexpr (!kAccum) {
                    avx512_st_vec<kFull64>(bp_q, roff, mask, z);
                }
                continue;
            }
            __m512i a = kAccum ? avx512_ld_vec<kFull64>(bp_q, roff, mask) : z;
            a = avx512_muladd_nibs_dense(a, v0_lo, v0_hi, h_grp[r][0]);
            a = avx512_muladd_nibs_dense(a, v1_lo, v1_hi, h_grp[r][1]);
            a = avx512_muladd_nibs_dense(a, v2_lo, v2_hi, h_grp[r][2]);
            a = avx512_muladd_nibs_dense(a, v3_lo, v3_hi, h_grp[r][3]);
            avx512_st_vec<kFull64>(bp_q, roff, mask, a);
        }
    }
}

template <bool kC2>
inline void avx512_couple_pair_vecs_t(
    __m512i va,
    __m512i vb,
    __m512i zero,
    __m512i poly,
    __m512i lo_c,
    __m512i hi_c,
    __m512i mask_0f,
    __m512i& out_a,
    __m512i& out_b) noexcept {
    const __m512i d = _mm512_xor_si512(va, vb);
    const __m512i t = [&]() noexcept -> __m512i {
        if constexpr (kC2) {
            (void)lo_c;
            (void)hi_c;
            (void)mask_0f;
            return avx512_xtime_vec512(d, zero, poly);
        } else {
            (void)zero;
            (void)poly;
            return avx512_mul_vec512(d, lo_c, hi_c, mask_0f);
        }
    }();
    out_a = _mm512_xor_si512(va, t);
    out_b = _mm512_xor_si512(vb, t);
}

inline __m512i avx512_couple_one_vec(
    uint8_t c,
    __m512i zero,
    __m512i poly,
    __m512i lo_c,
    __m512i hi_c,
    __m512i mask_0f,
    __m512i va,
    __m512i vb) noexcept {
    const __m512i d = _mm512_xor_si512(va, vb);
    const __m512i t = (c == 0x02u)
                          ? avx512_xtime_vec512(d, zero, poly)
                          : avx512_mul_vec512(d, lo_c, hi_c, mask_0f);
    return _mm512_xor_si512(va, t);
}

/*
 * Register-direct 6-pair couple-once schedule for a 4-node fiber:
 * couples each of the 6 off-diagonal pairs STRICTLY ONCE with peak <= 18 ZMMs
 * and zero internal CFG branches when kAllRows==true (0 %rsp ZMM spills on GCC 13 & Clang 20!).
 */
template <bool kFull64, bool kAccum, bool kC2, bool kAllRows>
inline void avx512_encode_fiber_rc4_step(
    const uint8_t* const in_p[4][4],
    uint8_t* const       bp[4],
    std::size_t          len,
    std::size_t          i,
    __mmask64            mask,
    __m512i              zero,
    __m512i              poly,
    __m512i              lo_c,
    __m512i              hi_c,
    __m512i              mask_0f,
    uint32_t             row_mask,
    const uint8_t        h_grp[4][4]) noexcept {
    const uint32_t eff_mask = kAllRows ? 0x0Fu : row_mask;
    if constexpr (!kAllRows) {
        /* Partial-row dead-row skip path: per-plane schedule keeps live ZMMs <= 14 -> 0 spills on GCC 13 & Clang 20. */
        const uint8_t c_val = kC2 ? 0x02u : 0x03u;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const __m512i v0 = (q == 0u) ? avx512_ld_vec<kFull64>(in_p[0][0], i, mask)
                                         : avx512_couple_one_vec(c_val, zero, poly, lo_c, hi_c, mask_0f,
                                                                 avx512_ld_vec<kFull64>(in_p[q][0], i, mask),
                                                                 avx512_ld_vec<kFull64>(in_p[0][q], i, mask));
            const __m512i v1 = (q == 1u) ? avx512_ld_vec<kFull64>(in_p[1][1], i, mask)
                                         : avx512_couple_one_vec(c_val, zero, poly, lo_c, hi_c, mask_0f,
                                                                 avx512_ld_vec<kFull64>(in_p[q][1], i, mask),
                                                                 avx512_ld_vec<kFull64>(in_p[1][q], i, mask));
            const __m512i v2 = (q == 2u) ? avx512_ld_vec<kFull64>(in_p[2][2], i, mask)
                                         : avx512_couple_one_vec(c_val, zero, poly, lo_c, hi_c, mask_0f,
                                                                 avx512_ld_vec<kFull64>(in_p[q][2], i, mask),
                                                                 avx512_ld_vec<kFull64>(in_p[2][q], i, mask));
            const __m512i v3 = (q == 3u) ? avx512_ld_vec<kFull64>(in_p[3][3], i, mask)
                                         : avx512_couple_one_vec(c_val, zero, poly, lo_c, hi_c, mask_0f,
                                                                 avx512_ld_vec<kFull64>(in_p[q][3], i, mask),
                                                                 avx512_ld_vec<kFull64>(in_p[3][q], i, mask));
            avx512_encode_plane_q<kFull64, kAccum, false>(
                bp[q], len, i, mask, v0, v1, v2, v3, eff_mask, h_grp, mask_0f);
        }
        return;
    }
    __m512i u10, u01, u20, u02, u30, u03;
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[1][0], i, mask), avx512_ld_vec<kFull64>(in_p[0][1], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u10, u01);
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[2][0], i, mask), avx512_ld_vec<kFull64>(in_p[0][2], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u20, u02);
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[3][0], i, mask), avx512_ld_vec<kFull64>(in_p[0][3], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u30, u03);
    avx512_encode_plane_q<kFull64, kAccum, true>(
        bp[0], len, i, mask, avx512_ld_vec<kFull64>(in_p[0][0], i, mask), u01, u02, u03,
        eff_mask, h_grp, mask_0f);

    __m512i u21, u12, u31, u13;
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[2][1], i, mask), avx512_ld_vec<kFull64>(in_p[1][2], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u21, u12);
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[3][1], i, mask), avx512_ld_vec<kFull64>(in_p[1][3], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u31, u13);
    avx512_encode_plane_q<kFull64, kAccum, true>(
        bp[1], len, i, mask, u10, avx512_ld_vec<kFull64>(in_p[1][1], i, mask), u12, u13,
        eff_mask, h_grp, mask_0f);

    __m512i u32, u23;
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[3][2], i, mask), avx512_ld_vec<kFull64>(in_p[2][3], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u32, u23);
    avx512_encode_plane_q<kFull64, kAccum, true>(
        bp[2], len, i, mask, u20, u21, avx512_ld_vec<kFull64>(in_p[2][2], i, mask), u23,
        eff_mask, h_grp, mask_0f);

    avx512_encode_plane_q<kFull64, kAccum, true>(
        bp[3], len, i, mask, u30, u31, u32, avx512_ld_vec<kFull64>(in_p[3][3], i, mask),
        eff_mask, h_grp, mask_0f);
}

template <bool kAccum, bool kC2, bool kAllRows>
LYNX_NOINLINE void avx512_encode_rc4_tail(
    const uint8_t* const in_p[4][4],
    uint8_t* const       bp[4],
    std::size_t          len,
    std::size_t          i,
    uint8_t              c,
    uint32_t             row_mask,
    const uint8_t        h_grp[4][4]) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i poly    = _mm512_set1_epi8(0x1B);
    const __m512i lo_c    = kC2 ? zero : avx512_load_lo512(c);
    const __m512i hi_c    = kC2 ? zero : avx512_load_hi512(c);
    avx512_encode_fiber_rc4_step<false, kAccum, kC2, kAllRows>(
        in_p, bp, len, i, avx512_tail_mask(len - i),
        zero, poly, lo_c, hi_c, mask_0f, row_mask, h_grp);
}

template <bool kAccum, bool kC2, bool kAllRows>
LYNX_NOINLINE void avx512_encode_rc4_loop_impl(
    const uint8_t* const in_p[4][4],
    uint8_t* const       bp[4],
    std::size_t          len,
    uint8_t              c,
    uint32_t             row_mask,
    const uint8_t        h_grp[4][4]) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i poly    = _mm512_set1_epi8(0x1B);
    const __m512i lo_c    = kC2 ? zero : avx512_load_lo512(c);
    const __m512i hi_c    = kC2 ? zero : avx512_load_hi512(c);
    std::size_t i = 0u;
    for (; len - i >= 64u; i += 64u) {
        avx512_encode_fiber_rc4_step<true, kAccum, kC2, kAllRows>(
            in_p, bp, len, i, static_cast<__mmask64>(~0ULL),
            zero, poly, lo_c, hi_c, mask_0f, row_mask, h_grp);
    }
    if (i < len) {
        avx512_encode_rc4_tail<kAccum, kC2, kAllRows>(in_p, bp, len, i, c, row_mask, h_grp);
    }
}

template <bool kAccum>
inline void avx512_encode_rc4_loop(
    const uint8_t* const in_p[4][4],
    uint8_t* const       bp[4],
    std::size_t          len,
    uint8_t              c,
    uint32_t             row_mask,
    const uint8_t        h_grp[4][4]) noexcept {
    if (row_mask == 0x0Fu) {
        if (c == 0x02u) {
            avx512_encode_rc4_loop_impl<kAccum, true, true>(in_p, bp, len, c, row_mask, h_grp);
        } else {
            avx512_encode_rc4_loop_impl<kAccum, false, true>(in_p, bp, len, c, row_mask, h_grp);
        }
    } else {
        if (c == 0x02u) {
            avx512_encode_rc4_loop_impl<kAccum, true, false>(in_p, bp, len, c, row_mask, h_grp);
        } else {
            avx512_encode_rc4_loop_impl<kAccum, false, false>(in_p, bp, len, c, row_mask, h_grp);
        }
    }
}

template <bool kAccum>
LYNX_NOINLINE void avx512_encode_short_loop(
    const ClayEncodeGroupQ4Args* args,
    const uint8_t* const         in_p[4][4],
    uint8_t* const               bp[4],
    uint32_t                     real_cnt,
    std::size_t                  len) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i poly    = _mm512_set1_epi8(0x1B);
    const uint8_t c       = args->coupling_c;
    const __m512i lo_c    = avx512_load_lo512(c);
    const __m512i hi_c    = avx512_load_hi512(c);

    for (std::size_t i = 0u; i < len; i += 64u) {
        const bool      full64 = (len - i >= 64u);
        const __mmask64 mask   = full64 ? static_cast<__mmask64>(~0ULL) : avx512_tail_mask(len - i);
        const std::size_t o0 = i, o1 = len + i, o2 = 2u * len + i, o3 = 3u * len + i;

        for (uint32_t u = 0u; u < 4u; ++u) {
            __m512i a0 = kAccum ? (full64 ? _mm512_loadu_si512(bp[u] + o0) : _mm512_maskz_loadu_epi8(mask, bp[u] + o0)) : zero;
            __m512i a1 = kAccum ? (full64 ? _mm512_loadu_si512(bp[u] + o1) : _mm512_maskz_loadu_epi8(mask, bp[u] + o1)) : zero;
            __m512i a2 = kAccum ? (full64 ? _mm512_loadu_si512(bp[u] + o2) : _mm512_maskz_loadu_epi8(mask, bp[u] + o2)) : zero;
            __m512i a3 = kAccum ? (full64 ? _mm512_loadu_si512(bp[u] + o3) : _mm512_maskz_loadu_epi8(mask, bp[u] + o3)) : zero;

            if (u < real_cnt) {
                for (uint32_t j = 0u; j < real_cnt; ++j) {
                    const __m512i x = (j == u)
                        ? (full64 ? _mm512_loadu_si512(in_p[u][u] + i) : _mm512_maskz_loadu_epi8(mask, in_p[u][u] + i))
                        : avx512_couple_one_vec(c, zero, poly, lo_c, hi_c, mask_0f,
                            full64 ? _mm512_loadu_si512(in_p[u][j] + i) : _mm512_maskz_loadu_epi8(mask, in_p[u][j] + i),
                            full64 ? _mm512_loadu_si512(in_p[j][u] + i) : _mm512_maskz_loadu_epi8(mask, in_p[j][u] + i));
                    avx512_acc_vec_r4(a0, a1, a2, a3, x,
                        args->h_grp[0][j], args->h_grp[1][j], args->h_grp[2][j], args->h_grp[3][j], mask_0f);
                }
                for (uint32_t j = real_cnt; j < 4u; ++j) {
                    const __m512i x = full64 ? _mm512_loadu_si512(in_p[j][u] + i) : _mm512_maskz_loadu_epi8(mask, in_p[j][u] + i);
                    avx512_acc_vec_r4(a0, a1, a2, a3, x,
                        args->h_grp_c[0][j], args->h_grp_c[1][j], args->h_grp_c[2][j], args->h_grp_c[3][j], mask_0f);
                }
            } else {
                for (uint32_t j = 0u; j < real_cnt; ++j) {
                    const __m512i x = full64 ? _mm512_loadu_si512(in_p[u][j] + i) : _mm512_maskz_loadu_epi8(mask, in_p[u][j] + i);
                    avx512_acc_vec_r4(a0, a1, a2, a3, x,
                        args->h_grp_c1[0][j], args->h_grp_c1[1][j], args->h_grp_c1[2][j], args->h_grp_c1[3][j], mask_0f);
                }
            }
            if (full64) {
                _mm512_storeu_si512(bp[u] + o0, a0);
                _mm512_storeu_si512(bp[u] + o1, a1);
                _mm512_storeu_si512(bp[u] + o2, a2);
                _mm512_storeu_si512(bp[u] + o3, a3);
            } else {
                _mm512_mask_storeu_epi8(bp[u] + o0, mask, a0);
                _mm512_mask_storeu_epi8(bp[u] + o1, mask, a1);
                _mm512_mask_storeu_epi8(bp[u] + o2, mask, a2);
                _mm512_mask_storeu_epi8(bp[u] + o3, mask, a3);
            }
        }
    }
}

inline void avx512_emit_mode1_chunk(
    const ClayCoupleMatvecR4Args& job,
    uint32_t j,
    std::size_t i,
    std::size_t mb,
    __m512i av,
    __m512i lo_ic,
    __m512i hi_ic,
    __m512i lo_ic1,
    __m512i hi_ic1,
    __m512i mask_0f) noexcept {
    if (j == job.uf_slot) {
        avx512_store_chunk(job.out_ptrs[j], i, mb, av);
    } else if (job.peer_ptrs[j] != nullptr) {
        const __m512i p0 = avx512_mul_vec512(av, lo_ic, hi_ic, mask_0f);
        const __m512i pv = avx512_load_chunk(job.peer_ptrs[j], i, mb);
        avx512_store_chunk(job.out_ptrs[j], i, mb,
            avx512_muladd_vec512(p0, pv, lo_ic1, hi_ic1, mask_0f));
    } else {
        avx512_store_chunk(job.out_ptrs[j], i, mb,
            avx512_mul_vec512(av, lo_ic, hi_ic, mask_0f));
    }
}

inline void avx512_couple_pair_uncouple(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    std::size_t    len,
    uint8_t        c,
    bool           use_nt,
    __m512i        zero,
    __m512i        poly,
    __m512i        lo_c,
    __m512i        hi_c,
    __m512i        mask_0f) noexcept {
    std::size_t i = 0u;
    if (c == 0x02u) {
        for (; len - i >= 64u; i += 64u) {
            const __m512i va = _mm512_loadu_si512(a + i);
            const __m512i vb = _mm512_loadu_si512(b + i);
            const __m512i u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            const __m512i oa = _mm512_xor_si512(va, u);
            const __m512i ob = _mm512_xor_si512(vb, u);
            if (use_nt) {
                _mm512_stream_si512(reinterpret_cast<__m512i*>(out_a + i), oa);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(out_b + i), ob);
            } else {
                _mm512_storeu_si512(out_a + i, oa);
                _mm512_storeu_si512(out_b + i, ob);
            }
        }
        if (i < len) {
            const __mmask64 m  = avx512_tail_mask(len - i);
            const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
            const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
            const __m512i   u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            _mm512_mask_storeu_epi8(out_a + i, m, _mm512_xor_si512(va, u));
            _mm512_mask_storeu_epi8(out_b + i, m, _mm512_xor_si512(vb, u));
        }
        return;
    }
    for (; len - i >= 64u; i += 64u) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        const __m512i u  = avx512_mul_vec512(_mm512_xor_si512(va, vb), lo_c, hi_c, mask_0f);
        const __m512i oa = _mm512_xor_si512(va, u);
        const __m512i ob = _mm512_xor_si512(vb, u);
        if (use_nt) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(out_a + i), oa);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(out_b + i), ob);
        } else {
            _mm512_storeu_si512(out_a + i, oa);
            _mm512_storeu_si512(out_b + i, ob);
        }
    }
    if (i < len) {
        const __mmask64 m  = avx512_tail_mask(len - i);
        const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
        const __m512i   u  = avx512_mul_vec512(_mm512_xor_si512(va, vb), lo_c, hi_c, mask_0f);
        _mm512_mask_storeu_epi8(out_a + i, m, _mm512_xor_si512(va, u));
        _mm512_mask_storeu_epi8(out_b + i, m, _mm512_xor_si512(vb, u));
    }
}

} // namespace

LYNX_NOINLINE void clay_encode_group_q4_avx512(
    const ClayEncodeGroupQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->real_cnt == 0u || args->real_cnt > 4u ||
        args->alpha < 4u || args->dim_stride == 0u) {
        return;
    }
    const std::size_t len      = args->len;
    const uint32_t    alpha    = args->alpha;
    const uint32_t    s        = args->dim_stride;
    const uint32_t    step     = 4u * s;
    const uint32_t    real_cnt = args->real_cnt;
    const bool        accum    = (args->accumulate != 0u);
    const uint8_t     c        = args->coupling_c;
    const bool        has_perm = ((args->slot_perm[0] | args->slot_perm[1] |
                                   args->slot_perm[2] | args->slot_perm[3]) != 0u);
    const uint32_t    sp0      = (has_perm ? static_cast<uint32_t>(args->slot_perm[0]) : 0u) * s;
    const uint32_t    sp1      = (has_perm ? static_cast<uint32_t>(args->slot_perm[1]) : 1u) * s;
    const uint32_t    sp2      = (has_perm ? static_cast<uint32_t>(args->slot_perm[2]) : 2u) * s;
    const uint32_t    sp3      = (has_perm ? static_cast<uint32_t>(args->slot_perm[3]) : 3u) * s;

    uint32_t row_mask = 0u;
    if (real_cnt == 4u) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            if ((args->h_grp[r][0] | args->h_grp[r][1] | args->h_grp[r][2] | args->h_grp[r][3]) != 0u) {
                row_mask |= (1u << r);
            }
        }
    }

    const uint32_t n_fib  = alpha >> 2u;
    const bool     s_pow2 = ((s & (s - 1u)) == 0u);
    uint32_t       s_sh   = 0u;
    if (s_pow2) {
        uint32_t ts = s;
        while (ts > 1u) { ts >>= 1u; ++s_sh; }
    }
    const uint32_t s_mask    = s - 1u;
    const bool     do_fib_pf = (len <= 64u && n_fib >= 16u);

    for (uint32_t fidx = 0u; fidx < n_fib; ++fidx) {
        if (do_fib_pf && fidx + 8u < n_fib) {
            const uint32_t nf    = fidx + 8u;
            const uint32_t nbase = s_pow2
                ? (((nf >> s_sh) << (s_sh + 2u)) + (nf & s_mask))
                : ((nf / s) * step + (nf % s));
            const uint32_t nz[4] = { nbase + sp0, nbase + sp1, nbase + sp2, nbase + sp3 };
            for (uint32_t j = 0u; j < real_cnt; ++j) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    _mm_prefetch(reinterpret_cast<const char*>(avx512_resolve_src(args, j, nz[u])), _MM_HINT_T0);
                }
            }
        }
        const uint32_t base = s_pow2
            ? (((fidx >> s_sh) << (s_sh + 2u)) + (fidx & s_mask))
            : ((fidx / s) * step + (fidx % s));
        const uint32_t z_f[4] = { base + sp0, base + sp1, base + sp2, base + sp3 };
        const uint8_t* in_p[4][4]{};
        for (uint32_t j = 0u; j < real_cnt; ++j) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                in_p[u][j] = avx512_resolve_src(args, j, z_f[u]);
            }
        }
        uint8_t* const bp[4] = {
            args->b_par + static_cast<std::size_t>(z_f[0]) * 4u * len,
            args->b_par + static_cast<std::size_t>(z_f[1]) * 4u * len,
            args->b_par + static_cast<std::size_t>(z_f[2]) * 4u * len,
            args->b_par + static_cast<std::size_t>(z_f[3]) * 4u * len
        };

        if (real_cnt == 4u) {
            if (accum) {
                avx512_encode_rc4_loop<true>(in_p, bp, len, c, row_mask, args->h_grp);
            } else {
                avx512_encode_rc4_loop<false>(in_p, bp, len, c, row_mask, args->h_grp);
            }
        } else {
            if (accum) {
                avx512_encode_short_loop<true>(args, in_p, bp, real_cnt, len);
            } else {
                avx512_encode_short_loop<false>(args, in_p, bp, real_cnt, len);
            }
        }
    }
}

LYNX_NOINLINE void clay_uncouple_parity_q4_avx512(
    const ClayUncoupleParityQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->alpha < 4u || args->dim_stride == 0u) {
        return;
    }
    const std::size_t len     = args->len;
    const std::size_t sub_b   = args->subpacket_bytes;
    const uint32_t    alpha   = args->alpha;
    const uint32_t    s       = args->dim_stride;
    const uint32_t    step    = 4u * s;
    const uint8_t     c       = args->coupling_c;
    const __m512i     mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i     zero    = _mm512_setzero_si512();
    const __m512i     poly    = _mm512_set1_epi8(0x1B);
    const __m512i     lo_c    = avx512_load_lo512(c);
    const __m512i     hi_c    = avx512_load_hi512(c);
    const bool want_nt = (args->use_nt_stores != 0u) && ((len & 63u) == 0u) && ((sub_b & 63u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(args->parity_ptrs[0]) & 63u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(args->parity_ptrs[1]) & 63u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(args->parity_ptrs[2]) & 63u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(args->parity_ptrs[3]) & 63u) == 0u);
    bool did_nt = false;

    for (uint32_t hi = 0u; hi < alpha; hi += step) {
        for (uint32_t lo = 0u; lo < s; ++lo) {
            const uint32_t z_f[4] = {
                hi + lo,
                hi + lo + s,
                hi + lo + 2u * s,
                hi + lo + 3u * s
            };
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint8_t* dst = args->parity_ptrs[u] +
                    static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
                const uint8_t* src = args->b_par +
                    (static_cast<std::size_t>(z_f[u]) * 4u + u) * len;
                if (want_nt) {
                    did_nt = true;
                    for (std::size_t i = 0u; i < len; i += 64u) {
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_loadu_si512(src + i));
                    }
                } else {
                    std::size_t i = 0u;
                    for (; len - i >= 64u; i += 64u) {
                        _mm512_storeu_si512(dst + i, _mm512_loadu_si512(src + i));
                    }
                    if (i < len) {
                        const __mmask64 m = avx512_tail_mask(len - i);
                        _mm512_mask_storeu_epi8(dst + i, m, _mm512_maskz_loadu_epi8(m, src + i));
                    }
                }
            }
            for (uint32_t u = 1u; u < 4u; ++u) {
                for (uint32_t j = 0u; j < u; ++j) {
                    uint8_t* out1 = args->parity_ptrs[j] +
                        static_cast<std::size_t>(args->l2p_ptrs[j][z_f[u]]) * sub_b;
                    uint8_t* out2 = args->parity_ptrs[u] +
                        static_cast<std::size_t>(args->l2p_ptrs[u][z_f[j]]) * sub_b;
                    const uint8_t* bp1 = args->b_par +
                        (static_cast<std::size_t>(z_f[u]) * 4u + j) * len;
                    const uint8_t* bp2 = args->b_par +
                        (static_cast<std::size_t>(z_f[j]) * 4u + u) * len;
                    if (want_nt) {
                        did_nt = true;
                    }
                    avx512_couple_pair_uncouple(
                        out1, out2, bp1, bp2, len, c, want_nt,
                        zero, poly, lo_c, hi_c, mask_0f);
                }
            }
        }
    }
    if (did_nt) {
        _mm_sfence();
    }
}

LYNX_NOINLINE void clay_couple_matvec_r4_batch_avx512(
    const ClayCoupleMatvecR4Args* jobs,
    std::size_t                   job_count) noexcept {
    if (!jobs || job_count == 0u) {
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i poly    = _mm512_set1_epi8(0x1B);

    for (std::size_t ji = 0u; ji < job_count; ++ji) {
        const ClayCoupleMatvecR4Args& job = jobs[ji];
        const std::size_t len    = job.len;
        const uint32_t    n_rows = job.n_rows;
        if (len == 0u || n_rows == 0u || n_rows > 4u) {
            continue;
        }
        const uint8_t mode = job.uncouple_mode;
        if (mode == 3u && n_rows == 4u) {
            if (len <= 128u && ji + 6u < job_count) {
                const ClayCoupleMatvecR4Args& nj = jobs[ji + 6u];
                if (nj.uncouple_mode == 3u && nj.n_rows == 4u && nj.len > 0u) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        if (j != nj.uf_slot && nj.peer_ptrs[j] != nullptr) {
                            _mm_prefetch(reinterpret_cast<const char*>(nj.peer_ptrs[j]), _MM_HINT_T0);
                        }
                    }
                }
            }
            const __m512i lo_ic  = avx512_load_lo512(job.inv_c);
            const __m512i hi_ic  = avx512_load_hi512(job.inv_c);
            const __m512i lo_ic1 = avx512_load_lo512(job.inv_c_c1);
            const __m512i hi_ic1 = avx512_load_hi512(job.inv_c_c1);
            for (std::size_t i = 0u; i < len; i += 64u) {
                const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
                avx512_emit_mode1_chunk(job, 0u, i, mb, avx512_load_chunk(job.single_ptrs[0], i, mb), lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 1u, i, mb, avx512_load_chunk(job.single_ptrs[1], i, mb), lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 2u, i, mb, avx512_load_chunk(job.single_ptrs[2], i, mb), lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 3u, i, mb, avx512_load_chunk(job.single_ptrs[3], i, mb), lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
            }
            continue;
        }

        const uint8_t c      = job.coupling_c;
        const __m512i lo_c   = avx512_load_lo512(c);
        const __m512i hi_c   = avx512_load_hi512(c);
        const __m512i lo_ic  = (mode == 1u) ? avx512_load_lo512(job.inv_c)    : zero;
        const __m512i hi_ic  = (mode == 1u) ? avx512_load_hi512(job.inv_c)    : zero;
        const __m512i lo_ic1 = (mode == 1u) ? avx512_load_lo512(job.inv_c_c1) : zero;
        const __m512i hi_ic1 = (mode == 1u) ? avx512_load_hi512(job.inv_c_c1) : zero;
        __m512i nz_vec = zero;

        for (std::size_t i = 0u; i < len; i += 64u) {
            const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
            const bool do_pf = (len - i >= 576u);
            __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;

            for (std::size_t k = 0u; k < job.n_single; ++k) {
                if (do_pf) {
                    _mm_prefetch(reinterpret_cast<const char*>(job.single_ptrs[k] + i + 512u), _MM_HINT_T0);
                }
                const __m512i x    = avx512_load_chunk(job.single_ptrs[k], i, mb);
                const __m512i x_lo = _mm512_and_si512(x, mask_0f);
                const __m512i x_hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
                const uint8_t* w   = job.single_w + k * 4u;
                a0 = avx512_muladd_nibs(a0, x, x_lo, x_hi, w[0]);
                if (n_rows > 1u) a1 = avx512_muladd_nibs(a1, x, x_lo, x_hi, w[1]);
                if (n_rows > 2u) a2 = avx512_muladd_nibs(a2, x, x_lo, x_hi, w[2]);
                if (n_rows > 3u) a3 = avx512_muladd_nibs(a3, x, x_lo, x_hi, w[3]);
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                if (do_pf) {
                    _mm_prefetch(reinterpret_cast<const char*>(job.pair_a[k] + i + 512u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(job.pair_b[k] + i + 512u), _MM_HINT_T0);
                }
                const __m512i aa   = avx512_load_chunk(job.pair_a[k], i, mb);
                const __m512i ba   = avx512_load_chunk(job.pair_b[k], i, mb);
                const __m512i d    = _mm512_xor_si512(aa, ba);
                const __m512i t    = (c == 0x02u)
                                         ? avx512_xtime_vec512(d, zero, poly)
                                         : avx512_mul_vec512(d, lo_c, hi_c, mask_0f);
                const __m512i v    = _mm512_xor_si512(aa, t);
                const __m512i v_lo = _mm512_and_si512(v, mask_0f);
                const __m512i v_hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_0f);
                const uint8_t* w   = job.pair_w + k * 4u;
                a0 = avx512_muladd_nibs(a0, v, v_lo, v_hi, w[0]);
                if (n_rows > 1u) a1 = avx512_muladd_nibs(a1, v, v_lo, v_hi, w[1]);
                if (n_rows > 2u) a2 = avx512_muladd_nibs(a2, v, v_lo, v_hi, w[2]);
                if (n_rows > 3u) a3 = avx512_muladd_nibs(a3, v, v_lo, v_hi, w[3]);
            }

            if (mode == 0u) {
                avx512_store_chunk(job.out_ptrs[0], i, mb, a0);
                if (n_rows > 1u) avx512_store_chunk(job.out_ptrs[1], i, mb, a1);
                if (n_rows > 2u) avx512_store_chunk(job.out_ptrs[2], i, mb, a2);
                if (n_rows > 3u) avx512_store_chunk(job.out_ptrs[3], i, mb, a3);
            } else if (mode == 1u) {
                avx512_emit_mode1_chunk(job, 0u, i, mb, a0, lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 1u, i, mb, a1, lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 2u, i, mb, a2, lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 3u, i, mb, a3, lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
            } else {
                const __m512i t0 = _mm512_ternarylogic_epi32(a0, a1, a2, 0xFE);
                nz_vec = _mm512_ternarylogic_epi32(nz_vec, t0, a3, 0xFE);
            }
        }
        if (mode == 2u && _mm512_test_epi64_mask(nz_vec, nz_vec) != 0u) {
            if (job.out_nonzero != nullptr) {
                *job.out_nonzero = 1u;
                return;
            }
        }
    }
}

LYNX_NOINLINE void clay_sparse_matvec_4row_batch_avx512(
    const ClaySparse4RowTile* tiles,
    std::size_t               tile_count,
    std::size_t               len) noexcept {
    if (!tiles || tile_count == 0u || len == 0u) {
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i zero    = _mm512_setzero_si512();

    for (std::size_t ti = 0u; ti < tile_count; ++ti) {
        const ClaySparse4RowTile& t = tiles[ti];
        if (t.n_rows == 0u || t.n_rows > 4u) {
            continue;
        }
        if (t.n_cols == 0u) {
            for (uint32_t r = 0u; r < t.n_rows; ++r) {
                for (std::size_t i = 0u; i < len; i += 64u) {
                    avx512_store_chunk(t.out_ptrs[r], i, (len - i >= 64u) ? 64u : (len - i), zero);
                }
            }
            continue;
        }
        const uint32_t n_rows = t.n_rows;
        for (std::size_t i = 0u; i < len; i += 64u) {
            const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
            __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (std::size_t c = 0u; c < t.n_cols; ++c) {
                const __m512i x    = avx512_load_chunk(t.col_ptrs[c], i, mb);
                const __m512i x_lo = _mm512_and_si512(x, mask_0f);
                const __m512i x_hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
                const uint8_t* w   = t.col_w + c * 4u;
                a0 = avx512_muladd_nibs(a0, x, x_lo, x_hi, w[0]);
                if (n_rows > 1u) a1 = avx512_muladd_nibs(a1, x, x_lo, x_hi, w[1]);
                if (n_rows > 2u) a2 = avx512_muladd_nibs(a2, x, x_lo, x_hi, w[2]);
                if (n_rows > 3u) a3 = avx512_muladd_nibs(a3, x, x_lo, x_hi, w[3]);
            }
            avx512_store_chunk(t.out_ptrs[0], i, mb, a0);
            if (n_rows > 1u) avx512_store_chunk(t.out_ptrs[1], i, mb, a1);
            if (n_rows > 2u) avx512_store_chunk(t.out_ptrs[2], i, mb, a2);
            if (n_rows > 3u) avx512_store_chunk(t.out_ptrs[3], i, mb, a3);
        }
    }
}

} // namespace lynx_clay
