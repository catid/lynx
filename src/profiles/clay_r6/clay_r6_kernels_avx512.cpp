/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_kernels_avx512.cpp — Isolated x86-64 AVX-512 (F+BW+VL) Lynx r = 6 Kernels.
 * Uses strictly AVX-512F/BW/VL (vpshufb + vpternlogd); 0 GFNI, 0 PCLMUL,
 * 0 VBMI/VBMI2/CD/FMA/F16C, 0 %zmm spills, 0 .init_array, 0 COMDATs.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay_r6/clay_r6_kernels.hpp"

#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace lynx_clay_r6 {

namespace {

inline bool avx512_aligned64(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 63u) == 0u;
}

inline __mmask64 avx512_tmask(std::size_t rem) noexcept {
    return static_cast<__mmask64>((UINT64_C(1) << rem) - UINT64_C(1));
}

inline __m512i avx512_lo512(uint8_t c) noexcept {
    return _mm512_broadcast_i32x4(
        _mm_load_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[c])));
}

inline __m512i avx512_hi512(uint8_t c) noexcept {
    return _mm512_broadcast_i32x4(
        _mm_load_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[c])));
}

inline __m512i avx512_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi32(a, b, c, 0x96);
}

inline __m512i avx512_mul512(__m512i x, uint8_t c, __m512i m0f) noexcept {
    if (c == 0u) return _mm512_setzero_si512();
    if (c == 1u) return x;
    const __m512i lo = _mm512_and_si512(x, m0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), m0f);
    return _mm512_xor_si512(
        _mm512_shuffle_epi8(avx512_lo512(c), lo),
        _mm512_shuffle_epi8(avx512_hi512(c), hi));
}

inline __m512i avx512_mul512_tbl(__m512i x, __m512i tlo, __m512i thi, __m512i m0f) noexcept {
    const __m512i lo = _mm512_and_si512(x, m0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), m0f);
    return _mm512_xor_si512(_mm512_shuffle_epi8(tlo, lo), _mm512_shuffle_epi8(thi, hi));
}

inline __m512i avx512_madd512_tbl(__m512i acc, __m512i x, __m512i tlo, __m512i thi, __m512i m0f) noexcept {
    const __m512i lo = _mm512_and_si512(x, m0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), m0f);
    return _mm512_ternarylogic_epi32(
        acc, _mm512_shuffle_epi8(tlo, lo), _mm512_shuffle_epi8(thi, hi), 0x96);
}

inline __m512i avx512_madd512_nib(__m512i acc, __m512i x_lo, __m512i x_hi, __m512i tlo, __m512i thi) noexcept {
    return _mm512_ternarylogic_epi32(
        acc, _mm512_shuffle_epi8(tlo, x_lo), _mm512_shuffle_epi8(thi, x_hi), 0x96);
}

template <bool kStream>
inline void avx512_store64(uint8_t* dst, __m512i v) noexcept {
    if constexpr (kStream) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), v);
    } else {
        _mm512_storeu_si512(dst, v);
    }
}

template <uint8_t kC0, uint8_t kC1, uint8_t kC2>
inline void avx512_madd_col_64(
    const uint8_t (*tbl_lo)[16],
    const uint8_t (*tbl_hi)[16],
    __m512i  x,
    __m512i  m0f,
    __m512i& a,
    __m512i& b,
    __m512i& c) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+r"(tbl_lo), "+r"(tbl_hi));
#endif
    const __m512i x_lo = _mm512_and_si512(x, m0f);
    const __m512i x_hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), m0f);

    const __m512i lo0 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl_lo[kC0])));
    const __m512i hi0 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl_hi[kC0])));
    a = avx512_madd512_nib(a, x_lo, x_hi, lo0, hi0);

    const __m512i lo1 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl_lo[kC1])));
    const __m512i hi1 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl_hi[kC1])));
    if constexpr (kC1 == kC2) {
        const __m512i p = _mm512_xor_si512(_mm512_shuffle_epi8(lo1, x_lo), _mm512_shuffle_epi8(hi1, x_hi));
        b = _mm512_xor_si512(b, p);
        c = _mm512_xor_si512(c, p);
    } else {
        b = avx512_madd512_nib(b, x_lo, x_hi, lo1, hi1);
        const __m512i lo2 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl_lo[kC2])));
        const __m512i hi2 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl_hi[kC2])));
        c = avx512_madd512_nib(c, x_lo, x_hi, lo2, hi2);
    }
}

template <bool kStream>
LYNX_NOINLINE void avx512_xorsym_20mul_no_fence(
    const uint8_t* const srcs[10],
    uint8_t* const       dsts[6],
    std::size_t          bytes) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const auto* tbl_lo = lynx_internal::kGf8Tables.lo;
    const auto* tbl_hi = lynx_internal::kGf8Tables.hi;
    std::size_t i = 0u;

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i y0 = _mm512_loadu_si512(srcs[1] + i);
        __m512i       s0 = _mm512_xor_si512(_mm512_loadu_si512(srcs[0] + i), y0);
        const __m512i y4 = _mm512_loadu_si512(srcs[9] + i);
        const __m512i s4 = _mm512_xor_si512(_mm512_loadu_si512(srcs[8] + i), y4);
        const __m512i y04 = _mm512_xor_si512(y0, y4);
        const __m512i y1 = _mm512_loadu_si512(srcs[3] + i);
        const __m512i s1 = _mm512_xor_si512(_mm512_loadu_si512(srcs[2] + i), y1);
        const __m512i y2 = _mm512_loadu_si512(srcs[5] + i);
        const __m512i s2 = _mm512_xor_si512(_mm512_loadu_si512(srcs[4] + i), y2);
        const __m512i y3 = _mm512_loadu_si512(srcs[7] + i);
        const __m512i s3 = _mm512_xor_si512(_mm512_loadu_si512(srcs[6] + i), y3);

        const __m512i Y = _mm512_xor_si512(avx512_xor3(y0, y1, y2), y3);
        const __m512i W = _mm512_xor_si512(avx512_xor3(s0, s1, s2), s3);
        __m512i a = _mm512_xor_si512(y04, y1);
        __m512i b = _mm512_xor_si512(y04, y2);
        __m512i c = _mm512_xor_si512(y04, y3);

        avx512_madd_col_64< 22u, 104u, 126u>(tbl_lo, tbl_hi, Y,  m0f, a, b, c);
        avx512_madd_col_64<129u, 191u, 191u>(tbl_lo, tbl_hi, s0, m0f, a, b, c);
        s0 = _mm512_xor_si512(s0, s4);
        avx512_madd_col_64<  3u,   5u,   7u>(tbl_lo, tbl_hi, s4, m0f, a, b, c);
        avx512_madd_col_64<175u,  98u,  76u>(tbl_lo, tbl_hi, s1, m0f, a, b, c);
        avx512_madd_col_64<210u,   6u,  85u>(tbl_lo, tbl_hi, s2, m0f, a, b, c);
        avx512_madd_col_64<254u, 223u, 160u>(tbl_lo, tbl_hi, s3, m0f, a, b, c);

        avx512_store64<kStream>(dsts[0] + i, a);
        avx512_store64<kStream>(dsts[2] + i, b);
        avx512_store64<kStream>(dsts[4] + i, c);

        a = avx512_xor3(a, s0, s1);
        b = avx512_xor3(b, s0, s2);
        c = avx512_xor3(c, s0, s3);
        avx512_madd_col_64< 22u, 104u, 126u>(tbl_lo, tbl_hi, W,  m0f, a, b, c);

        avx512_store64<kStream>(dsts[1] + i, a);
        avx512_store64<kStream>(dsts[3] + i, b);
        avx512_store64<kStream>(dsts[5] + i, c);
    }

    if (i < bytes) {
        const __mmask64 m = avx512_tmask(bytes - i);
        const __m512i y0 = _mm512_maskz_loadu_epi8(m, srcs[1] + i);
        __m512i       s0 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, srcs[0] + i), y0);
        const __m512i y4 = _mm512_maskz_loadu_epi8(m, srcs[9] + i);
        const __m512i s4 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, srcs[8] + i), y4);
        const __m512i y04 = _mm512_xor_si512(y0, y4);
        const __m512i y1 = _mm512_maskz_loadu_epi8(m, srcs[3] + i);
        const __m512i s1 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, srcs[2] + i), y1);
        const __m512i y2 = _mm512_maskz_loadu_epi8(m, srcs[5] + i);
        const __m512i s2 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, srcs[4] + i), y2);
        const __m512i y3 = _mm512_maskz_loadu_epi8(m, srcs[7] + i);
        const __m512i s3 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, srcs[6] + i), y3);

        const __m512i Y = _mm512_xor_si512(avx512_xor3(y0, y1, y2), y3);
        const __m512i W = _mm512_xor_si512(avx512_xor3(s0, s1, s2), s3);
        __m512i a = _mm512_xor_si512(y04, y1);
        __m512i b = _mm512_xor_si512(y04, y2);
        __m512i c = _mm512_xor_si512(y04, y3);

        avx512_madd_col_64< 22u, 104u, 126u>(tbl_lo, tbl_hi, Y,  m0f, a, b, c);
        avx512_madd_col_64<129u, 191u, 191u>(tbl_lo, tbl_hi, s0, m0f, a, b, c);
        s0 = _mm512_xor_si512(s0, s4);
        avx512_madd_col_64<  3u,   5u,   7u>(tbl_lo, tbl_hi, s4, m0f, a, b, c);
        avx512_madd_col_64<175u,  98u,  76u>(tbl_lo, tbl_hi, s1, m0f, a, b, c);
        avx512_madd_col_64<210u,   6u,  85u>(tbl_lo, tbl_hi, s2, m0f, a, b, c);
        avx512_madd_col_64<254u, 223u, 160u>(tbl_lo, tbl_hi, s3, m0f, a, b, c);

        _mm512_mask_storeu_epi8(dsts[0] + i, m, a);
        _mm512_mask_storeu_epi8(dsts[2] + i, m, b);
        _mm512_mask_storeu_epi8(dsts[4] + i, m, c);

        a = avx512_xor3(a, s0, s1);
        b = avx512_xor3(b, s0, s2);
        c = avx512_xor3(c, s0, s3);
        avx512_madd_col_64< 22u, 104u, 126u>(tbl_lo, tbl_hi, W,  m0f, a, b, c);

        _mm512_mask_storeu_epi8(dsts[1] + i, m, a);
        _mm512_mask_storeu_epi8(dsts[3] + i, m, b);
        _mm512_mask_storeu_epi8(dsts[5] + i, m, c);
    }
}

template <bool kStream>
LYNX_NOINLINE void avx512_xorsym_pair_impl(
    const uint8_t* const       p_ord[10],
    uint8_t*                   out_u,
    uint8_t*                   out_v,
    std::size_t                bytes,
    const ClayR6XorSymPairOrd* desc,
    bool                       accumulate) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const uint8_t a0 = desc->a_ord[0], a1 = desc->a_ord[1];
    const uint8_t a2 = desc->a_ord[2], a3 = desc->a_ord[3];
    const uint8_t a4 = desc->a_ord[4], lam = desc->lam;

    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i y0 = _mm512_loadu_si512(p_ord[1] + i), s0 = _mm512_xor_si512(_mm512_loadu_si512(p_ord[0] + i), y0);
        const __m512i y1 = _mm512_loadu_si512(p_ord[3] + i), s1 = _mm512_xor_si512(_mm512_loadu_si512(p_ord[2] + i), y1);
        const __m512i y2 = _mm512_loadu_si512(p_ord[5] + i), s2 = _mm512_xor_si512(_mm512_loadu_si512(p_ord[4] + i), y2);
        const __m512i y3 = _mm512_loadu_si512(p_ord[7] + i), s3 = _mm512_xor_si512(_mm512_loadu_si512(p_ord[6] + i), y3);
        const __m512i y4 = _mm512_loadu_si512(p_ord[9] + i), s4 = _mm512_xor_si512(_mm512_loadu_si512(p_ord[8] + i), y4);

        const __m512i Y  = _mm512_xor_si512(avx512_xor3(y1, y2, y3), y4);
        const __m512i W  = _mm512_xor_si512(avx512_xor3(s1, s2, s3), s4);
        const __m512i as = avx512_xor3(
            avx512_xor3(avx512_mul512(s0, a0, m0f), avx512_mul512(s1, a1, m0f), avx512_mul512(s2, a2, m0f)),
            avx512_mul512(s3, a3, m0f), avx512_mul512(s4, a4, m0f));
        __m512i u = avx512_xor3(as, avx512_mul512(Y, lam, m0f), avx512_xor3(y3, y4, y0));
        __m512i v = avx512_xor3(u,  avx512_mul512(W, lam, m0f), avx512_xor3(s3, s4, s0));
        if constexpr (!kStream) {
            if (accumulate) {
                u = _mm512_xor_si512(u, _mm512_loadu_si512(out_u + i));
                v = _mm512_xor_si512(v, _mm512_loadu_si512(out_v + i));
            }
        }
        avx512_store64<kStream>(out_u + i, u);
        avx512_store64<kStream>(out_v + i, v);
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tmask(bytes - i);
        const __m512i y0 = _mm512_maskz_loadu_epi8(m, p_ord[1] + i), s0 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, p_ord[0] + i), y0);
        const __m512i y1 = _mm512_maskz_loadu_epi8(m, p_ord[3] + i), s1 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, p_ord[2] + i), y1);
        const __m512i y2 = _mm512_maskz_loadu_epi8(m, p_ord[5] + i), s2 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, p_ord[4] + i), y2);
        const __m512i y3 = _mm512_maskz_loadu_epi8(m, p_ord[7] + i), s3 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, p_ord[6] + i), y3);
        const __m512i y4 = _mm512_maskz_loadu_epi8(m, p_ord[9] + i), s4 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, p_ord[8] + i), y4);
        const __m512i Y  = _mm512_xor_si512(avx512_xor3(y1, y2, y3), y4);
        const __m512i W  = _mm512_xor_si512(avx512_xor3(s1, s2, s3), s4);
        const __m512i as = avx512_xor3(
            avx512_xor3(avx512_mul512(s0, a0, m0f), avx512_mul512(s1, a1, m0f), avx512_mul512(s2, a2, m0f)),
            avx512_mul512(s3, a3, m0f), avx512_mul512(s4, a4, m0f));
        __m512i u = avx512_xor3(as, avx512_mul512(Y, lam, m0f), avx512_xor3(y3, y4, y0));
        __m512i v = avx512_xor3(u,  avx512_mul512(W, lam, m0f), avx512_xor3(s3, s4, s0));
        if (accumulate) {
            u = _mm512_xor_si512(u, _mm512_maskz_loadu_epi8(m, out_u + i));
            v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(m, out_v + i));
        }
        _mm512_mask_storeu_epi8(out_u + i, m, u);
        _mm512_mask_storeu_epi8(out_v + i, m, v);
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

/*
 * 128 B paired-ZMM (2-Vec) AVX-512 vpshufb matvec with hoisted nibble extraction
 * (3x fewer shift/and uops per column, branchless, <= 17 ZMMs, 0 %zmm spills).
 * Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
 * Correspondence with Jeff Reid <jeffareid@jeffareid.net>
 */
template <bool kStream>
LYNX_NOINLINE void avx512_matvec_3rows_impl(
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
    bool                  accumulate) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    std::size_t i = 0u;
    for (; i + 128u <= bytes; i += 128u) {
        __m512i r00 = accumulate ? _mm512_loadu_si512(dst0 + i)       : _mm512_setzero_si512();
        __m512i r01 = accumulate ? _mm512_loadu_si512(dst0 + i + 64u) : _mm512_setzero_si512();
        __m512i r10 = (accumulate && rows_active >= 2u) ? _mm512_loadu_si512(dst1 + i)       : _mm512_setzero_si512();
        __m512i r11 = (accumulate && rows_active >= 2u) ? _mm512_loadu_si512(dst1 + i + 64u) : _mm512_setzero_si512();
        __m512i r20 = (accumulate && rows_active >= 3u) ? _mm512_loadu_si512(dst2 + i)       : _mm512_setzero_si512();
        __m512i r21 = (accumulate && rows_active >= 3u) ? _mm512_loadu_si512(dst2 + i + 64u) : _mm512_setzero_si512();

        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const __m512i x0 = _mm512_loadu_si512(srcs[c] + i);
            const __m512i x1 = _mm512_loadu_si512(srcs[c] + i + 64u);
            const __m512i x0_lo = _mm512_and_si512(x0, m0f);
            const __m512i x0_hi = _mm512_and_si512(_mm512_srli_epi16(x0, 4), m0f);
            const __m512i x1_lo = _mm512_and_si512(x1, m0f);
            const __m512i x1_hi = _mm512_and_si512(_mm512_srli_epi16(x1, 4), m0f);
            if (k0 != 0u) {
                const __m512i lo0 = avx512_lo512(k0), hi0 = avx512_hi512(k0);
                r00 = avx512_madd512_nib(r00, x0_lo, x0_hi, lo0, hi0);
                r01 = avx512_madd512_nib(r01, x1_lo, x1_hi, lo0, hi0);
            }
            if (rows_active >= 2u && k1 != 0u) {
                const __m512i lo1 = avx512_lo512(k1), hi1 = avx512_hi512(k1);
                r10 = avx512_madd512_nib(r10, x0_lo, x0_hi, lo1, hi1);
                r11 = avx512_madd512_nib(r11, x1_lo, x1_hi, lo1, hi1);
            }
            if (rows_active >= 3u && k2 != 0u) {
                const __m512i lo2 = avx512_lo512(k2), hi2 = avx512_hi512(k2);
                r20 = avx512_madd512_nib(r20, x0_lo, x0_hi, lo2, hi2);
                r21 = avx512_madd512_nib(r21, x1_lo, x1_hi, lo2, hi2);
            }
        }
        avx512_store64<kStream>(dst0 + i,       r00);
        avx512_store64<kStream>(dst0 + i + 64u, r01);
        if (rows_active >= 2u) {
            avx512_store64<kStream>(dst1 + i,       r10);
            avx512_store64<kStream>(dst1 + i + 64u, r11);
        }
        if (rows_active >= 3u) {
            avx512_store64<kStream>(dst2 + i,       r20);
            avx512_store64<kStream>(dst2 + i + 64u, r21);
        }
    }
    for (; i + 64u <= bytes; i += 64u) {
        __m512i r0 = accumulate ? _mm512_loadu_si512(dst0 + i) : _mm512_setzero_si512();
        __m512i r1 = (accumulate && rows_active >= 2u) ? _mm512_loadu_si512(dst1 + i) : _mm512_setzero_si512();
        __m512i r2 = (accumulate && rows_active >= 3u) ? _mm512_loadu_si512(dst2 + i) : _mm512_setzero_si512();
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const __m512i x = _mm512_loadu_si512(srcs[c] + i);
            const __m512i x_lo = _mm512_and_si512(x, m0f);
            const __m512i x_hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), m0f);
            if (k0 != 0u) r0 = avx512_madd512_nib(r0, x_lo, x_hi, avx512_lo512(k0), avx512_hi512(k0));
            if (rows_active >= 2u && k1 != 0u) r1 = avx512_madd512_nib(r1, x_lo, x_hi, avx512_lo512(k1), avx512_hi512(k1));
            if (rows_active >= 3u && k2 != 0u) r2 = avx512_madd512_nib(r2, x_lo, x_hi, avx512_lo512(k2), avx512_hi512(k2));
        }
        avx512_store64<kStream>(dst0 + i, r0);
        if (rows_active >= 2u) avx512_store64<kStream>(dst1 + i, r1);
        if (rows_active >= 3u) avx512_store64<kStream>(dst2 + i, r2);
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tmask(bytes - i);
        __m512i r0 = accumulate ? _mm512_maskz_loadu_epi8(m, dst0 + i) : _mm512_setzero_si512();
        __m512i r1 = (accumulate && rows_active >= 2u) ? _mm512_maskz_loadu_epi8(m, dst1 + i) : _mm512_setzero_si512();
        __m512i r2 = (accumulate && rows_active >= 3u) ? _mm512_maskz_loadu_epi8(m, dst2 + i) : _mm512_setzero_si512();
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const __m512i x = _mm512_maskz_loadu_epi8(m, srcs[c] + i);
            if (k0 != 0u) r0 = _mm512_xor_si512(r0, avx512_mul512(x, k0, m0f));
            if (rows_active >= 2u && k1 != 0u) r1 = _mm512_xor_si512(r1, avx512_mul512(x, k1, m0f));
            if (rows_active >= 3u && k2 != 0u) r2 = _mm512_xor_si512(r2, avx512_mul512(x, k2, m0f));
        }
        _mm512_mask_storeu_epi8(dst0 + i, m, r0);
        if (rows_active >= 2u) _mm512_mask_storeu_epi8(dst1 + i, m, r1);
        if (rows_active >= 3u) _mm512_mask_storeu_epi8(dst2 + i, m, r2);
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

/*
 * 128 B paired-ZMM (2-Vec) AVX-512 vpshufb Augmented Self-Reciprocal RS (ASR-RS, r = 6)
 * 3-constant LFSR with Horner C_5(beta) epilogue (<= 24 ZMMs, 0 %zmm spills).
 * Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
 * Correspondence with Jeff Reid <jeffareid@jeffareid.net>
 */
template <bool kStream, bool kFull6>
LYNX_NOINLINE void avx512_asr_rs_encode_impl(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t* const*       dsts,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i lo1 = avx512_lo512(206u), hi1 = avx512_hi512(206u);
    const __m512i lo2 = avx512_lo512(230u), hi2 = avx512_hi512(230u);
    const __m512i lob = avx512_lo512(8u),   hib = avx512_hi512(8u);

    std::size_t i = 0u;
    for (; i + 128u <= bytes; i += 128u) {
        __m512i p0a = _mm512_setzero_si512(), p0b = _mm512_setzero_si512();
        __m512i p1a = _mm512_setzero_si512(), p1b = _mm512_setzero_si512();
        __m512i p2a = _mm512_setzero_si512(), p2b = _mm512_setzero_si512();
        __m512i p3a = _mm512_setzero_si512(), p3b = _mm512_setzero_si512();
        __m512i p4a = _mm512_setzero_si512(), p4b = _mm512_setzero_si512();
        __m512i aa  = _mm512_setzero_si512(), ab  = _mm512_setzero_si512();

        if (bytes - i > 128u) {
            const bool pf_second = (bytes - i > 192u);
            for (std::size_t c = 0u; c < cols; ++c) {
                const uint8_t* sp = srcs[c];
                if (sp != nullptr) {
                    _mm_prefetch(reinterpret_cast<const char*>(sp + i + 128u), _MM_HINT_T0);
                    if (pf_second) {
                        _mm_prefetch(reinterpret_cast<const char*>(sp + i + 192u), _MM_HINT_T0);
                    }
                }
            }
        }
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t* sp = srcs[c];
            const __m512i da  = (sp != nullptr) ? _mm512_loadu_si512(sp + i) : _mm512_setzero_si512();
            if constexpr (kFull6) {
                const __m512i aal = _mm512_and_si512(aa, m0f);
                const __m512i aah = _mm512_and_si512(_mm512_srli_epi16(aa, 4), m0f);
                aa = avx512_madd512_nib(da, aal, aah, lob, hib);
            }
            {
                const __m512i fa  = _mm512_xor_si512(da, p4a);
                const __m512i fal = _mm512_and_si512(fa, m0f);
                const __m512i fah = _mm512_and_si512(_mm512_srli_epi16(fa, 4), m0f);
                const __m512i t1a = _mm512_xor_si512(_mm512_shuffle_epi8(lo1, fal), _mm512_shuffle_epi8(hi1, fah));
                const __m512i t2a = _mm512_xor_si512(_mm512_shuffle_epi8(lo2, fal), _mm512_shuffle_epi8(hi2, fah));
                p4a = _mm512_xor_si512(p3a, t1a);
                p3a = _mm512_xor_si512(p2a, t2a);
                p2a = _mm512_xor_si512(p1a, t2a);
                p1a = _mm512_xor_si512(p0a, t1a);
                p0a = fa;
            }
            const __m512i db  = (sp != nullptr) ? _mm512_loadu_si512(sp + i + 64u) : _mm512_setzero_si512();
            if constexpr (kFull6) {
                const __m512i abl = _mm512_and_si512(ab, m0f);
                const __m512i abh = _mm512_and_si512(_mm512_srli_epi16(ab, 4), m0f);
                ab = avx512_madd512_nib(db, abl, abh, lob, hib);
            }
            {
                const __m512i fb  = _mm512_xor_si512(db, p4b);
                const __m512i fbl = _mm512_and_si512(fb, m0f);
                const __m512i fbh = _mm512_and_si512(_mm512_srli_epi16(fb, 4), m0f);
                const __m512i t1b = _mm512_xor_si512(_mm512_shuffle_epi8(lo1, fbl), _mm512_shuffle_epi8(hi1, fbh));
                const __m512i t2b = _mm512_xor_si512(_mm512_shuffle_epi8(lo2, fbl), _mm512_shuffle_epi8(hi2, fbh));
                p4b = _mm512_xor_si512(p3b, t1b);
                p3b = _mm512_xor_si512(p2b, t2b);
                p2b = _mm512_xor_si512(p1b, t2b);
                p1b = _mm512_xor_si512(p0b, t1b);
                p0b = fb;
            }
        }
        __m512i p5a = _mm512_setzero_si512(), p5b = _mm512_setzero_si512();
        if constexpr (kFull6) {
            /* Horner evaluation of C_5(beta): reuses pinned lob/hib (0 extra LUT ZMMs). */
            p5a = _mm512_xor_si512(avx512_mul512_tbl(aa,  lob, hib, m0f), p4a);
            p5b = _mm512_xor_si512(avx512_mul512_tbl(ab,  lob, hib, m0f), p4b);
            p5a = _mm512_xor_si512(avx512_mul512_tbl(p5a, lob, hib, m0f), p3a);
            p5b = _mm512_xor_si512(avx512_mul512_tbl(p5b, lob, hib, m0f), p3b);
            p5a = _mm512_xor_si512(avx512_mul512_tbl(p5a, lob, hib, m0f), p2a);
            p5b = _mm512_xor_si512(avx512_mul512_tbl(p5b, lob, hib, m0f), p2b);
            p5a = _mm512_xor_si512(avx512_mul512_tbl(p5a, lob, hib, m0f), p1a);
            p5b = _mm512_xor_si512(avx512_mul512_tbl(p5b, lob, hib, m0f), p1b);
            p5a = _mm512_xor_si512(avx512_mul512_tbl(p5a, lob, hib, m0f), p0a);
            p5b = _mm512_xor_si512(avx512_mul512_tbl(p5b, lob, hib, m0f), p0b);
        }
        if (accumulate) {
            p0a = _mm512_xor_si512(p0a, _mm512_loadu_si512(dsts[0] + i));
            p0b = _mm512_xor_si512(p0b, _mm512_loadu_si512(dsts[0] + i + 64u));
            p1a = _mm512_xor_si512(p1a, _mm512_loadu_si512(dsts[1] + i));
            p1b = _mm512_xor_si512(p1b, _mm512_loadu_si512(dsts[1] + i + 64u));
            p2a = _mm512_xor_si512(p2a, _mm512_loadu_si512(dsts[2] + i));
            p2b = _mm512_xor_si512(p2b, _mm512_loadu_si512(dsts[2] + i + 64u));
            p3a = _mm512_xor_si512(p3a, _mm512_loadu_si512(dsts[3] + i));
            p3b = _mm512_xor_si512(p3b, _mm512_loadu_si512(dsts[3] + i + 64u));
            if constexpr (kFull6) {
                p4a = _mm512_xor_si512(p4a, _mm512_loadu_si512(dsts[4] + i));
                p4b = _mm512_xor_si512(p4b, _mm512_loadu_si512(dsts[4] + i + 64u));
                p5a = _mm512_xor_si512(p5a, _mm512_loadu_si512(dsts[5] + i));
                p5b = _mm512_xor_si512(p5b, _mm512_loadu_si512(dsts[5] + i + 64u));
            }
        }
        avx512_store64<kStream>(dsts[0] + i, p0a); avx512_store64<kStream>(dsts[0] + i + 64u, p0b);
        avx512_store64<kStream>(dsts[1] + i, p1a); avx512_store64<kStream>(dsts[1] + i + 64u, p1b);
        avx512_store64<kStream>(dsts[2] + i, p2a); avx512_store64<kStream>(dsts[2] + i + 64u, p2b);
        avx512_store64<kStream>(dsts[3] + i, p3a); avx512_store64<kStream>(dsts[3] + i + 64u, p3b);
        if constexpr (kFull6) {
            avx512_store64<kStream>(dsts[4] + i, p4a); avx512_store64<kStream>(dsts[4] + i + 64u, p4b);
            avx512_store64<kStream>(dsts[5] + i, p5a); avx512_store64<kStream>(dsts[5] + i + 64u, p5b);
        }
    }
    for (; i + 64u <= bytes; i += 64u) {
        __m512i p0 = _mm512_setzero_si512(), p1 = _mm512_setzero_si512();
        __m512i p2 = _mm512_setzero_si512(), p3 = _mm512_setzero_si512();
        __m512i p4 = _mm512_setzero_si512(), aa = _mm512_setzero_si512();
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t* sp = srcs[c];
            const __m512i d  = (sp != nullptr) ? _mm512_loadu_si512(sp + i) : _mm512_setzero_si512();
            if constexpr (kFull6) aa = _mm512_xor_si512(avx512_mul512_tbl(aa, lob, hib, m0f), d);
            const __m512i f  = _mm512_xor_si512(d, p4);
            const __m512i fl = _mm512_and_si512(f, m0f);
            const __m512i fh = _mm512_and_si512(_mm512_srli_epi16(f, 4), m0f);
            const __m512i t1 = _mm512_xor_si512(_mm512_shuffle_epi8(lo1, fl), _mm512_shuffle_epi8(hi1, fh));
            const __m512i t2 = _mm512_xor_si512(_mm512_shuffle_epi8(lo2, fl), _mm512_shuffle_epi8(hi2, fh));
            p4 = _mm512_xor_si512(p3, t1); p3 = _mm512_xor_si512(p2, t2);
            p2 = _mm512_xor_si512(p1, t2); p1 = _mm512_xor_si512(p0, t1);
            p0 = f;
        }
        __m512i p5 = _mm512_setzero_si512();
        if constexpr (kFull6) {
            p5 = _mm512_xor_si512(avx512_mul512_tbl(aa, lob, hib, m0f), p4);
            p5 = _mm512_xor_si512(avx512_mul512_tbl(p5, lob, hib, m0f), p3);
            p5 = _mm512_xor_si512(avx512_mul512_tbl(p5, lob, hib, m0f), p2);
            p5 = _mm512_xor_si512(avx512_mul512_tbl(p5, lob, hib, m0f), p1);
            p5 = _mm512_xor_si512(avx512_mul512_tbl(p5, lob, hib, m0f), p0);
        }
        if (accumulate) {
            p0 = _mm512_xor_si512(p0, _mm512_loadu_si512(dsts[0] + i));
            p1 = _mm512_xor_si512(p1, _mm512_loadu_si512(dsts[1] + i));
            p2 = _mm512_xor_si512(p2, _mm512_loadu_si512(dsts[2] + i));
            p3 = _mm512_xor_si512(p3, _mm512_loadu_si512(dsts[3] + i));
            if constexpr (kFull6) {
                p4 = _mm512_xor_si512(p4, _mm512_loadu_si512(dsts[4] + i));
                p5 = _mm512_xor_si512(p5, _mm512_loadu_si512(dsts[5] + i));
            }
        }
        avx512_store64<kStream>(dsts[0] + i, p0); avx512_store64<kStream>(dsts[1] + i, p1);
        avx512_store64<kStream>(dsts[2] + i, p2); avx512_store64<kStream>(dsts[3] + i, p3);
        if constexpr (kFull6) {
            avx512_store64<kStream>(dsts[4] + i, p4); avx512_store64<kStream>(dsts[5] + i, p5);
        }
    }
    if (i < bytes) {
        const __mmask64 m = static_cast<__mmask64>((UINT64_C(1) << (bytes - i)) - UINT64_C(1));
        __m512i p0 = _mm512_setzero_si512(), p1 = _mm512_setzero_si512();
        __m512i p2 = _mm512_setzero_si512(), p3 = _mm512_setzero_si512();
        __m512i p4 = _mm512_setzero_si512(), aa = _mm512_setzero_si512();
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t* sp = srcs[c];
            const __m512i d  = (sp != nullptr) ? _mm512_maskz_loadu_epi8(m, sp + i) : _mm512_setzero_si512();
            if constexpr (kFull6) aa = _mm512_xor_si512(avx512_mul512_tbl(aa, lob, hib, m0f), d);
            const __m512i f  = _mm512_xor_si512(d, p4);
            const __m512i fl = _mm512_and_si512(f, m0f);
            const __m512i fh = _mm512_and_si512(_mm512_srli_epi16(f, 4), m0f);
            const __m512i t1 = _mm512_xor_si512(_mm512_shuffle_epi8(lo1, fl), _mm512_shuffle_epi8(hi1, fh));
            const __m512i t2 = _mm512_xor_si512(_mm512_shuffle_epi8(lo2, fl), _mm512_shuffle_epi8(hi2, fh));
            p4 = _mm512_xor_si512(p3, t1); p3 = _mm512_xor_si512(p2, t2);
            p2 = _mm512_xor_si512(p1, t2); p1 = _mm512_xor_si512(p0, t1);
            p0 = f;
        }
        __m512i p5 = _mm512_setzero_si512();
        if constexpr (kFull6) {
            p5 = _mm512_xor_si512(avx512_mul512_tbl(aa, lob, hib, m0f), p4);
            p5 = _mm512_xor_si512(avx512_mul512_tbl(p5, lob, hib, m0f), p3);
            p5 = _mm512_xor_si512(avx512_mul512_tbl(p5, lob, hib, m0f), p2);
            p5 = _mm512_xor_si512(avx512_mul512_tbl(p5, lob, hib, m0f), p1);
            p5 = _mm512_xor_si512(avx512_mul512_tbl(p5, lob, hib, m0f), p0);
        }
        if (accumulate) {
            p0 = _mm512_xor_si512(p0, _mm512_maskz_loadu_epi8(m, dsts[0] + i));
            p1 = _mm512_xor_si512(p1, _mm512_maskz_loadu_epi8(m, dsts[1] + i));
            p2 = _mm512_xor_si512(p2, _mm512_maskz_loadu_epi8(m, dsts[2] + i));
            p3 = _mm512_xor_si512(p3, _mm512_maskz_loadu_epi8(m, dsts[3] + i));
            if constexpr (kFull6) {
                p4 = _mm512_xor_si512(p4, _mm512_maskz_loadu_epi8(m, dsts[4] + i));
                p5 = _mm512_xor_si512(p5, _mm512_maskz_loadu_epi8(m, dsts[5] + i));
            }
        }
        _mm512_mask_storeu_epi8(dsts[0] + i, m, p0); _mm512_mask_storeu_epi8(dsts[1] + i, m, p1);
        _mm512_mask_storeu_epi8(dsts[2] + i, m, p2); _mm512_mask_storeu_epi8(dsts[3] + i, m, p3);
        if constexpr (kFull6) {
            _mm512_mask_storeu_epi8(dsts[4] + i, m, p4); _mm512_mask_storeu_epi8(dsts[5] + i, m, p5);
        }
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void avx512_flat_e2_twist_impl(
    const uint8_t* d0,
    const uint8_t* d1,
    const uint8_t* d2,
    const uint8_t* bp,
    uint8_t*       dst,
    uint8_t        a0,
    std::size_t    bytes) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i tlo = avx512_lo512(a0), thi = avx512_hi512(a0);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        __m512i wl = _mm512_loadu_si512(d0 + blk);
        __m512i wh = _mm512_loadu_si512(d0 + blk + 64u);
        if (d1 != nullptr) {
            wl = _mm512_xor_si512(wl, _mm512_loadu_si512(d1 + blk));
            wh = _mm512_xor_si512(wh, _mm512_loadu_si512(d1 + blk + 64u));
        }
        if (d2 != nullptr) {
            wl = _mm512_xor_si512(wl, _mm512_loadu_si512(d2 + blk));
            wh = _mm512_xor_si512(wh, _mm512_loadu_si512(d2 + blk + 64u));
        }
        const __m512i rl = _mm512_xor_si512(_mm512_loadu_si512(bp + blk), avx512_mul512_tbl(wh, tlo, thi, m0f));
        const __m512i rh = avx512_xor3(_mm512_loadu_si512(bp + blk + 64u), wl, wh);
        avx512_store64<kStream>(dst + blk,       rl);
        avx512_store64<kStream>(dst + blk + 64u, rh);
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void avx512_flat_e4_twist_impl(
    const uint8_t* const* srcs,
    std::size_t           src_count,
    const uint8_t*        bp,
    uint8_t*              dst,
    uint8_t               c0,
    std::size_t           bytes) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i tlo = avx512_lo512(c0), thi = avx512_hi512(c0);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        __m512i x0 = _mm512_setzero_si512(), x1 = _mm512_setzero_si512();
        __m512i x2 = _mm512_setzero_si512(), x3 = _mm512_setzero_si512();
        for (std::size_t s = 0u; s < src_count; ++s) {
            const uint8_t* sp = srcs[s] + blk;
            x0 = _mm512_xor_si512(x0, _mm512_loadu_si512(sp));
            x1 = _mm512_xor_si512(x1, _mm512_loadu_si512(sp + 64u));
            x2 = _mm512_xor_si512(x2, _mm512_loadu_si512(sp + 128u));
            x3 = _mm512_xor_si512(x3, _mm512_loadu_si512(sp + 192u));
        }
        const __m512i r0 = _mm512_xor_si512(_mm512_loadu_si512(bp + blk), avx512_mul512_tbl(x3, tlo, thi, m0f));
        const __m512i r1 = _mm512_xor_si512(_mm512_loadu_si512(bp + blk + 64u), x0);
        const __m512i r2 = avx512_xor3(_mm512_loadu_si512(bp + blk + 128u), x1, x3);
        const __m512i r3 = avx512_xor3(_mm512_loadu_si512(bp + blk + 192u), x2, x3);
        avx512_store64<kStream>(dst + blk,        r0);
        avx512_store64<kStream>(dst + blk + 64u,  r1);
        avx512_store64<kStream>(dst + blk + 128u, r2);
        avx512_store64<kStream>(dst + blk + 192u, r3);
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void avx512_e2_lincomb_impl(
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
    bool                  accumulate) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    auto step_row = [&](const ClayR6E2Coeff cf, __m512i xl, __m512i xh, __m512i xy, __m512i& al, __m512i& ah) noexcept {
        const __m512i p = avx512_mul512(xl, cf.c0, m0f);
        al = avx512_xor3(al, p, avx512_mul512(xh, cf.c1, m0f));
        ah = avx512_xor3(ah, p, avx512_mul512(xy, cf.c2, m0f));
    };
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        __m512i a0l = accumulate ? _mm512_loadu_si512(dst0 + blk)       : _mm512_setzero_si512();
        __m512i a0h = accumulate ? _mm512_loadu_si512(dst0 + blk + 64u) : _mm512_setzero_si512();
        __m512i a1l = (rows_active >= 2u && accumulate) ? _mm512_loadu_si512(dst1 + blk)       : _mm512_setzero_si512();
        __m512i a1h = (rows_active >= 2u && accumulate) ? _mm512_loadu_si512(dst1 + blk + 64u) : _mm512_setzero_si512();
        __m512i a2l = (rows_active >= 3u && accumulate) ? _mm512_loadu_si512(dst2 + blk)       : _mm512_setzero_si512();
        __m512i a2h = (rows_active >= 3u && accumulate) ? _mm512_loadu_si512(dst2 + blk + 64u) : _mm512_setzero_si512();
        __m512i a3l = (rows_active >= 4u && accumulate) ? _mm512_loadu_si512(dst3 + blk)       : _mm512_setzero_si512();
        __m512i a3h = (rows_active >= 4u && accumulate) ? _mm512_loadu_si512(dst3 + blk + 64u) : _mm512_setzero_si512();

        for (std::size_t c = 0u; c < cols; ++c) {
            const ClayR6E2Coeff k0 = row0[c];
            const ClayR6E2Coeff k1 = (rows_active >= 2u) ? row1[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
            const ClayR6E2Coeff k2 = (rows_active >= 3u) ? row2[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
            const ClayR6E2Coeff k3 = (rows_active >= 4u) ? row3[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
            if ((k0.kind | k1.kind | k2.kind | k3.kind) == 0u) continue;
            const __m512i xl = _mm512_loadu_si512(srcs[c] + blk);
            const __m512i xh = _mm512_loadu_si512(srcs[c] + blk + 64u);
            const __m512i xy = _mm512_xor_si512(xl, xh);
            step_row(k0, xl, xh, xy, a0l, a0h);
            if (rows_active >= 2u) step_row(k1, xl, xh, xy, a1l, a1h);
            if (rows_active >= 3u) step_row(k2, xl, xh, xy, a2l, a2h);
            if (rows_active >= 4u) step_row(k3, xl, xh, xy, a3l, a3h);
        }

        avx512_store64<kStream>(dst0 + blk,       a0l);
        avx512_store64<kStream>(dst0 + blk + 64u, a0h);
        if (rows_active >= 2u) {
            avx512_store64<kStream>(dst1 + blk,       a1l);
            avx512_store64<kStream>(dst1 + blk + 64u, a1h);
        }
        if (rows_active >= 3u) {
            avx512_store64<kStream>(dst2 + blk,       a2l);
            avx512_store64<kStream>(dst2 + blk + 64u, a2h);
        }
        if (rows_active >= 4u) {
            avx512_store64<kStream>(dst3 + blk,       a3l);
            avx512_store64<kStream>(dst3 + blk + 64u, a3h);
        }
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void avx512_e2_inv_z_peel_impl(
    const uint8_t* rhs,
    const uint8_t* diag0,
    const uint8_t* diag1,
    uint8_t*       dst,
    uint8_t        g0,
    uint8_t        g1,
    uint8_t        inv_a0,
    std::size_t    bytes) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i tlo = avx512_lo512(inv_a0), thi = avx512_hi512(inv_a0);
    if (diag1 == nullptr) {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i rl = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk),
                                                avx512_mul512(_mm512_loadu_si512(diag0 + blk), g0, m0f));
            const __m512i rh = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk + 64u),
                                                avx512_mul512(_mm512_loadu_si512(diag0 + blk + 64u), g0, m0f));
            const __m512i t  = avx512_mul512_tbl(rl, tlo, thi, m0f);
            avx512_store64<kStream>(dst + blk,       _mm512_xor_si512(t, rh));
            avx512_store64<kStream>(dst + blk + 64u, t);
        }
    } else {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i rl = avx512_xor3(_mm512_loadu_si512(rhs + blk),
                                           avx512_mul512(_mm512_loadu_si512(diag0 + blk), g0, m0f),
                                           avx512_mul512(_mm512_loadu_si512(diag1 + blk), g1, m0f));
            const __m512i rh = avx512_xor3(_mm512_loadu_si512(rhs + blk + 64u),
                                           avx512_mul512(_mm512_loadu_si512(diag0 + blk + 64u), g0, m0f),
                                           avx512_mul512(_mm512_loadu_si512(diag1 + blk + 64u), g1, m0f));
            const __m512i t  = avx512_mul512_tbl(rl, tlo, thi, m0f);
            avx512_store64<kStream>(dst + blk,       _mm512_xor_si512(t, rh));
            avx512_store64<kStream>(dst + blk + 64u, t);
        }
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void avx512_e4_inv_u_peel_impl(
    const uint8_t* rhs,
    const uint8_t* diag_f,
    uint8_t*       dst,
    uint8_t        g_pf,
    uint8_t        inv_c0,
    std::size_t    bytes) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        const __m512i y0 = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk),
                                            avx512_mul512(_mm512_loadu_si512(diag_f + blk), g_pf, m0f));
        const __m512i y1 = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk + 64u),
                                            avx512_mul512(_mm512_loadu_si512(diag_f + blk + 64u), g_pf, m0f));
        const __m512i y2 = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk + 128u),
                                            avx512_mul512(_mm512_loadu_si512(diag_f + blk + 128u), g_pf, m0f));
        const __m512i y3 = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk + 192u),
                                            avx512_mul512(_mm512_loadu_si512(diag_f + blk + 192u), g_pf, m0f));
        const __m512i t0 = avx512_mul512(y0, inv_c0, m0f);
        avx512_store64<kStream>(dst + blk,        y1);
        avx512_store64<kStream>(dst + blk + 64u,  _mm512_xor_si512(y2, t0));
        avx512_store64<kStream>(dst + blk + 128u, _mm512_xor_si512(y3, t0));
        avx512_store64<kStream>(dst + blk + 192u, t0);
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStreamOut>
LYNX_NOINLINE void avx512_couple_tz_no_fence(
    const uint8_t* sa,
    const uint8_t* sb,
    uint8_t*       da,
    uint8_t*       db,
    uint8_t        a0,
    std::size_t    bytes) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i tlo = avx512_lo512(a0), thi = avx512_hi512(a0);
    if (db != nullptr) {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i al = _mm512_loadu_si512(sa + blk);
            const __m512i ah = _mm512_loadu_si512(sa + blk + 64u);
            const __m512i bl = _mm512_loadu_si512(sb + blk);
            const __m512i bh = _mm512_loadu_si512(sb + blk + 64u);
            const __m512i dl = _mm512_xor_si512(al, bl);
            const __m512i dh = _mm512_xor_si512(ah, bh);
            const __m512i tl = avx512_mul512_tbl(dh, tlo, thi, m0f);
            const __m512i th = _mm512_xor_si512(dl, dh);
            avx512_store64<kStreamOut>(da + blk,       _mm512_xor_si512(al, tl));
            avx512_store64<kStreamOut>(da + blk + 64u, _mm512_xor_si512(ah, th));
            avx512_store64<kStreamOut>(db + blk,       _mm512_xor_si512(bl, tl));
            avx512_store64<kStreamOut>(db + blk + 64u, _mm512_xor_si512(bh, th));
        }
    } else {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i al = _mm512_loadu_si512(sa + blk);
            const __m512i ah = _mm512_loadu_si512(sa + blk + 64u);
            const __m512i bl = _mm512_loadu_si512(sb + blk);
            const __m512i bh = _mm512_loadu_si512(sb + blk + 64u);
            const __m512i dl = _mm512_xor_si512(al, bl);
            const __m512i dh = _mm512_xor_si512(ah, bh);
            const __m512i tl = avx512_mul512_tbl(dh, tlo, thi, m0f);
            const __m512i th = _mm512_xor_si512(dl, dh);
            avx512_store64<kStreamOut>(da + blk,       _mm512_xor_si512(al, tl));
            avx512_store64<kStreamOut>(da + blk + 64u, _mm512_xor_si512(ah, th));
        }
    }
}

template <bool kStreamPar>
LYNX_NOINLINE void avx512_peel_mixed_no_fence(
    const uint8_t* d_known,
    const uint8_t* b_par_known,
    uint8_t*       a_par_out,
    uint8_t*       b_dat_out,
    uint8_t        inv_a0,
    std::size_t    bytes) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i tlo = avx512_lo512(inv_a0), thi = avx512_hi512(inv_a0);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        const __m512i dl  = (d_known != nullptr) ? _mm512_loadu_si512(d_known + blk)       : _mm512_setzero_si512();
        const __m512i dh  = (d_known != nullptr) ? _mm512_loadu_si512(d_known + blk + 64u) : _mm512_setzero_si512();
        const __m512i bl  = _mm512_loadu_si512(b_par_known + blk);
        const __m512i bh  = _mm512_loadu_si512(b_par_known + blk + 64u);
        const __m512i ul  = _mm512_xor_si512(bl, dl);
        const __m512i uh  = _mm512_xor_si512(bh, dh);
        const __m512i apl = _mm512_xor_si512(dl, uh);
        const __m512i aph = _mm512_xor_si512(dh, avx512_mul512_tbl(_mm512_xor_si512(ul, uh), tlo, thi, m0f));
        avx512_store64<kStreamPar>(a_par_out + blk,       apl);
        avx512_store64<kStreamPar>(a_par_out + blk + 64u, aph);
        if (b_dat_out != nullptr) {
            _mm512_storeu_si512(b_dat_out + blk,       _mm512_xor_si512(ul, apl));
            _mm512_storeu_si512(b_dat_out + blk + 64u, _mm512_xor_si512(uh, aph));
        }
    }
}

template <bool kStream>
LYNX_NOINLINE void avx512_peel_offdiag_impl(
    const uint8_t* c_known,
    const uint8_t* u_peer,
    uint8_t*       dst,
    uint8_t        inv_a0,
    std::size_t    bytes) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i tlo = avx512_lo512(inv_a0), thi = avx512_hi512(inv_a0);
    if (u_peer != nullptr) {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i pl = _mm512_loadu_si512(u_peer + blk);
            const __m512i ph = _mm512_loadu_si512(u_peer + blk + 64u);
            const __m512i dl = _mm512_xor_si512(_mm512_loadu_si512(c_known + blk),       pl);
            const __m512i dh = _mm512_xor_si512(_mm512_loadu_si512(c_known + blk + 64u), ph);
            const __m512i t  = avx512_mul512_tbl(dl, tlo, thi, m0f);
            avx512_store64<kStream>(dst + blk,       avx512_xor3(pl, t, dh));
            avx512_store64<kStream>(dst + blk + 64u, _mm512_xor_si512(ph, t));
        }
    } else {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i cl = _mm512_loadu_si512(c_known + blk);
            const __m512i ch = _mm512_loadu_si512(c_known + blk + 64u);
            const __m512i t  = avx512_mul512_tbl(cl, tlo, thi, m0f);
            avx512_store64<kStream>(dst + blk,       _mm512_xor_si512(t, ch));
            avx512_store64<kStream>(dst + blk + 64u, t);
        }
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void avx512_copy_stream_impl(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    block_bytes,
    std::size_t    block_count,
    std::size_t    dst_stride) noexcept {
    for (std::size_t b = 0u; b < block_count; ++b) {
        uint8_t* dp = dst + b * dst_stride;
        const uint8_t* sp = src + b * block_bytes;
        std::size_t i = 0u;
        for (; i + 64u <= block_bytes; i += 64u) {
            avx512_store64<kStream>(dp + i, _mm512_loadu_si512(sp + i));
        }
        if (i < block_bytes) {
            const __mmask64 m = avx512_tmask(block_bytes - i);
            _mm512_mask_storeu_epi8(dp + i, m, _mm512_maskz_loadu_epi8(m, sp + i));
        }
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

} // namespace

LYNX_NOINLINE void clay_r6_xorsym_20mul_10to6_avx512(
    const uint8_t* const srcs[10],
    uint8_t* const       dsts[6],
    std::size_t          bytes,
    bool                 stream_out) noexcept {
    bool can_stream = stream_out && (bytes >= 64u);
    if (can_stream) {
        for (uint32_t r = 0u; r < 6u; ++r) {
            if (!avx512_aligned64(dsts[r])) {
                can_stream = false;
                break;
            }
        }
    }
    if (can_stream) {
        avx512_xorsym_20mul_no_fence<true>(srcs, dsts, bytes);
        _mm_sfence();
    } else {
        avx512_xorsym_20mul_no_fence<false>(srcs, dsts, bytes);
    }
}

LYNX_NOINLINE void clay_r6_xorsym_pair_10in_avx512(
    const uint8_t* const       p_ord[10],
    uint8_t*                   out_u,
    uint8_t*                   out_v,
    std::size_t                bytes,
    const ClayR6XorSymPairOrd* desc,
    bool                       accumulate,
    bool                       stream_out) noexcept {
    if (stream_out && !accumulate && (bytes >= 64u) && avx512_aligned64(out_u) && avx512_aligned64(out_v)) {
        avx512_xorsym_pair_impl<true>(p_ord, out_u, out_v, bytes, desc, false);
    } else {
        avx512_xorsym_pair_impl<false>(p_ord, out_u, out_v, bytes, desc, accumulate);
    }
}

LYNX_NOINLINE void clay_r6_matvec_3rows_avx512(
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
    bool                  stream_out) noexcept {
    if (rows_active == 0u || bytes == 0u) return;
    const bool can_stream = stream_out && !accumulate && (bytes >= 64u) &&
                            avx512_aligned64(dst0) &&
                            (rows_active < 2u || avx512_aligned64(dst1)) &&
                            (rows_active < 3u || avx512_aligned64(dst2));
    if (can_stream) {
        avx512_matvec_3rows_impl<true>(srcs, cols, dst0, dst1, dst2, rows_active, c0, c1, c2, bytes, false);
    } else {
        avx512_matvec_3rows_impl<false>(srcs, cols, dst0, dst1, dst2, rows_active, c0, c1, c2, bytes, accumulate);
    }
}

LYNX_NOINLINE void clay_r6_asr_rs_encode_avx512(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t* const*       dsts,
    std::size_t           rows_out,
    const uint8_t*        /*G_mat*/,
    std::size_t           bytes,
    bool                  accumulate,
    bool                  stream_out) noexcept {
    if (rows_out == 0u || bytes == 0u) return;
    bool can_stream = stream_out && !accumulate && (bytes >= 64u);
    if (can_stream && (rows_out == 4u || rows_out == 6u)) {
        for (std::size_t r = 0u; r < rows_out; ++r) {
            if (!avx512_aligned64(dsts[r])) { can_stream = false; break; }
        }
    }
    if (rows_out == 4u) {
        if (can_stream) {
            avx512_asr_rs_encode_impl<true, false>(srcs, cols, dsts, bytes, false);
        } else {
            avx512_asr_rs_encode_impl<false, false>(srcs, cols, dsts, bytes, accumulate);
        }
        return;
    }
    if (rows_out == 6u) {
        if (can_stream) {
            avx512_asr_rs_encode_impl<true, true>(srcs, cols, dsts, bytes, false);
        } else {
            avx512_asr_rs_encode_impl<false, true>(srcs, cols, dsts, bytes, accumulate);
        }
        return;
    }
    clay_r6_asr_rs_encode_scalar(srcs, cols, dsts, rows_out, nullptr, bytes, accumulate, stream_out);
}

LYNX_NOINLINE void clay_r6_flat_e2_twist_add_avx512(
    const uint8_t* d0,
    const uint8_t* d1,
    const uint8_t* d2,
    const uint8_t* base_src,
    uint8_t*       dst,
    uint8_t        a0,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    if (stream_out && (bytes >= 128u) && avx512_aligned64(dst)) {
        avx512_flat_e2_twist_impl<true>(d0, d1, d2, bp, dst, a0, bytes);
    } else {
        avx512_flat_e2_twist_impl<false>(d0, d1, d2, bp, dst, a0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_flat_e4_twist_add_avx512(
    const uint8_t* const* srcs,
    std::size_t           src_count,
    const uint8_t*        base_src,
    uint8_t*              dst,
    uint8_t               c0,
    std::size_t           bytes,
    bool                  stream_out) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    if (stream_out && (bytes >= 256u) && avx512_aligned64(dst)) {
        avx512_flat_e4_twist_impl<true>(srcs, src_count, bp, dst, c0, bytes);
    } else {
        avx512_flat_e4_twist_impl<false>(srcs, src_count, bp, dst, c0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_e2_lincomb_128_avx512(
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
    bool                  stream_out) noexcept {
    if (rows_active == 0u || bytes == 0u) return;
    const std::size_t nr = (rows_active > 4u) ? 4u : rows_active;
    const bool aligned =
        avx512_aligned64(dst0) &&
        (nr < 2u || avx512_aligned64(dst1)) &&
        (nr < 3u || avx512_aligned64(dst2)) &&
        (nr < 4u || avx512_aligned64(dst3));
    if (stream_out && !accumulate && (bytes >= 128u) && aligned) {
        avx512_e2_lincomb_impl<true>(srcs, cols, dst0, dst1, dst2, dst3, nr, row0, row1, row2, row3, bytes, false);
    } else {
        avx512_e2_lincomb_impl<false>(srcs, cols, dst0, dst1, dst2, dst3, nr, row0, row1, row2, row3, bytes, accumulate);
    }
}

LYNX_NOINLINE void clay_r6_e2_inv_z_peel_avx512(
    const uint8_t* rhs,
    const uint8_t* diag0,
    const uint8_t* diag1,
    uint8_t*       dst,
    uint8_t        g0,
    uint8_t        g1,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    if (stream_out && (bytes >= 128u) && avx512_aligned64(dst)) {
        avx512_e2_inv_z_peel_impl<true>(rhs, diag0, diag1, dst, g0, g1, inv_a0, bytes);
    } else {
        avx512_e2_inv_z_peel_impl<false>(rhs, diag0, diag1, dst, g0, g1, inv_a0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_e4_inv_u_peel_avx512(
    const uint8_t* rhs,
    const uint8_t* diag_f,
    uint8_t*       dst,
    uint8_t        g_pf,
    uint8_t        inv_c0,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    if (stream_out && (bytes >= 256u) && avx512_aligned64(dst)) {
        avx512_e4_inv_u_peel_impl<true>(rhs, diag_f, dst, g_pf, inv_c0, bytes);
    } else {
        avx512_e4_inv_u_peel_impl<false>(rhs, diag_f, dst, g_pf, inv_c0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_shared16_couple_tz_avx512(
    const uint8_t* sa,
    const uint8_t* sb,
    uint8_t*       da,
    uint8_t*       db,
    uint8_t        a0,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    const bool can_stream = stream_out && (bytes >= 128u) &&
                            avx512_aligned64(da) && (db == nullptr || avx512_aligned64(db));
    if (can_stream) {
        avx512_couple_tz_no_fence<true>(sa, sb, da, db, a0, bytes);
        _mm_sfence();
    } else {
        avx512_couple_tz_no_fence<false>(sa, sb, da, db, a0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_mixed_tz_avx512(
    const uint8_t* d_known,
    const uint8_t* b_par_known,
    uint8_t*       a_par_out,
    uint8_t*       b_dat_out,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           stream_par) noexcept {
    if (stream_par && (bytes >= 128u) && avx512_aligned64(a_par_out)) {
        avx512_peel_mixed_no_fence<true>(d_known, b_par_known, a_par_out, b_dat_out, inv_a0, bytes);
        _mm_sfence();
    } else {
        avx512_peel_mixed_no_fence<false>(d_known, b_par_known, a_par_out, b_dat_out, inv_a0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_offdiag_tz_avx512(
    const uint8_t* c_known,
    const uint8_t* u_peer,
    uint8_t*       dst,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    if (stream_out && (bytes >= 128u) && avx512_aligned64(dst)) {
        avx512_peel_offdiag_impl<true>(c_known, u_peer, dst, inv_a0, bytes);
    } else {
        avx512_peel_offdiag_impl<false>(c_known, u_peer, dst, inv_a0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_copy_stream_avx512(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    block_bytes,
    std::size_t    block_count,
    std::size_t    dst_stride,
    bool           stream_out) noexcept {
    if (block_bytes == 0u || block_count == 0u) return;
    if (block_count == 1u && dst == src) return;
    const bool aligned = avx512_aligned64(dst) && ((block_count <= 1u) || ((dst_stride & 63u) == 0u));
    if (stream_out && (block_bytes >= 64u) && aligned) {
        avx512_copy_stream_impl<true>(dst, src, block_bytes, block_count, dst_stride);
    } else {
        avx512_copy_stream_impl<false>(dst, src, block_bytes, block_count, dst_stride);
    }
}

} // namespace lynx_clay_r6
