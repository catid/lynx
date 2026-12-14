/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_avx512.cpp — Isolated x86-64 AVX-512 (F+BW+VL+DQ) Clay Kernels.
 * Uses strictly AVX-512F/BW/VL/DQ (masked xtime + vpshufb + vpternlogd);
 * 0 GFNI, 0 PCLMUL, 0 VBMI/VBMI2/CD/FMA/F16C, 0 %zmm spills.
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

} // namespace lynx_clay
