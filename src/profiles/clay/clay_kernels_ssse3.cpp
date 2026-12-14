/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_ssse3.cpp — Isolated x86-64 SSSE3 Clay Coupled-Pair Kernels.
 * Uses strictly SSE2 + SSSE3 (pshufb); 0 SSE4.x, 0 PCLMUL, 0 VEX/AVX, 0 EVEX.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include <cstring>
#include <tmmintrin.h>

namespace lynx_clay {

namespace {

inline uint8_t ssse3_gf8_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

inline uint8_t ssse3_xtime_byte(uint8_t x) noexcept {
    const uint8_t hi = static_cast<uint8_t>((x & 0x80u) ? 0x1Bu : 0x00u);
    return static_cast<uint8_t>((x << 1u) ^ hi);
}

inline __m128i ssse3_xtime_vec(__m128i d, __m128i zero, __m128i poly) noexcept {
    const __m128i sh  = _mm_add_epi8(d, d);
    const __m128i msk = _mm_cmpgt_epi8(zero, d);
    return _mm_xor_si128(sh, _mm_and_si128(msk, poly));
}

inline __m128i ssse3_load_lo(uint8_t c) noexcept {
    return _mm_load_si128(
        reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[c]));
}

inline __m128i ssse3_load_hi(uint8_t c) noexcept {
    return _mm_load_si128(
        reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[c]));
}

inline __m128i ssse3_mul_vec(
    __m128i x,
    __m128i lo_tbl,
    __m128i hi_tbl,
    __m128i mask_0f) noexcept {
    const __m128i lo = _mm_and_si128(x, mask_0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo), _mm_shuffle_epi8(hi_tbl, hi));
}

inline void ssse3_scale_one(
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
        const __m128i zero = _mm_setzero_si128();
        const __m128i poly = _mm_set1_epi8(0x1B);
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), ssse3_xtime_vec(vx, zero, poly));
        }
        for (; i < bytes; ++i) {
            out[i] = ssse3_xtime_byte(src[i]);
        }
        return;
    }
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i lo_tbl  = ssse3_load_lo(c);
    const __m128i hi_tbl  = ssse3_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(out + i),
            ssse3_mul_vec(vx, lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < bytes; ++i) {
        out[i] = ssse3_gf8_byte(c, src[i]);
    }
}

} // namespace

LYNX_NOINLINE void clay_couple_pair_ssse3(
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
        for (; bytes - i >= 16u; i += 16u) {
            const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
            const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i), va);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i), vb);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            out_a[i] = va;
            out_b[i] = vb;
        }
        return;
    }
    if (c == 0x01u) {
        if (out_a == b && out_b == a) {
            return;
        }
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
            const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i), vb);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i), va);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            out_a[i] = vb;
            out_b[i] = va;
        }
        return;
    }
    if (c == 0x02u) {
        const __m128i zero = _mm_setzero_si128();
        const __m128i poly = _mm_set1_epi8(0x1B);
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
            const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
            const __m128i u  = ssse3_xtime_vec(_mm_xor_si128(va, vb), zero, poly);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i), _mm_xor_si128(va, u));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i), _mm_xor_si128(vb, u));
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = ssse3_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out_a[i] = static_cast<uint8_t>(va ^ u);
            out_b[i] = static_cast<uint8_t>(vb ^ u);
        }
        return;
    }
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i lo_tbl  = ssse3_load_lo(c);
    const __m128i hi_tbl  = ssse3_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i u  = ssse3_mul_vec(_mm_xor_si128(va, vb), lo_tbl, hi_tbl, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i), _mm_xor_si128(va, u));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i), _mm_xor_si128(vb, u));
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = ssse3_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out_a[i] = static_cast<uint8_t>(va ^ u);
        out_b[i] = static_cast<uint8_t>(vb ^ u);
    }
}

LYNX_NOINLINE void clay_couple_one_ssse3(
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
        const __m128i zero = _mm_setzero_si128();
        const __m128i poly = _mm_set1_epi8(0x1B);
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
            const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
            const __m128i u  = ssse3_xtime_vec(_mm_xor_si128(va, vb), zero, poly);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(va, u));
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = ssse3_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out[i] = static_cast<uint8_t>(va ^ u);
        }
        return;
    }
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i lo_tbl  = ssse3_load_lo(c);
    const __m128i hi_tbl  = ssse3_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i u  = ssse3_mul_vec(_mm_xor_si128(va, vb), lo_tbl, hi_tbl, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(va, u));
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = ssse3_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out[i] = static_cast<uint8_t>(va ^ u);
    }
}

LYNX_NOINLINE void clay_lincomb2_ssse3(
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
        ssse3_scale_one(out, src1, c1, bytes);
        return;
    }
    if (c1 == 0u) {
        ssse3_scale_one(out, src0, c0, bytes);
        return;
    }
    if (c0 == 1u && c1 == 1u) {
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(v0, v1));
        }
        for (; i < bytes; ++i) {
            out[i] = static_cast<uint8_t>(src0[i] ^ src1[i]);
        }
        return;
    }
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i lo0     = ssse3_load_lo(c0);
    const __m128i hi0     = ssse3_load_hi(c0);
    const __m128i lo1     = ssse3_load_lo(c1);
    const __m128i hi1     = ssse3_load_hi(c1);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + i));
        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + i));
        const __m128i p0 = ssse3_mul_vec(x0, lo0, hi0, mask_0f);
        const __m128i p1 = ssse3_mul_vec(x1, lo1, hi1, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(p0, p1));
    }
    for (; i < bytes; ++i) {
        const uint8_t x0 = src0[i];
        const uint8_t x1 = src1[i];
        out[i] = static_cast<uint8_t>(ssse3_gf8_byte(c0, x0) ^ ssse3_gf8_byte(c1, x1));
    }
}

} // namespace lynx_clay
