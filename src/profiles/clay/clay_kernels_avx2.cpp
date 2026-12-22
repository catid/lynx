#if defined(__x86_64__) || defined(_M_X64)
/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_avx2.cpp — Isolated x86-64 AVX2 Clay Coupled-Pair Kernels.
 * Uses strictly AVX2 (vpshufb + fast xtime); 0 GFNI, 0 PCLMUL, 0 FMA, 0 EVEX.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sse4.1,sse4.2,avx,avx2"))), apply_to=function)
#endif

namespace lynx_clay {

namespace {

inline uint8_t avx2_gf8_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

inline uint8_t avx2_xtime_byte(uint8_t x) noexcept {
    const uint8_t hi = static_cast<uint8_t>((x & 0x80u) ? 0x1Du : 0x00u);
    return static_cast<uint8_t>((x << 1u) ^ hi);
}

inline __m256i avx2_xtime_vec256(__m256i d, __m256i zero, __m256i poly) noexcept {
    const __m256i sh  = _mm256_add_epi8(d, d);
    const __m256i msk = _mm256_cmpgt_epi8(zero, d);
    return _mm256_xor_si256(sh, _mm256_and_si256(msk, poly));
}

inline __m256i avx2_load_lo256(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(
        reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[c]));
    return _mm256_broadcastsi128_si256(t);
}

inline __m256i avx2_load_hi256(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(
        reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[c]));
    return _mm256_broadcastsi128_si256(t);
}

inline __m256i avx2_mul_vec256(
    __m256i x,
    __m256i lo_tbl,
    __m256i hi_tbl,
    __m256i mask_0f) noexcept {
    const __m256i lo = _mm256_and_si256(x, mask_0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
    return _mm256_xor_si256(
        _mm256_shuffle_epi8(lo_tbl, lo),
        _mm256_shuffle_epi8(hi_tbl, hi));
}

inline void avx2_scale_one(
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
        const __m256i zero = _mm256_setzero_si256();
        const __m256i poly = _mm256_set1_epi8(0x1D);
        std::size_t i = 0u;
        for (; bytes - i >= 32u; i += 32u) {
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(out + i),
                avx2_xtime_vec256(vx, zero, poly));
        }
        for (; i < bytes; ++i) {
            out[i] = avx2_xtime_byte(src[i]);
        }
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo_tbl  = avx2_load_lo256(c);
    const __m256i hi_tbl  = avx2_load_hi256(c);
    std::size_t i = 0u;
    for (; bytes - i >= 32u; i += 32u) {
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(out + i),
            avx2_mul_vec256(vx, lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < bytes; ++i) {
        out[i] = avx2_gf8_byte(c, src[i]);
    }
}

} // namespace

LYNX_NOINLINE void clay_couple_pair_avx2(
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
        for (; bytes - i >= 32u; i += 32u) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i), va);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i), vb);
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
        for (; bytes - i >= 32u; i += 32u) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i), vb);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i), va);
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
        const __m256i zero = _mm256_setzero_si256();
        const __m256i poly = _mm256_set1_epi8(0x1D);
        std::size_t i = 0u;
        for (; bytes - i >= 32u; i += 32u) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i u  = avx2_xtime_vec256(_mm256_xor_si256(va, vb), zero, poly);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i), _mm256_xor_si256(va, u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i), _mm256_xor_si256(vb, u));
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = avx2_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out_a[i] = static_cast<uint8_t>(va ^ u);
            out_b[i] = static_cast<uint8_t>(vb ^ u);
        }
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo_tbl  = avx2_load_lo256(c);
    const __m256i hi_tbl  = avx2_load_hi256(c);
    std::size_t i = 0u;
    for (; bytes - i >= 32u; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i u  = avx2_mul_vec256(_mm256_xor_si256(va, vb), lo_tbl, hi_tbl, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i), _mm256_xor_si256(va, u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i), _mm256_xor_si256(vb, u));
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = avx2_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out_a[i] = static_cast<uint8_t>(va ^ u);
        out_b[i] = static_cast<uint8_t>(vb ^ u);
    }
}

LYNX_NOINLINE void clay_couple_one_avx2(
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
        const __m256i zero = _mm256_setzero_si256();
        const __m256i poly = _mm256_set1_epi8(0x1D);
        std::size_t i = 0u;
        for (; bytes - i >= 32u; i += 32u) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i u  = avx2_xtime_vec256(_mm256_xor_si256(va, vb), zero, poly);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(va, u));
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = avx2_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out[i] = static_cast<uint8_t>(va ^ u);
        }
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo_tbl  = avx2_load_lo256(c);
    const __m256i hi_tbl  = avx2_load_hi256(c);
    std::size_t i = 0u;
    for (; bytes - i >= 32u; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i u  = avx2_mul_vec256(_mm256_xor_si256(va, vb), lo_tbl, hi_tbl, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(va, u));
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = avx2_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out[i] = static_cast<uint8_t>(va ^ u);
    }
}

LYNX_NOINLINE void clay_lincomb2_avx2(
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
        avx2_scale_one(out, src1, c1, bytes);
        return;
    }
    if (c1 == 0u) {
        avx2_scale_one(out, src0, c0, bytes);
        return;
    }
    if (c0 == 1u && c1 == 1u) {
        std::size_t i = 0u;
        for (; bytes - i >= 32u; i += 32u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(v0, v1));
        }
        for (; i < bytes; ++i) {
            out[i] = static_cast<uint8_t>(src0[i] ^ src1[i]);
        }
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo0     = avx2_load_lo256(c0);
    const __m256i hi0     = avx2_load_hi256(c0);
    const __m256i lo1     = avx2_load_lo256(c1);
    const __m256i hi1     = avx2_load_hi256(c1);
    std::size_t i = 0u;
    for (; bytes - i >= 32u; i += 32u) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i));
        const __m256i p0 = avx2_mul_vec256(x0, lo0, hi0, mask_0f);
        const __m256i p1 = avx2_mul_vec256(x1, lo1, hi1, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(p0, p1));
    }
    for (; i < bytes; ++i) {
        const uint8_t x0 = src0[i];
        const uint8_t x1 = src1[i];
        out[i] = static_cast<uint8_t>(avx2_gf8_byte(c0, x0) ^ avx2_gf8_byte(c1, x1));
    }
}

namespace {

constexpr std::size_t kAvx2TileBytes = 256u;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline void avx2_couple_pair_tile(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    std::size_t    tb,
    uint8_t        c,
    __m256i        lo_c,
    __m256i        hi_c,
    __m256i        mask_0f) noexcept {
    std::size_t i = 0u;
    if (c == 0x02u) {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i poly = _mm256_set1_epi8(0x1D);
        for (; tb - i >= 64u; i += 64u) {
            const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u));
            const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u));
            const __m256i t0  = avx2_xtime_vec256(_mm256_xor_si256(va0, vb0), zero, poly);
            const __m256i t1  = avx2_xtime_vec256(_mm256_xor_si256(va1, vb1), zero, poly);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i), _mm256_xor_si256(va0, t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i), _mm256_xor_si256(vb0, t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i + 32u), _mm256_xor_si256(va1, t1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i + 32u), _mm256_xor_si256(vb1, t1));
        }
        for (; tb - i >= 32u; i += 32u) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i t  = avx2_xtime_vec256(_mm256_xor_si256(va, vb), zero, poly);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i), _mm256_xor_si256(va, t));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i), _mm256_xor_si256(vb, t));
        }
        if (tb - i >= 16u) {
            const __m128i z128 = _mm_setzero_si128();
            const __m128i p128 = _mm_set1_epi8(0x1D);
            const __m128i va   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
            const __m128i vb   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
            const __m128i d128 = _mm_xor_si128(va, vb);
            const __m128i t128 = _mm_xor_si128(_mm_add_epi8(d128, d128), _mm_and_si128(_mm_cmpgt_epi8(z128, d128), p128));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i), _mm_xor_si128(va, t128));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i), _mm_xor_si128(vb, t128));
            i += 16u;
        }
        for (; i < tb; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t t  = avx2_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out_a[i] = static_cast<uint8_t>(va ^ t);
            out_b[i] = static_cast<uint8_t>(vb ^ t);
        }
        return;
    }
    for (; tb - i >= 64u; i += 64u) {
        const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u));
        const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u));
        const __m256i t0  = avx2_mul_vec256(_mm256_xor_si256(va0, vb0), lo_c, hi_c, mask_0f);
        const __m256i t1  = avx2_mul_vec256(_mm256_xor_si256(va1, vb1), lo_c, hi_c, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i), _mm256_xor_si256(va0, t0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i), _mm256_xor_si256(vb0, t0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i + 32u), _mm256_xor_si256(va1, t1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i + 32u), _mm256_xor_si256(vb1, t1));
    }
    for (; tb - i >= 32u; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i t  = avx2_mul_vec256(_mm256_xor_si256(va, vb), lo_c, hi_c, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i), _mm256_xor_si256(va, t));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i), _mm256_xor_si256(vb, t));
    }
    if (tb - i >= 16u) {
        const __m128i m128  = _mm_set1_epi8(0x0F);
        const __m128i lc128 = _mm256_castsi256_si128(lo_c);
        const __m128i hc128 = _mm256_castsi256_si128(hi_c);
        const __m128i va    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i d128  = _mm_xor_si128(va, vb);
        const __m128i t128  = _mm_xor_si128(
            _mm_shuffle_epi8(lc128, _mm_and_si128(d128, m128)),
            _mm_shuffle_epi8(hc128, _mm_and_si128(_mm_srli_epi16(d128, 4), m128)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i), _mm_xor_si128(va, t128));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i), _mm_xor_si128(vb, t128));
        i += 16u;
    }
    for (; i < tb; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t t  = avx2_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out_a[i] = static_cast<uint8_t>(va ^ t);
        out_b[i] = static_cast<uint8_t>(vb ^ t);
    }
}

template <bool kFirst>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline void avx2_acc1_tile_tbl(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        w,
    __m256i        lo,
    __m256i        hi,
    std::size_t    tb,
    __m256i        mask_0f) noexcept {
    if (w == 0u) {
        if constexpr (kFirst) {
            const __m256i z = _mm256_setzero_si256();
            std::size_t i = 0u;
            for (; tb - i >= 32u; i += 32u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), z);
            }
            for (; i < tb; ++i) {
                dst[i] = 0u;
            }
        }
        return;
    }
    if (w == 1u) {
        if constexpr (kFirst) {
            std::size_t i = 0u;
            for (; tb - i >= 32u; i += 32u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
            }
            for (; i < tb; ++i) {
                dst[i] = src[i];
            }
        } else {
            std::size_t i = 0u;
            for (; tb - i >= 64u; i += 64u) {
                const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d0, x0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(d1, x1));
            }
            for (; tb - i >= 32u; i += 32u) {
                const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d0, x0));
            }
            for (; i < tb; ++i) {
                dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
            }
        }
        return;
    }
    std::size_t i = 0u;
    for (; tb - i >= 64u; i += 64u) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        __m256i p0       = avx2_mul_vec256(x0, lo, hi, mask_0f);
        __m256i p1       = avx2_mul_vec256(x1, lo, hi, mask_0f);
        if constexpr (!kFirst) {
            p0 = _mm256_xor_si256(p0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)));
            p1 = _mm256_xor_si256(p1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), p1);
    }
    for (; tb - i >= 32u; i += 32u) {
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i p       = avx2_mul_vec256(x, lo, hi, mask_0f);
        if constexpr (!kFirst) {
            p = _mm256_xor_si256(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), p);
    }
    for (; i < tb; ++i) {
        const uint8_t p = avx2_gf8_byte(w, src[i]);
        dst[i] = kFirst ? p : static_cast<uint8_t>(dst[i] ^ p);
    }
}

/* Accumulate src[0..tb) into TWO destination rows (dst0, dst1) with preloaded
 * (lo0, hi0, lo1, hi1). Peak 12 YMMs <= 16 -> 0 register spills, 1 nibble split per 2 rows! */
template <bool kFirst>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline void avx2_acc2_tile_tbl(
    uint8_t*       dst0,
    uint8_t*       dst1,
    const uint8_t* src,
    uint8_t        w0,
    uint8_t        w1,
    __m256i        lo0,
    __m256i        hi0,
    __m256i        lo1,
    __m256i        hi1,
    std::size_t    tb,
    __m256i        mask_0f) noexcept {
    if (w0 <= 1u || w1 <= 1u) {
        avx2_acc1_tile_tbl<kFirst>(dst0, src, w0, lo0, hi0, tb, mask_0f);
        avx2_acc1_tile_tbl<kFirst>(dst1, src, w1, lo1, hi1, tb, mask_0f);
        return;
    }
    std::size_t i = 0u;
    for (; tb - i >= 32u; i += 32u) {
        const __m256i x    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i x_lo = _mm256_and_si256(x, mask_0f);
        const __m256i x_hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
        __m256i p0 = _mm256_xor_si256(
            _mm256_shuffle_epi8(lo0, x_lo),
            _mm256_shuffle_epi8(hi0, x_hi));
        __m256i p1 = _mm256_xor_si256(
            _mm256_shuffle_epi8(lo1, x_lo),
            _mm256_shuffle_epi8(hi1, x_hi));
        if constexpr (!kFirst) {
            p0 = _mm256_xor_si256(p0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + i)));
            p1 = _mm256_xor_si256(p1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + i)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + i), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + i), p1);
    }
    for (; i < tb; ++i) {
        const uint8_t x  = src[i];
        const uint8_t p0 = avx2_gf8_byte(w0, x);
        const uint8_t p1 = avx2_gf8_byte(w1, x);
        dst0[i] = kFirst ? p0 : static_cast<uint8_t>(dst0[i] ^ p0);
        dst1[i] = kFirst ? p1 : static_cast<uint8_t>(dst1[i] ^ p1);
    }
}

template <bool kFirst>
inline void avx2_acc1_dispatch_tile(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        w,
    std::size_t    tb) noexcept {
    if (w == 0u) {
        if constexpr (kFirst) {
            std::memset(dst, 0, tb);
        }
        return;
    }
    if (w == 1u) {
        if constexpr (kFirst) {
            std::memcpy(dst, src, tb);
        } else {
            avx2_acc1_tile_tbl<false>(dst, src, 1u, _mm256_setzero_si256(), _mm256_setzero_si256(), tb, _mm256_set1_epi8(0x0F));
        }
        return;
    }
    avx2_acc1_tile_tbl<kFirst>(dst, src, w, avx2_load_lo256(w), avx2_load_hi256(w), tb, _mm256_set1_epi8(0x0F));
}

template <bool kFirst>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline void avx2_acc_rows_tile(
    uint8_t* const dst[4],
    const uint8_t* src,
    const uint8_t  w[4],
    uint32_t       n_rows,
    std::size_t    tb,
    __m256i        mask_0f) noexcept {
    (void)mask_0f;
    if (n_rows == 1u) {
        avx2_acc1_dispatch_tile<kFirst>(dst[0], src, w[0], tb);
        return;
    }
    if (w[0] > 1u && w[1] > 1u) {
        avx2_acc2_tile_tbl<kFirst>(
            dst[0], dst[1], src, w[0], w[1],
            avx2_load_lo256(w[0]), avx2_load_hi256(w[0]),
            avx2_load_lo256(w[1]), avx2_load_hi256(w[1]), tb, _mm256_set1_epi8(0x0F));
    } else {
        avx2_acc1_dispatch_tile<kFirst>(dst[0], src, w[0], tb);
        avx2_acc1_dispatch_tile<kFirst>(dst[1], src, w[1], tb);
    }
    if (n_rows == 3u) {
        avx2_acc1_dispatch_tile<kFirst>(dst[2], src, w[2], tb);
    } else if (n_rows == 4u) {
        if (w[2] > 1u && w[3] > 1u) {
            avx2_acc2_tile_tbl<kFirst>(
                dst[2], dst[3], src, w[2], w[3],
                avx2_load_lo256(w[2]), avx2_load_hi256(w[2]),
                avx2_load_lo256(w[3]), avx2_load_hi256(w[3]), tb, _mm256_set1_epi8(0x0F));
        } else {
            avx2_acc1_dispatch_tile<kFirst>(dst[2], src, w[2], tb);
            avx2_acc1_dispatch_tile<kFirst>(dst[3], src, w[3], tb);
        }
    }
}

inline void avx2_emit_mode1_row(
    uint8_t*       out,
    const uint8_t* bv,
    const uint8_t* peer,
    bool           is_uf,
    std::size_t    tb,
    uint8_t        inv_c,
    uint8_t        inv_c_c1,
    __m256i        lo_ic,
    __m256i        hi_ic,
    __m256i        lo_ic1,
    __m256i        hi_ic1,
    __m256i        mask_0f) noexcept {
    if (is_uf) {
        std::memcpy(out, bv, tb);
        return;
    }
    std::size_t i = 0u;
    const __m128i m128   = _mm_set1_epi8(0x0F);
    const __m128i lic128 = _mm256_castsi256_si128(lo_ic);
    const __m128i hic128 = _mm256_castsi256_si128(hi_ic);
    auto mul128 = [&](__m128i x, __m128i lo, __m128i hi) noexcept -> __m128i {
        return _mm_xor_si128(
            _mm_shuffle_epi8(lo, _mm_and_si128(x, m128)),
            _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), m128)));
    };
    if (peer != nullptr) {
        if (static_cast<uint8_t>(inv_c ^ inv_c_c1) == 1u) {
            for (; tb - i >= 32u; i += 32u) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bv + i));
                const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(peer + i));
                const __m256i p0 = avx2_mul_vec256(_mm256_xor_si256(v0, pv), lo_ic, hi_ic, mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(pv, p0));
            }
            if (tb - i >= 16u) {
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bv + i));
                const __m128i pv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(peer + i));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(pv, mul128(_mm_xor_si128(v0, pv), lic128, hic128)));
                i += 16u;
            }
            for (; i < tb; ++i) {
                const uint8_t pv = peer[i];
                out[i] = static_cast<uint8_t>(pv ^ avx2_gf8_byte(inv_c, static_cast<uint8_t>(bv[i] ^ pv)));
            }
        } else {
            for (; tb - i >= 32u; i += 32u) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bv + i));
                const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(peer + i));
                const __m256i p0 = avx2_mul_vec256(v0, lo_ic, hi_ic, mask_0f);
                const __m256i p1 = avx2_mul_vec256(pv, lo_ic1, hi_ic1, mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(p0, p1));
            }
            if (tb - i >= 16u) {
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bv + i));
                const __m128i pv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(peer + i));
                const __m128i p0 = mul128(v0, lic128, hic128);
                const __m128i p1 = mul128(pv, _mm256_castsi256_si128(lo_ic1), _mm256_castsi256_si128(hi_ic1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(p0, p1));
                i += 16u;
            }
            for (; i < tb; ++i) {
                out[i] = static_cast<uint8_t>(
                    avx2_gf8_byte(inv_c, bv[i]) ^ avx2_gf8_byte(inv_c_c1, peer[i]));
            }
        }
        return;
    }
    for (; tb - i >= 64u; i += 64u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bv + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bv + i + 32u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), avx2_mul_vec256(v0, lo_ic, hi_ic, mask_0f));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 32u), avx2_mul_vec256(v1, lo_ic, hi_ic, mask_0f));
    }
    for (; tb - i >= 32u; i += 32u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bv + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), avx2_mul_vec256(v0, lo_ic, hi_ic, mask_0f));
    }
    if (tb - i >= 16u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bv + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), mul128(v0, lic128, hic128));
        i += 16u;
    }
    for (; i < tb; ++i) {
        out[i] = avx2_gf8_byte(inv_c, bv[i]);
    }
}

inline __m128i avx2_xtime_vec128(__m128i d, __m128i zero, __m128i poly) noexcept {
    const __m128i hi   = _mm_cmpgt_epi8(zero, d);
    const __m128i sh   = _mm_add_epi8(d, d);
    return _mm_xor_si128(sh, _mm_and_si128(hi, poly));
}

inline __m128i avx2_mul_vec128(__m128i x, __m128i lo, __m128i hi, __m128i mask_0f) noexcept {
    const __m128i x_lo = _mm_and_si128(x, mask_0f);
    const __m128i x_hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(_mm_shuffle_epi8(lo, x_lo), _mm_shuffle_epi8(hi, x_hi));
}

inline void avx2_couple_pair_128(
    __m128i va, __m128i vb, uint8_t c,
    __m128i zero, __m128i poly, __m128i lo_c, __m128i hi_c, __m128i mask_0f,
    __m128i& oa, __m128i& ob) noexcept {
    const __m128i d = _mm_xor_si128(va, vb);
    const __m128i t = (c == 0x02u) ? avx2_xtime_vec128(d, zero, poly) : avx2_mul_vec128(d, lo_c, hi_c, mask_0f);
    oa = _mm_xor_si128(va, t);
    ob = _mm_xor_si128(vb, t);
}

inline __m128i avx2_load_lo128(uint8_t c) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[c]));
}

inline __m128i avx2_load_hi128(uint8_t c) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[c]));
}

LYNX_NOINLINE void avx2_couple_4x4_16(
    uint8_t*                fb16,
    const uint8_t* const    in_p[4][4],
    uint8_t                 c) noexcept {
    const __m128i m128  = _mm_set1_epi8(0x0F);
    const __m128i z128  = _mm_setzero_si128();
    const __m128i p128  = _mm_set1_epi8(0x1D);
    const __m128i lc128 = avx2_load_lo128(c);
    const __m128i hc128 = avx2_load_hi128(c);

    for (uint32_t u = 0u; u < 4u; ++u) {
        _mm_store_si128(reinterpret_cast<__m128i*>(fb16 + (u * 4u + u) * 16u),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[u][u])));
    }
    for (uint32_t u = 1u; u < 4u; ++u) {
        for (uint32_t j = 0u; j < u; ++j) {
            __m128i o_uj, o_ju;
            avx2_couple_pair_128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[u][j])),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[j][u])),
                c, z128, p128, lc128, hc128, m128, o_uj, o_ju);
            _mm_store_si128(reinterpret_cast<__m128i*>(fb16 + (u * 4u + j) * 16u), o_uj);
            _mm_store_si128(reinterpret_cast<__m128i*>(fb16 + (j * 4u + u) * 16u), o_ju);
        }
    }
}

LYNX_NOINLINE void avx2_planes4_16_rc4(
    uint8_t* const       bp_u[4],
    bool                 accum,
    const uint8_t*       fb16,
    const uint8_t        h_grp[4][4]) noexcept {
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    for (uint32_t u = 0u; u < 4u; ++u) {
        uint8_t* const dst = bp_u[u];
        __m128i y0 = accum ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 0u * 16u)) : _mm_setzero_si128();
        __m128i y1 = accum ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 1u * 16u)) : _mm_setzero_si128();
        __m128i y2 = accum ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 2u * 16u)) : _mm_setzero_si128();
        __m128i y3 = accum ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 3u * 16u)) : _mm_setzero_si128();
        for (uint32_t j = 0u; j < 4u; ++j) {
            const __m128i vj = _mm_load_si128(reinterpret_cast<const __m128i*>(fb16 + (u * 4u + j) * 16u));
            const __m128i vl = _mm_and_si128(vj, mask_0f);
            const __m128i vh = _mm_and_si128(_mm_srli_epi16(vj, 4), mask_0f);
#if defined(__GNUC__) && !defined(__clang__)
            __asm__("" : "+x"(y0), "+x"(y1), "+x"(y2), "+x"(y3));
#endif
            y0 = _mm_xor_si128(y0, _mm_xor_si128(_mm_shuffle_epi8(avx2_load_lo128(h_grp[0][j]), vl),
                                                 _mm_shuffle_epi8(avx2_load_hi128(h_grp[0][j]), vh)));
            y1 = _mm_xor_si128(y1, _mm_xor_si128(_mm_shuffle_epi8(avx2_load_lo128(h_grp[1][j]), vl),
                                                 _mm_shuffle_epi8(avx2_load_hi128(h_grp[1][j]), vh)));
#if defined(__GNUC__) && !defined(__clang__)
            __asm__("" : "+x"(y0), "+x"(y1));
#endif
            y2 = _mm_xor_si128(y2, _mm_xor_si128(_mm_shuffle_epi8(avx2_load_lo128(h_grp[2][j]), vl),
                                                 _mm_shuffle_epi8(avx2_load_hi128(h_grp[2][j]), vh)));
            y3 = _mm_xor_si128(y3, _mm_xor_si128(_mm_shuffle_epi8(avx2_load_lo128(h_grp[3][j]), vl),
                                                 _mm_shuffle_epi8(avx2_load_hi128(h_grp[3][j]), vh)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u * 16u), y0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 1u * 16u), y1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 2u * 16u), y2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 3u * 16u), y3);
    }
}

inline void avx2_couple_pair_256(
    __m256i va, __m256i vb, uint8_t c,
    __m256i zero, __m256i poly, __m256i lo_c, __m256i hi_c, __m256i mask_0f,
    __m256i& oa, __m256i& ob) noexcept {
    const __m256i d = _mm256_xor_si256(va, vb);
    const __m256i t = (c == 0x02u) ? avx2_xtime_vec256(d, zero, poly) : avx2_mul_vec256(d, lo_c, hi_c, mask_0f);
    oa = _mm256_xor_si256(va, t);
    ob = _mm256_xor_si256(vb, t);
}

inline uint8_t avx2_gf_inv(uint8_t x) noexcept {
    if (x <= 1u) return x;
    const uint8_t x2  = avx2_gf8_byte(x, x);
    const uint8_t x4  = avx2_gf8_byte(x2, x2);
    const uint8_t x8  = avx2_gf8_byte(x4, x4);
    const uint8_t x16 = avx2_gf8_byte(x8, x8);
    const uint8_t x32 = avx2_gf8_byte(x16, x16);
    const uint8_t x64 = avx2_gf8_byte(x32, x32);
    const uint8_t x128 = avx2_gf8_byte(x64, x64);
    return avx2_gf8_byte(x2, avx2_gf8_byte(x4, avx2_gf8_byte(x8, avx2_gf8_byte(x16, avx2_gf8_byte(x32, avx2_gf8_byte(x64, x128))))));
}

inline bool avx2_is_col_scaled_xorconv1(
    const uint8_t h[4][4],
    uint8_t       out_v[4],
    uint8_t       out_d[4]) noexcept {
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (h[r][j] == 0u) return false;
        }
    }
    const uint8_t inv_h00 = avx2_gf_inv(h[0][0]);
    const uint8_t dr[4] = {
        1u,
        avx2_gf8_byte(h[1][1], inv_h00),
        avx2_gf8_byte(h[2][2], inv_h00),
        avx2_gf8_byte(h[3][3], inv_h00)
    };
    const uint8_t d0 = static_cast<uint8_t>(
        h[0][0] ^ avx2_gf8_byte(h[0][1], avx2_gf_inv(dr[1])) ^
        avx2_gf8_byte(h[0][2], avx2_gf_inv(dr[2])) ^ avx2_gf8_byte(h[0][3], avx2_gf_inv(dr[3])));
    if (d0 == 0u) return false;
    for (uint32_t j = 0u; j < 4u; ++j) {
        out_d[j] = avx2_gf8_byte(d0, dr[j]);
        out_v[j] = avx2_gf8_byte(h[0][j], avx2_gf_inv(out_d[j]));
    }
    if (static_cast<uint8_t>(out_v[0] ^ out_v[1] ^ out_v[2] ^ out_v[3]) != 1u) return false;
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (avx2_gf8_byte(out_v[r ^ j], out_d[j]) != h[r][j]) return false;
        }
    }
    return true;
}

inline bool avx2_is_xor_conv1(const uint8_t h[4][4]) noexcept {
    return (h[0][0] == h[1][1] && h[0][0] == h[2][2] && h[0][0] == h[3][3]) &&
           (h[0][1] == h[1][0] && h[0][1] == h[2][3] && h[0][1] == h[3][2]) &&
           (h[0][2] == h[2][0] && h[0][2] == h[1][3] && h[0][2] == h[3][1]) &&
           (h[0][3] == h[3][0] && h[0][3] == h[1][2] && h[0][3] == h[2][1]) &&
           (static_cast<uint8_t>(h[0][0] ^ h[0][1] ^ h[0][2] ^ h[0][3]) == 1u);
}

LYNX_NOINLINE void avx2_couple_4x4_32(
    uint8_t*             fb32,
    const uint8_t* const in_p[4][4],
    std::size_t          off,
    uint8_t              c,
    bool                 xc_col,
    const uint8_t        cs_d[4]) noexcept {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    {
        const __m256i zero256 = _mm256_setzero_si256();
        const __m256i poly256 = _mm256_set1_epi8(0x1D);
        const __m256i lo_c    = avx2_load_lo256(c);
        const __m256i hi_c    = avx2_load_hi256(c);

        for (uint32_t u = 0u; u < 4u; ++u) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(fb32 + (u * 4u + u) * 32u),
                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[u][u] + off)));
        }
        for (uint32_t u = 1u; u < 4u; ++u) {
            for (uint32_t j = 0u; j < u; ++j) {
                __m256i o_uj, o_ju;
                avx2_couple_pair_256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[u][j] + off)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[j][u] + off)),
                    c, zero256, poly256, lo_c, hi_c, mask_0f, o_uj, o_ju);
                _mm256_store_si256(reinterpret_cast<__m256i*>(fb32 + (u * 4u + j) * 32u), o_uj);
                _mm256_store_si256(reinterpret_cast<__m256i*>(fb32 + (j * 4u + u) * 32u), o_ju);
            }
        }
    }
    if (xc_col) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            const __m256i ld = avx2_load_lo256(cs_d[j]);
            const __m256i hd = avx2_load_hi256(cs_d[j]);
            for (uint32_t u = 0u; u < 4u; ++u) {
                __m256i* slot = reinterpret_cast<__m256i*>(fb32 + (u * 4u + j) * 32u);
                _mm256_store_si256(slot, avx2_mul_vec256(_mm256_load_si256(slot), ld, hd, mask_0f));
            }
        }
    }
}

LYNX_NOINLINE void avx2_planes4_32_xorconv1(
    uint8_t* const bp_u[4],
    std::size_t    len,
    std::size_t    off,
    bool           accum,
    const uint8_t* fb32,
    uint8_t        b_c,
    uint8_t        c_c,
    uint8_t        d_c) noexcept {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo_B    = avx2_load_lo256(b_c), hi_B = avx2_load_hi256(b_c);

    for (uint32_t up = 0u; up < 4u; ++up) {
        uint8_t* const dst = bp_u[up];
        const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb32 + (up * 4u + 0u) * 32u));
        const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb32 + (up * 4u + 1u) * 32u));
        const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb32 + (up * 4u + 2u) * 32u));
        const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb32 + (up * 4u + 3u) * 32u));

        const __m256i u  = _mm256_xor_si256(x1, x3);
        const __m256i v  = _mm256_xor_si256(x2, x3);
        const __m256i s  = _mm256_xor_si256(_mm256_xor_si256(x0, x2), u);
        const __m256i sl = _mm256_and_si256(s, mask_0f);
        const __m256i sh = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask_0f);

        const __m256i p  = _mm256_xor_si256(_mm256_shuffle_epi8(lo_B, sl), _mm256_shuffle_epi8(hi_B, sh));
        __m256i       w  = avx2_mul_vec256(v, lo_B, hi_B, mask_0f);

        uint32_t c_idx = c_c;
#if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+r"(c_idx));
#endif
        const __m256i lo_C = avx2_load_lo256(static_cast<uint8_t>(c_idx));
        const __m256i hi_C = avx2_load_hi256(static_cast<uint8_t>(c_idx));
        const __m256i q    = _mm256_xor_si256(_mm256_shuffle_epi8(lo_C, sl), _mm256_shuffle_epi8(hi_C, sh));
        w                  = _mm256_xor_si256(w, avx2_mul_vec256(u, lo_C, hi_C, mask_0f));

        uint32_t d_idx = d_c;
#if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+r"(d_idx));
#endif
        const __m256i ds = _mm256_xor_si256(_mm256_shuffle_epi8(avx2_load_lo256(static_cast<uint8_t>(d_idx)), sl),
                                            _mm256_shuffle_epi8(avx2_load_hi256(static_cast<uint8_t>(d_idx)), sh));
        w                = _mm256_xor_si256(w, ds);

        __m256i y0 = _mm256_xor_si256(x0, _mm256_xor_si256(_mm256_xor_si256(p, q), w));
        __m256i y1 = _mm256_xor_si256(x1, _mm256_xor_si256(p, w));
        __m256i y2 = _mm256_xor_si256(x2, _mm256_xor_si256(q, w));
        __m256i y3 = _mm256_xor_si256(x3, w);

        if (accum) {
            y0 = _mm256_xor_si256(y0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 0u * len + off)));
            y1 = _mm256_xor_si256(y1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 1u * len + off)));
            y2 = _mm256_xor_si256(y2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 2u * len + off)));
            y3 = _mm256_xor_si256(y3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 3u * len + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0u * len + off), y0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 1u * len + off), y1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2u * len + off), y2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 3u * len + off), y3);
    }
}

LYNX_NOINLINE void avx2_planes4_32_rc4(
    uint8_t* const bp_u[4],
    std::size_t    len,
    std::size_t    off,
    bool           accum,
    const uint8_t* fb32,
    const uint8_t  h_grp[4][4],
    uint32_t       row_mask,
    uint32_t       unit_mask) noexcept {
    const uint32_t gen_mask = row_mask & ~unit_mask;
    const __m256i  mask_0f  = _mm256_set1_epi8(0x0F);

    for (uint32_t up = 0u; up < 4u; ++up) {
        uint8_t* const dst = bp_u[up];
        if (unit_mask != 0u) {
            const __m256i v0   = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb32 + (up * 4u + 0u) * 32u));
            const __m256i v1   = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb32 + (up * 4u + 1u) * 32u));
            const __m256i v2   = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb32 + (up * 4u + 2u) * 32u));
            const __m256i v3   = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb32 + (up * 4u + 3u) * 32u));
            const __m256i usum = _mm256_xor_si256(_mm256_xor_si256(v0, v1), _mm256_xor_si256(v2, v3));
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (((row_mask >> r) & 1u) != 0u && ((unit_mask >> r) & 1u) != 0u) {
                    uint8_t* d = dst + static_cast<std::size_t>(r) * len + off;
                    const __m256i a = accum ? _mm256_xor_si256(usum, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d))) : usum;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), a);
                }
            }
        }
        if (!accum && row_mask != 0x0Fu) {
            const __m256i z = _mm256_setzero_si256();
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (((row_mask >> r) & 1u) == 0u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<std::size_t>(r) * len + off), z);
                }
            }
        }
        if (gen_mask == 0u) {
            continue;
        }

        __m256i y0 = (accum && ((gen_mask & 1u) != 0u))
                         ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 0u * len + off))
                         : _mm256_setzero_si256();
        __m256i y1 = (accum && ((gen_mask & 2u) != 0u))
                         ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 1u * len + off))
                         : _mm256_setzero_si256();
        __m256i y2 = (accum && ((gen_mask & 4u) != 0u))
                         ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 2u * len + off))
                         : _mm256_setzero_si256();
        __m256i y3 = (accum && ((gen_mask & 8u) != 0u))
                         ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 3u * len + off))
                         : _mm256_setzero_si256();

        for (uint32_t j = 0u; j < 4u; ++j) {
            const __m256i vj = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb32 + (up * 4u + j) * 32u));
            const __m256i vl = _mm256_and_si256(vj, mask_0f);
            const __m256i vh = _mm256_and_si256(_mm256_srli_epi16(vj, 4), mask_0f);
#if defined(__GNUC__) && !defined(__clang__)
            __asm__("" : "+x"(y0), "+x"(y1), "+x"(y2), "+x"(y3));
#endif
            if ((gen_mask & 1u) != 0u) {
                y0 = _mm256_xor_si256(y0, _mm256_xor_si256(_mm256_shuffle_epi8(avx2_load_lo256(h_grp[0][j]), vl),
                                                           _mm256_shuffle_epi8(avx2_load_hi256(h_grp[0][j]), vh)));
            }
            if ((gen_mask & 2u) != 0u) {
                y1 = _mm256_xor_si256(y1, _mm256_xor_si256(_mm256_shuffle_epi8(avx2_load_lo256(h_grp[1][j]), vl),
                                                           _mm256_shuffle_epi8(avx2_load_hi256(h_grp[1][j]), vh)));
            }
#if defined(__GNUC__) && !defined(__clang__)
            __asm__("" : "+x"(y0), "+x"(y1));
#endif
            if ((gen_mask & 4u) != 0u) {
                y2 = _mm256_xor_si256(y2, _mm256_xor_si256(_mm256_shuffle_epi8(avx2_load_lo256(h_grp[2][j]), vl),
                                                           _mm256_shuffle_epi8(avx2_load_hi256(h_grp[2][j]), vh)));
            }
            if ((gen_mask & 8u) != 0u) {
                y3 = _mm256_xor_si256(y3, _mm256_xor_si256(_mm256_shuffle_epi8(avx2_load_lo256(h_grp[3][j]), vl),
                                                           _mm256_shuffle_epi8(avx2_load_hi256(h_grp[3][j]), vh)));
            }
        }

        if ((gen_mask & 1u) != 0u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0u * len + off), y0);
        if ((gen_mask & 2u) != 0u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 1u * len + off), y1);
        if ((gen_mask & 4u) != 0u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2u * len + off), y2);
        if ((gen_mask & 8u) != 0u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 3u * len + off), y3);
    }
}

LYNX_NOINLINE void avx2_couple_pair_tile_c(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    std::size_t    tb,
    uint8_t        c) noexcept {
    avx2_couple_pair_tile(
        out_a, out_b, a, b, tb, c,
        avx2_load_lo256(c), avx2_load_hi256(c), _mm256_set1_epi8(0x0F));
}

template <bool kFirst>
LYNX_NOINLINE void avx2_acc2_4planes_tile(
    uint8_t* const       bp_u[4],
    std::size_t          row0,
    std::size_t          len,
    std::size_t          off,
    const uint8_t* const src_u[4],
    uint8_t              w0,
    uint8_t              w1,
    std::size_t          tb) noexcept {
    if ((w0 | w1) == 0u) {
        if constexpr (kFirst) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                std::memset(bp_u[u] + row0 * len + off, 0, tb);
                std::memset(bp_u[u] + (row0 + 1u) * len + off, 0, tb);
            }
        }
        return;
    }
    if (w0 > 1u && w1 > 1u) {
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i l0      = avx2_load_lo256(w0);
        const __m256i h0      = avx2_load_hi256(w0);
        const __m256i l1      = avx2_load_lo256(w1);
        const __m256i h1      = avx2_load_hi256(w1);
        for (uint32_t u = 0u; u < 4u; ++u) {
            avx2_acc2_tile_tbl<kFirst>(
                bp_u[u] + row0 * len + off,
                bp_u[u] + (row0 + 1u) * len + off,
                src_u[u], w0, w1, l0, h0, l1, h1, tb, mask_0f);
        }
        return;
    }
    if (w0 > 1u) {
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i l0      = avx2_load_lo256(w0);
        const __m256i h0      = avx2_load_hi256(w0);
        for (uint32_t u = 0u; u < 4u; ++u) {
            avx2_acc1_tile_tbl<kFirst>(bp_u[u] + row0 * len + off, src_u[u], w0, l0, h0, tb, mask_0f);
        }
    } else {
        for (uint32_t u = 0u; u < 4u; ++u) {
            avx2_acc1_dispatch_tile<kFirst>(bp_u[u] + row0 * len + off, src_u[u], w0, tb);
        }
    }
    if (w1 > 1u) {
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i l1      = avx2_load_lo256(w1);
        const __m256i h1      = avx2_load_hi256(w1);
        for (uint32_t u = 0u; u < 4u; ++u) {
            avx2_acc1_tile_tbl<kFirst>(bp_u[u] + (row0 + 1u) * len + off, src_u[u], w1, l1, h1, tb, mask_0f);
        }
    } else {
        for (uint32_t u = 0u; u < 4u; ++u) {
            avx2_acc1_dispatch_tile<kFirst>(bp_u[u] + (row0 + 1u) * len + off, src_u[u], w1, tb);
        }
    }
}

template <bool kAccum>
LYNX_NOINLINE void avx2_acc2_nc_tile(
    uint8_t*             dst0,
    uint8_t*             dst1,
    const uint8_t* const srcs[4],
    uint32_t             nc,
    const uint8_t        w0[4],
    const uint8_t        w1[4],
    std::size_t          tb) noexcept {
    uint8_t or0 = 0u, or1 = 0u;
    for (uint32_t ci = 0u; ci < nc; ++ci) {
        or0 = static_cast<uint8_t>(or0 | w0[ci]);
        or1 = static_cast<uint8_t>(or1 | w1[ci]);
    }
    if ((or0 | or1) == 0u) {
        if constexpr (!kAccum) {
            std::memset(dst0, 0, tb);
            std::memset(dst1, 0, tb);
        }
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    if (or0 == 0u || or1 == 0u) {
        if constexpr (!kAccum) {
            if (or0 == 0u) std::memset(dst0, 0, tb);
            else           std::memset(dst1, 0, tb);
        }
        uint8_t* const       d = (or0 != 0u) ? dst0 : dst1;
        const uint8_t* const w = (or0 != 0u) ? w0   : w1;
        std::size_t i = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; tb - i >= 64u; i += 64u) {
            __m256i aa = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + i))       : _mm256_setzero_si256();
            __m256i ab = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + i + 32u)) : _mm256_setzero_si256();
            for (uint32_t ci = 0u; ci < nc; ++ci) {
                const uint8_t c0 = w[ci];
                if (c0 == 0u) continue;
                const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
                const __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i + 32u));
                if (c0 == 1u) {
                    aa = _mm256_xor_si256(aa, xa);
                    ab = _mm256_xor_si256(ab, xb);
                } else {
                    const __m256i lo = avx2_load_lo256(c0);
                    const __m256i hi = avx2_load_hi256(c0);
                    aa = _mm256_xor_si256(aa, avx2_mul_vec256(xa, lo, hi, mask_0f));
                    ab = _mm256_xor_si256(ab, avx2_mul_vec256(xb, lo, hi, mask_0f));
                }
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i),       aa);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 32u), ab);
        }
        for (; tb - i >= 32u; i += 32u) {
            __m256i a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + i)) : _mm256_setzero_si256();
            for (uint32_t ci = 0u; ci < nc; ++ci) {
                const uint8_t c0 = w[ci];
                if (c0 == 0u) continue;
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
                if (c0 == 1u) a = _mm256_xor_si256(a, x);
                else          a = _mm256_xor_si256(a, avx2_mul_vec256(x, avx2_load_lo256(c0), avx2_load_hi256(c0), mask_0f));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), a);
        }
        for (; i < tb; ++i) {
            uint8_t v = kAccum ? d[i] : 0u;
            for (uint32_t ci = 0u; ci < nc; ++ci) v = static_cast<uint8_t>(v ^ avx2_gf8_byte(w[ci], srcs[ci][i]));
            d[i] = v;
        }
        return;
    }
    std::size_t i = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; tb - i >= 64u; i += 64u) {
        __m256i a0a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + i))       : _mm256_setzero_si256();
        __m256i a0b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + i + 32u)) : _mm256_setzero_si256();
        __m256i a1a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + i))       : _mm256_setzero_si256();
        __m256i a1b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + i + 32u)) : _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t ci = 0u; ci < nc; ++ci) {
            const uint8_t c0 = w0[ci];
            const uint8_t c1 = w1[ci];
            if ((c0 | c1) == 0u) continue;
            const __m256i xa  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
            const __m256i xb  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i + 32u));
            const __m256i xla = _mm256_and_si256(xa, mask_0f);
            const __m256i xha = _mm256_and_si256(_mm256_srli_epi16(xa, 4), mask_0f);
            const __m256i xlb = _mm256_and_si256(xb, mask_0f);
            const __m256i xhb = _mm256_and_si256(_mm256_srli_epi16(xb, 4), mask_0f);
            if (c0 == 1u) {
                a0a = _mm256_xor_si256(a0a, xa);
                a0b = _mm256_xor_si256(a0b, xb);
            } else if (c0 != 0u) {
                const __m256i lo = avx2_load_lo256(c0);
                const __m256i hi = avx2_load_hi256(c0);
                a0a = _mm256_xor_si256(a0a, _mm256_xor_si256(_mm256_shuffle_epi8(lo, xla), _mm256_shuffle_epi8(hi, xha)));
                a0b = _mm256_xor_si256(a0b, _mm256_xor_si256(_mm256_shuffle_epi8(lo, xlb), _mm256_shuffle_epi8(hi, xhb)));
            }
            if (c1 == 1u) {
                a1a = _mm256_xor_si256(a1a, xa);
                a1b = _mm256_xor_si256(a1b, xb);
            } else if (c1 != 0u) {
                const __m256i lo = avx2_load_lo256(c1);
                const __m256i hi = avx2_load_hi256(c1);
                a1a = _mm256_xor_si256(a1a, _mm256_xor_si256(_mm256_shuffle_epi8(lo, xla), _mm256_shuffle_epi8(hi, xha)));
                a1b = _mm256_xor_si256(a1b, _mm256_xor_si256(_mm256_shuffle_epi8(lo, xlb), _mm256_shuffle_epi8(hi, xhb)));
            }
#if defined(__GNUC__) || defined(__clang__)
            __asm__("" : "+x"(a0a), "+x"(a0b), "+x"(a1a), "+x"(a1b));
#endif
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + i),       a0a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + i + 32u), a0b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + i),       a1a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + i + 32u), a1b);
    }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; tb - i >= 32u; i += 32u) {
        __m256i a0 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + i)) : _mm256_setzero_si256();
        __m256i a1 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + i)) : _mm256_setzero_si256();
        for (uint32_t ci = 0u; ci < nc; ++ci) {
            const uint8_t c0 = w0[ci];
            const uint8_t c1 = w1[ci];
            if ((c0 | c1) == 0u) continue;
            const __m256i x  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
            const __m256i xl = _mm256_and_si256(x, mask_0f);
            const __m256i xh = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
            if (c0 == 1u) {
                a0 = _mm256_xor_si256(a0, x);
            } else if (c0 != 0u) {
                a0 = _mm256_xor_si256(a0, _mm256_xor_si256(_mm256_shuffle_epi8(avx2_load_lo256(c0), xl), _mm256_shuffle_epi8(avx2_load_hi256(c0), xh)));
            }
            if (c1 == 1u) {
                a1 = _mm256_xor_si256(a1, x);
            } else if (c1 != 0u) {
                a1 = _mm256_xor_si256(a1, _mm256_xor_si256(_mm256_shuffle_epi8(avx2_load_lo256(c1), xl), _mm256_shuffle_epi8(avx2_load_hi256(c1), xh)));
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + i), a1);
    }
    for (; i < tb; ++i) {
        uint8_t v0 = kAccum ? dst0[i] : 0u;
        uint8_t v1 = kAccum ? dst1[i] : 0u;
        for (uint32_t ci = 0u; ci < nc; ++ci) {
            const uint8_t x = srcs[ci][i];
            v0 = static_cast<uint8_t>(v0 ^ avx2_gf8_byte(w0[ci], x));
            v1 = static_cast<uint8_t>(v1 ^ avx2_gf8_byte(w1[ci], x));
        }
        dst0[i] = v0;
        dst1[i] = v1;
    }
}

template <std::size_t kGroupTileBytes>
LYNX_NOINLINE void clay_encode_group_q4_avx2_impl(
    const ClayEncodeGroupQ4Args* args,
    uint8_t* const __restrict    fb_base) noexcept {
    static_assert(kGroupTileBytes >= 64u && (kGroupTileBytes % 32u) == 0u,
                  "Clay AVX2 group tile bytes must be >= 64B and 32B-aligned");
    auto fb_slot = [fb_base](std::size_t idx) noexcept -> uint8_t* {
        return fb_base + idx * kGroupTileBytes;
    };

    const std::size_t len      = args->len;
    const std::size_t sub_b    = args->subpacket_bytes;
    const uint32_t    alpha    = args->alpha;
    const uint32_t    s        = args->dim_stride;
    const uint32_t    step     = 4u * s;
    const uint32_t    real_cnt = args->real_cnt;
    const bool        accum    = (args->accumulate != 0u);
    const uint8_t     c        = args->coupling_c;
    const bool     has_perm = ((args->slot_perm[0] | args->slot_perm[1] |
                                args->slot_perm[2] | args->slot_perm[3]) != 0u);
    const uint32_t sp[4]    = {
        (has_perm ? static_cast<uint32_t>(args->slot_perm[0]) : 0u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[1]) : 1u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[2]) : 2u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[3]) : 3u) * s
    };

    const uint32_t n_fib_tot  = alpha >> 2u;
    const uint32_t fib_beg    = args->fiber_begin;
    const uint32_t n_fib      = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    const bool     compact_bp = ((args->reserved0 & 1u) != 0u);
    const bool     s_pow2     = ((s & (s - 1u)) == 0u);
    uint32_t       s_sh       = 0u;
    if (s_pow2) {
        uint32_t ts = s;
        while (ts > 1u) { ts >>= 1u; ++s_sh; }
    }
    const uint32_t s_mask    = s - 1u;
    const bool     do_fib_pf = (len <= 64u && (n_fib - fib_beg) >= 16u);

    uint32_t row_mask_h = 0u, unit_mask_h = 0u;
    bool xc1_h = false, xc_col_h = false, use_xc_h = false;
    uint8_t b_c_h = 0u, c_c_h = 0u, d_c_h = 0u;
    uint8_t cs_d_h[4]{};
    if (real_cnt == 4u && len >= 32u && (len & 31u) == 0u) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint8_t or_v  = static_cast<uint8_t>(args->h_grp[r][0] | args->h_grp[r][1] | args->h_grp[r][2] | args->h_grp[r][3]);
            const uint8_t and_v = static_cast<uint8_t>(args->h_grp[r][0] & args->h_grp[r][1] & args->h_grp[r][2] & args->h_grp[r][3]);
            if (or_v != 0u) row_mask_h |= (UINT32_C(1) << r);
            if (or_v == 1u && and_v == 1u) unit_mask_h |= (UINT32_C(1) << r);
        }
        xc1_h = (row_mask_h == 0x0Fu) && avx2_is_xor_conv1(args->h_grp);
        uint8_t cs_v[4]{};
        xc_col_h = (!xc1_h && row_mask_h == 0x0Fu) && avx2_is_col_scaled_xorconv1(args->h_grp, cs_v, cs_d_h);
        b_c_h = xc_col_h ? static_cast<uint8_t>(cs_v[1] ^ cs_v[3]) : static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]);
        c_c_h = xc_col_h ? static_cast<uint8_t>(cs_v[2] ^ cs_v[3]) : static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]);
        d_c_h = xc_col_h ? cs_v[3] : args->h_grp[0][3];
        use_xc_h = xc1_h || xc_col_h;
    }

    uint8_t wmat_u[4][4][4]{};
    if (real_cnt < 4u) {
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t nc = 0u;
            if (u < real_cnt) {
                for (uint32_t j = 0u; j < real_cnt; ++j) {
                    for (uint32_t r = 0u; r < 4u; ++r) wmat_u[u][r][nc] = args->h_grp[r][j];
                    ++nc;
                }
                for (uint32_t j = real_cnt; j < 4u; ++j) {
                    for (uint32_t r = 0u; r < 4u; ++r) wmat_u[u][r][nc] = args->h_grp_c[r][j];
                    ++nc;
                }
            } else {
                for (uint32_t j = 0u; j < real_cnt; ++j) {
                    for (uint32_t r = 0u; r < 4u; ++r) wmat_u[u][r][nc] = args->h_grp_c1[r][j];
                    ++nc;
                }
            }
        }
    }

    for (uint32_t fidx = fib_beg; fidx < n_fib; ++fidx) {
        if (do_fib_pf && fidx + 8u < n_fib) {
            const uint32_t nf    = fidx + 8u;
            const uint32_t nbase = s_pow2
                ? (((nf >> s_sh) << (s_sh + 2u)) + (nf & s_mask))
                : ((((s & (s - 1u)) == 0u) ? (((nf & ~(s - 1u)) << 2u) | (nf & (s - 1u))) : ((nf / s) * step + (nf % s))));
            const uint32_t nz[4] = { nbase + sp[0], nbase + sp[1], nbase + sp[2], nbase + sp[3] };
            for (uint32_t j = 0u; j < real_cnt; ++j) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint32_t zo = (args->plane_map != nullptr)
                                            ? static_cast<uint32_t>(args->plane_map[nz[u]])
                                            : nz[u];
                    const uint32_t ps = static_cast<uint32_t>(args->l2p_ptrs[j][zo]);
                    const uint8_t* np = (args->data_ptrs[j] != nullptr)
                                            ? (args->data_ptrs[j] + static_cast<std::size_t>(ps) * sub_b)
                                            : (args->subpkt_ptrs[j][ps] + args->subpkt_off);
                    _mm_prefetch(reinterpret_cast<const char*>(np), _MM_HINT_T0);
                }
            }
        }
        const uint32_t base = s_pow2
            ? (((fidx >> s_sh) << (s_sh + 2u)) + (fidx & s_mask))
            : ((((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s))));
        const uint32_t z_f[4] = { base + sp[0], base + sp[1], base + sp[2], base + sp[3] };
        const uint8_t* in_p[4][4]{};
        for (uint32_t j = 0u; j < real_cnt; ++j) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t z_orig = (args->plane_map != nullptr)
                                            ? static_cast<uint32_t>(args->plane_map[z_f[u]])
                                            : z_f[u];
                const uint32_t pslot = static_cast<uint32_t>(args->l2p_ptrs[j][z_orig]);
                in_p[u][j] = (args->data_ptrs[j] != nullptr)
                                 ? (args->data_ptrs[j] + static_cast<std::size_t>(pslot) * sub_b)
                                 : (args->subpkt_ptrs[j][pslot] + args->subpkt_off);
            }
        }
        uint8_t* bp_u[4];
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t slot_u = has_perm ? static_cast<uint32_t>(args->slot_perm[u]) : u;
            const uint32_t bp_idx = compact_bp ? ((fidx - fib_beg) * 4u + slot_u) : z_f[u];
            bp_u[u] = args->b_par + static_cast<std::size_t>(bp_idx) * 4u * len;
        }

        static_assert(12u * kGroupTileBytes >= 16u * 32u,
                      "Clay AVX2 group scratch must hold 16 x 32B coupled plane slots");
        if (real_cnt == 4u && len == 16u) {
            avx2_couple_4x4_16(fb_base, in_p, c);
            avx2_planes4_16_rc4(bp_u, accum, fb_base, args->h_grp);
            continue;
        }
        if (real_cnt == 4u && (len == 32u || (use_xc_h && len >= 32u && (len & 31u) == 0u))) {
            for (std::size_t off = 0u; off < len; off += 32u) {
                avx2_couple_4x4_32(fb_base, in_p, off, c, xc_col_h, cs_d_h);
                if (use_xc_h) {
                    avx2_planes4_32_xorconv1(bp_u, len, off, accum, fb_base, b_c_h, c_c_h, d_c_h);
                } else {
                    avx2_planes4_32_rc4(bp_u, len, off, accum, fb_base, args->h_grp, row_mask_h, unit_mask_h);
                }
            }
            continue;
        }

        if (real_cnt == 4u) {
                for (std::size_t off = 0u; off < len; off += kGroupTileBytes) {
                    const std::size_t tb = (len - off >= kGroupTileBytes) ? kGroupTileBytes : (len - off);
                    /* Pass A: Couple all 6 off-diagonal pairs ONCE into L1D-hot fb_base[0..11] (0 live YMMs across call). */
                    avx2_couple_pair_tile_c(fb_slot(0),  fb_slot(1),  in_p[1][0] + off, in_p[0][1] + off, tb, c);
                    avx2_couple_pair_tile_c(fb_slot(2),  fb_slot(3),  in_p[2][0] + off, in_p[0][2] + off, tb, c);
                    avx2_couple_pair_tile_c(fb_slot(4),  fb_slot(5),  in_p[2][1] + off, in_p[1][2] + off, tb, c);
                    avx2_couple_pair_tile_c(fb_slot(6),  fb_slot(7),  in_p[3][0] + off, in_p[0][3] + off, tb, c);
                    avx2_couple_pair_tile_c(fb_slot(8),  fb_slot(9),  in_p[3][1] + off, in_p[1][3] + off, tb, c);
                    avx2_couple_pair_tile_c(fb_slot(10), fb_slot(11), in_p[3][2] + off, in_p[2][3] + off, tb, c);

                    const uint8_t* const src_col[4][4] = {
                        { in_p[0][0] + off, fb_slot(0),       fb_slot(2),       fb_slot(6)        },
                        { fb_slot(1),       in_p[1][1] + off, fb_slot(4),       fb_slot(8)        },
                        { fb_slot(3),       fb_slot(5),       in_p[2][2] + off, fb_slot(10)       },
                        { fb_slot(7),       fb_slot(9),       fb_slot(11),      in_p[3][3] + off  }
                    };

                    /* Pass B: Hoist nibble tables per (col, row-pair) across ALL 4 planes inside leaf (0 YMM spills). */
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint8_t w0 = args->h_grp[0][j];
                        const uint8_t w1 = args->h_grp[1][j];
                        const uint8_t w2 = args->h_grp[2][j];
                        const uint8_t w3 = args->h_grp[3][j];
                        if (!accum && j == 0u) {
                            avx2_acc2_4planes_tile<true>(bp_u, 0u, len, off, src_col[0], w0, w1, tb);
                            avx2_acc2_4planes_tile<true>(bp_u, 2u, len, off, src_col[0], w2, w3, tb);
                        } else {
                            avx2_acc2_4planes_tile<false>(bp_u, 0u, len, off, src_col[j], w0, w1, tb);
                            avx2_acc2_4planes_tile<false>(bp_u, 2u, len, off, src_col[j], w2, w3, tb);
                        }
                    }
                }
            } else {
                for (std::size_t off = 0u; off < len; off += kGroupTileBytes) {
                    const std::size_t tb = (len - off >= kGroupTileBytes) ? kGroupTileBytes : (len - off);
                    uint32_t fb_idx[4][4]{};
                    uint32_t fslot = 0u;
                    for (uint32_t u = 1u; u < real_cnt; ++u) {
                        for (uint32_t j = 0u; j < u; ++j) {
                            fb_idx[u][j] = fslot++;
                            fb_idx[j][u] = fslot++;
                            avx2_couple_pair_tile_c(
                                fb_slot(fb_idx[u][j]), fb_slot(fb_idx[j][u]),
                                in_p[u][j] + off, in_p[j][u] + off, tb, c);
                        }
                    }
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        const uint8_t* srcs[4];
                        uint32_t nc = 0u;
                        if (u < real_cnt) {
                            for (uint32_t j = 0u; j < real_cnt; ++j) {
                                srcs[nc++] = (j == u) ? (in_p[u][u] + off) : fb_slot(fb_idx[u][j]);
                            }
                            for (uint32_t j = real_cnt; j < 4u; ++j) {
                                srcs[nc++] = in_p[j][u] + off;
                            }
                        } else {
                            for (uint32_t j = 0u; j < real_cnt; ++j) {
                                srcs[nc++] = in_p[u][j] + off;
                            }
                        }
                        uint8_t* const d0 = bp_u[u] + 0u * len + off;
                        uint8_t* const d1 = bp_u[u] + 1u * len + off;
                        uint8_t* const d2 = bp_u[u] + 2u * len + off;
                        uint8_t* const d3 = bp_u[u] + 3u * len + off;
                        if (accum) {
                            avx2_acc2_nc_tile<true>(d0, d1, srcs, nc, wmat_u[u][0], wmat_u[u][1], tb);
                            avx2_acc2_nc_tile<true>(d2, d3, srcs, nc, wmat_u[u][2], wmat_u[u][3], tb);
                        } else {
                            avx2_acc2_nc_tile<false>(d0, d1, srcs, nc, wmat_u[u][0], wmat_u[u][1], tb);
                            avx2_acc2_nc_tile<false>(d2, d3, srcs, nc, wmat_u[u][2], wmat_u[u][3], tb);
                        }
                    }
                }
            }
    }
}

LYNX_NOINLINE void clay_encode_group_q4_avx2_stk64(
    const ClayEncodeGroupQ4Args* args) noexcept {
    alignas(32) uint8_t fb_stk[12u * 64u];
    clay_encode_group_q4_avx2_impl<64u>(args, fb_stk);
}

} // namespace

LYNX_NOINLINE void clay_encode_group_q4_avx2(
    const ClayEncodeGroupQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->real_cnt == 0u || args->real_cnt > 4u ||
        args->alpha < 4u || args->dim_stride == 0u) {
        return;
    }
    if (args->tile_scratch != nullptr) {
        clay_encode_group_q4_avx2_impl<256u>(args, args->tile_scratch);
        return;
    }
    clay_encode_group_q4_avx2_stk64(args);
}

LYNX_NOINLINE void clay_uncouple_parity_q4_avx2(
    const ClayUncoupleParityQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->alpha < 4u || args->dim_stride == 0u) {
        return;
    }
    const std::size_t len   = args->len;
    const std::size_t sub_b = args->subpacket_bytes;
    const uint32_t    alpha = args->alpha;
    const uint32_t    s     = args->dim_stride;
    const uint32_t    step  = 4u * s;
    const uint8_t     c     = args->coupling_c;
    const __m256i     mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i     lo_c    = avx2_load_lo256(c);
    const __m256i     hi_c    = avx2_load_hi256(c);

    const uint32_t n_fib_tot  = alpha >> 2u;
    const uint32_t fib_beg    = args->fiber_begin;
    const uint32_t fib_end    = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    const bool     compact_bp = ((args->reserved[0] & 1u) != 0u);
    const bool     has_rs     = ((args->row_scale[0] | args->row_scale[1] | args->row_scale[2] | args->row_scale[3]) != 0u) &&
                                !(args->row_scale[0] == 1u && args->row_scale[1] == 1u &&
                                  args->row_scale[2] == 1u && args->row_scale[3] == 1u);

    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        const uint32_t base = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
        const uint32_t z_f[4] = { base, base + s, base + 2u * s, base + 3u * s };
        const uint32_t bp_z[4] = {
            compact_bp ? ((fidx - fib_beg) * 4u + 0u) : z_f[0],
            compact_bp ? ((fidx - fib_beg) * 4u + 1u) : z_f[1],
            compact_bp ? ((fidx - fib_beg) * 4u + 2u) : z_f[2],
            compact_bp ? ((fidx - fib_beg) * 4u + 3u) : z_f[3]
        };
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint8_t* dst = args->parity_ptrs[u] +
                static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
            const uint8_t* src = args->b_par +
                (static_cast<std::size_t>(bp_z[u]) * 4u + u) * len;
            if (has_rs && args->row_scale[u] != 1u) {
                avx2_scale_one(dst, src, args->row_scale[u], len);
            } else {
                std::memcpy(dst, src, len);
            }
        }
        for (uint32_t u = 1u; u < 4u; ++u) {
            for (uint32_t j = 0u; j < u; ++j) {
                uint8_t* out1 = args->parity_ptrs[j] +
                    static_cast<std::size_t>(args->l2p_ptrs[j][z_f[u]]) * sub_b;
                uint8_t* out2 = args->parity_ptrs[u] +
                    static_cast<std::size_t>(args->l2p_ptrs[u][z_f[j]]) * sub_b;
                const uint8_t* bp1 = args->b_par +
                    (static_cast<std::size_t>(bp_z[u]) * 4u + j) * len;
                const uint8_t* bp2 = args->b_par +
                    (static_cast<std::size_t>(bp_z[j]) * 4u + u) * len;
                if (has_rs) {
                    avx2_scale_one(out1, bp1, args->row_scale[j], len);
                    avx2_scale_one(out2, bp2, args->row_scale[u], len);
                    avx2_couple_pair_tile(out1, out2, out1, out2, len, c, lo_c, hi_c, mask_0f);
                } else {
                    avx2_couple_pair_tile(out1, out2, bp1, bp2, len, c, lo_c, hi_c, mask_0f);
                }
            }
        }
    }
}

LYNX_NOINLINE void clay_encode_fused_pair_q4_avx2(
    const ClayEncodeFusedPairQ4Args* fargs) noexcept {
    if (!fargs || fargs->n_grps == 0u || fargs->n_grps > 3u || !fargs->grps[0]) {
        return;
    }
    const ClayEncodeGroupQ4Args* g0 = fargs->grps[0];
    const std::size_t full_len = g0->len;
    const uint32_t    alpha    = g0->alpha;
    const uint32_t    s        = g0->dim_stride;
    if (full_len == 0u || alpha < 4u || s == 0u) {
        return;
    }
    const uint32_t n_fib_tot = alpha >> 2u;
    const uint32_t fib_beg   = g0->fiber_begin;
    const uint32_t fib_end   = (g0->fiber_end == 0u || g0->fiber_end > n_fib_tot) ? n_fib_tot : g0->fiber_end;
    if (fib_beg >= fib_end) {
        return;
    }
    const uint32_t step = 4u * s;
    constexpr std::size_t kSub = 128u;
    alignas(64) uint8_t fbuf[16u * kSub];

    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        if (fargs->verify_nonzero != nullptr && *fargs->verify_nonzero != 0u) {
            return;
        }
        const uint32_t base = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
        for (std::size_t off = 0u; off < full_len; off += kSub) {
            const std::size_t slen = (full_len - off < kSub) ? (full_len - off) : kSub;
            if (g0->accumulate != 0u) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint8_t* src_bp = g0->b_par + static_cast<std::size_t>(base + u * s) * 4u * full_len + off;
                    uint8_t*       dst_fb = fbuf + static_cast<std::size_t>(u) * 4u * slen;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        std::memcpy(dst_fb + static_cast<std::size_t>(r) * slen,
                                    src_bp + static_cast<std::size_t>(r) * full_len, slen);
                    }
                }
            }
            for (uint32_t gi = 0u; gi < fargs->n_grps; ++gi) {
                ClayEncodeGroupQ4Args lg = *fargs->grps[gi];
                for (uint32_t j = 0u; j < lg.real_cnt; ++j) {
                    if (lg.data_ptrs[j] != nullptr) {
                        lg.data_ptrs[j] += off;
                    }
                }
                lg.subpkt_off  += off;
                lg.b_par        = fbuf;
                lg.len          = slen;
                lg.accumulate   = (gi == 0u) ? g0->accumulate : 1u;
                lg.reserved0    = static_cast<uint8_t>(lg.reserved0 | 1u);
                lg.fiber_begin  = fidx;
                lg.fiber_end    = fidx + 1u;
                clay_encode_group_q4_avx2(&lg);
            }
            if (fargs->uncouple != nullptr) {
                ClayUncoupleParityQ4Args lu = *fargs->uncouple;
                for (uint32_t u = 0u; u < 4u; ++u) {
                    lu.parity_ptrs[u] += off;
                }
                lu.b_par         = fbuf;
                lu.len           = slen;
                lu.use_nt_stores = (lu.use_nt_stores != 0u && (off & 63u) == 0u && (slen & 63u) == 0u) ? 1u : 0u;
                lu.reserved[0]   = static_cast<uint8_t>(lu.reserved[0] | 1u);
                lu.fiber_begin   = fidx;
                lu.fiber_end     = fidx + 1u;
                clay_uncouple_parity_q4_avx2(&lu);
            } else if (fargs->verify_nonzero != nullptr) {
                uint64_t nz = 0u;
                const std::size_t tot = (slen <= kSub) ? (16u * slen) : (16u * kSub);
                for (std::size_t k = 0u; k + 8u <= tot; k += 8u) {
                    uint64_t v = 0u;
                    std::memcpy(&v, fbuf + k, 8u);
                    nz |= v;
                }
                if (nz != 0u) {
                    *fargs->verify_nonzero = 1u;
                    return;
                }
            } else {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    uint8_t*       dst_bp = g0->b_par + static_cast<std::size_t>(base + u * s) * 4u * full_len + off;
                    const uint8_t* src_fb = fbuf + static_cast<std::size_t>(u) * 4u * slen;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        std::memcpy(dst_bp + static_cast<std::size_t>(r) * full_len,
                                    src_fb + static_cast<std::size_t>(r) * slen, slen);
                    }
                }
            }
        }
    }
}


LYNX_NOINLINE void clay_couple_matvec_r4_batch_avx2(
    const ClayCoupleMatvecR4Args* jobs,
    std::size_t                   job_count) noexcept {
    if (!jobs || job_count == 0u) {
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i zero    = _mm256_setzero_si256();
    const __m256i poly    = _mm256_set1_epi8(0x1D);

    for (std::size_t ji = 0u; ji < job_count; ++ji) {
        const ClayCoupleMatvecR4Args& job = jobs[ji];
        const std::size_t len    = job.len;
        const uint32_t    n_rows = job.n_rows;
        if (len == 0u || n_rows == 0u || n_rows > 4u) {
            continue;
        }
        const uint8_t mode   = job.uncouple_mode;
        const __m256i lo_ic  = avx2_load_lo256(job.inv_c);
        const __m256i hi_ic  = avx2_load_hi256(job.inv_c);
        const __m256i lo_ic1 = avx2_load_lo256(job.inv_c_c1);
        const __m256i hi_ic1 = avx2_load_hi256(job.inv_c_c1);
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
            for (uint32_t j = 0u; j < 4u; ++j) {
                const bool is_uf = (j == job.uf_slot);
                avx2_emit_mode1_row(
                    job.out_ptrs[j], job.single_ptrs[j], is_uf ? nullptr : job.peer_ptrs[j],
                    is_uf, len, job.inv_c, job.inv_c_c1,
                    lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
            }
            continue;
        }

        const uint8_t c    = job.coupling_c;
        const __m256i lo_c = avx2_load_lo256(c);
        const __m256i hi_c = avx2_load_hi256(c);
        __m256i       nz_vec = zero;
        uint8_t       nz_s   = 0u;

        auto acc1 = [&](__m256i acc, __m256i x, __m256i x_lo, __m256i x_hi, uint8_t w) noexcept -> __m256i {
            if (w == 0u) {
                return acc;
            }
            if (w == 1u) {
                return _mm256_xor_si256(acc, x);
            }
            return _mm256_xor_si256(
                acc,
                _mm256_xor_si256(
                    _mm256_shuffle_epi8(avx2_load_lo256(w), x_lo),
                    _mm256_shuffle_epi8(avx2_load_hi256(w), x_hi)));
        };

        std::size_t i = 0u;
        for (; len - i >= 32u; i += 32u) {
            const bool do_pf = ((i & 32u) == 0u) && (len - i >= 576u);
            __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const uint8_t* p   = job.single_ptrs[k] + i;
                if (do_pf) {
                    _mm_prefetch(reinterpret_cast<const char*>(p + 512u), _MM_HINT_T0);
                }
                const __m256i x    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                const __m256i x_lo = _mm256_and_si256(x, mask_0f);
                const __m256i x_hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
                const uint8_t* w   = job.single_w + k * 4u;
                a0 = acc1(a0, x, x_lo, x_hi, w[0]);
                if (n_rows > 1u) a1 = acc1(a1, x, x_lo, x_hi, w[1]);
                if (n_rows > 2u) a2 = acc1(a2, x, x_lo, x_hi, w[2]);
                if (n_rows > 3u) a3 = acc1(a3, x, x_lo, x_hi, w[3]);
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                const uint8_t* pa  = job.pair_a[k] + i;
                const uint8_t* pb  = job.pair_b[k] + i;
                if (do_pf) {
                    _mm_prefetch(reinterpret_cast<const char*>(pa + 512u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pb + 512u), _MM_HINT_T0);
                }
                const __m256i aa   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa));
                const __m256i ba   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb));
                const __m256i d    = _mm256_xor_si256(aa, ba);
                const __m256i t    = (c == 0x02u)
                                         ? avx2_xtime_vec256(d, zero, poly)
                                         : avx2_mul_vec256(d, lo_c, hi_c, mask_0f);
                const __m256i v    = _mm256_xor_si256(aa, t);
                const __m256i v_lo = _mm256_and_si256(v, mask_0f);
                const __m256i v_hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
                const uint8_t* w   = job.pair_w + k * 4u;
                a0 = acc1(a0, v, v_lo, v_hi, w[0]);
                if (n_rows > 1u) a1 = acc1(a1, v, v_lo, v_hi, w[1]);
                if (n_rows > 2u) a2 = acc1(a2, v, v_lo, v_hi, w[2]);
                if (n_rows > 3u) a3 = acc1(a3, v, v_lo, v_hi, w[3]);
            }
            if (mode == 0u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[0] + i), a0);
                if (n_rows > 1u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[1] + i), a1);
                if (n_rows > 2u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[2] + i), a2);
                if (n_rows > 3u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[3] + i), a3);
            } else if (mode == 1u) {
                const __m256i av[4] = { a0, a1, a2, a3 };
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (j == job.uf_slot) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i), av[j]);
                    } else if (job.peer_ptrs[j] != nullptr) {
                        const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.peer_ptrs[j] + i));
                        if (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u) {
                            const __m256i p0 = avx2_mul_vec256(_mm256_xor_si256(av[j], pv), lo_ic, hi_ic, mask_0f);
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i), _mm256_xor_si256(pv, p0));
                        } else {
                            const __m256i p0 = avx2_mul_vec256(av[j], lo_ic, hi_ic, mask_0f);
                            const __m256i p1 = avx2_mul_vec256(pv, lo_ic1, hi_ic1, mask_0f);
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i), _mm256_xor_si256(p0, p1));
                        }
                    } else {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i),
                            avx2_mul_vec256(av[j], lo_ic, hi_ic, mask_0f));
                    }
                }
            } else {
                nz_vec = _mm256_or_si256(nz_vec, _mm256_or_si256(_mm256_or_si256(a0, a1), _mm256_or_si256(a2, a3)));
            }
        }
        if (len - i >= 16u) {
            const __m128i m128   = _mm_set1_epi8(0x0F);
            const __m128i z128   = _mm_setzero_si128();
            const __m128i p128   = _mm_set1_epi8(0x1D);
            const __m128i lc128  = _mm256_castsi256_si128(lo_c);
            const __m128i hc128  = _mm256_castsi256_si128(hi_c);
            const __m128i lic128 = _mm256_castsi256_si128(lo_ic);
            const __m128i hic128 = _mm256_castsi256_si128(hi_ic);
            auto mul128w = [&](__m128i x, uint8_t w) noexcept -> __m128i {
                const __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[w]));
                const __m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[w]));
                return _mm_xor_si128(
                    _mm_shuffle_epi8(lo, _mm_and_si128(x, m128)),
                    _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), m128)));
            };
            __m128i acc128[4] = {z128, z128, z128, z128};
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const __m128i x  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.single_ptrs[k] + i));
                const uint8_t* w = job.single_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] == 1u) acc128[r] = _mm_xor_si128(acc128[r], x);
                    else if (w[r] != 0u) acc128[r] = _mm_xor_si128(acc128[r], mul128w(x, w[r]));
                }
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                const __m128i aa = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.pair_a[k] + i));
                const __m128i ba = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.pair_b[k] + i));
                const __m128i d  = _mm_xor_si128(aa, ba);
                const __m128i t  = (c == 0x02u)
                    ? avx2_xtime_vec128(d, z128, p128)
                    : _mm_xor_si128(_mm_shuffle_epi8(lc128, _mm_and_si128(d, m128)),
                                    _mm_shuffle_epi8(hc128, _mm_and_si128(_mm_srli_epi16(d, 4), m128)));
                const __m128i v  = _mm_xor_si128(aa, t);
                const uint8_t* w = job.pair_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] == 1u) acc128[r] = _mm_xor_si128(acc128[r], v);
                    else if (w[r] != 0u) acc128[r] = _mm_xor_si128(acc128[r], mul128w(v, w[r]));
                }
            }
            if (mode == 0u) {
                for (uint32_t r = 0u; r < n_rows; ++r) _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[r] + i), acc128[r]);
            } else if (mode == 1u) {
                const bool one_m = (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (j == job.uf_slot) {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), acc128[j]);
                    } else if (job.peer_ptrs[j] != nullptr) {
                        const __m128i pv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.peer_ptrs[j] + i));
                        if (one_m) {
                            const __m128i xd = _mm_xor_si128(acc128[j], pv);
                            const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lic128, _mm_and_si128(xd, m128)),
                                                             _mm_shuffle_epi8(hic128, _mm_and_si128(_mm_srli_epi16(xd, 4), m128)));
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), _mm_xor_si128(pv, p0));
                        } else {
                            const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lic128, _mm_and_si128(acc128[j], m128)),
                                                             _mm_shuffle_epi8(hic128, _mm_and_si128(_mm_srli_epi16(acc128[j], 4), m128)));
                            const __m128i p1 = mul128w(pv, job.inv_c_c1);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), _mm_xor_si128(p0, p1));
                        }
                    } else {
                        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lic128, _mm_and_si128(acc128[j], m128)),
                                                         _mm_shuffle_epi8(hic128, _mm_and_si128(_mm_srli_epi16(acc128[j], 4), m128)));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), p0);
                    }
                }
            } else {
                const __m128i or128 = _mm_or_si128(_mm_or_si128(acc128[0], acc128[1]), _mm_or_si128(acc128[2], acc128[3]));
                if (!_mm_testz_si128(or128, or128)) nz_s = 1u;
            }
            i += 16u;
        }
        for (; i < len; ++i) {
            uint8_t acc[4] = { 0u, 0u, 0u, 0u };
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const uint8_t x = job.single_ptrs[k][i];
                const uint8_t* w = job.single_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ avx2_gf8_byte(w[r], x));
                }
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                const uint8_t a = job.pair_a[k][i];
                const uint8_t b = job.pair_b[k][i];
                const uint8_t v = static_cast<uint8_t>(a ^ avx2_gf8_byte(c, static_cast<uint8_t>(a ^ b)));
                const uint8_t* w = job.pair_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ avx2_gf8_byte(w[r], v));
                }
            }
            if (mode == 0u) {
                for (uint32_t r = 0u; r < n_rows; ++r) job.out_ptrs[r][i] = acc[r];
            } else if (mode == 1u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (j == job.uf_slot) {
                        job.out_ptrs[j][i] = acc[j];
                    } else if (job.peer_ptrs[j] != nullptr) {
                        job.out_ptrs[j][i] = static_cast<uint8_t>(
                            avx2_gf8_byte(job.inv_c, acc[j]) ^
                            avx2_gf8_byte(job.inv_c_c1, job.peer_ptrs[j][i]));
                    } else {
                        job.out_ptrs[j][i] = avx2_gf8_byte(job.inv_c, acc[j]);
                    }
                }
            } else {
                for (uint32_t r = 0u; r < n_rows; ++r) nz_s = static_cast<uint8_t>(nz_s | acc[r]);
            }
        }
        if (mode == 2u && (nz_s != 0u || _mm256_testz_si256(nz_vec, nz_vec) == 0)) {
            if (job.out_nonzero != nullptr) {
                *job.out_nonzero = 1u;
                return;
            }
        }
    }
}

LYNX_NOINLINE void clay_sparse_matvec_4row_batch_avx2(
    const ClaySparse4RowTile* tiles,
    std::size_t               tile_count,
    std::size_t               len) noexcept {
    if (!tiles || tile_count == 0u || len == 0u) {
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    alignas(32) uint8_t acc[4][kAvx2TileBytes];
    uint8_t* const acc_ptrs[4] = { acc[0], acc[1], acc[2], acc[3] };

    for (std::size_t ti = 0u; ti < tile_count; ++ti) {
        const ClaySparse4RowTile& t = tiles[ti];
        if (t.n_rows == 0u || t.n_rows > 4u) {
            continue;
        }
        if (t.n_cols == 0u) {
            for (uint32_t r = 0u; r < t.n_rows; ++r) {
                std::memset(t.out_ptrs[r], 0, len);
            }
            continue;
        }
        const uint32_t n_rows = t.n_rows;
        for (std::size_t off = 0u; off < len; off += kAvx2TileBytes) {
            const std::size_t tb = (len - off >= kAvx2TileBytes) ? kAvx2TileBytes : (len - off);
            bool first = true;
            for (std::size_t c = 0u; c < t.n_cols; ++c) {
                const uint8_t* wc = t.col_w + c * 4u;
                const uint8_t w[4] = {
                    wc[0],
                    (n_rows > 1u) ? wc[1] : static_cast<uint8_t>(0u),
                    (n_rows > 2u) ? wc[2] : static_cast<uint8_t>(0u),
                    (n_rows > 3u) ? wc[3] : static_cast<uint8_t>(0u)
                };
                if ((w[0] | w[1] | w[2] | w[3]) == 0u) {
                    continue;
                }
                if (first) {
                    avx2_acc_rows_tile<true>(acc_ptrs, t.col_ptrs[c] + off, w, n_rows, tb, mask_0f);
                    first = false;
                } else {
                    avx2_acc_rows_tile<false>(acc_ptrs, t.col_ptrs[c] + off, w, n_rows, tb, mask_0f);
                }
            }
            if (first) {
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    std::memset(t.out_ptrs[r] + off, 0, tb);
                }
            } else {
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    std::memcpy(t.out_ptrs[r] + off, acc[r], tb);
                }
            }
        }
    }
}


LYNX_NOINLINE void clay_uncouple_pair_q4_avx2(
    const ClayUncouplePairQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->alpha < 4u || args->dim_stride == 0u) return;
    const std::size_t len   = args->len;
    const std::size_t sub_b = args->subpacket_bytes;
    const uint32_t    s     = args->dim_stride;
    const uint32_t    step  = 4u * s;
    const uint32_t    n_tot = args->alpha >> 2u;
    const uint32_t    fb    = args->fiber_begin;
    const uint32_t    fe    = (args->fiber_end == 0u || args->fiber_end > n_tot) ? n_tot : args->fiber_end;
    if (fb >= fe) return;
    const uint32_t e0 = args->e0, e1 = args->e1, s0 = args->s0, s1 = args->s1;
    const uint8_t  c = args->coupling_c, ic1 = args->inv_c1;
    const uint8_t  k00 = args->k00, k01 = args->k01, k10 = args->k10, k11 = args->k11;
    const bool     kf = (args->has_kfold != 0u);
    const bool     s_pow2 = ((s & (s - 1u)) == 0u);

    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo_ic1  = avx2_load_lo256(ic1), hi_ic1 = avx2_load_hi256(ic1);
    const __m256i lo_c    = avx2_load_lo256(c),   hi_c   = avx2_load_hi256(c);
    alignas(32) __m256i lk[4] = { avx2_load_lo256(k00), avx2_load_lo256(k01), avx2_load_lo256(k10), avx2_load_lo256(k11) };
    alignas(32) __m256i hk[4] = { avx2_load_hi256(k00), avx2_load_hi256(k01), avx2_load_hi256(k10), avx2_load_hi256(k11) };

    for (uint32_t fidx = fb; fidx < fe; ++fidx) {
        const uint32_t base = s_pow2 ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u)))
                                     : ((fidx / s) * step + (fidx % s));
        const uint32_t zf[4] = { base, base + s, base + 2u * s, base + 3u * s };
        const uint8_t* const x0 = args->b_par + (static_cast<std::size_t>(zf[s0]) * 4u + e0) * len;
        const uint8_t* const x1 = args->b_par + (static_cast<std::size_t>(zf[s1]) * 4u + e0) * len;
        const uint8_t* const u0 = args->b_par + (static_cast<std::size_t>(zf[e0]) * 4u + e0) * len;
        const uint8_t* const v0 = args->b_par + (static_cast<std::size_t>(zf[e1]) * 4u + e0) * len;
        const uint8_t* const y0 = args->b_par + (static_cast<std::size_t>(zf[s0]) * 4u + e1) * len;
        const uint8_t* const y1 = args->b_par + (static_cast<std::size_t>(zf[s1]) * 4u + e1) * len;
        const uint8_t* const v1 = args->b_par + (static_cast<std::size_t>(zf[e0]) * 4u + e1) * len;
        const uint8_t* const u1 = args->b_par + (static_cast<std::size_t>(zf[e1]) * 4u + e1) * len;

        uint8_t* const d0_s0 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[s0]]) * sub_b;
        uint8_t* const d0_s1 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[s1]]) * sub_b;
        uint8_t* const d0_e0 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[e0]]) * sub_b;
        uint8_t* const d0_e1 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[e1]]) * sub_b;
        uint8_t* const d1_s0 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[s0]]) * sub_b;
        uint8_t* const d1_s1 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[s1]]) * sub_b;
        uint8_t* const d1_e0 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[e0]]) * sub_b;
        uint8_t* const d1_e1 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[e1]]) * sub_b;

        std::size_t i = 0u;
        if (!kf) {
            for (; i + 32u <= len; i += 32u) {
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + i));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + i));
                const __m256i vy0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0 + i));
                const __m256i vy1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1 + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_s0 + i), avx2_mul_vec256(vx0, lo_ic1, hi_ic1, mask_0f));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_s1 + i), avx2_mul_vec256(vx1, lo_ic1, hi_ic1, mask_0f));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_s0 + i), avx2_mul_vec256(vy0, lo_ic1, hi_ic1, mask_0f));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_s1 + i), avx2_mul_vec256(vy1, lo_ic1, hi_ic1, mask_0f));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e0 + i), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + i)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e1 + i), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + i)));
                const __m256i b01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v0 + i));
                const __m256i b10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v1 + i));
                const __m256i t   = avx2_mul_vec256(_mm256_xor_si256(b01, b10), lo_c, hi_c, mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e1 + i), _mm256_xor_si256(b01, t));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e0 + i), _mm256_xor_si256(b10, t));
            }
        } else {
            for (; i + 32u <= len; i += 32u) {
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + i));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + i));
                const __m256i x0l = _mm256_and_si256(vx0, mask_0f), x0h = _mm256_and_si256(_mm256_srli_epi16(vx0, 4), mask_0f);
                const __m256i x1l = _mm256_and_si256(vx1, mask_0f), x1h = _mm256_and_si256(_mm256_srli_epi16(vx1, 4), mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_s0 + i), _mm256_xor_si256(_mm256_shuffle_epi8(lo_ic1, x0l), _mm256_shuffle_epi8(hi_ic1, x0h)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_s1 + i), _mm256_xor_si256(_mm256_shuffle_epi8(lo_ic1, x1l), _mm256_shuffle_epi8(hi_ic1, x1h)));
                const __m256i b00 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + i)),
                    _mm256_xor_si256(
                        _mm256_xor_si256(_mm256_shuffle_epi8(lk[0], x0l), _mm256_shuffle_epi8(hk[0], x0h)),
                        _mm256_xor_si256(_mm256_shuffle_epi8(lk[1], x1l), _mm256_shuffle_epi8(hk[1], x1h))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e0 + i), b00);
                const __m256i b10 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v1 + i)),
                    _mm256_xor_si256(
                        _mm256_xor_si256(_mm256_shuffle_epi8(lk[2], x0l), _mm256_shuffle_epi8(hk[2], x0h)),
                        _mm256_xor_si256(_mm256_shuffle_epi8(lk[3], x1l), _mm256_shuffle_epi8(hk[3], x1h))));

                const __m256i vy0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0 + i));
                const __m256i vy1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1 + i));
                const __m256i y0l = _mm256_and_si256(vy0, mask_0f), y0h = _mm256_and_si256(_mm256_srli_epi16(vy0, 4), mask_0f);
                const __m256i y1l = _mm256_and_si256(vy1, mask_0f), y1h = _mm256_and_si256(_mm256_srli_epi16(vy1, 4), mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_s0 + i), _mm256_xor_si256(_mm256_shuffle_epi8(lo_ic1, y0l), _mm256_shuffle_epi8(hi_ic1, y0h)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_s1 + i), _mm256_xor_si256(_mm256_shuffle_epi8(lo_ic1, y1l), _mm256_shuffle_epi8(hi_ic1, y1h)));
                const __m256i b11 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + i)),
                    _mm256_xor_si256(
                        _mm256_xor_si256(_mm256_shuffle_epi8(lk[2], y0l), _mm256_shuffle_epi8(hk[2], y0h)),
                        _mm256_xor_si256(_mm256_shuffle_epi8(lk[3], y1l), _mm256_shuffle_epi8(hk[3], y1h))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e1 + i), b11);
                const __m256i b01 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v0 + i)),
                    _mm256_xor_si256(
                        _mm256_xor_si256(_mm256_shuffle_epi8(lk[0], y0l), _mm256_shuffle_epi8(hk[0], y0h)),
                        _mm256_xor_si256(_mm256_shuffle_epi8(lk[1], y1l), _mm256_shuffle_epi8(hk[1], y1h))));

                const __m256i t = avx2_mul_vec256(_mm256_xor_si256(b01, b10), lo_c, hi_c, mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e1 + i), _mm256_xor_si256(b01, t));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e0 + i), _mm256_xor_si256(b10, t));
            }
        }
        for (; i < len; ++i) {
            const uint8_t bx0 = x0[i], bx1 = x1[i], by0 = y0[i], by1 = y1[i];
            d0_s0[i] = avx2_gf8_byte(ic1, bx0);
            d0_s1[i] = avx2_gf8_byte(ic1, bx1);
            d1_s0[i] = avx2_gf8_byte(ic1, by0);
            d1_s1[i] = avx2_gf8_byte(ic1, by1);
            const uint8_t b00 = kf ? static_cast<uint8_t>(u0[i] ^ avx2_gf8_byte(k00, bx0) ^ avx2_gf8_byte(k01, bx1)) : u0[i];
            const uint8_t b11 = kf ? static_cast<uint8_t>(u1[i] ^ avx2_gf8_byte(k10, by0) ^ avx2_gf8_byte(k11, by1)) : u1[i];
            const uint8_t b01 = kf ? static_cast<uint8_t>(v0[i] ^ avx2_gf8_byte(k00, by0) ^ avx2_gf8_byte(k01, by1)) : v0[i];
            const uint8_t b10 = kf ? static_cast<uint8_t>(v1[i] ^ avx2_gf8_byte(k10, bx0) ^ avx2_gf8_byte(k11, bx1)) : v1[i];
            d0_e0[i] = b00;
            d1_e1[i] = b11;
            const uint8_t t = avx2_gf8_byte(c, static_cast<uint8_t>(b01 ^ b10));
            d0_e1[i] = static_cast<uint8_t>(b01 ^ t);
            d1_e0[i] = static_cast<uint8_t>(b10 ^ t);
        }
    }
}

} // namespace lynx_clay

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
