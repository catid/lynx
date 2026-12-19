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
            std::memset(dst, 0, tb);
        }
        return;
    }
    if (w == 1u) {
        if constexpr (kFirst) {
            std::memcpy(dst, src, tb);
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
inline void avx2_acc_rows_tile(
    uint8_t* const dst[4],
    const uint8_t* src,
    const uint8_t  w[4],
    uint32_t       n_rows,
    std::size_t    tb,
    __m256i        mask_0f) noexcept {
    if (n_rows == 1u) {
        const __m256i lo0 = (w[0] > 1u) ? avx2_load_lo256(w[0]) : mask_0f;
        const __m256i hi0 = (w[0] > 1u) ? avx2_load_hi256(w[0]) : mask_0f;
        avx2_acc1_tile_tbl<kFirst>(dst[0], src, w[0], lo0, hi0, tb, mask_0f);
        return;
    }
    {
        const __m256i lo0 = (w[0] > 1u) ? avx2_load_lo256(w[0]) : mask_0f;
        const __m256i hi0 = (w[0] > 1u) ? avx2_load_hi256(w[0]) : mask_0f;
        const __m256i lo1 = (w[1] > 1u) ? avx2_load_lo256(w[1]) : mask_0f;
        const __m256i hi1 = (w[1] > 1u) ? avx2_load_hi256(w[1]) : mask_0f;
        avx2_acc2_tile_tbl<kFirst>(dst[0], dst[1], src, w[0], w[1], lo0, hi0, lo1, hi1, tb, mask_0f);
    }
    if (n_rows == 3u) {
        const __m256i lo2 = (w[2] > 1u) ? avx2_load_lo256(w[2]) : mask_0f;
        const __m256i hi2 = (w[2] > 1u) ? avx2_load_hi256(w[2]) : mask_0f;
        avx2_acc1_tile_tbl<kFirst>(dst[2], src, w[2], lo2, hi2, tb, mask_0f);
    } else if (n_rows == 4u) {
        const __m256i lo2 = (w[2] > 1u) ? avx2_load_lo256(w[2]) : mask_0f;
        const __m256i hi2 = (w[2] > 1u) ? avx2_load_hi256(w[2]) : mask_0f;
        const __m256i lo3 = (w[3] > 1u) ? avx2_load_lo256(w[3]) : mask_0f;
        const __m256i hi3 = (w[3] > 1u) ? avx2_load_hi256(w[3]) : mask_0f;
        avx2_acc2_tile_tbl<kFirst>(dst[2], dst[3], src, w[2], w[3], lo2, hi2, lo3, hi3, tb, mask_0f);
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

inline void avx2_plane_16_rc4(
    uint8_t* bp_u, bool accum,
    __m128i v0, __m128i v1, __m128i v2, __m128i v3,
    const __m256i lo_h[4][4], const __m256i hi_h[4][4], __m128i mask_0f) noexcept {
    const __m128i v0l = _mm_and_si128(v0, mask_0f), v0h = _mm_and_si128(_mm_srli_epi16(v0, 4), mask_0f);
    const __m128i v1l = _mm_and_si128(v1, mask_0f), v1h = _mm_and_si128(_mm_srli_epi16(v1, 4), mask_0f);
    const __m128i v2l = _mm_and_si128(v2, mask_0f), v2h = _mm_and_si128(_mm_srli_epi16(v2, 4), mask_0f);
    const __m128i v3l = _mm_and_si128(v3, mask_0f), v3h = _mm_and_si128(_mm_srli_epi16(v3, 4), mask_0f);
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint8_t* d = bp_u + static_cast<std::size_t>(r) * 16u;
        __m128i a = accum ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(d)) : _mm_setzero_si128();
        a = _mm_xor_si128(a, _mm_xor_si128(_mm_shuffle_epi8(_mm256_castsi256_si128(lo_h[r][0]), v0l),
                                           _mm_shuffle_epi8(_mm256_castsi256_si128(hi_h[r][0]), v0h)));
        a = _mm_xor_si128(a, _mm_xor_si128(_mm_shuffle_epi8(_mm256_castsi256_si128(lo_h[r][1]), v1l),
                                           _mm_shuffle_epi8(_mm256_castsi256_si128(hi_h[r][1]), v1h)));
        a = _mm_xor_si128(a, _mm_xor_si128(_mm_shuffle_epi8(_mm256_castsi256_si128(lo_h[r][2]), v2l),
                                           _mm_shuffle_epi8(_mm256_castsi256_si128(hi_h[r][2]), v2h)));
        a = _mm_xor_si128(a, _mm_xor_si128(_mm_shuffle_epi8(_mm256_castsi256_si128(lo_h[r][3]), v3l),
                                           _mm_shuffle_epi8(_mm256_castsi256_si128(hi_h[r][3]), v3h)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), a);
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

inline void avx2_plane_32_xorconv1(
    uint8_t* bp_u, std::size_t len, std::size_t off, bool accum,
    __m256i x0, __m256i x1, __m256i x2, __m256i x3,
    __m256i lo_B, __m256i hi_B, __m256i lo_C, __m256i hi_C, __m256i lo_D, __m256i hi_D,
    __m256i mask_0f) noexcept {
    const __m256i u  = _mm256_xor_si256(x1, x3);
    const __m256i v  = _mm256_xor_si256(x2, x3);
    const __m256i s  = _mm256_xor_si256(_mm256_xor_si256(x0, x2), u);
    const __m256i sl = _mm256_and_si256(s, mask_0f), sh = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask_0f);
    const __m256i p  = _mm256_xor_si256(_mm256_shuffle_epi8(lo_B, sl), _mm256_shuffle_epi8(hi_B, sh));
    const __m256i q  = _mm256_xor_si256(_mm256_shuffle_epi8(lo_C, sl), _mm256_shuffle_epi8(hi_C, sh));
    const __m256i ds = _mm256_xor_si256(_mm256_shuffle_epi8(lo_D, sl), _mm256_shuffle_epi8(hi_D, sh));
    const __m256i bv = avx2_mul_vec256(v, lo_B, hi_B, mask_0f);
    const __m256i cu = avx2_mul_vec256(u, lo_C, hi_C, mask_0f);
    const __m256i w  = _mm256_xor_si256(_mm256_xor_si256(bv, cu), ds);

    __m256i y0 = _mm256_xor_si256(x0, _mm256_xor_si256(_mm256_xor_si256(p, q), w));
    __m256i y1 = _mm256_xor_si256(x1, _mm256_xor_si256(p, w));
    __m256i y2 = _mm256_xor_si256(x2, _mm256_xor_si256(q, w));
    __m256i y3 = _mm256_xor_si256(x3, w);

    if (accum) {
        y0 = _mm256_xor_si256(y0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 0u * len + off)));
        y1 = _mm256_xor_si256(y1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 1u * len + off)));
        y2 = _mm256_xor_si256(y2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 2u * len + off)));
        y3 = _mm256_xor_si256(y3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 3u * len + off)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 0u * len + off), y0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 1u * len + off), y1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 2u * len + off), y2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 3u * len + off), y3);
}

inline __m256i avx2_tbl_lo(const lynx_internal::Gf8NibbleTables* tbl, uint8_t c) noexcept {
    return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl->lo[c])));
}

inline __m256i avx2_tbl_hi(const lynx_internal::Gf8NibbleTables* tbl, uint8_t c) noexcept {
    return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl->hi[c])));
}

inline void avx2_plane_32_xorconv1_2col(
    uint8_t* bp_u, std::size_t len, std::size_t off, bool accum,
    __m256i x0, __m256i x1, uint8_t b_c, uint8_t c_c, uint8_t d_c, __m256i mask_0f) noexcept {
    const lynx_internal::Gf8NibbleTables* tbl = &lynx_internal::kGf8Tables;
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(tbl));
#endif
    const __m256i s    = _mm256_xor_si256(x0, x1);
    const __m256i sl   = _mm256_and_si256(s, mask_0f), sh = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask_0f);
    const __m256i p    = _mm256_xor_si256(_mm256_shuffle_epi8(avx2_tbl_lo(tbl, b_c), sl),
                                          _mm256_shuffle_epi8(avx2_tbl_hi(tbl, b_c), sh));
    const __m256i ds   = _mm256_xor_si256(_mm256_shuffle_epi8(avx2_tbl_lo(tbl, d_c), sl),
                                          _mm256_shuffle_epi8(avx2_tbl_hi(tbl, d_c), sh));
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(tbl));
#endif
    const __m256i lo_C = avx2_tbl_lo(tbl, c_c), hi_C = avx2_tbl_hi(tbl, c_c);
    const __m256i q    = _mm256_xor_si256(_mm256_shuffle_epi8(lo_C, sl), _mm256_shuffle_epi8(hi_C, sh));
    const __m256i w    = _mm256_xor_si256(avx2_mul_vec256(x1, lo_C, hi_C, mask_0f), ds);

    __m256i y0 = _mm256_xor_si256(x0, _mm256_xor_si256(_mm256_xor_si256(p, q), w));
    __m256i y1 = _mm256_xor_si256(x1, _mm256_xor_si256(p, w));
    __m256i y2 = _mm256_xor_si256(q, w);
    __m256i y3 = w;
    if (accum) {
        y0 = _mm256_xor_si256(y0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 0u * len + off)));
        y1 = _mm256_xor_si256(y1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 1u * len + off)));
        y2 = _mm256_xor_si256(y2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 2u * len + off)));
        y3 = _mm256_xor_si256(y3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 3u * len + off)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 0u * len + off), y0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 1u * len + off), y1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 2u * len + off), y2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 3u * len + off), y3);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline)) inline
#elif defined(_MSC_VER)
__forceinline
#else
inline
#endif
void avx2_plane_32_xorconv1_slim_mem0(
    uint8_t* bp_u, std::size_t len, std::size_t off, bool accum,
    const uint8_t* p_a, __m256i x1, __m256i x2, __m256i x3, bool a_is_col0,
    uint8_t b_c, uint8_t c_c, uint8_t d_c, __m256i mask_0f) noexcept {
    const lynx_internal::Gf8NibbleTables* tbl = &lynx_internal::kGf8Tables;
    __m256i w;
    {
        const __m256i v = _mm256_xor_si256(x2, x3);
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(tbl));
#endif
        w = avx2_mul_vec256(v, avx2_tbl_lo(tbl, b_c), avx2_tbl_hi(tbl, b_c), mask_0f);
    }
    {
        const __m256i u = a_is_col0
            ? _mm256_xor_si256(x1, x3)
            : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_a)), x3);
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(tbl));
#endif
        w = _mm256_xor_si256(w, avx2_mul_vec256(u, avx2_tbl_lo(tbl, c_c), avx2_tbl_hi(tbl, c_c), mask_0f));
    }
    const __m256i va_mem = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_a));
    const __m256i s  = _mm256_xor_si256(_mm256_xor_si256(va_mem, x1), _mm256_xor_si256(x2, x3));
    const __m256i sl = _mm256_and_si256(s, mask_0f), sh = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask_0f);
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(tbl));
#endif
    w = _mm256_xor_si256(w, _mm256_xor_si256(_mm256_shuffle_epi8(avx2_tbl_lo(tbl, d_c), sl),
                                             _mm256_shuffle_epi8(avx2_tbl_hi(tbl, d_c), sh)));
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(tbl));
#endif
    const __m256i p = _mm256_xor_si256(_mm256_shuffle_epi8(avx2_tbl_lo(tbl, b_c), sl),
                                       _mm256_shuffle_epi8(avx2_tbl_hi(tbl, b_c), sh));
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(tbl));
#endif
    const __m256i q = _mm256_xor_si256(_mm256_shuffle_epi8(avx2_tbl_lo(tbl, c_c), sl),
                                       _mm256_shuffle_epi8(avx2_tbl_hi(tbl, c_c), sh));

    {
        __m256i y3 = _mm256_xor_si256(x3, w);
        if (accum) {
            y3 = _mm256_xor_si256(y3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 3u * len + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 3u * len + off), y3);
    }
    {
        __m256i y2 = _mm256_xor_si256(x2, _mm256_xor_si256(q, w));
        if (accum) {
            y2 = _mm256_xor_si256(y2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 2u * len + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 2u * len + off), y2);
    }
    const __m256i c0 = a_is_col0 ? va_mem : x1;
    const __m256i c1 = a_is_col0 ? x1 : va_mem;
    {
        __m256i y1 = _mm256_xor_si256(c1, _mm256_xor_si256(p, w));
        if (accum) {
            y1 = _mm256_xor_si256(y1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 1u * len + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 1u * len + off), y1);
    }
    {
        __m256i y0 = _mm256_xor_si256(c0, _mm256_xor_si256(_mm256_xor_si256(p, q), w));
        if (accum) {
            y0 = _mm256_xor_si256(y0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u + 0u * len + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u + 0u * len + off), y0);
    }
}

LYNX_NOINLINE std::size_t avx2_encode_rc2_xorconv1_32(
    const uint8_t* const in_p[4][4],
    uint8_t* const       bp_u[4],
    std::size_t          len,
    bool                 accum,
    uint8_t              c,
    uint8_t              b_c,
    uint8_t              c_c,
    uint8_t              d_c) noexcept {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    std::size_t off = 0u;
    for (; len - off >= 32u; off += 32u) {
        const lynx_internal::Gf8NibbleTables* tbl = &lynx_internal::kGf8Tables;
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(tbl));
#endif
        __m256i u10, x20, x30;
        {
            __m256i u01, c_v20, c_v30;
            {
                const __m256i lo_c = avx2_tbl_lo(tbl, c), hi_c = avx2_tbl_hi(tbl, c);
                const __m256i va   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[1][0] + off));
                const __m256i vb   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[0][1] + off));
                const __m256i t    = avx2_mul_vec256(_mm256_xor_si256(va, vb), lo_c, hi_c, mask_0f);
                u10   = _mm256_xor_si256(va, t);
                u01   = _mm256_xor_si256(vb, t);
                c_v20 = avx2_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][0] + off)), lo_c, hi_c, mask_0f);
                c_v30 = avx2_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][0] + off)), lo_c, hi_c, mask_0f);
            }
#if defined(__GNUC__) || defined(__clang__)
            asm volatile("" : "+r"(tbl));
#endif
            avx2_plane_32_xorconv1_slim_mem0(
                bp_u[0], len, off, accum, in_p[0][0] + off, u01, c_v20, c_v30, true,
                b_c, c_c, d_c, mask_0f);
            x20 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][0] + off)), c_v20);
            x30 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][0] + off)), c_v30);
        }
        {
            __m256i c_v21;
            {
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+r"(tbl));
#endif
                const __m256i lo_c = avx2_tbl_lo(tbl, c), hi_c = avx2_tbl_hi(tbl, c);
                const __m256i v21  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][1] + off));
                c_v21              = avx2_mul_vec256(v21, lo_c, hi_c, mask_0f);
                avx2_plane_32_xorconv1_2col(bp_u[2], len, off, accum, x20, _mm256_xor_si256(v21, c_v21), b_c, c_c, d_c, mask_0f);
            }
            __m256i c_v31;
            {
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+r"(tbl));
#endif
                const __m256i lo_c = avx2_tbl_lo(tbl, c), hi_c = avx2_tbl_hi(tbl, c);
                const __m256i v31  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][1] + off));
                c_v31              = avx2_mul_vec256(v31, lo_c, hi_c, mask_0f);
                avx2_plane_32_xorconv1_2col(bp_u[3], len, off, accum, x30, _mm256_xor_si256(v31, c_v31), b_c, c_c, d_c, mask_0f);
            }
#if defined(__GNUC__) || defined(__clang__)
            asm volatile("" : "+r"(tbl));
#endif
            avx2_plane_32_xorconv1_slim_mem0(
                bp_u[1], len, off, accum, in_p[1][1] + off, u10, c_v21, c_v31, false,
                b_c, c_c, d_c, mask_0f);
        }
    }
    return off;
}

inline void avx2_plane_32_rc4(
    uint8_t* bp_u, std::size_t len, std::size_t off, bool accum,
    __m256i v0, __m256i v1, __m256i v2, __m256i v3,
    const __m256i lo_h[4][4], const __m256i hi_h[4][4], __m256i mask_0f,
    uint32_t row_mask = 0x0Fu, uint32_t unit_mask = 0u) noexcept {
    const __m256i v0l = _mm256_and_si256(v0, mask_0f), v0h = _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask_0f);
    const __m256i v1l = _mm256_and_si256(v1, mask_0f), v1h = _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask_0f);
    const __m256i v2l = _mm256_and_si256(v2, mask_0f), v2h = _mm256_and_si256(_mm256_srli_epi16(v2, 4), mask_0f);
    const __m256i v3l = _mm256_and_si256(v3, mask_0f), v3h = _mm256_and_si256(_mm256_srli_epi16(v3, 4), mask_0f);
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint8_t* d = bp_u + static_cast<std::size_t>(r) * len + off;
        if (((row_mask >> r) & 1u) == 0u) {
            if (!accum) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), _mm256_setzero_si256());
            continue;
        }
        if (((unit_mask >> r) & 1u) != 0u) {
            __m256i a = _mm256_xor_si256(_mm256_xor_si256(v0, v1), _mm256_xor_si256(v2, v3));
            if (accum) a = _mm256_xor_si256(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), a);
            continue;
        }
        __m256i a = accum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d)) : _mm256_setzero_si256();
        a = _mm256_xor_si256(a, _mm256_xor_si256(_mm256_shuffle_epi8(lo_h[r][0], v0l), _mm256_shuffle_epi8(hi_h[r][0], v0h)));
        a = _mm256_xor_si256(a, _mm256_xor_si256(_mm256_shuffle_epi8(lo_h[r][1], v1l), _mm256_shuffle_epi8(hi_h[r][1], v1h)));
        a = _mm256_xor_si256(a, _mm256_xor_si256(_mm256_shuffle_epi8(lo_h[r][2], v2l), _mm256_shuffle_epi8(hi_h[r][2], v2h)));
        a = _mm256_xor_si256(a, _mm256_xor_si256(_mm256_shuffle_epi8(lo_h[r][3], v3l), _mm256_shuffle_epi8(hi_h[r][3], v3h)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), a);
    }
}

} // namespace

LYNX_NOINLINE void clay_encode_group_q4_avx2(
    const ClayEncodeGroupQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->real_cnt == 0u || args->real_cnt > 4u ||
        args->alpha < 4u || args->dim_stride == 0u) {
        return;
    }
    const std::size_t len      = args->len;
    const std::size_t sub_b    = args->subpacket_bytes;
    const uint32_t    alpha    = args->alpha;
    const uint32_t    s        = args->dim_stride;
    const uint32_t    step     = 4u * s;
    const uint32_t    real_cnt = args->real_cnt;
    const bool        accum    = (args->accumulate != 0u);
    const uint8_t     c        = args->coupling_c;
    const __m256i     mask_0f  = _mm256_set1_epi8(0x0F);
    const __m256i     zero256  = _mm256_setzero_si256();
    const __m256i     poly256  = _mm256_set1_epi8(0x1D);
    const __m256i     lo_c     = avx2_load_lo256(c);
    const __m256i     hi_c     = avx2_load_hi256(c);

    constexpr std::size_t kStkTileBytes  = 64u;
    constexpr std::size_t kFullTileBytes = 256u;
    alignas(32) uint8_t fb_stk[12][kStkTileBytes];
    const std::size_t kGroupTileBytes = (args->tile_scratch != nullptr) ? kFullTileBytes : kStkTileBytes;
    uint8_t* fb[12];
    for (uint32_t fi = 0u; fi < 12u; ++fi) {
        fb[fi] = (args->tile_scratch != nullptr)
                     ? (args->tile_scratch + static_cast<std::size_t>(fi) * kFullTileBytes)
                     : fb_stk[fi];
    }
    const bool     has_perm = ((args->slot_perm[0] | args->slot_perm[1] |
                                args->slot_perm[2] | args->slot_perm[3]) != 0u);
    const uint32_t sp[4]    = {
        (has_perm ? static_cast<uint32_t>(args->slot_perm[0]) : 0u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[1]) : 1u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[2]) : 2u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[3]) : 3u) * s
    };

    /* Preload PSHUFB nibble tables ONCE per group across all fibers and tiles! */
    __m256i lo_h[4][4];
    __m256i hi_h[4][4];
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            lo_h[r][j] = avx2_load_lo256(args->h_grp[r][j]);
            hi_h[r][j] = avx2_load_hi256(args->h_grp[r][j]);
        }
    }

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
    __m256i lo_B_h = zero256, hi_B_h = zero256, lo_C_h = zero256, hi_C_h = zero256, lo_D_h = zero256, hi_D_h = zero256;
    __m256i lo_d0_h = zero256, hi_d0_h = zero256, lo_d1_h = zero256, hi_d1_h = zero256;
    __m256i lo_d2_h = zero256, hi_d2_h = zero256, lo_d3_h = zero256, hi_d3_h = zero256;
    bool    rc2_xc1_h = false;
    uint8_t b_rc2_h = 0u, c_rc2_h = 0u, d_rc2_h = 0u;
    if (real_cnt == 2u && avx2_is_xor_conv1(args->h_grp)) {
        rc2_xc1_h = true;
        const uint8_t c1 = static_cast<uint8_t>(c ^ 1u);
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (args->h_grp_c[r][2]  != avx2_gf8_byte(c,  args->h_grp[r][2]) ||
                args->h_grp_c[r][3]  != avx2_gf8_byte(c,  args->h_grp[r][3]) ||
                args->h_grp_c1[r][0] != avx2_gf8_byte(c1, args->h_grp[r][0]) ||
                args->h_grp_c1[r][1] != avx2_gf8_byte(c1, args->h_grp[r][1])) {
                rc2_xc1_h = false;
                break;
            }
        }
        if (rc2_xc1_h) {
            b_rc2_h = static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]);
            c_rc2_h = static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]);
            d_rc2_h = args->h_grp[0][3];
        }
    }
    if (real_cnt == 4u && (len == 32u || len == 64u)) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint8_t or_v  = static_cast<uint8_t>(args->h_grp[r][0] | args->h_grp[r][1] | args->h_grp[r][2] | args->h_grp[r][3]);
            const uint8_t and_v = static_cast<uint8_t>(args->h_grp[r][0] & args->h_grp[r][1] & args->h_grp[r][2] & args->h_grp[r][3]);
            if (or_v != 0u) row_mask_h |= (UINT32_C(1) << r);
            if (or_v == 1u && and_v == 1u) unit_mask_h |= (UINT32_C(1) << r);
        }
        xc1_h = (row_mask_h == 0x0Fu) && avx2_is_xor_conv1(args->h_grp);
        uint8_t cs_v[4]{}, cs_d[4]{};
        xc_col_h = (!xc1_h && row_mask_h == 0x0Fu) && avx2_is_col_scaled_xorconv1(args->h_grp, cs_v, cs_d);
        const uint8_t b_c = xc_col_h ? static_cast<uint8_t>(cs_v[1] ^ cs_v[3]) : static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]);
        const uint8_t c_c = xc_col_h ? static_cast<uint8_t>(cs_v[2] ^ cs_v[3]) : static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]);
        const uint8_t d_c = xc_col_h ? cs_v[3] : args->h_grp[0][3];
        use_xc_h = xc1_h || xc_col_h;
        if (use_xc_h) {
            lo_B_h = avx2_load_lo256(b_c); hi_B_h = avx2_load_hi256(b_c);
            lo_C_h = avx2_load_lo256(c_c); hi_C_h = avx2_load_hi256(c_c);
            lo_D_h = avx2_load_lo256(d_c); hi_D_h = avx2_load_hi256(d_c);
        }
        if (xc_col_h) {
            lo_d0_h = avx2_load_lo256(cs_d[0]); hi_d0_h = avx2_load_hi256(cs_d[0]);
            lo_d1_h = avx2_load_lo256(cs_d[1]); hi_d1_h = avx2_load_hi256(cs_d[1]);
            lo_d2_h = avx2_load_lo256(cs_d[2]); hi_d2_h = avx2_load_hi256(cs_d[2]);
            lo_d3_h = avx2_load_lo256(cs_d[3]); hi_d3_h = avx2_load_hi256(cs_d[3]);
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

        if (real_cnt == 4u && len == 16u) {
            const __m128i m128  = _mm256_castsi256_si128(mask_0f);
            const __m128i z128  = _mm_setzero_si128();
            const __m128i p128  = _mm_set1_epi8(0x1D);
            const __m128i lc128 = _mm256_castsi256_si128(lo_c);
            const __m128i hc128 = _mm256_castsi256_si128(hi_c);
            __m128i u10, u01, u20, u02, u30, u03, u21, u12, u31, u13, u32, u23;
            avx2_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][0])),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][1])), c, z128, p128, lc128, hc128, m128, u10, u01);
            avx2_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][0])),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][2])), c, z128, p128, lc128, hc128, m128, u20, u02);
            avx2_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][0])),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][3])), c, z128, p128, lc128, hc128, m128, u30, u03);
            avx2_plane_16_rc4(bp_u[0], accum, _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][0])), u01, u02, u03, lo_h, hi_h, m128);
            avx2_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][1])),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][2])), c, z128, p128, lc128, hc128, m128, u21, u12);
            avx2_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][1])),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][3])), c, z128, p128, lc128, hc128, m128, u31, u13);
            avx2_plane_16_rc4(bp_u[1], accum, u10, _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][1])), u12, u13, lo_h, hi_h, m128);
            avx2_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][2])),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][3])), c, z128, p128, lc128, hc128, m128, u32, u23);
            avx2_plane_16_rc4(bp_u[2], accum, u20, u21, _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][2])), u23, lo_h, hi_h, m128);
            avx2_plane_16_rc4(bp_u[3], accum, u30, u31, u32, _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][3])), lo_h, hi_h, m128);
            continue;
        }
        if (real_cnt == 4u && (len == 32u || len == 64u)) {
            const uint32_t row_mask = row_mask_h, unit_mask = unit_mask_h;
            const bool xc_col = xc_col_h, use_xc = use_xc_h;
            const __m256i lo_B = lo_B_h, hi_B = hi_B_h, lo_C = lo_C_h, hi_C = hi_C_h, lo_D = lo_D_h, hi_D = hi_D_h;
            const __m256i lo_d0 = lo_d0_h, hi_d0 = hi_d0_h, lo_d1 = lo_d1_h, hi_d1 = hi_d1_h;
            const __m256i lo_d2 = lo_d2_h, hi_d2 = hi_d2_h, lo_d3 = lo_d3_h, hi_d3 = hi_d3_h;
            for (std::size_t off = 0u; off < len; off += 32u) {
                __m256i u10, u01, u20, u02, u30, u03, u21, u12, u31, u13, u32, u23;
                avx2_couple_pair_256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[1][0] + off)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[0][1] + off)), c, zero256, poly256, lo_c, hi_c, mask_0f, u10, u01);
                avx2_couple_pair_256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][0] + off)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[0][2] + off)), c, zero256, poly256, lo_c, hi_c, mask_0f, u20, u02);
                avx2_couple_pair_256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][0] + off)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[0][3] + off)), c, zero256, poly256, lo_c, hi_c, mask_0f, u30, u03);
                __m256i d00 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[0][0] + off));
                if (xc_col) {
                    d00 = avx2_mul_vec256(d00, lo_d0, hi_d0, mask_0f);
                    u10 = avx2_mul_vec256(u10, lo_d0, hi_d0, mask_0f);
                    u20 = avx2_mul_vec256(u20, lo_d0, hi_d0, mask_0f);
                    u30 = avx2_mul_vec256(u30, lo_d0, hi_d0, mask_0f);
                    u01 = avx2_mul_vec256(u01, lo_d1, hi_d1, mask_0f);
                    u02 = avx2_mul_vec256(u02, lo_d2, hi_d2, mask_0f);
                    u03 = avx2_mul_vec256(u03, lo_d3, hi_d3, mask_0f);
                }
                if (use_xc) {
                    avx2_plane_32_xorconv1(bp_u[0], len, off, accum, d00, u01, u02, u03, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                } else {
                    avx2_plane_32_rc4(bp_u[0], len, off, accum, d00, u01, u02, u03, lo_h, hi_h, mask_0f, row_mask, unit_mask);
                }
                avx2_couple_pair_256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][1] + off)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[1][2] + off)), c, zero256, poly256, lo_c, hi_c, mask_0f, u21, u12);
                avx2_couple_pair_256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][1] + off)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[1][3] + off)), c, zero256, poly256, lo_c, hi_c, mask_0f, u31, u13);
                __m256i d11 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[1][1] + off));
                if (xc_col) {
                    d11 = avx2_mul_vec256(d11, lo_d1, hi_d1, mask_0f);
                    u21 = avx2_mul_vec256(u21, lo_d1, hi_d1, mask_0f);
                    u31 = avx2_mul_vec256(u31, lo_d1, hi_d1, mask_0f);
                    u12 = avx2_mul_vec256(u12, lo_d2, hi_d2, mask_0f);
                    u13 = avx2_mul_vec256(u13, lo_d3, hi_d3, mask_0f);
                }
                if (use_xc) {
                    avx2_plane_32_xorconv1(bp_u[1], len, off, accum, u10, d11, u12, u13, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                } else {
                    avx2_plane_32_rc4(bp_u[1], len, off, accum, u10, d11, u12, u13, lo_h, hi_h, mask_0f, row_mask, unit_mask);
                }
                avx2_couple_pair_256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][2] + off)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][3] + off)), c, zero256, poly256, lo_c, hi_c, mask_0f, u32, u23);
                __m256i d22 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][2] + off));
                __m256i d33 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][3] + off));
                if (xc_col) {
                    d22 = avx2_mul_vec256(d22, lo_d2, hi_d2, mask_0f);
                    u32 = avx2_mul_vec256(u32, lo_d2, hi_d2, mask_0f);
                    u23 = avx2_mul_vec256(u23, lo_d3, hi_d3, mask_0f);
                    d33 = avx2_mul_vec256(d33, lo_d3, hi_d3, mask_0f);
                }
                if (use_xc) {
                    avx2_plane_32_xorconv1(bp_u[2], len, off, accum, u20, u21, d22, u23, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                    avx2_plane_32_xorconv1(bp_u[3], len, off, accum, u30, u31, u32, d33, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                } else {
                    avx2_plane_32_rc4(bp_u[2], len, off, accum, u20, u21, d22, u23, lo_h, hi_h, mask_0f, row_mask, unit_mask);
                    avx2_plane_32_rc4(bp_u[3], len, off, accum, u30, u31, u32, d33, lo_h, hi_h, mask_0f, row_mask, unit_mask);
                }
            }
            continue;
        }

        if (real_cnt == 4u) {
                for (std::size_t off = 0u; off < len; off += kGroupTileBytes) {
                    const std::size_t tb = (len - off >= kGroupTileBytes) ? kGroupTileBytes : (len - off);
                    /* Pass A: Couple all 6 off-diagonal pairs ONCE into L1D-hot fb[12][tb]. */
                    avx2_couple_pair_tile(fb[0],  fb[1],  in_p[1][0] + off, in_p[0][1] + off, tb, c, lo_c, hi_c, mask_0f);
                    avx2_couple_pair_tile(fb[2],  fb[3],  in_p[2][0] + off, in_p[0][2] + off, tb, c, lo_c, hi_c, mask_0f);
                    avx2_couple_pair_tile(fb[4],  fb[5],  in_p[2][1] + off, in_p[1][2] + off, tb, c, lo_c, hi_c, mask_0f);
                    avx2_couple_pair_tile(fb[6],  fb[7],  in_p[3][0] + off, in_p[0][3] + off, tb, c, lo_c, hi_c, mask_0f);
                    avx2_couple_pair_tile(fb[8],  fb[9],  in_p[3][1] + off, in_p[1][3] + off, tb, c, lo_c, hi_c, mask_0f);
                    avx2_couple_pair_tile(fb[10], fb[11], in_p[3][2] + off, in_p[2][3] + off, tb, c, lo_c, hi_c, mask_0f);

                    const uint8_t* const src_m[4][4] = {
                        { in_p[0][0] + off, fb[1],           fb[3],           fb[7]            },
                        { fb[0],            in_p[1][1] + off, fb[5],          fb[9]            },
                        { fb[2],            fb[4],            in_p[2][2] + off, fb[11]         },
                        { fb[6],            fb[8],            fb[10],          in_p[3][3] + off }
                    };

                    /* Pass B: Hoist nibble tables per (col, row-pair) across ALL 4 planes! */
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint8_t w0 = args->h_grp[0][j];
                        const uint8_t w1 = args->h_grp[1][j];
                        const uint8_t w2 = args->h_grp[2][j];
                        const uint8_t w3 = args->h_grp[3][j];
                        const __m256i l0 = lo_h[0][j], h0 = hi_h[0][j];
                        const __m256i l1 = lo_h[1][j], h1 = hi_h[1][j];
                        const __m256i l2 = lo_h[2][j], h2 = hi_h[2][j];
                        const __m256i l3 = lo_h[3][j], h3 = hi_h[3][j];
                        if (!accum && j == 0u) {
                            for (uint32_t u = 0u; u < 4u; ++u) {
                                avx2_acc2_tile_tbl<true>(
                                    bp_u[u] + 0u * len + off, bp_u[u] + 1u * len + off,
                                    src_m[u][0], w0, w1, l0, h0, l1, h1, tb, mask_0f);
                                avx2_acc2_tile_tbl<true>(
                                    bp_u[u] + 2u * len + off, bp_u[u] + 3u * len + off,
                                    src_m[u][0], w2, w3, l2, h2, l3, h3, tb, mask_0f);
                            }
                        } else {
                            for (uint32_t u = 0u; u < 4u; ++u) {
                                avx2_acc2_tile_tbl<false>(
                                    bp_u[u] + 0u * len + off, bp_u[u] + 1u * len + off,
                                    src_m[u][j], w0, w1, l0, h0, l1, h1, tb, mask_0f);
                                avx2_acc2_tile_tbl<false>(
                                    bp_u[u] + 2u * len + off, bp_u[u] + 3u * len + off,
                                    src_m[u][j], w2, w3, l2, h2, l3, h3, tb, mask_0f);
                            }
                        }
                    }
                }
            } else {
                std::size_t off = 0u;
                if (rc2_xc1_h && len >= 32u) {
                    off = avx2_encode_rc2_xorconv1_32(
                        in_p, bp_u, len, accum, c, b_rc2_h, c_rc2_h, d_rc2_h);
                }
                for (; off < len; off += kGroupTileBytes) {
                    const std::size_t tb = (len - off >= kGroupTileBytes) ? kGroupTileBytes : (len - off);
                    uint32_t fb_idx[4][4]{};
                    uint32_t fslot = 0u;
                    for (uint32_t u = 1u; u < real_cnt; ++u) {
                        for (uint32_t j = 0u; j < u; ++j) {
                            fb_idx[u][j] = fslot++;
                            fb_idx[j][u] = fslot++;
                            avx2_couple_pair_tile(
                                fb[fb_idx[u][j]], fb[fb_idx[j][u]],
                                in_p[u][j] + off, in_p[j][u] + off,
                                tb, c, lo_c, hi_c, mask_0f);
                        }
                    }
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        uint8_t* const dst4[4] = {
                            bp_u[u] + 0u * len + off,
                            bp_u[u] + 1u * len + off,
                            bp_u[u] + 2u * len + off,
                            bp_u[u] + 3u * len + off
                        };
                        bool first = !accum;
                        if (u < real_cnt) {
                            for (uint32_t j = 0u; j < real_cnt; ++j) {
                                const uint8_t* src = (j == u) ? (in_p[u][u] + off) : fb[fb_idx[u][j]];
                                const uint8_t w0 = args->h_grp[0][j], w1 = args->h_grp[1][j];
                                const uint8_t w2 = args->h_grp[2][j], w3 = args->h_grp[3][j];
                                if (first) {
                                    avx2_acc2_tile_tbl<true>(dst4[0], dst4[1], src, w0, w1,
                                        lo_h[0][j], hi_h[0][j], lo_h[1][j], hi_h[1][j], tb, mask_0f);
                                    avx2_acc2_tile_tbl<true>(dst4[2], dst4[3], src, w2, w3,
                                        lo_h[2][j], hi_h[2][j], lo_h[3][j], hi_h[3][j], tb, mask_0f);
                                    first = false;
                                } else {
                                    avx2_acc2_tile_tbl<false>(dst4[0], dst4[1], src, w0, w1,
                                        lo_h[0][j], hi_h[0][j], lo_h[1][j], hi_h[1][j], tb, mask_0f);
                                    avx2_acc2_tile_tbl<false>(dst4[2], dst4[3], src, w2, w3,
                                        lo_h[2][j], hi_h[2][j], lo_h[3][j], hi_h[3][j], tb, mask_0f);
                                }
                            }
                            for (uint32_t j = real_cnt; j < 4u; ++j) {
                                const uint8_t w[4] = {
                                    args->h_grp_c[0][j], args->h_grp_c[1][j],
                                    args->h_grp_c[2][j], args->h_grp_c[3][j]
                                };
                                if (first) {
                                    avx2_acc_rows_tile<true>(dst4, in_p[j][u] + off, w, 4u, tb, mask_0f);
                                    first = false;
                                } else {
                                    avx2_acc_rows_tile<false>(dst4, in_p[j][u] + off, w, 4u, tb, mask_0f);
                                }
                            }
                        } else {
                            for (uint32_t j = 0u; j < real_cnt; ++j) {
                                const uint8_t w[4] = {
                                    args->h_grp_c1[0][j], args->h_grp_c1[1][j],
                                    args->h_grp_c1[2][j], args->h_grp_c1[3][j]
                                };
                                if (first) {
                                    avx2_acc_rows_tile<true>(dst4, in_p[u][j] + off, w, 4u, tb, mask_0f);
                                    first = false;
                                } else {
                                    avx2_acc_rows_tile<false>(dst4, in_p[u][j] + off, w, 4u, tb, mask_0f);
                                }
                            }
                        }
                    }
                }
            }
    }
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
