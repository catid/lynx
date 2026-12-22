#if defined(__x86_64__) || defined(_M_X64)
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

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3"))), apply_to=function)
#endif

namespace lynx_clay {

namespace {

inline uint8_t ssse3_gf8_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

inline uint8_t ssse3_xtime_byte(uint8_t x) noexcept {
    const uint8_t hi = static_cast<uint8_t>((x & 0x80u) ? 0x1Du : 0x00u);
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
        const __m128i poly = _mm_set1_epi8(0x1D);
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
        const __m128i poly = _mm_set1_epi8(0x1D);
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
        const __m128i poly = _mm_set1_epi8(0x1D);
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

namespace {

constexpr std::size_t kSsse3TileBytes = 256u;

inline void ssse3_couple_pair_tile(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    std::size_t    tb,
    uint8_t        c,
    __m128i        lo_c,
    __m128i        hi_c,
    __m128i        mask_0f) noexcept {
    std::size_t i = 0u;
    if (c == 0x02u) {
        const __m128i zero = _mm_setzero_si128();
        const __m128i poly = _mm_set1_epi8(0x1D);
        for (; tb - i >= 32u; i += 32u) {
            const __m128i va0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
            const __m128i vb0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
            const __m128i va1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16u));
            const __m128i vb1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16u));
            const __m128i t0  = ssse3_xtime_vec(_mm_xor_si128(va0, vb0), zero, poly);
            const __m128i t1  = ssse3_xtime_vec(_mm_xor_si128(va1, vb1), zero, poly);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i), _mm_xor_si128(va0, t0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i), _mm_xor_si128(vb0, t0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i + 16u), _mm_xor_si128(va1, t1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i + 16u), _mm_xor_si128(vb1, t1));
        }
        for (; tb - i >= 16u; i += 16u) {
            const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
            const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
            const __m128i t  = ssse3_xtime_vec(_mm_xor_si128(va, vb), zero, poly);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i), _mm_xor_si128(va, t));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i), _mm_xor_si128(vb, t));
        }
        for (; i < tb; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t t  = ssse3_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out_a[i] = static_cast<uint8_t>(va ^ t);
            out_b[i] = static_cast<uint8_t>(vb ^ t);
        }
        return;
    }
    for (; tb - i >= 32u; i += 32u) {
        const __m128i va0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i va1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16u));
        const __m128i vb1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16u));
        const __m128i t0  = ssse3_mul_vec(_mm_xor_si128(va0, vb0), lo_c, hi_c, mask_0f);
        const __m128i t1  = ssse3_mul_vec(_mm_xor_si128(va1, vb1), lo_c, hi_c, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i), _mm_xor_si128(va0, t0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i), _mm_xor_si128(vb0, t0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i + 16u), _mm_xor_si128(va1, t1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i + 16u), _mm_xor_si128(vb1, t1));
    }
    for (; tb - i >= 16u; i += 16u) {
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i t  = ssse3_mul_vec(_mm_xor_si128(va, vb), lo_c, hi_c, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i), _mm_xor_si128(va, t));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i), _mm_xor_si128(vb, t));
    }
    for (; i < tb; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t t  = ssse3_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out_a[i] = static_cast<uint8_t>(va ^ t);
        out_b[i] = static_cast<uint8_t>(vb ^ t);
    }
}

template <bool kFirst>
inline void ssse3_acc1_tile_tbl(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        w,
    __m128i        lo,
    __m128i        hi,
    std::size_t    tb,
    __m128i        mask_0f) noexcept {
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
            for (; tb - i >= 32u; i += 32u) {
                const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
                const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16u));
                const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d0, x0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), _mm_xor_si128(d1, x1));
            }
            for (; tb - i >= 16u; i += 16u) {
                const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
                const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d0, x0));
            }
            for (; i < tb; ++i) {
                dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
            }
        }
        return;
    }
    std::size_t i = 0u;
    for (; tb - i >= 32u; i += 32u) {
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u));
        __m128i p0       = ssse3_mul_vec(x0, lo, hi, mask_0f);
        __m128i p1       = ssse3_mul_vec(x1, lo, hi, mask_0f);
        if constexpr (!kFirst) {
            p0 = _mm_xor_si128(p0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)));
            p1 = _mm_xor_si128(p1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16u)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), p0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), p1);
    }
    for (; tb - i >= 16u; i += 16u) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m128i p       = ssse3_mul_vec(x, lo, hi, mask_0f);
        if constexpr (!kFirst) {
            p = _mm_xor_si128(p, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), p);
    }
    for (; i < tb; ++i) {
        const uint8_t p = ssse3_gf8_byte(w, src[i]);
        dst[i] = kFirst ? p : static_cast<uint8_t>(dst[i] ^ p);
    }
}

template <bool kFirst>
inline void ssse3_acc2_tile_tbl(
    uint8_t*       dst0,
    uint8_t*       dst1,
    const uint8_t* src,
    uint8_t        w0,
    uint8_t        w1,
    __m128i        lo0,
    __m128i        hi0,
    __m128i        lo1,
    __m128i        hi1,
    std::size_t    tb,
    __m128i        mask_0f) noexcept {
    if (w0 <= 1u || w1 <= 1u) {
        ssse3_acc1_tile_tbl<kFirst>(dst0, src, w0, lo0, hi0, tb, mask_0f);
        ssse3_acc1_tile_tbl<kFirst>(dst1, src, w1, lo1, hi1, tb, mask_0f);
        return;
    }
    std::size_t i = 0u;
    for (; tb - i >= 16u; i += 16u) {
        const __m128i x    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i x_lo = _mm_and_si128(x, mask_0f);
        const __m128i x_hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
        __m128i p0 = _mm_xor_si128(
            _mm_shuffle_epi8(lo0, x_lo),
            _mm_shuffle_epi8(hi0, x_hi));
        __m128i p1 = _mm_xor_si128(
            _mm_shuffle_epi8(lo1, x_lo),
            _mm_shuffle_epi8(hi1, x_hi));
        if constexpr (!kFirst) {
            p0 = _mm_xor_si128(p0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0 + i)));
            p1 = _mm_xor_si128(p1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst1 + i)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst0 + i), p0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1 + i), p1);
    }
    for (; i < tb; ++i) {
        const uint8_t x  = src[i];
        const uint8_t p0 = ssse3_gf8_byte(w0, x);
        const uint8_t p1 = ssse3_gf8_byte(w1, x);
        dst0[i] = kFirst ? p0 : static_cast<uint8_t>(dst0[i] ^ p0);
        dst1[i] = kFirst ? p1 : static_cast<uint8_t>(dst1[i] ^ p1);
    }
}

template <bool kFirst>
inline void ssse3_acc_rows_tile(
    uint8_t* const dst[4],
    const uint8_t* src,
    const uint8_t  w[4],
    uint32_t       n_rows,
    std::size_t    tb,
    __m128i        mask_0f) noexcept {
    if (n_rows == 1u) {
        const __m128i lo0 = (w[0] > 1u) ? ssse3_load_lo(w[0]) : mask_0f;
        const __m128i hi0 = (w[0] > 1u) ? ssse3_load_hi(w[0]) : mask_0f;
        ssse3_acc1_tile_tbl<kFirst>(dst[0], src, w[0], lo0, hi0, tb, mask_0f);
        return;
    }
    {
        const __m128i lo0 = (w[0] > 1u) ? ssse3_load_lo(w[0]) : mask_0f;
        const __m128i hi0 = (w[0] > 1u) ? ssse3_load_hi(w[0]) : mask_0f;
        const __m128i lo1 = (w[1] > 1u) ? ssse3_load_lo(w[1]) : mask_0f;
        const __m128i hi1 = (w[1] > 1u) ? ssse3_load_hi(w[1]) : mask_0f;
        ssse3_acc2_tile_tbl<kFirst>(dst[0], dst[1], src, w[0], w[1], lo0, hi0, lo1, hi1, tb, mask_0f);
    }
    if (n_rows == 3u) {
        const __m128i lo2 = (w[2] > 1u) ? ssse3_load_lo(w[2]) : mask_0f;
        const __m128i hi2 = (w[2] > 1u) ? ssse3_load_hi(w[2]) : mask_0f;
        ssse3_acc1_tile_tbl<kFirst>(dst[2], src, w[2], lo2, hi2, tb, mask_0f);
    } else if (n_rows == 4u) {
        const __m128i lo2 = (w[2] > 1u) ? ssse3_load_lo(w[2]) : mask_0f;
        const __m128i hi2 = (w[2] > 1u) ? ssse3_load_hi(w[2]) : mask_0f;
        const __m128i lo3 = (w[3] > 1u) ? ssse3_load_lo(w[3]) : mask_0f;
        const __m128i hi3 = (w[3] > 1u) ? ssse3_load_hi(w[3]) : mask_0f;
        ssse3_acc2_tile_tbl<kFirst>(dst[2], dst[3], src, w[2], w[3], lo2, hi2, lo3, hi3, tb, mask_0f);
    }
}

inline void ssse3_emit_mode1_row(
    uint8_t*       out,
    const uint8_t* bv,
    const uint8_t* peer,
    bool           is_uf,
    std::size_t    tb,
    uint8_t        inv_c,
    uint8_t        inv_c_c1,
    __m128i        lo_ic,
    __m128i        hi_ic,
    __m128i        lo_ic1,
    __m128i        hi_ic1,
    __m128i        mask_0f) noexcept {
    if (is_uf) {
        std::memcpy(out, bv, tb);
        return;
    }
    std::size_t i = 0u;
    if (peer != nullptr) {
        if (static_cast<uint8_t>(inv_c ^ inv_c_c1) == 1u) {
            for (; tb - i >= 16u; i += 16u) {
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bv + i));
                const __m128i pv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(peer + i));
                const __m128i p0 = ssse3_mul_vec(_mm_xor_si128(v0, pv), lo_ic, hi_ic, mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(pv, p0));
            }
            for (; i < tb; ++i) {
                const uint8_t pv = peer[i];
                out[i] = static_cast<uint8_t>(pv ^ ssse3_gf8_byte(inv_c, static_cast<uint8_t>(bv[i] ^ pv)));
            }
        } else {
            for (; tb - i >= 16u; i += 16u) {
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bv + i));
                const __m128i pv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(peer + i));
                const __m128i p0 = ssse3_mul_vec(v0, lo_ic, hi_ic, mask_0f);
                const __m128i p1 = ssse3_mul_vec(pv, lo_ic1, hi_ic1, mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(p0, p1));
            }
            for (; i < tb; ++i) {
                out[i] = static_cast<uint8_t>(
                    ssse3_gf8_byte(inv_c, bv[i]) ^ ssse3_gf8_byte(inv_c_c1, peer[i]));
            }
        }
        return;
    }
    for (; tb - i >= 32u; i += 32u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bv + i));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bv + i + 16u));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), ssse3_mul_vec(v0, lo_ic, hi_ic, mask_0f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 16u), ssse3_mul_vec(v1, lo_ic, hi_ic, mask_0f));
    }
    for (; tb - i >= 16u; i += 16u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bv + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), ssse3_mul_vec(v0, lo_ic, hi_ic, mask_0f));
    }
    for (; i < tb; ++i) {
        out[i] = ssse3_gf8_byte(inv_c, bv[i]);
    }
}

inline void ssse3_couple_pair_128(
    __m128i va, __m128i vb, uint8_t c,
    __m128i zero, __m128i poly, __m128i lo_c, __m128i hi_c, __m128i mask_0f,
    __m128i& oa, __m128i& ob) noexcept {
    const __m128i d = _mm_xor_si128(va, vb);
    const __m128i t = (c == 0x02u) ? ssse3_xtime_vec(d, zero, poly) : ssse3_mul_vec(d, lo_c, hi_c, mask_0f);
    oa = _mm_xor_si128(va, t);
    ob = _mm_xor_si128(vb, t);
}

inline void ssse3_plane_16_rc4(
    uint8_t* bp_u, std::size_t len, std::size_t off, bool accum,
    __m128i v0, __m128i v1, __m128i v2, __m128i v3,
    const __m128i lo_h[4][4], const __m128i hi_h[4][4], __m128i mask_0f) noexcept {
    const __m128i v0l = _mm_and_si128(v0, mask_0f), v0h = _mm_and_si128(_mm_srli_epi16(v0, 4), mask_0f);
    const __m128i v1l = _mm_and_si128(v1, mask_0f), v1h = _mm_and_si128(_mm_srli_epi16(v1, 4), mask_0f);
    const __m128i v2l = _mm_and_si128(v2, mask_0f), v2h = _mm_and_si128(_mm_srli_epi16(v2, 4), mask_0f);
    const __m128i v3l = _mm_and_si128(v3, mask_0f), v3h = _mm_and_si128(_mm_srli_epi16(v3, 4), mask_0f);
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint8_t* d = bp_u + static_cast<std::size_t>(r) * len + off;
        __m128i a = accum ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(d)) : _mm_setzero_si128();
        a = _mm_xor_si128(a, _mm_xor_si128(_mm_shuffle_epi8(lo_h[r][0], v0l), _mm_shuffle_epi8(hi_h[r][0], v0h)));
        a = _mm_xor_si128(a, _mm_xor_si128(_mm_shuffle_epi8(lo_h[r][1], v1l), _mm_shuffle_epi8(hi_h[r][1], v1h)));
        a = _mm_xor_si128(a, _mm_xor_si128(_mm_shuffle_epi8(lo_h[r][2], v2l), _mm_shuffle_epi8(hi_h[r][2], v2h)));
        a = _mm_xor_si128(a, _mm_xor_si128(_mm_shuffle_epi8(lo_h[r][3], v3l), _mm_shuffle_epi8(hi_h[r][3], v3h)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), a);
    }
}

} // namespace

LYNX_NOINLINE void clay_encode_group_q4_ssse3(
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
    const __m128i     mask_0f  = _mm_set1_epi8(0x0F);
    const __m128i     zero128  = _mm_setzero_si128();
    const __m128i     poly128  = _mm_set1_epi8(0x1D);
    const __m128i     lo_c     = ssse3_load_lo(c);
    const __m128i     hi_c     = ssse3_load_hi(c);

    constexpr std::size_t kStkTileBytes  = 64u;
    constexpr std::size_t kFullTileBytes = 256u;
    alignas(16) uint8_t fb_stk[12][kStkTileBytes];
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

    __m128i lo_h[4][4];
    __m128i hi_h[4][4];
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            lo_h[r][j] = ssse3_load_lo(args->h_grp[r][j]);
            hi_h[r][j] = ssse3_load_hi(args->h_grp[r][j]);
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

        if (real_cnt == 4u && len <= 64u && len >= 16u && (len & 15u) == 0u) {
            for (std::size_t off = 0u; off < len; off += 16u) {
                __m128i u10, u01, u20, u02, u30, u03, u21, u12, u31, u13, u32, u23;
                ssse3_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][0] + off)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][1] + off)), c, zero128, poly128, lo_c, hi_c, mask_0f, u10, u01);
                ssse3_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][0] + off)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][2] + off)), c, zero128, poly128, lo_c, hi_c, mask_0f, u20, u02);
                ssse3_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][0] + off)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][3] + off)), c, zero128, poly128, lo_c, hi_c, mask_0f, u30, u03);
                ssse3_plane_16_rc4(bp_u[0], len, off, accum, _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][0] + off)), u01, u02, u03, lo_h, hi_h, mask_0f);
                ssse3_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][1] + off)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][2] + off)), c, zero128, poly128, lo_c, hi_c, mask_0f, u21, u12);
                ssse3_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][1] + off)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][3] + off)), c, zero128, poly128, lo_c, hi_c, mask_0f, u31, u13);
                ssse3_plane_16_rc4(bp_u[1], len, off, accum, u10, _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][1] + off)), u12, u13, lo_h, hi_h, mask_0f);
                ssse3_couple_pair_128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][2] + off)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][3] + off)), c, zero128, poly128, lo_c, hi_c, mask_0f, u32, u23);
                ssse3_plane_16_rc4(bp_u[2], len, off, accum, u20, u21, _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][2] + off)), u23, lo_h, hi_h, mask_0f);
                ssse3_plane_16_rc4(bp_u[3], len, off, accum, u30, u31, u32, _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][3] + off)), lo_h, hi_h, mask_0f);
            }
            continue;
        }

        if (real_cnt == 4u) {
                for (std::size_t off = 0u; off < len; off += kGroupTileBytes) {
                    const std::size_t tb = (len - off >= kGroupTileBytes) ? kGroupTileBytes : (len - off);
                    ssse3_couple_pair_tile(fb[0],  fb[1],  in_p[1][0] + off, in_p[0][1] + off, tb, c, lo_c, hi_c, mask_0f);
                    ssse3_couple_pair_tile(fb[2],  fb[3],  in_p[2][0] + off, in_p[0][2] + off, tb, c, lo_c, hi_c, mask_0f);
                    ssse3_couple_pair_tile(fb[4],  fb[5],  in_p[2][1] + off, in_p[1][2] + off, tb, c, lo_c, hi_c, mask_0f);
                    ssse3_couple_pair_tile(fb[6],  fb[7],  in_p[3][0] + off, in_p[0][3] + off, tb, c, lo_c, hi_c, mask_0f);
                    ssse3_couple_pair_tile(fb[8],  fb[9],  in_p[3][1] + off, in_p[1][3] + off, tb, c, lo_c, hi_c, mask_0f);
                    ssse3_couple_pair_tile(fb[10], fb[11], in_p[3][2] + off, in_p[2][3] + off, tb, c, lo_c, hi_c, mask_0f);

                    const uint8_t* const src_m[4][4] = {
                        { in_p[0][0] + off, fb[1],           fb[3],           fb[7]            },
                        { fb[0],            in_p[1][1] + off, fb[5],          fb[9]            },
                        { fb[2],            fb[4],            in_p[2][2] + off, fb[11]         },
                        { fb[6],            fb[8],            fb[10],          in_p[3][3] + off }
                    };

                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint8_t w0 = args->h_grp[0][j];
                        const uint8_t w1 = args->h_grp[1][j];
                        const uint8_t w2 = args->h_grp[2][j];
                        const uint8_t w3 = args->h_grp[3][j];
                        const __m128i l0 = lo_h[0][j], h0 = hi_h[0][j];
                        const __m128i l1 = lo_h[1][j], h1 = hi_h[1][j];
                        const __m128i l2 = lo_h[2][j], h2 = hi_h[2][j];
                        const __m128i l3 = lo_h[3][j], h3 = hi_h[3][j];
                        if (!accum && j == 0u) {
                            for (uint32_t u = 0u; u < 4u; ++u) {
                                ssse3_acc2_tile_tbl<true>(
                                    bp_u[u] + 0u * len + off, bp_u[u] + 1u * len + off,
                                    src_m[u][0], w0, w1, l0, h0, l1, h1, tb, mask_0f);
                                ssse3_acc2_tile_tbl<true>(
                                    bp_u[u] + 2u * len + off, bp_u[u] + 3u * len + off,
                                    src_m[u][0], w2, w3, l2, h2, l3, h3, tb, mask_0f);
                            }
                        } else {
                            for (uint32_t u = 0u; u < 4u; ++u) {
                                ssse3_acc2_tile_tbl<false>(
                                    bp_u[u] + 0u * len + off, bp_u[u] + 1u * len + off,
                                    src_m[u][j], w0, w1, l0, h0, l1, h1, tb, mask_0f);
                                ssse3_acc2_tile_tbl<false>(
                                    bp_u[u] + 2u * len + off, bp_u[u] + 3u * len + off,
                                    src_m[u][j], w2, w3, l2, h2, l3, h3, tb, mask_0f);
                            }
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
                            ssse3_couple_pair_tile(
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
                                    ssse3_acc2_tile_tbl<true>(dst4[0], dst4[1], src, w0, w1,
                                        lo_h[0][j], hi_h[0][j], lo_h[1][j], hi_h[1][j], tb, mask_0f);
                                    ssse3_acc2_tile_tbl<true>(dst4[2], dst4[3], src, w2, w3,
                                        lo_h[2][j], hi_h[2][j], lo_h[3][j], hi_h[3][j], tb, mask_0f);
                                    first = false;
                                } else {
                                    ssse3_acc2_tile_tbl<false>(dst4[0], dst4[1], src, w0, w1,
                                        lo_h[0][j], hi_h[0][j], lo_h[1][j], hi_h[1][j], tb, mask_0f);
                                    ssse3_acc2_tile_tbl<false>(dst4[2], dst4[3], src, w2, w3,
                                        lo_h[2][j], hi_h[2][j], lo_h[3][j], hi_h[3][j], tb, mask_0f);
                                }
                            }
                            for (uint32_t j = real_cnt; j < 4u; ++j) {
                                const uint8_t w[4] = {
                                    args->h_grp_c[0][j], args->h_grp_c[1][j],
                                    args->h_grp_c[2][j], args->h_grp_c[3][j]
                                };
                                if (first) {
                                    ssse3_acc_rows_tile<true>(dst4, in_p[j][u] + off, w, 4u, tb, mask_0f);
                                    first = false;
                                } else {
                                    ssse3_acc_rows_tile<false>(dst4, in_p[j][u] + off, w, 4u, tb, mask_0f);
                                }
                            }
                        } else {
                            for (uint32_t j = 0u; j < real_cnt; ++j) {
                                const uint8_t w[4] = {
                                    args->h_grp_c1[0][j], args->h_grp_c1[1][j],
                                    args->h_grp_c1[2][j], args->h_grp_c1[3][j]
                                };
                                if (first) {
                                    ssse3_acc_rows_tile<true>(dst4, in_p[u][j] + off, w, 4u, tb, mask_0f);
                                    first = false;
                                } else {
                                    ssse3_acc_rows_tile<false>(dst4, in_p[u][j] + off, w, 4u, tb, mask_0f);
                                }
                            }
                        }
                    }
                }
            }
    }
}

LYNX_NOINLINE void clay_uncouple_parity_q4_ssse3(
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
    const __m128i     mask_0f = _mm_set1_epi8(0x0F);
    const __m128i     lo_c    = ssse3_load_lo(c);
    const __m128i     hi_c    = ssse3_load_hi(c);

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
                ssse3_scale_one(dst, src, args->row_scale[u], len);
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
                    ssse3_scale_one(out1, bp1, args->row_scale[j], len);
                    ssse3_scale_one(out2, bp2, args->row_scale[u], len);
                    ssse3_couple_pair_tile(out1, out2, out1, out2, len, c, lo_c, hi_c, mask_0f);
                } else {
                    ssse3_couple_pair_tile(out1, out2, bp1, bp2, len, c, lo_c, hi_c, mask_0f);
                }
            }
        }
    }
}

LYNX_NOINLINE void clay_encode_fused_pair_q4_ssse3(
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
                clay_encode_group_q4_ssse3(&lg);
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
                clay_uncouple_parity_q4_ssse3(&lu);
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


LYNX_NOINLINE void clay_couple_matvec_r4_batch_ssse3(
    const ClayCoupleMatvecR4Args* jobs,
    std::size_t                   job_count) noexcept {
    if (!jobs || job_count == 0u) {
        return;
    }
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i zero    = _mm_setzero_si128();
    const __m128i poly    = _mm_set1_epi8(0x1D);

    for (std::size_t ji = 0u; ji < job_count; ++ji) {
        const ClayCoupleMatvecR4Args& job = jobs[ji];
        const std::size_t len    = job.len;
        const uint32_t    n_rows = job.n_rows;
        if (len == 0u || n_rows == 0u || n_rows > 4u) {
            continue;
        }
        const uint8_t mode   = job.uncouple_mode;
        const __m128i lo_ic  = ssse3_load_lo(job.inv_c);
        const __m128i hi_ic  = ssse3_load_hi(job.inv_c);
        const __m128i lo_ic1 = ssse3_load_lo(job.inv_c_c1);
        const __m128i hi_ic1 = ssse3_load_hi(job.inv_c_c1);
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
                ssse3_emit_mode1_row(
                    job.out_ptrs[j], job.single_ptrs[j], is_uf ? nullptr : job.peer_ptrs[j],
                    is_uf, len, job.inv_c, job.inv_c_c1,
                    lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
            }
            continue;
        }

        const uint8_t c    = job.coupling_c;
        const __m128i lo_c = ssse3_load_lo(c);
        const __m128i hi_c = ssse3_load_hi(c);
        __m128i       nz_vec = zero;
        uint8_t       nz_s   = 0u;

        auto acc1 = [&](__m128i acc, __m128i x, __m128i x_lo, __m128i x_hi, uint8_t w) noexcept -> __m128i {
            if (w == 0u) {
                return acc;
            }
            if (w == 1u) {
                return _mm_xor_si128(acc, x);
            }
            return _mm_xor_si128(
                acc,
                _mm_xor_si128(
                    _mm_shuffle_epi8(ssse3_load_lo(w), x_lo),
                    _mm_shuffle_epi8(ssse3_load_hi(w), x_hi)));
        };

        std::size_t i = 0u;
        if (n_rows == 4u && len < 576u && job.n_single <= 16u && job.n_pair <= 16u) {
            const bool one_mul_m1 = (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u);
            for (; len - i >= 16u; i += 16u) {
                __m128i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
                for (std::size_t k = 0u; k < job.n_single; ++k) {
                    const __m128i x    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.single_ptrs[k] + i));
                    const __m128i x_lo = _mm_and_si128(x, mask_0f);
                    const __m128i x_hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
                    const uint8_t* w   = job.single_w + k * 4u;
                    a0 = acc1(a0, x, x_lo, x_hi, w[0]);
                    a1 = acc1(a1, x, x_lo, x_hi, w[1]);
                    a2 = acc1(a2, x, x_lo, x_hi, w[2]);
                    a3 = acc1(a3, x, x_lo, x_hi, w[3]);
                }
                for (std::size_t k = 0u; k < job.n_pair; ++k) {
                    const __m128i aa   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.pair_a[k] + i));
                    const __m128i ba   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.pair_b[k] + i));
                    const __m128i d    = _mm_xor_si128(aa, ba);
                    const __m128i t    = (c == 0x02u)
                                             ? ssse3_xtime_vec(d, zero, poly)
                                             : ssse3_mul_vec(d, lo_c, hi_c, mask_0f);
                    const __m128i v    = _mm_xor_si128(aa, t);
                    const __m128i v_lo = _mm_and_si128(v, mask_0f);
                    const __m128i v_hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
                    const uint8_t* w   = job.pair_w + k * 4u;
                    a0 = acc1(a0, v, v_lo, v_hi, w[0]);
                    a1 = acc1(a1, v, v_lo, v_hi, w[1]);
                    a2 = acc1(a2, v, v_lo, v_hi, w[2]);
                    a3 = acc1(a3, v, v_lo, v_hi, w[3]);
                }
                if (mode == 0u) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[0] + i), a0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[1] + i), a1);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[2] + i), a2);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[3] + i), a3);
                } else if (mode == 1u) {
                    const __m128i av[4] = { a0, a1, a2, a3 };
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        if (j == job.uf_slot) {
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), av[j]);
                        } else if (job.peer_ptrs[j] != nullptr) {
                            const __m128i pv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.peer_ptrs[j] + i));
                            if (one_mul_m1) {
                                const __m128i p0 = ssse3_mul_vec(_mm_xor_si128(av[j], pv), lo_ic, hi_ic, mask_0f);
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), _mm_xor_si128(pv, p0));
                            } else {
                                const __m128i p0 = ssse3_mul_vec(av[j], lo_ic, hi_ic, mask_0f);
                                const __m128i p1 = ssse3_mul_vec(pv, lo_ic1, hi_ic1, mask_0f);
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), _mm_xor_si128(p0, p1));
                            }
                        } else {
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i),
                                ssse3_mul_vec(av[j], lo_ic, hi_ic, mask_0f));
                        }
                    }
                } else {
                    nz_vec = _mm_or_si128(nz_vec, _mm_or_si128(_mm_or_si128(a0, a1), _mm_or_si128(a2, a3)));
                }
            }
        }
        for (; len - i >= 16u; i += 16u) {
            const bool do_pf = ((i & 48u) == 0u) && (len - i >= 576u);
            __m128i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const uint8_t* p   = job.single_ptrs[k] + i;
                if (do_pf) {
                    _mm_prefetch(reinterpret_cast<const char*>(p + 512u), _MM_HINT_T0);
                }
                const __m128i x    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                const __m128i x_lo = _mm_and_si128(x, mask_0f);
                const __m128i x_hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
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
                const __m128i aa   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pa));
                const __m128i ba   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb));
                const __m128i d    = _mm_xor_si128(aa, ba);
                const __m128i t    = (c == 0x02u)
                                         ? ssse3_xtime_vec(d, zero, poly)
                                         : ssse3_mul_vec(d, lo_c, hi_c, mask_0f);
                const __m128i v    = _mm_xor_si128(aa, t);
                const __m128i v_lo = _mm_and_si128(v, mask_0f);
                const __m128i v_hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
                const uint8_t* w   = job.pair_w + k * 4u;
                a0 = acc1(a0, v, v_lo, v_hi, w[0]);
                if (n_rows > 1u) a1 = acc1(a1, v, v_lo, v_hi, w[1]);
                if (n_rows > 2u) a2 = acc1(a2, v, v_lo, v_hi, w[2]);
                if (n_rows > 3u) a3 = acc1(a3, v, v_lo, v_hi, w[3]);
            }
            if (mode == 0u) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[0] + i), a0);
                if (n_rows > 1u) _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[1] + i), a1);
                if (n_rows > 2u) _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[2] + i), a2);
                if (n_rows > 3u) _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[3] + i), a3);
            } else if (mode == 1u) {
                const __m128i av[4] = { a0, a1, a2, a3 };
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (j == job.uf_slot) {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), av[j]);
                    } else if (job.peer_ptrs[j] != nullptr) {
                        const __m128i pv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.peer_ptrs[j] + i));
                        if (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u) {
                            const __m128i p0 = ssse3_mul_vec(_mm_xor_si128(av[j], pv), lo_ic, hi_ic, mask_0f);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), _mm_xor_si128(pv, p0));
                        } else {
                            const __m128i p0 = ssse3_mul_vec(av[j], lo_ic, hi_ic, mask_0f);
                            const __m128i p1 = ssse3_mul_vec(pv, lo_ic1, hi_ic1, mask_0f);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), _mm_xor_si128(p0, p1));
                        }
                    } else {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i),
                            ssse3_mul_vec(av[j], lo_ic, hi_ic, mask_0f));
                    }
                }
            } else {
                nz_vec = _mm_or_si128(nz_vec, _mm_or_si128(_mm_or_si128(a0, a1), _mm_or_si128(a2, a3)));
            }
        }
        for (; i < len; ++i) {
            uint8_t acc[4] = { 0u, 0u, 0u, 0u };
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const uint8_t x = job.single_ptrs[k][i];
                const uint8_t* w = job.single_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ ssse3_gf8_byte(w[r], x));
                }
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                const uint8_t a = job.pair_a[k][i];
                const uint8_t b = job.pair_b[k][i];
                const uint8_t v = static_cast<uint8_t>(a ^ ssse3_gf8_byte(c, static_cast<uint8_t>(a ^ b)));
                const uint8_t* w = job.pair_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ ssse3_gf8_byte(w[r], v));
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
                            ssse3_gf8_byte(job.inv_c, acc[j]) ^
                            ssse3_gf8_byte(job.inv_c_c1, job.peer_ptrs[j][i]));
                    } else {
                        job.out_ptrs[j][i] = ssse3_gf8_byte(job.inv_c, acc[j]);
                    }
                }
            } else {
                for (uint32_t r = 0u; r < n_rows; ++r) nz_s = static_cast<uint8_t>(nz_s | acc[r]);
            }
        }
        /* Strictly SSE2 zero-check (0 SSE4.1 ptest!). */
        if (mode == 2u && (nz_s != 0u || _mm_movemask_epi8(_mm_cmpeq_epi8(nz_vec, zero)) != 0xFFFF)) {
            if (job.out_nonzero != nullptr) {
                *job.out_nonzero = 1u;
                return;
            }
        }
    }
}

LYNX_NOINLINE void clay_sparse_matvec_4row_batch_ssse3(
    const ClaySparse4RowTile* tiles,
    std::size_t               tile_count,
    std::size_t               len) noexcept {
    if (!tiles || tile_count == 0u || len == 0u) {
        return;
    }
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    alignas(16) uint8_t acc[4][kSsse3TileBytes];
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
        for (std::size_t off = 0u; off < len; off += kSsse3TileBytes) {
            const std::size_t tb = (len - off >= kSsse3TileBytes) ? kSsse3TileBytes : (len - off);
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
                    ssse3_acc_rows_tile<true>(acc_ptrs, t.col_ptrs[c] + off, w, n_rows, tb, mask_0f);
                    first = false;
                } else {
                    ssse3_acc_rows_tile<false>(acc_ptrs, t.col_ptrs[c] + off, w, n_rows, tb, mask_0f);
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


LYNX_NOINLINE void clay_uncouple_pair_q4_ssse3(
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

    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i lo_ic1  = ssse3_load_lo(ic1), hi_ic1 = ssse3_load_hi(ic1);
    const __m128i lo_c    = ssse3_load_lo(c),   hi_c   = ssse3_load_hi(c);
    alignas(16) __m128i lk[4] = { ssse3_load_lo(k00), ssse3_load_lo(k01), ssse3_load_lo(k10), ssse3_load_lo(k11) };
    alignas(16) __m128i hk[4] = { ssse3_load_hi(k00), ssse3_load_hi(k01), ssse3_load_hi(k10), ssse3_load_hi(k11) };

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
            for (; i + 16u <= len; i += 16u) {
                const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + i));
                const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + i));
                const __m128i vy0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y0 + i));
                const __m128i vy1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y1 + i));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d0_s0 + i), ssse3_mul_vec(vx0, lo_ic1, hi_ic1, mask_0f));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d0_s1 + i), ssse3_mul_vec(vx1, lo_ic1, hi_ic1, mask_0f));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d1_s0 + i), ssse3_mul_vec(vy0, lo_ic1, hi_ic1, mask_0f));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d1_s1 + i), ssse3_mul_vec(vy1, lo_ic1, hi_ic1, mask_0f));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d0_e0 + i), _mm_loadu_si128(reinterpret_cast<const __m128i*>(u0 + i)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d1_e1 + i), _mm_loadu_si128(reinterpret_cast<const __m128i*>(u1 + i)));
                const __m128i b01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v0 + i));
                const __m128i b10 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v1 + i));
                const __m128i t   = ssse3_mul_vec(_mm_xor_si128(b01, b10), lo_c, hi_c, mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d0_e1 + i), _mm_xor_si128(b01, t));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d1_e0 + i), _mm_xor_si128(b10, t));
            }
        } else {
            for (; i + 16u <= len; i += 16u) {
                const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + i));
                const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + i));
                const __m128i x0l = _mm_and_si128(vx0, mask_0f), x0h = _mm_and_si128(_mm_srli_epi16(vx0, 4), mask_0f);
                const __m128i x1l = _mm_and_si128(vx1, mask_0f), x1h = _mm_and_si128(_mm_srli_epi16(vx1, 4), mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d0_s0 + i), _mm_xor_si128(_mm_shuffle_epi8(lo_ic1, x0l), _mm_shuffle_epi8(hi_ic1, x0h)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d0_s1 + i), _mm_xor_si128(_mm_shuffle_epi8(lo_ic1, x1l), _mm_shuffle_epi8(hi_ic1, x1h)));
                const __m128i b00 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(u0 + i)),
                    _mm_xor_si128(
                        _mm_xor_si128(_mm_shuffle_epi8(lk[0], x0l), _mm_shuffle_epi8(hk[0], x0h)),
                        _mm_xor_si128(_mm_shuffle_epi8(lk[1], x1l), _mm_shuffle_epi8(hk[1], x1h))));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d0_e0 + i), b00);
                const __m128i b10 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(v1 + i)),
                    _mm_xor_si128(
                        _mm_xor_si128(_mm_shuffle_epi8(lk[2], x0l), _mm_shuffle_epi8(hk[2], x0h)),
                        _mm_xor_si128(_mm_shuffle_epi8(lk[3], x1l), _mm_shuffle_epi8(hk[3], x1h))));

                const __m128i vy0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y0 + i));
                const __m128i vy1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y1 + i));
                const __m128i y0l = _mm_and_si128(vy0, mask_0f), y0h = _mm_and_si128(_mm_srli_epi16(vy0, 4), mask_0f);
                const __m128i y1l = _mm_and_si128(vy1, mask_0f), y1h = _mm_and_si128(_mm_srli_epi16(vy1, 4), mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d1_s0 + i), _mm_xor_si128(_mm_shuffle_epi8(lo_ic1, y0l), _mm_shuffle_epi8(hi_ic1, y0h)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d1_s1 + i), _mm_xor_si128(_mm_shuffle_epi8(lo_ic1, y1l), _mm_shuffle_epi8(hi_ic1, y1h)));
                const __m128i b11 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(u1 + i)),
                    _mm_xor_si128(
                        _mm_xor_si128(_mm_shuffle_epi8(lk[2], y0l), _mm_shuffle_epi8(hk[2], y0h)),
                        _mm_xor_si128(_mm_shuffle_epi8(lk[3], y1l), _mm_shuffle_epi8(hk[3], y1h))));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d1_e1 + i), b11);
                const __m128i b01 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(v0 + i)),
                    _mm_xor_si128(
                        _mm_xor_si128(_mm_shuffle_epi8(lk[0], y0l), _mm_shuffle_epi8(hk[0], y0h)),
                        _mm_xor_si128(_mm_shuffle_epi8(lk[1], y1l), _mm_shuffle_epi8(hk[1], y1h))));

                const __m128i t = ssse3_mul_vec(_mm_xor_si128(b01, b10), lo_c, hi_c, mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d0_e1 + i), _mm_xor_si128(b01, t));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d1_e0 + i), _mm_xor_si128(b10, t));
            }
        }
        for (; i < len; ++i) {
            const uint8_t bx0 = x0[i], bx1 = x1[i], by0 = y0[i], by1 = y1[i];
            d0_s0[i] = ssse3_gf8_byte(ic1, bx0);
            d0_s1[i] = ssse3_gf8_byte(ic1, bx1);
            d1_s0[i] = ssse3_gf8_byte(ic1, by0);
            d1_s1[i] = ssse3_gf8_byte(ic1, by1);
            const uint8_t b00 = kf ? static_cast<uint8_t>(u0[i] ^ ssse3_gf8_byte(k00, bx0) ^ ssse3_gf8_byte(k01, bx1)) : u0[i];
            const uint8_t b11 = kf ? static_cast<uint8_t>(u1[i] ^ ssse3_gf8_byte(k10, by0) ^ ssse3_gf8_byte(k11, by1)) : u1[i];
            const uint8_t b01 = kf ? static_cast<uint8_t>(v0[i] ^ ssse3_gf8_byte(k00, by0) ^ ssse3_gf8_byte(k01, by1)) : v0[i];
            const uint8_t b10 = kf ? static_cast<uint8_t>(v1[i] ^ ssse3_gf8_byte(k10, bx0) ^ ssse3_gf8_byte(k11, bx1)) : v1[i];
            d0_e0[i] = b00;
            d1_e1[i] = b11;
            const uint8_t t = ssse3_gf8_byte(c, static_cast<uint8_t>(b01 ^ b10));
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
