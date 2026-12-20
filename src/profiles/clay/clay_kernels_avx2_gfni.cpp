/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_avx2_gfni.cpp — Isolated x86-64 AVX2+GFNI Clay Coupled-Pair Kernels.
 * Uses strictly VEX-encoded AVX2 + VEX vgf2p8affineqb over GF(2^8) 0x11D (0 EVEX, 0 ZMM, 0 FMA, 0 vpclmul).
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include <cstring>
#include <immintrin.h>

namespace lynx_clay {

namespace {

inline uint8_t avx2_gfni_gf8_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

inline __m256i avx2_gfni_bcast256(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<int64_t>(lynx_internal::kGf8Tables.mul_mat_11d[c]));
}

inline __m128i avx2_gfni_bcast128(uint8_t c) noexcept {
    return _mm_set1_epi64x(static_cast<int64_t>(lynx_internal::kGf8Tables.mul_mat_11d[c]));
}

inline void avx2_gfni_scale_one(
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
    const __m256i vc256 = avx2_gfni_bcast256(c);
    std::size_t i = 0u;
    for (; bytes - i >= 32u; i += 32u) {
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(out + i),
            _mm256_gf2p8affine_epi64_epi8(vx, vc256, 0));
    }
    if (bytes - i >= 16u) {
        const __m128i vc128 = avx2_gfni_bcast128(c);
        const __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(out + i),
            _mm_gf2p8affine_epi64_epi8(vx, vc128, 0));
        i += 16u;
    }
    for (; i < bytes; ++i) {
        out[i] = avx2_gfni_gf8_byte(c, src[i]);
    }
}

} // namespace

LYNX_NOINLINE void clay_couple_pair_avx2_gfni(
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
    const __m256i vc256 = avx2_gfni_bcast256(c);
    std::size_t i = 0u;
    for (; bytes - i >= 32u; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i u  = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va, vb), vc256, 0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i), _mm256_xor_si256(va, u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i), _mm256_xor_si256(vb, u));
    }
    if (bytes - i >= 16u) {
        const __m128i vc128 = avx2_gfni_bcast128(c);
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i u  = _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(va, vb), vc128, 0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_a + i), _mm_xor_si128(va, u));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + i), _mm_xor_si128(vb, u));
        i += 16u;
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = avx2_gfni_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out_a[i] = static_cast<uint8_t>(va ^ u);
        out_b[i] = static_cast<uint8_t>(vb ^ u);
    }
}

LYNX_NOINLINE void clay_couple_one_avx2_gfni(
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
    const __m256i vc256 = avx2_gfni_bcast256(c);
    std::size_t i = 0u;
    for (; bytes - i >= 32u; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i u  = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va, vb), vc256, 0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(va, u));
    }
    if (bytes - i >= 16u) {
        const __m128i vc128 = avx2_gfni_bcast128(c);
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i u  = _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(va, vb), vc128, 0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(va, u));
        i += 16u;
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = avx2_gfni_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out[i] = static_cast<uint8_t>(va ^ u);
    }
}

LYNX_NOINLINE void clay_lincomb2_avx2_gfni(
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
        avx2_gfni_scale_one(out, src1, c1, bytes);
        return;
    }
    if (c1 == 0u) {
        avx2_gfni_scale_one(out, src0, c0, bytes);
        return;
    }
    if (c0 == 1u && c1 == 1u) {
        std::size_t i = 0u;
        for (; bytes - i >= 32u; i += 32u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(v0, v1));
        }
        if (bytes - i >= 16u) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(v0, v1));
            i += 16u;
        }
        for (; i < bytes; ++i) {
            out[i] = static_cast<uint8_t>(src0[i] ^ src1[i]);
        }
        return;
    }
    const __m256i vc0 = avx2_gfni_bcast256(c0);
    const __m256i vc1 = avx2_gfni_bcast256(c1);
    std::size_t i = 0u;
    for (; bytes - i >= 32u; i += 32u) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i));
        const __m256i p0 = _mm256_gf2p8affine_epi64_epi8(x0, vc0, 0);
        const __m256i p1 = _mm256_gf2p8affine_epi64_epi8(x1, vc1, 0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(p0, p1));
    }
    if (bytes - i >= 16u) {
        const __m128i s0 = avx2_gfni_bcast128(c0);
        const __m128i s1 = avx2_gfni_bcast128(c1);
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + i));
        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + i));
        const __m128i p0 = _mm_gf2p8affine_epi64_epi8(x0, s0, 0);
        const __m128i p1 = _mm_gf2p8affine_epi64_epi8(x1, s1, 0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(p0, p1));
        i += 16u;
    }
    for (; i < bytes; ++i) {
        const uint8_t x0 = src0[i];
        const uint8_t x1 = src1[i];
        out[i] = static_cast<uint8_t>(avx2_gfni_gf8_byte(c0, x0) ^ avx2_gfni_gf8_byte(c1, x1));
    }
}

namespace {

inline void avx2_gfni_couple_pair_tile(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    __m256i        vc,
    std::size_t    n) noexcept {
    std::size_t i = 0u;
    for (; n - i >= 64u; i += 64u) {
        const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u));
        const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u));
        const __m256i t0  = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va0, vb0), vc, 0);
        const __m256i t1  = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va1, vb1), vc, 0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_a + i),       _mm256_xor_si256(va0, t0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_b + i),       _mm256_xor_si256(vb0, t0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_a + i + 32u), _mm256_xor_si256(va1, t1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_b + i + 32u), _mm256_xor_si256(vb1, t1));
    }
    for (; n - i >= 32u; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i t  = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va, vb), vc, 0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_a + i), _mm256_xor_si256(va, t));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_b + i), _mm256_xor_si256(vb, t));
    }
}

template <bool kAccum>
LYNX_NOINLINE void avx2_gfni_dense4x4_tile(
    uint8_t*       d0,
    uint8_t*       d1,
    uint8_t*       d2,
    uint8_t*       d3,
    const uint8_t* s0,
    const uint8_t* s1,
    const uint8_t* s2,
    const uint8_t* s3,
    const uint64_t hm64[4][4],
    std::size_t    tlen) noexcept {
    const uint8_t* const srcs[4] = { s0, s1, s2, s3 };
    std::size_t i = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; tlen - i >= 64u; i += 64u) {
        __m256i a0a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i))       : _mm256_setzero_si256();
        __m256i a0b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i + 32u)) : _mm256_setzero_si256();
        __m256i a1a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i))       : _mm256_setzero_si256();
        __m256i a1b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i + 32u)) : _mm256_setzero_si256();
        __m256i a2a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i))       : _mm256_setzero_si256();
        __m256i a2b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i + 32u)) : _mm256_setzero_si256();
        __m256i a3a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i))       : _mm256_setzero_si256();
        __m256i a3b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i + 32u)) : _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t ci = 0u; ci < 4u; ++ci) {
            const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
            const __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i + 32u));
            { const __m256i m = _mm256_set1_epi64x(static_cast<int64_t>(hm64[0][ci])); a0a = _mm256_xor_si256(a0a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a0b = _mm256_xor_si256(a0b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
            { const __m256i m = _mm256_set1_epi64x(static_cast<int64_t>(hm64[1][ci])); a1a = _mm256_xor_si256(a1a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a1b = _mm256_xor_si256(a1b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
            { const __m256i m = _mm256_set1_epi64x(static_cast<int64_t>(hm64[2][ci])); a2a = _mm256_xor_si256(a2a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a2b = _mm256_xor_si256(a2b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
            { const __m256i m = _mm256_set1_epi64x(static_cast<int64_t>(hm64[3][ci])); a3a = _mm256_xor_si256(a3a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a3b = _mm256_xor_si256(a3b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
#if defined(__GNUC__) || defined(__clang__)
            __asm__("" : "+x"(a0a), "+x"(a0b), "+x"(a1a), "+x"(a1b), "+x"(a2a), "+x"(a2b), "+x"(a3a), "+x"(a3b));
#endif
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i),       a0a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i + 32u), a0b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i),       a1a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i + 32u), a1b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i),       a2a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i + 32u), a2b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i),       a3a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i + 32u), a3b);
    }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; tlen - i >= 32u; i += 32u) {
        __m256i a0 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)) : _mm256_setzero_si256();
        __m256i a1 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)) : _mm256_setzero_si256();
        __m256i a2 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i)) : _mm256_setzero_si256();
        __m256i a3 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i)) : _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t ci = 0u; ci < 4u; ++ci) {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(x, _mm256_set1_epi64x(static_cast<int64_t>(hm64[0][ci])), 0));
            a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(x, _mm256_set1_epi64x(static_cast<int64_t>(hm64[1][ci])), 0));
            a2 = _mm256_xor_si256(a2, _mm256_gf2p8affine_epi64_epi8(x, _mm256_set1_epi64x(static_cast<int64_t>(hm64[2][ci])), 0));
            a3 = _mm256_xor_si256(a3, _mm256_gf2p8affine_epi64_epi8(x, _mm256_set1_epi64x(static_cast<int64_t>(hm64[3][ci])), 0));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), a3);
    }
}

template <bool kAccum>
LYNX_NOINLINE void avx2_gfni_matvec_nc_1pass(
    uint8_t* const       act_d[4],
    uint32_t             nr,
    const uint8_t* const srcs[4],
    uint32_t             nc,
    const uint8_t        wm[4][4],
    std::size_t          tlen) noexcept {
    if (nr == 4u) {
        uint8_t* const d0 = act_d[0];
        uint8_t* const d1 = act_d[1];
        uint8_t* const d2 = act_d[2];
        uint8_t* const d3 = act_d[3];
        std::size_t i = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; tlen - i >= 64u; i += 64u) {
            __m256i a0a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i))       : _mm256_setzero_si256();
            __m256i a0b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i + 32u)) : _mm256_setzero_si256();
            __m256i a1a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i))       : _mm256_setzero_si256();
            __m256i a1b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i + 32u)) : _mm256_setzero_si256();
            __m256i a2a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i))       : _mm256_setzero_si256();
            __m256i a2b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i + 32u)) : _mm256_setzero_si256();
            __m256i a3a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i))       : _mm256_setzero_si256();
            __m256i a3b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i + 32u)) : _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t ci = 0u; ci < nc; ++ci) {
                const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
                const __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i + 32u));
                { const __m256i m = avx2_gfni_bcast256(wm[0][ci]); a0a = _mm256_xor_si256(a0a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a0b = _mm256_xor_si256(a0b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
                { const __m256i m = avx2_gfni_bcast256(wm[1][ci]); a1a = _mm256_xor_si256(a1a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a1b = _mm256_xor_si256(a1b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
                { const __m256i m = avx2_gfni_bcast256(wm[2][ci]); a2a = _mm256_xor_si256(a2a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a2b = _mm256_xor_si256(a2b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
                { const __m256i m = avx2_gfni_bcast256(wm[3][ci]); a3a = _mm256_xor_si256(a3a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a3b = _mm256_xor_si256(a3b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
#if defined(__GNUC__) || defined(__clang__)
                __asm__("" : "+x"(a0a), "+x"(a0b), "+x"(a1a), "+x"(a1b), "+x"(a2a), "+x"(a2b), "+x"(a3a), "+x"(a3b));
#endif
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i),       a0a);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i + 32u), a0b);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i),       a1a);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i + 32u), a1b);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i),       a2a);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i + 32u), a2b);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i),       a3a);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i + 32u), a3b);
        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; tlen - i >= 32u; i += 32u) {
            __m256i a0 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)) : _mm256_setzero_si256();
            __m256i a1 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)) : _mm256_setzero_si256();
            __m256i a2 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i)) : _mm256_setzero_si256();
            __m256i a3 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i)) : _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t ci = 0u; ci < nc; ++ci) {
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(wm[0][ci]), 0));
                a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(wm[1][ci]), 0));
                a2 = _mm256_xor_si256(a2, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(wm[2][ci]), 0));
                a3 = _mm256_xor_si256(a3, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(wm[3][ci]), 0));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), a3);
        }
        return;
    }
    if (nr == 3u) {
        uint8_t* const d0 = act_d[0];
        uint8_t* const d1 = act_d[1];
        uint8_t* const d2 = act_d[2];
        std::size_t i = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; tlen - i >= 64u; i += 64u) {
            __m256i a0a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i))       : _mm256_setzero_si256();
            __m256i a0b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i + 32u)) : _mm256_setzero_si256();
            __m256i a1a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i))       : _mm256_setzero_si256();
            __m256i a1b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i + 32u)) : _mm256_setzero_si256();
            __m256i a2a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i))       : _mm256_setzero_si256();
            __m256i a2b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i + 32u)) : _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t ci = 0u; ci < nc; ++ci) {
                const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
                const __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i + 32u));
                { const __m256i m = avx2_gfni_bcast256(wm[0][ci]); a0a = _mm256_xor_si256(a0a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a0b = _mm256_xor_si256(a0b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
                { const __m256i m = avx2_gfni_bcast256(wm[1][ci]); a1a = _mm256_xor_si256(a1a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a1b = _mm256_xor_si256(a1b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
                { const __m256i m = avx2_gfni_bcast256(wm[2][ci]); a2a = _mm256_xor_si256(a2a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a2b = _mm256_xor_si256(a2b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
#if defined(__GNUC__) || defined(__clang__)
                __asm__("" : "+x"(a0a), "+x"(a0b), "+x"(a1a), "+x"(a1b), "+x"(a2a), "+x"(a2b));
#endif
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i),       a0a);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i + 32u), a0b);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i),       a1a);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i + 32u), a1b);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i),       a2a);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i + 32u), a2b);
        }
        for (; tlen - i >= 32u; i += 32u) {
            __m256i a0 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)) : _mm256_setzero_si256();
            __m256i a1 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)) : _mm256_setzero_si256();
            __m256i a2 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i)) : _mm256_setzero_si256();
            for (uint32_t ci = 0u; ci < nc; ++ci) {
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(wm[0][ci]), 0));
                a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(wm[1][ci]), 0));
                a2 = _mm256_xor_si256(a2, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(wm[2][ci]), 0));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), a2);
        }
        return;
    }
    if (nr == 2u) {
        uint8_t* const d0 = act_d[0];
        uint8_t* const d1 = act_d[1];
        std::size_t i = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; tlen - i >= 64u; i += 64u) {
            __m256i a0a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i))       : _mm256_setzero_si256();
            __m256i a0b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i + 32u)) : _mm256_setzero_si256();
            __m256i a1a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i))       : _mm256_setzero_si256();
            __m256i a1b = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i + 32u)) : _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t ci = 0u; ci < nc; ++ci) {
                const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
                const __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i + 32u));
                { const __m256i m = avx2_gfni_bcast256(wm[0][ci]); a0a = _mm256_xor_si256(a0a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a0b = _mm256_xor_si256(a0b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
                { const __m256i m = avx2_gfni_bcast256(wm[1][ci]); a1a = _mm256_xor_si256(a1a, _mm256_gf2p8affine_epi64_epi8(xa, m, 0)); a1b = _mm256_xor_si256(a1b, _mm256_gf2p8affine_epi64_epi8(xb, m, 0)); }
#if defined(__GNUC__) || defined(__clang__)
                __asm__("" : "+x"(a0a), "+x"(a0b), "+x"(a1a), "+x"(a1b));
#endif
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i),       a0a);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i + 32u), a0b);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i),       a1a);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i + 32u), a1b);
        }
        for (; tlen - i >= 32u; i += 32u) {
            __m256i a0 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)) : _mm256_setzero_si256();
            __m256i a1 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)) : _mm256_setzero_si256();
            for (uint32_t ci = 0u; ci < nc; ++ci) {
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i));
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(wm[0][ci]), 0));
                a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(wm[1][ci]), 0));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), a1);
        }
        return;
    }
    if (nr == 1u) {
        uint8_t* const dr = act_d[0];
        std::size_t i = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; tlen - i >= 64u; i += 64u) {
            __m256i aa = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + i))       : _mm256_setzero_si256();
            __m256i ab = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + i + 32u)) : _mm256_setzero_si256();
            for (uint32_t ci = 0u; ci < nc; ++ci) {
                const __m256i m = avx2_gfni_bcast256(wm[0][ci]);
                aa = _mm256_xor_si256(aa, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i)),       m, 0));
                ab = _mm256_xor_si256(ab, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i + 32u)), m, 0));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + i),       aa);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + i + 32u), ab);
        }
        for (; tlen - i >= 32u; i += 32u) {
            __m256i a = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + i)) : _mm256_setzero_si256();
            for (uint32_t ci = 0u; ci < nc; ++ci) {
                a = _mm256_xor_si256(a, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[ci] + i)), avx2_gfni_bcast256(wm[0][ci]), 0));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + i), a);
        }
    }
}

/* 0-spill column-scaled XOR-circulant 4x4 plane tile (<= 14 of 16 YMMs live). */
template <bool kAccum>
LYNX_NOINLINE void avx2_gfni_xc_col_tile(
    uint8_t*       d0,
    uint8_t*       d1,
    uint8_t*       d2,
    uint8_t*       d3,
    const uint8_t* s0,
    const uint8_t* s1,
    const uint8_t* s2,
    const uint8_t* s3,
    const uint8_t  bcd[3],
    const uint8_t  csd[4],
    std::size_t    tlen) noexcept {
    const __m256i vB  = avx2_gfni_bcast256(bcd[0]);
    const __m256i vC  = avx2_gfni_bcast256(bcd[1]);
    const __m256i vD  = avx2_gfni_bcast256(bcd[2]);
    const __m256i vd0 = avx2_gfni_bcast256(csd[0]);
    const __m256i vd1 = avx2_gfni_bcast256(csd[1]);
    const __m256i vd2 = avx2_gfni_bcast256(csd[2]);
    const __m256i vd3 = avx2_gfni_bcast256(csd[3]);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (std::size_t i = 0u; tlen - i >= 32u; i += 32u) {
        __m256i x0 = _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)), vd0, 0);
        __m256i x1 = _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)), vd1, 0);
        __m256i x2 = _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i)), vd2, 0);
        __m256i x3 = _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i)), vd3, 0);
        __m256i u = _mm256_xor_si256(x1, x3);
        const __m256i s = _mm256_xor_si256(_mm256_xor_si256(x0, x2), u);
        u = _mm256_gf2p8affine_epi64_epi8(u, vC, 0);
        u = _mm256_xor_si256(u, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(x2, x3), vB, 0));
        __m256i w = _mm256_xor_si256(u, _mm256_gf2p8affine_epi64_epi8(s, vD, 0));
#if defined(__GNUC__) && !defined(__clang__)
        __asm__("" : "+x"(w));
#endif
        x3 = _mm256_xor_si256(x3, w);
        if constexpr (kAccum) {
            x3 = _mm256_xor_si256(x3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), x3);
        const __m256i p = _mm256_gf2p8affine_epi64_epi8(s, vB, 0);
        x0 = _mm256_xor_si256(x0, p);
        x1 = _mm256_xor_si256(x1, _mm256_xor_si256(p, w));
        if constexpr (kAccum) {
            x1 = _mm256_xor_si256(x1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), x1);
        const __m256i qw = _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(s, vC, 0), w);
        x2 = _mm256_xor_si256(x2, qw);
        x0 = _mm256_xor_si256(x0, qw);
        if constexpr (kAccum) {
            x2 = _mm256_xor_si256(x2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i)));
            x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), x2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), x0);
    }
}

template <bool kAccum>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline void avx2_gfni_plane_matvec4(
    uint8_t*       bp_u,
    std::size_t    len,
    std::size_t    off,
    std::size_t    tlen,
    const uint8_t* s0,
    const uint8_t* s1,
    const uint8_t* s2,
    const uint8_t* s3,
    const uint64_t hm64[4][4],
    uint32_t       row_mask,
    bool           use_xc,
    bool           xc_col,
    const uint8_t  xc_bcd[3],
    const uint8_t  xc_d[4]) noexcept {
    uint8_t* d0 = bp_u + 0u * len + off;
    uint8_t* d1 = bp_u + 1u * len + off;
    uint8_t* d2 = bp_u + 2u * len + off;
    uint8_t* d3 = bp_u + 3u * len + off;
    if (use_xc) {
        if (xc_col) {
            avx2_gfni_xc_col_tile<kAccum>(d0, d1, d2, d3, s0, s1, s2, s3, xc_bcd, xc_d, tlen);
            return;
        }
        const __m256i vB = avx2_gfni_bcast256(xc_bcd[0]);
        const __m256i vC = avx2_gfni_bcast256(xc_bcd[1]);
        const __m256i vD = avx2_gfni_bcast256(xc_bcd[2]);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (std::size_t i = 0u; tlen - i >= 32u; i += 32u) {
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i));
            __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i));
            __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i));
            __m256i u = _mm256_xor_si256(x1, x3);
            const __m256i s = _mm256_xor_si256(_mm256_xor_si256(x0, x2), u);
            u = _mm256_gf2p8affine_epi64_epi8(u, vC, 0);
            u = _mm256_xor_si256(u, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(x2, x3), vB, 0));
            __m256i w = _mm256_xor_si256(u, _mm256_gf2p8affine_epi64_epi8(s, vD, 0));
#if defined(__GNUC__) && !defined(__clang__)
            __asm__("" : "+x"(w));
#endif
            x3 = _mm256_xor_si256(x3, w);
            if constexpr (kAccum) {
                x3 = _mm256_xor_si256(x3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), x3);
            const __m256i p = _mm256_gf2p8affine_epi64_epi8(s, vB, 0);
            x0 = _mm256_xor_si256(x0, p);
            x1 = _mm256_xor_si256(x1, _mm256_xor_si256(p, w));
            if constexpr (kAccum) {
                x1 = _mm256_xor_si256(x1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), x1);
            const __m256i qw = _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(s, vC, 0), w);
            x2 = _mm256_xor_si256(x2, qw);
            x0 = _mm256_xor_si256(x0, qw);
            if constexpr (kAccum) {
                x2 = _mm256_xor_si256(x2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i)));
                x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), x2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), x0);
        }
        return;
    }
    if (row_mask != 0x0Fu) {
        uint8_t* dsts[4] = { d0, d1, d2, d3 };
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint8_t* dr = dsts[r];
            if (((row_mask >> r) & 1u) == 0u) {
                if constexpr (!kAccum) {
                    std::memset(dr, 0, tlen & ~static_cast<std::size_t>(31u));
                }
                continue;
            }
            const __m256i c0 = _mm256_set1_epi64x(static_cast<int64_t>(hm64[r][0]));
            const __m256i c1 = _mm256_set1_epi64x(static_cast<int64_t>(hm64[r][1]));
            const __m256i c2 = _mm256_set1_epi64x(static_cast<int64_t>(hm64[r][2]));
            const __m256i c3 = _mm256_set1_epi64x(static_cast<int64_t>(hm64[r][3]));
            std::size_t i = 0u;
            for (; tlen - i >= 64u; i += 64u) {
                __m256i a0 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + i)) : _mm256_setzero_si256();
                __m256i a1 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + i + 32u)) : _mm256_setzero_si256();
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)), c0, 0));
                a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i + 32u)), c0, 0));
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)), c1, 0));
                a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i + 32u)), c1, 0));
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i)), c2, 0));
                a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i + 32u)), c2, 0));
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i)), c3, 0));
                a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i + 32u)), c3, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + i), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + i + 32u), a1);
            }
            for (; tlen - i >= 32u; i += 32u) {
                __m256i a0 = kAccum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + i)) : _mm256_setzero_si256();
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)), c0, 0));
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)), c1, 0));
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i)), c2, 0));
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i)), c3, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + i), a0);
            }
        }
        return;
    }
    avx2_gfni_dense4x4_tile<kAccum>(d0, d1, d2, d3, s0, s1, s2, s3, hm64, tlen);
}

inline void avx2_gfni_emit_mode1_64(
    const ClayCoupleMatvecR4Args& job,
    uint32_t    j,
    std::size_t i,
    __m256i     aa,
    __m256i     ab,
    __m256i     vinv_c,
    __m256i     vinv_c1,
    bool        use_nt) noexcept {
    __m256i oa, ob;
    if (j == job.uf_slot) {
        oa = aa;
        ob = ab;
    } else if (job.peer_ptrs[j] != nullptr) {
        const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.peer_ptrs[j] + i));
        const __m256i pb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.peer_ptrs[j] + i + 32u));
        if (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u) {
            oa = _mm256_xor_si256(pa, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(aa, pa), vinv_c, 0));
            ob = _mm256_xor_si256(pb, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(ab, pb), vinv_c, 0));
        } else {
            oa = _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(aa, vinv_c, 0), _mm256_gf2p8affine_epi64_epi8(pa, vinv_c1, 0));
            ob = _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(ab, vinv_c, 0), _mm256_gf2p8affine_epi64_epi8(pb, vinv_c1, 0));
        }
    } else {
        oa = _mm256_gf2p8affine_epi64_epi8(aa, vinv_c, 0);
        ob = _mm256_gf2p8affine_epi64_epi8(ab, vinv_c, 0);
    }
    if (use_nt) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i),       oa);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i + 32u), ob);
    } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i),       oa);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i + 32u), ob);
    }
}

inline uint8_t avx2_gfni_gf_inv(uint8_t x) noexcept {
    if (x <= 1u) return x;
    const uint8_t x2  = avx2_gfni_gf8_byte(x, x);
    const uint8_t x4  = avx2_gfni_gf8_byte(x2, x2);
    const uint8_t x8  = avx2_gfni_gf8_byte(x4, x4);
    const uint8_t x16 = avx2_gfni_gf8_byte(x8, x8);
    const uint8_t x32 = avx2_gfni_gf8_byte(x16, x16);
    const uint8_t x64 = avx2_gfni_gf8_byte(x32, x32);
    const uint8_t x128 = avx2_gfni_gf8_byte(x64, x64);
    return avx2_gfni_gf8_byte(x2, avx2_gfni_gf8_byte(x4, avx2_gfni_gf8_byte(x8, avx2_gfni_gf8_byte(x16, avx2_gfni_gf8_byte(x32, avx2_gfni_gf8_byte(x64, x128))))));
}

inline bool avx2_gfni_is_col_scaled_xorconv1(
    const uint8_t h[4][4],
    uint8_t       out_v[4],
    uint8_t       out_d[4]) noexcept {
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (h[r][j] == 0u) return false;
        }
    }
    const uint8_t inv_h00 = avx2_gfni_gf_inv(h[0][0]);
    const uint8_t dr[4] = {
        1u,
        avx2_gfni_gf8_byte(h[1][1], inv_h00),
        avx2_gfni_gf8_byte(h[2][2], inv_h00),
        avx2_gfni_gf8_byte(h[3][3], inv_h00)
    };
    const uint8_t d0 = static_cast<uint8_t>(
        h[0][0] ^ avx2_gfni_gf8_byte(h[0][1], avx2_gfni_gf_inv(dr[1])) ^
        avx2_gfni_gf8_byte(h[0][2], avx2_gfni_gf_inv(dr[2])) ^ avx2_gfni_gf8_byte(h[0][3], avx2_gfni_gf_inv(dr[3])));
    if (d0 == 0u) return false;
    for (uint32_t j = 0u; j < 4u; ++j) {
        out_d[j] = avx2_gfni_gf8_byte(d0, dr[j]);
        out_v[j] = avx2_gfni_gf8_byte(h[0][j], avx2_gfni_gf_inv(out_d[j]));
    }
    if (static_cast<uint8_t>(out_v[0] ^ out_v[1] ^ out_v[2] ^ out_v[3]) != 1u) return false;
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (avx2_gfni_gf8_byte(out_v[r ^ j], out_d[j]) != h[r][j]) return false;
        }
    }
    return true;
}

inline bool avx2_gfni_is_xor_conv1(const uint8_t h[4][4]) noexcept {
    return (h[0][0] == h[1][1] && h[0][0] == h[2][2] && h[0][0] == h[3][3]) &&
           (h[0][1] == h[1][0] && h[0][1] == h[2][3] && h[0][1] == h[3][2]) &&
           (h[0][2] == h[2][0] && h[0][2] == h[1][3] && h[0][2] == h[3][1]) &&
           (h[0][3] == h[3][0] && h[0][3] == h[1][2] && h[0][3] == h[2][1]) &&
           (static_cast<uint8_t>(h[0][0] ^ h[0][1] ^ h[0][2] ^ h[0][3]) == 1u);
}

inline void avx2_gfni_plane_matvec4_32(
    uint8_t*      bp_u,
    std::size_t   len,
    std::size_t   off,
    bool          accum,
    __m256i       x0,
    __m256i       x1,
    __m256i       x2,
    __m256i       x3,
    const uint8_t h_grp[4][4],
    uint32_t      row_mask,
    uint32_t      unit_mask,
    bool          xc1,
    __m256i       vB,
    __m256i       vC,
    __m256i       vD) noexcept {
    if (xc1) {
        const __m256i u = _mm256_xor_si256(x1, x3);
        const __m256i v = _mm256_xor_si256(x2, x3);
        const __m256i s = _mm256_xor_si256(_mm256_xor_si256(x0, x2), u);
        const __m256i p = _mm256_gf2p8affine_epi64_epi8(s, vB, 0);
        const __m256i q = _mm256_gf2p8affine_epi64_epi8(s, vC, 0);
        const __m256i w = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(v, vB, 0), _mm256_gf2p8affine_epi64_epi8(u, vC, 0)),
            _mm256_gf2p8affine_epi64_epi8(s, vD, 0));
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
        return;
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint8_t* d = bp_u + static_cast<std::size_t>(r) * len + off;
        if (((row_mask >> r) & 1u) == 0u) {
            if (!accum) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), _mm256_setzero_si256());
            continue;
        }
        if (((unit_mask >> r) & 1u) != 0u) {
            __m256i a = _mm256_xor_si256(_mm256_xor_si256(x0, x1), _mm256_xor_si256(x2, x3));
            if (accum) a = _mm256_xor_si256(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), a);
            continue;
        }
        __m256i a = accum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d)) : _mm256_setzero_si256();
        a = _mm256_xor_si256(a, _mm256_gf2p8affine_epi64_epi8(x0, avx2_gfni_bcast256(h_grp[r][0]), 0));
        a = _mm256_xor_si256(a, _mm256_gf2p8affine_epi64_epi8(x1, avx2_gfni_bcast256(h_grp[r][1]), 0));
        a = _mm256_xor_si256(a, _mm256_gf2p8affine_epi64_epi8(x2, avx2_gfni_bcast256(h_grp[r][2]), 0));
        a = _mm256_xor_si256(a, _mm256_gf2p8affine_epi64_epi8(x3, avx2_gfni_bcast256(h_grp[r][3]), 0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), a);
    }
}

inline void avx2_gfni_project4_2col_32(
    uint8_t* bp_u, std::size_t len, std::size_t off, bool accum,
    __m256i x0, __m256i x1, __m256i vB, __m256i vC, __m256i vD) noexcept {
    const __m256i s = _mm256_xor_si256(x0, x1);
    const __m256i p = _mm256_gf2p8affine_epi64_epi8(s, vB, 0);
    const __m256i q = _mm256_gf2p8affine_epi64_epi8(s, vC, 0);
    const __m256i w = _mm256_xor_si256(
        _mm256_gf2p8affine_epi64_epi8(x1, vC, 0),
        _mm256_gf2p8affine_epi64_epi8(s,  vD, 0));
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

inline void avx2_gfni_project5_slim_32(
    uint8_t* bp_u, std::size_t len, std::size_t off, bool accum,
    __m256i x0, __m256i x1, __m256i x2, __m256i x3,
    __m256i vB, __m256i vC, __m256i vD) noexcept {
    const __m256i u  = _mm256_xor_si256(x1, x3);
    const __m256i v  = _mm256_xor_si256(x2, x3);
    const __m256i s  = _mm256_xor_si256(_mm256_xor_si256(x0, x2), u);
    const __m256i p  = _mm256_gf2p8affine_epi64_epi8(s, vB, 0);
    __m256i       y0 = _mm256_xor_si256(x0, p);
    __m256i       y1 = _mm256_xor_si256(_mm256_xor_si256(x3, u), p);
    const __m256i q  = _mm256_gf2p8affine_epi64_epi8(s, vC, 0);
    y0 = _mm256_xor_si256(y0, q);
    __m256i       y2 = _mm256_xor_si256(_mm256_xor_si256(x3, v), q);
    const __m256i w  = _mm256_xor_si256(
        _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(v, vB, 0),
                         _mm256_gf2p8affine_epi64_epi8(u, vC, 0)),
        _mm256_gf2p8affine_epi64_epi8(s, vD, 0));
    y0 = _mm256_xor_si256(y0, w);
    y1 = _mm256_xor_si256(y1, w);
    y2 = _mm256_xor_si256(y2, w);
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

/* 23-mul shortened rc=2 XOR-circulant leaf ordered bp_u[2]->[3]->[0]->[1] (peak <= 14 YMMs, 0 spills). */
LYNX_NOINLINE void avx2_gfni_encode_rc2_xorconv1_32(
    const uint8_t* const in_p[4][4],
    uint8_t* const       bp_u[4],
    std::size_t          len,
    std::size_t          vec_len,
    bool                 accum,
    uint8_t              c,
    uint8_t              b_byte,
    uint8_t              c_byte,
    uint8_t              d_byte) noexcept {
    const uint64_t cm64 = lynx_internal::kGf8Tables.mul_mat_11d[c];
    const __m256i  vB   = avx2_gfni_bcast256(b_byte);
    const __m256i  vC   = avx2_gfni_bcast256(c_byte);
    const __m256i  vD   = avx2_gfni_bcast256(d_byte);
    for (std::size_t off = 0u; off < vec_len; off += 32u) {
        uint64_t cm = cm64;
        __m256i c_v20, c_v21, c_v30, c_v31, u10;
        {
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+r"(cm));
#endif
            const __m256i vc  = _mm256_set1_epi64x(static_cast<int64_t>(cm));
            const __m256i v20 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][0] + off));
            const __m256i v21 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][1] + off));
            c_v20             = _mm256_gf2p8affine_epi64_epi8(v20, vc, 0);
            c_v21             = _mm256_gf2p8affine_epi64_epi8(v21, vc, 0);
            avx2_gfni_project4_2col_32(bp_u[2], len, off, accum,
                _mm256_xor_si256(v20, c_v20), _mm256_xor_si256(v21, c_v21), vB, vC, vD);
        }
        {
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+r"(cm));
#endif
            const __m256i vc  = _mm256_set1_epi64x(static_cast<int64_t>(cm));
            const __m256i v30 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][0] + off));
            const __m256i v31 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][1] + off));
            c_v30             = _mm256_gf2p8affine_epi64_epi8(v30, vc, 0);
            c_v31             = _mm256_gf2p8affine_epi64_epi8(v31, vc, 0);
            avx2_gfni_project4_2col_32(bp_u[3], len, off, accum,
                _mm256_xor_si256(v30, c_v30), _mm256_xor_si256(v31, c_v31), vB, vC, vD);
        }
        {
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+r"(cm));
#endif
            const __m256i vc  = _mm256_set1_epi64x(static_cast<int64_t>(cm));
            const __m256i va  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[1][0] + off));
            const __m256i vb  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[0][1] + off));
            const __m256i t   = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va, vb), vc, 0);
            u10               = _mm256_xor_si256(va, t);
            const __m256i u01 = _mm256_xor_si256(vb, t);
            avx2_gfni_project5_slim_32(bp_u[0], len, off, accum,
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[0][0] + off)),
                u01, c_v20, c_v30, vB, vC, vD);
        }
        avx2_gfni_project5_slim_32(bp_u[1], len, off, accum,
            u10, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[1][1] + off)),
            c_v21, c_v31, vB, vC, vD);
    }
}

inline void avx2_gfni_plane_matvec4_16(
    uint8_t*       bp_u,
    bool           accum,
    __m128i        x0,
    __m128i        x1,
    __m128i        x2,
    __m128i        x3,
    const uint8_t  h_grp[4][4]) noexcept {
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint8_t* d = bp_u + static_cast<std::size_t>(r) * 16u;
        __m128i a = accum ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(d)) : _mm_setzero_si128();
        a = _mm_xor_si128(a, _mm_gf2p8affine_epi64_epi8(x0, avx2_gfni_bcast128(h_grp[r][0]), 0));
        a = _mm_xor_si128(a, _mm_gf2p8affine_epi64_epi8(x1, avx2_gfni_bcast128(h_grp[r][1]), 0));
        a = _mm_xor_si128(a, _mm_gf2p8affine_epi64_epi8(x2, avx2_gfni_bcast128(h_grp[r][2]), 0));
        a = _mm_xor_si128(a, _mm_gf2p8affine_epi64_epi8(x3, avx2_gfni_bcast128(h_grp[r][3]), 0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), a);
    }
}

} // namespace

LYNX_NOINLINE void clay_encode_group_q4_avx2_gfni(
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
    const __m256i     vc256    = avx2_gfni_bcast256(c);
    const __m128i     vc128    = avx2_gfni_bcast128(c);

    constexpr std::size_t kTile = 256u;
    alignas(32) uint8_t fb[12][kTile];
    const bool     has_perm = ((args->slot_perm[0] | args->slot_perm[1] |
                                args->slot_perm[2] | args->slot_perm[3]) != 0u);
    const uint32_t sp[4]    = {
        (has_perm ? static_cast<uint32_t>(args->slot_perm[0]) : 0u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[1]) : 1u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[2]) : 2u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[3]) : 3u) * s
    };
    const std::size_t vec_len    = len & ~static_cast<std::size_t>(31u);
    const uint32_t    n_fib_tot  = alpha >> 2u;
    const uint32_t    fib_beg    = args->fiber_begin;
    const uint32_t    n_fib      = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    const bool        compact_bp = ((args->reserved0 & 1u) != 0u);
    const bool        s_pow2     = ((s & (s - 1u)) == 0u);
    uint32_t          s_sh       = 0u;
    if (s_pow2) {
        uint32_t ts = s;
        while (ts > 1u) { ts >>= 1u; ++s_sh; }
    }
    const uint32_t s_mask    = s - 1u;
    const bool     do_fib_pf = (len <= 64u && (n_fib - fib_beg) >= 16u);

    uint32_t row_mask_h = 0u, unit_mask_h = 0u;
    bool xc1_h = false, xc_col_h = false, use_xc_h = false;
    uint8_t xc_bcd_h[3]{}, xc_d_h[4]{};
    alignas(32) uint64_t hm64_h[4][4]{};
    bool rc2_xc1_h = false;
    uint8_t rc2_b = 0u, rc2_c = 0u, rc2_d = 0u;
    if (real_cnt == 2u && avx2_gfni_is_xor_conv1(args->h_grp)) {
        rc2_xc1_h = true;
        const uint8_t c1 = static_cast<uint8_t>(c ^ 1u);
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (args->h_grp_c[r][2]  != avx2_gfni_gf8_byte(c,  args->h_grp[r][2]) ||
                args->h_grp_c[r][3]  != avx2_gfni_gf8_byte(c,  args->h_grp[r][3]) ||
                args->h_grp_c1[r][0] != avx2_gfni_gf8_byte(c1, args->h_grp[r][0]) ||
                args->h_grp_c1[r][1] != avx2_gfni_gf8_byte(c1, args->h_grp[r][1])) {
                rc2_xc1_h = false;
                break;
            }
        }
        if (rc2_xc1_h) {
            rc2_b = static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]);
            rc2_c = static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]);
            rc2_d = args->h_grp[0][3];
        }
    }
    if (real_cnt == 4u) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint8_t or_v  = static_cast<uint8_t>(args->h_grp[r][0] | args->h_grp[r][1] | args->h_grp[r][2] | args->h_grp[r][3]);
            const uint8_t and_v = static_cast<uint8_t>(args->h_grp[r][0] & args->h_grp[r][1] & args->h_grp[r][2] & args->h_grp[r][3]);
            if (or_v != 0u) row_mask_h |= (UINT32_C(1) << r);
            if (or_v == 1u && and_v == 1u) unit_mask_h |= (UINT32_C(1) << r);
            for (uint32_t j = 0u; j < 4u; ++j) {
                hm64_h[r][j] = lynx_internal::kGf8Tables.mul_mat_11d[args->h_grp[r][j]];
            }
        }
        xc1_h = (row_mask_h == 0x0Fu) && avx2_gfni_is_xor_conv1(args->h_grp);
        uint8_t cs_v[4]{};
        xc_col_h = (!xc1_h && row_mask_h == 0x0Fu) && avx2_gfni_is_col_scaled_xorconv1(args->h_grp, cs_v, xc_d_h);
        use_xc_h = xc1_h || xc_col_h;
        xc_bcd_h[0] = xc_col_h ? static_cast<uint8_t>(cs_v[1] ^ cs_v[3]) : static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]);
        xc_bcd_h[1] = xc_col_h ? static_cast<uint8_t>(cs_v[2] ^ cs_v[3]) : static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]);
        xc_bcd_h[2] = xc_col_h ? cs_v[3] : args->h_grp[0][3];
    }

    uint8_t wmat_u[4][4][4]{};
    uint8_t act_r_u[4][4]{};
    uint8_t nr_u[4]{};
    uint8_t zero_mask_u[4]{};
    if (real_cnt < 4u && !rc2_xc1_h && vec_len > 0u) {
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint8_t raw_w[4][4]{};
            uint32_t nc = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (j < real_cnt && u < real_cnt) {
                    for (uint32_t r = 0u; r < 4u; ++r) raw_w[r][nc] = args->h_grp[r][j];
                    ++nc;
                } else if (j < real_cnt && u >= real_cnt) {
                    for (uint32_t r = 0u; r < 4u; ++r) raw_w[r][nc] = args->h_grp_c1[r][j];
                    ++nc;
                } else if (j >= real_cnt && u < real_cnt) {
                    for (uint32_t r = 0u; r < 4u; ++r) raw_w[r][nc] = args->h_grp_c[r][j];
                    ++nc;
                }
            }
            uint32_t nr = 0u;
            uint8_t zmask = 0u;
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint8_t row_or = 0u;
                for (uint32_t ci = 0u; ci < nc; ++ci) row_or = static_cast<uint8_t>(row_or | raw_w[r][ci]);
                if (row_or == 0u) {
                    zmask = static_cast<uint8_t>(zmask | (1u << r));
                    continue;
                }
                act_r_u[u][nr] = static_cast<uint8_t>(r);
                for (uint32_t ci = 0u; ci < nc; ++ci) wmat_u[u][nr][ci] = raw_w[r][ci];
                ++nr;
            }
            nr_u[u] = static_cast<uint8_t>(nr);
            zero_mask_u[u] = zmask;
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
            const __m128i a10 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][0]));
            const __m128i a01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][1]));
            const __m128i t01 = _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(a10, a01), vc128, 0);
            const __m128i u10 = _mm_xor_si128(a10, t01), u01 = _mm_xor_si128(a01, t01);

            const __m128i a20 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][0]));
            const __m128i a02 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][2]));
            const __m128i t02 = _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(a20, a02), vc128, 0);
            const __m128i u20 = _mm_xor_si128(a20, t02), u02 = _mm_xor_si128(a02, t02);

            const __m128i a30 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][0]));
            const __m128i a03 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][3]));
            const __m128i t03 = _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(a30, a03), vc128, 0);
            const __m128i u30 = _mm_xor_si128(a30, t03), u03 = _mm_xor_si128(a03, t03);

            avx2_gfni_plane_matvec4_16(bp_u[0], accum,
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[0][0])), u01, u02, u03, args->h_grp);

            const __m128i a21 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][1]));
            const __m128i a12 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][2]));
            const __m128i t12 = _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(a21, a12), vc128, 0);
            const __m128i u21 = _mm_xor_si128(a21, t12), u12 = _mm_xor_si128(a12, t12);

            const __m128i a31 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][1]));
            const __m128i a13 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][3]));
            const __m128i t13 = _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(a31, a13), vc128, 0);
            const __m128i u31 = _mm_xor_si128(a31, t13), u13 = _mm_xor_si128(a13, t13);

            avx2_gfni_plane_matvec4_16(bp_u[1], accum,
                u10, _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[1][1])), u12, u13, args->h_grp);

            const __m128i a32 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][2]));
            const __m128i a23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][3]));
            const __m128i t23 = _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(a32, a23), vc128, 0);
            const __m128i u32 = _mm_xor_si128(a32, t23), u23 = _mm_xor_si128(a23, t23);

            avx2_gfni_plane_matvec4_16(bp_u[2], accum,
                u20, u21, _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[2][2])), u23, args->h_grp);
            avx2_gfni_plane_matvec4_16(bp_u[3], accum,
                u30, u31, u32, _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p[3][3])), args->h_grp);
            continue;
        }

        if (real_cnt == 4u && (len == 32u || len == 64u)) {
            const uint32_t row_mask = row_mask_h, unit_mask = unit_mask_h;
            const bool xc_col = xc_col_h, use_xc = use_xc_h;
            const __m256i vB = avx2_gfni_bcast256(xc_bcd_h[0]);
            const __m256i vC = avx2_gfni_bcast256(xc_bcd_h[1]);
            const __m256i vD = avx2_gfni_bcast256(xc_bcd_h[2]);
            const __m256i vd0 = xc_col ? avx2_gfni_bcast256(xc_d_h[0]) : vB;
            const __m256i vd1 = xc_col ? avx2_gfni_bcast256(xc_d_h[1]) : vB;
            const __m256i vd2 = xc_col ? avx2_gfni_bcast256(xc_d_h[2]) : vB;
            const __m256i vd3 = xc_col ? avx2_gfni_bcast256(xc_d_h[3]) : vB;
            for (std::size_t off = 0u; off < len; off += 32u) {
                const __m256i a10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[1][0] + off));
                const __m256i a01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[0][1] + off));
                const __m256i t01 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(a10, a01), vc256, 0);
                __m256i u10 = _mm256_xor_si256(a10, t01), u01 = _mm256_xor_si256(a01, t01);

                const __m256i a20 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][0] + off));
                const __m256i a02 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[0][2] + off));
                const __m256i t02 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(a20, a02), vc256, 0);
                __m256i u20 = _mm256_xor_si256(a20, t02), u02 = _mm256_xor_si256(a02, t02);

                const __m256i a30 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][0] + off));
                const __m256i a03 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[0][3] + off));
                const __m256i t03 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(a30, a03), vc256, 0);
                __m256i u30 = _mm256_xor_si256(a30, t03), u03 = _mm256_xor_si256(a03, t03);
                __m256i d00 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[0][0] + off));
                if (xc_col) {
                    d00 = _mm256_gf2p8affine_epi64_epi8(d00, vd0, 0); u10 = _mm256_gf2p8affine_epi64_epi8(u10, vd0, 0);
                    u20 = _mm256_gf2p8affine_epi64_epi8(u20, vd0, 0); u30 = _mm256_gf2p8affine_epi64_epi8(u30, vd0, 0);
                    u01 = _mm256_gf2p8affine_epi64_epi8(u01, vd1, 0); u02 = _mm256_gf2p8affine_epi64_epi8(u02, vd2, 0); u03 = _mm256_gf2p8affine_epi64_epi8(u03, vd3, 0);
                }
                avx2_gfni_plane_matvec4_32(bp_u[0], len, off, accum,
                    d00, u01, u02, u03, args->h_grp, row_mask, unit_mask, use_xc, vB, vC, vD);

                const __m256i a21 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][1] + off));
                const __m256i a12 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[1][2] + off));
                const __m256i t12 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(a21, a12), vc256, 0);
                __m256i u21 = _mm256_xor_si256(a21, t12), u12 = _mm256_xor_si256(a12, t12);

                const __m256i a31 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][1] + off));
                const __m256i a13 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[1][3] + off));
                const __m256i t13 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(a31, a13), vc256, 0);
                __m256i u31 = _mm256_xor_si256(a31, t13), u13 = _mm256_xor_si256(a13, t13);
                __m256i d11 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[1][1] + off));
                if (xc_col) {
                    d11 = _mm256_gf2p8affine_epi64_epi8(d11, vd1, 0); u21 = _mm256_gf2p8affine_epi64_epi8(u21, vd1, 0);
                    u31 = _mm256_gf2p8affine_epi64_epi8(u31, vd1, 0); u12 = _mm256_gf2p8affine_epi64_epi8(u12, vd2, 0); u13 = _mm256_gf2p8affine_epi64_epi8(u13, vd3, 0);
                }
                avx2_gfni_plane_matvec4_32(bp_u[1], len, off, accum,
                    u10, d11, u12, u13, args->h_grp, row_mask, unit_mask, use_xc, vB, vC, vD);

                const __m256i a32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][2] + off));
                const __m256i a23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][3] + off));
                const __m256i t23 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(a32, a23), vc256, 0);
                __m256i u32 = _mm256_xor_si256(a32, t23), u23 = _mm256_xor_si256(a23, t23);
                __m256i d22 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[2][2] + off));
                __m256i d33 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[3][3] + off));
                if (xc_col) {
                    d22 = _mm256_gf2p8affine_epi64_epi8(d22, vd2, 0); u32 = _mm256_gf2p8affine_epi64_epi8(u32, vd2, 0);
                    u23 = _mm256_gf2p8affine_epi64_epi8(u23, vd3, 0); d33 = _mm256_gf2p8affine_epi64_epi8(d33, vd3, 0);
                }
                avx2_gfni_plane_matvec4_32(bp_u[2], len, off, accum,
                    u20, u21, d22, u23, args->h_grp, row_mask, unit_mask, use_xc, vB, vC, vD);
                avx2_gfni_plane_matvec4_32(bp_u[3], len, off, accum,
                    u30, u31, u32, d33, args->h_grp, row_mask, unit_mask, use_xc, vB, vC, vD);
            }
            continue;
        }
        if (real_cnt == 4u) {
                for (std::size_t off = 0u; off < vec_len; off += kTile) {
                    const std::size_t tlen = (vec_len - off < kTile) ? (vec_len - off) : kTile;
                    avx2_gfni_couple_pair_tile(fb[0],  fb[1],  in_p[1][0] + off, in_p[0][1] + off, vc256, tlen);
                    avx2_gfni_couple_pair_tile(fb[2],  fb[3],  in_p[2][0] + off, in_p[0][2] + off, vc256, tlen);
                    avx2_gfni_couple_pair_tile(fb[4],  fb[5],  in_p[2][1] + off, in_p[1][2] + off, vc256, tlen);
                    avx2_gfni_couple_pair_tile(fb[6],  fb[7],  in_p[3][0] + off, in_p[0][3] + off, vc256, tlen);
                    avx2_gfni_couple_pair_tile(fb[8],  fb[9],  in_p[3][1] + off, in_p[1][3] + off, vc256, tlen);
                    avx2_gfni_couple_pair_tile(fb[10], fb[11], in_p[3][2] + off, in_p[2][3] + off, vc256, tlen);
                    if (accum) {
                        avx2_gfni_plane_matvec4<true>(bp_u[0], len, off, tlen, in_p[0][0] + off, fb[1],  fb[3],  fb[7],  hm64_h, row_mask_h, use_xc_h, xc_col_h, xc_bcd_h, xc_d_h);
                        avx2_gfni_plane_matvec4<true>(bp_u[1], len, off, tlen, fb[0],  in_p[1][1] + off, fb[5],  fb[9],  hm64_h, row_mask_h, use_xc_h, xc_col_h, xc_bcd_h, xc_d_h);
                        avx2_gfni_plane_matvec4<true>(bp_u[2], len, off, tlen, fb[2],  fb[4],  in_p[2][2] + off, fb[11], hm64_h, row_mask_h, use_xc_h, xc_col_h, xc_bcd_h, xc_d_h);
                        avx2_gfni_plane_matvec4<true>(bp_u[3], len, off, tlen, fb[6],  fb[8],  fb[10], in_p[3][3] + off, hm64_h, row_mask_h, use_xc_h, xc_col_h, xc_bcd_h, xc_d_h);
                    } else {
                        avx2_gfni_plane_matvec4<false>(bp_u[0], len, off, tlen, in_p[0][0] + off, fb[1],  fb[3],  fb[7],  hm64_h, row_mask_h, use_xc_h, xc_col_h, xc_bcd_h, xc_d_h);
                        avx2_gfni_plane_matvec4<false>(bp_u[1], len, off, tlen, fb[0],  in_p[1][1] + off, fb[5],  fb[9],  hm64_h, row_mask_h, use_xc_h, xc_col_h, xc_bcd_h, xc_d_h);
                        avx2_gfni_plane_matvec4<false>(bp_u[2], len, off, tlen, fb[2],  fb[4],  in_p[2][2] + off, fb[11], hm64_h, row_mask_h, use_xc_h, xc_col_h, xc_bcd_h, xc_d_h);
                        avx2_gfni_plane_matvec4<false>(bp_u[3], len, off, tlen, fb[6],  fb[8],  fb[10], in_p[3][3] + off, hm64_h, row_mask_h, use_xc_h, xc_col_h, xc_bcd_h, xc_d_h);
                    }
                }
            } else if (rc2_xc1_h) {
                avx2_gfni_encode_rc2_xorconv1_32(
                    in_p, bp_u, len, vec_len, accum, c, rc2_b, rc2_c, rc2_d);
            } else {
                for (std::size_t off = 0u; off < vec_len; off += kTile) {
                    const std::size_t tlen = (vec_len - off < kTile) ? (vec_len - off) : kTile;
                    uint32_t fb_idx[4][4]{};
                    uint32_t fslot = 0u;
                    for (uint32_t u = 1u; u < real_cnt; ++u) {
                        for (uint32_t j = 0u; j < u; ++j) {
                            fb_idx[u][j] = fslot++;
                            fb_idx[j][u] = fslot++;
                            avx2_gfni_couple_pair_tile(
                                fb[fb_idx[u][j]], fb[fb_idx[j][u]],
                                in_p[u][j] + off, in_p[j][u] + off, vc256, tlen);
                        }
                    }
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        const uint8_t* srcs[4];
                        uint32_t nc = 0u;
                        if (u < real_cnt) {
                            for (uint32_t j = 0u; j < real_cnt; ++j) {
                                srcs[nc++] = (j == u) ? (in_p[u][j] + off) : fb[fb_idx[u][j]];
                            }
                            for (uint32_t j = real_cnt; j < 4u; ++j) {
                                srcs[nc++] = in_p[j][u] + off;
                            }
                        } else {
                            for (uint32_t j = 0u; j < real_cnt; ++j) {
                                srcs[nc++] = in_p[u][j] + off;
                            }
                        }
                        if (!accum && zero_mask_u[u] != 0u) {
                            const __m256i z256 = _mm256_setzero_si256();
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                if (((zero_mask_u[u] >> r) & 1u) != 0u) {
                                    uint8_t* const dr = bp_u[u] + static_cast<std::size_t>(r) * len + off;
                                    for (std::size_t zi = 0u; zi < tlen; zi += 32u) {
                                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + zi), z256);
                                    }
                                }
                            }
                        }
                        const uint32_t nr = nr_u[u];
                        if (nr == 0u) continue;
                        uint8_t* act_d[4];
                        for (uint32_t ri = 0u; ri < nr; ++ri) {
                            act_d[ri] = bp_u[u] + static_cast<std::size_t>(act_r_u[u][ri]) * len + off;
                        }
                        if (accum) {
                            avx2_gfni_matvec_nc_1pass<true>(act_d, nr, srcs, nc, wmat_u[u], tlen);
                        } else {
                            avx2_gfni_matvec_nc_1pass<false>(act_d, nr, srcs, nc, wmat_u[u], tlen);
                        }
                    }
                }
            }

            /* Scalar tail (< 32B). */
            for (std::size_t i = vec_len; i < len; ++i) {
                uint8_t acc[4][4];
                if (accum) {
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            acc[u][r] = bp_u[u][r * len + i];
                        }
                    }
                } else {
                    std::memset(acc, 0, sizeof(acc));
                }
                for (uint32_t u = 0u; u < real_cnt; ++u) {
                    const uint8_t x = in_p[u][u][i];
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ avx2_gfni_gf8_byte(args->h_grp[r][u], x));
                    }
                }
                for (uint32_t u = 1u; u < 4u; ++u) {
                    for (uint32_t j = 0u; j < u; ++j) {
                        if (j >= real_cnt) continue;
                        const uint8_t x = in_p[u][j][i];
                        if (u < real_cnt) {
                            const uint8_t y  = in_p[j][u][i];
                            const uint8_t t  = avx2_gfni_gf8_byte(c, static_cast<uint8_t>(x ^ y));
                            const uint8_t b1 = static_cast<uint8_t>(x ^ t);
                            const uint8_t b2 = static_cast<uint8_t>(y ^ t);
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ avx2_gfni_gf8_byte(args->h_grp[r][j], b1));
                                acc[j][r] = static_cast<uint8_t>(acc[j][r] ^ avx2_gfni_gf8_byte(args->h_grp[r][u], b2));
                            }
                        } else {
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ avx2_gfni_gf8_byte(args->h_grp_c1[r][j], x));
                                acc[j][r] = static_cast<uint8_t>(acc[j][r] ^ avx2_gfni_gf8_byte(args->h_grp_c[r][u], x));
                            }
                        }
                    }
                }
                for (uint32_t u = 0u; u < 4u; ++u) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        bp_u[u][r * len + i] = acc[u][r];
                    }
                }
            }
    }
}

LYNX_NOINLINE void clay_uncouple_parity_q4_avx2_gfni(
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
    const __m256i     vc256 = avx2_gfni_bcast256(c);
    const bool        want_nt = (args->use_nt_stores != 0u) && ((len & 31u) == 0u) && (len >= 32u);
    bool              did_nt  = false;

    const uint32_t n_fib_tot  = alpha >> 2u;
    const uint32_t fib_beg    = args->fiber_begin;
    const uint32_t fib_end    = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    const bool     compact_bp = ((args->reserved[0] & 1u) != 0u);
    const bool     has_rs     = ((args->row_scale[0] | args->row_scale[1] | args->row_scale[2] | args->row_scale[3]) != 0u) &&
                                !(args->row_scale[0] == 1u && args->row_scale[1] == 1u &&
                                  args->row_scale[2] == 1u && args->row_scale[3] == 1u);

    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        {
            const uint32_t base = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
            const uint32_t z_f[4] = { base, base + s, base + 2u * s, base + 3u * s };
            const uint32_t bp_z[4] = {
                compact_bp ? ((fidx - fib_beg) * 4u + 0u) : z_f[0],
                compact_bp ? ((fidx - fib_beg) * 4u + 1u) : z_f[1],
                compact_bp ? ((fidx - fib_beg) * 4u + 2u) : z_f[2],
                compact_bp ? ((fidx - fib_beg) * 4u + 3u) : z_f[3]
            };
            if (has_rs) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    uint8_t* dst = args->parity_ptrs[u] +
                        static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
                    const uint8_t* src = args->b_par +
                        (static_cast<std::size_t>(bp_z[u]) * 4u + u) * len;
                    if (args->row_scale[u] != 1u) avx2_gfni_scale_one(dst, src, args->row_scale[u], len);
                    else std::memcpy(dst, src, len);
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
                        avx2_gfni_scale_one(out1, bp1, args->row_scale[j], len);
                        avx2_gfni_scale_one(out2, bp2, args->row_scale[u], len);
                        clay_couple_pair_avx2_gfni(out1, out2, out1, out2, c, len);
                    }
                }
                continue;
            }
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint8_t* dst = args->parity_ptrs[u] +
                    static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
                const uint8_t* src = args->b_par +
                    (static_cast<std::size_t>(bp_z[u]) * 4u + u) * len;
                if (want_nt && ((reinterpret_cast<std::uintptr_t>(dst) & 31u) == 0u)) {
                    did_nt = true;
                    std::size_t i = 0u;
                    for (; len - i >= 64u; i += 64u) {
                        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i),       v0);
                        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
                    }
                    for (; i < len; i += 32u) {
                        _mm256_stream_si256(
                            reinterpret_cast<__m256i*>(dst + i),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
                    }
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
                    const bool nt_pair = want_nt &&
                        ((reinterpret_cast<std::uintptr_t>(out1) & 31u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(out2) & 31u) == 0u);
                    if (nt_pair) {
                        did_nt = true;
                        std::size_t i = 0u;
                        for (; len - i >= 64u; i += 64u) {
                            const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + i));
                            const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 + i));
                            const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + i + 32u));
                            const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 + i + 32u));
                            const __m256i t0  = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va0, vb0), vc256, 0);
                            const __m256i t1  = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va1, vb1), vc256, 0);
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(out1 + i),       _mm256_xor_si256(va0, t0));
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(out2 + i),       _mm256_xor_si256(vb0, t0));
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(out1 + i + 32u), _mm256_xor_si256(va1, t1));
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(out2 + i + 32u), _mm256_xor_si256(vb1, t1));
                        }
                        for (; i < len; i += 32u) {
                            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + i));
                            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 + i));
                            const __m256i t  = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va, vb), vc256, 0);
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(out1 + i), _mm256_xor_si256(va, t));
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(out2 + i), _mm256_xor_si256(vb, t));
                        }
                    } else {
                        std::size_t i = 0u;
                        for (; len - i >= 64u; i += 64u) {
                            const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + i));
                            const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 + i));
                            const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + i + 32u));
                            const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 + i + 32u));
                            const __m256i t0  = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va0, vb0), vc256, 0);
                            const __m256i t1  = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va1, vb1), vc256, 0);
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + i),       _mm256_xor_si256(va0, t0));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out2 + i),       _mm256_xor_si256(vb0, t0));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + i + 32u), _mm256_xor_si256(va1, t1));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out2 + i + 32u), _mm256_xor_si256(vb1, t1));
                        }
                        for (; len - i >= 32u; i += 32u) {
                            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + i));
                            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 + i));
                            const __m256i t  = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(va, vb), vc256, 0);
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + i), _mm256_xor_si256(va, t));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out2 + i), _mm256_xor_si256(vb, t));
                        }
                        if (len - i >= 16u) {
                            const __m128i vc128 = avx2_gfni_bcast128(c);
                            const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1 + i));
                            const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp2 + i));
                            const __m128i t  = _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(va, vb), vc128, 0);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(out1 + i), _mm_xor_si128(va, t));
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(out2 + i), _mm_xor_si128(vb, t));
                            i += 16u;
                        }
                        for (; i < len; ++i) {
                            const uint8_t va = bp1[i];
                            const uint8_t vb = bp2[i];
                            const uint8_t t  = avx2_gfni_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
                            out1[i] = static_cast<uint8_t>(va ^ t);
                            out2[i] = static_cast<uint8_t>(vb ^ t);
                        }
                    }
                }
            }
        }
    }
    if (did_nt && ((args->reserved[0] & 4u) == 0u)) {
        _mm_sfence();
    }
}

LYNX_NOINLINE void clay_encode_fused_pair_q4_avx2_gfni(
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
    constexpr std::size_t kSub = 64u;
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
                clay_encode_group_q4_avx2_gfni(&lg);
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
                clay_uncouple_parity_q4_avx2_gfni(&lu);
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

LYNX_NOINLINE void clay_couple_matvec_r4_batch_avx2_gfni(
    const ClayCoupleMatvecR4Args* jobs,
    std::size_t                   job_count) noexcept {
    if (!jobs || job_count == 0u) {
        return;
    }
    bool did_nt_any = false;
    for (std::size_t ji = 0u; ji < job_count; ++ji) {
        const ClayCoupleMatvecR4Args& job = jobs[ji];
        const std::size_t len    = job.len;
        const uint32_t    n_rows = job.n_rows;
        if (len == 0u || n_rows == 0u || n_rows > 4u) {
            continue;
        }
        const uint8_t     c        = job.coupling_c;
        const __m256i     vc       = avx2_gfni_bcast256(c);
        const std::size_t n_single = job.n_single;
        const std::size_t n_pair   = job.n_pair;
        const uint8_t     mode     = job.uncouple_mode;
        const __m256i     vinv_c   = avx2_gfni_bcast256(job.inv_c);
        const __m256i     vinv_c1  = avx2_gfni_bcast256(job.inv_c_c1);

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
            const bool want_nt_m3 = (job.reserved[0] != 0u) && (len >= 1024u) && ((len & 31u) == 0u);
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint8_t*       dst = job.out_ptrs[j];
                const uint8_t* src = job.single_ptrs[j];
                const bool     nt  = want_nt_m3 && ((reinterpret_cast<std::uintptr_t>(dst) & 31u) == 0u);
                if (nt) {
                    did_nt_any = true;
                }
                if (j == job.uf_slot) {
                    if (nt) {
                        std::size_t i = 0u;
                        for (; len - i >= 64u; i += 64u) {
                            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i),       a);
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), b);
                        }
                        for (; i < len; i += 32u) {
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
                        }
                    } else {
                        std::memcpy(dst, src, len);
                    }
                } else if (job.peer_ptrs[j] != nullptr) {
                    const uint8_t* peer    = job.peer_ptrs[j];
                    const bool     one_mul = (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u);
                    std::size_t i = 0u;
                    if (nt) {
                        for (; len - i >= 64u; i += 64u) {
                            const __m256i ba = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                            const __m256i bb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                            const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(peer + i));
                            const __m256i pb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(peer + i + 32u));
                            const __m256i oa = one_mul
                                ? _mm256_xor_si256(pa, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(ba, pa), vinv_c, 0))
                                : _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(ba, vinv_c, 0), _mm256_gf2p8affine_epi64_epi8(pa, vinv_c1, 0));
                            const __m256i ob = one_mul
                                ? _mm256_xor_si256(pb, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(bb, pb), vinv_c, 0))
                                : _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(bb, vinv_c, 0), _mm256_gf2p8affine_epi64_epi8(pb, vinv_c1, 0));
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i),       oa);
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), ob);
                        }
                        for (; i < len; i += 32u) {
                            const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                            const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(peer + i));
                            const __m256i ov = one_mul
                                ? _mm256_xor_si256(pv, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(bv, pv), vinv_c, 0))
                                : _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(bv, vinv_c, 0), _mm256_gf2p8affine_epi64_epi8(pv, vinv_c1, 0));
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), ov);
                        }
                    } else {
                        for (; len - i >= 64u; i += 64u) {
                            const __m256i ba = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                            const __m256i bb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                            const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(peer + i));
                            const __m256i pb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(peer + i + 32u));
                            const __m256i oa = one_mul
                                ? _mm256_xor_si256(pa, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(ba, pa), vinv_c, 0))
                                : _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(ba, vinv_c, 0), _mm256_gf2p8affine_epi64_epi8(pa, vinv_c1, 0));
                            const __m256i ob = one_mul
                                ? _mm256_xor_si256(pb, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(bb, pb), vinv_c, 0))
                                : _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(bb, vinv_c, 0), _mm256_gf2p8affine_epi64_epi8(pb, vinv_c1, 0));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),       oa);
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), ob);
                        }
                        for (; len - i >= 32u; i += 32u) {
                            const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                            const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(peer + i));
                            const __m256i ov = one_mul
                                ? _mm256_xor_si256(pv, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(bv, pv), vinv_c, 0))
                                : _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(bv, vinv_c, 0), _mm256_gf2p8affine_epi64_epi8(pv, vinv_c1, 0));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), ov);
                        }
                        if (len - i >= 16u) {
                            const __m128i ic128  = avx2_gfni_bcast128(job.inv_c);
                            const __m128i ic1128 = avx2_gfni_bcast128(job.inv_c_c1);
                            const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                            const __m128i pv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(peer + i));
                            const __m128i ov = one_mul
                                ? _mm_xor_si128(pv, _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(bv, pv), ic128, 0))
                                : _mm_xor_si128(_mm_gf2p8affine_epi64_epi8(bv, ic128, 0), _mm_gf2p8affine_epi64_epi8(pv, ic1128, 0));
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), ov);
                            i += 16u;
                        }
                        for (; i < len; ++i) {
                            const uint8_t pv = peer[i];
                            dst[i] = one_mul
                                ? static_cast<uint8_t>(pv ^ avx2_gfni_gf8_byte(job.inv_c, static_cast<uint8_t>(src[i] ^ pv)))
                                : static_cast<uint8_t>(avx2_gfni_gf8_byte(job.inv_c, src[i]) ^ avx2_gfni_gf8_byte(job.inv_c_c1, pv));
                        }
                    }
                } else {
                    std::size_t i = 0u;
                    if (nt) {
                        for (; len - i >= 64u; i += 64u) {
                            const __m256i ba = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                            const __m256i bb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i),       _mm256_gf2p8affine_epi64_epi8(ba, vinv_c, 0));
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_gf2p8affine_epi64_epi8(bb, vinv_c, 0));
                        }
                        for (; i < len; i += 32u) {
                            const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_gf2p8affine_epi64_epi8(bv, vinv_c, 0));
                        }
                    } else {
                        for (; len - i >= 64u; i += 64u) {
                            const __m256i ba = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                            const __m256i bb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),       _mm256_gf2p8affine_epi64_epi8(ba, vinv_c, 0));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_gf2p8affine_epi64_epi8(bb, vinv_c, 0));
                        }
                        for (; len - i >= 32u; i += 32u) {
                            const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_gf2p8affine_epi64_epi8(bv, vinv_c, 0));
                        }
                        if (len - i >= 16u) {
                            const __m128i ic128 = avx2_gfni_bcast128(job.inv_c);
                            const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_gf2p8affine_epi64_epi8(bv, ic128, 0));
                            i += 16u;
                        }
                        for (; i < len; ++i) {
                            dst[i] = avx2_gfni_gf8_byte(job.inv_c, src[i]);
                        }
                    }
                }
            }
            continue;
        }

        __m256i nz_vec = _mm256_setzero_si256();
        uint8_t nz_s   = 0u;
        std::size_t i  = 0u;

        if (n_rows == 4u) {
            alignas(32) uint64_t sw64[32][4]{};
            alignas(32) uint64_t pw64[32][4]{};
            if (n_single <= 32u && n_pair <= 32u) {
                for (std::size_t k = 0u; k < n_single; ++k) {
                    const uint8_t* w = job.single_w + k * 4u;
                    sw64[k][0] = lynx_internal::kGf8Tables.mul_mat_11d[w[0]];
                    sw64[k][1] = lynx_internal::kGf8Tables.mul_mat_11d[w[1]];
                    sw64[k][2] = lynx_internal::kGf8Tables.mul_mat_11d[w[2]];
                    sw64[k][3] = lynx_internal::kGf8Tables.mul_mat_11d[w[3]];
                }
                for (std::size_t k = 0u; k < n_pair; ++k) {
                    const uint8_t* w = job.pair_w + k * 4u;
                    pw64[k][0] = lynx_internal::kGf8Tables.mul_mat_11d[w[0]];
                    pw64[k][1] = lynx_internal::kGf8Tables.mul_mat_11d[w[1]];
                    pw64[k][2] = lynx_internal::kGf8Tables.mul_mat_11d[w[2]];
                    pw64[k][3] = lynx_internal::kGf8Tables.mul_mat_11d[w[3]];
                }
            }
            const bool use_hw64 = (n_single <= 32u && n_pair <= 32u);
            const bool want_nt_m1 = (mode == 1u) && (job.reserved[0] != 0u) && ((len & 31u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[0]) & 31u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[1]) & 31u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[2]) & 31u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[3]) & 31u) == 0u);
            for (; len - i >= 64u; i += 64u) {
                __m256i a0a = _mm256_setzero_si256(), a0b = _mm256_setzero_si256();
                __m256i a1a = _mm256_setzero_si256(), a1b = _mm256_setzero_si256();
                __m256i a2a = _mm256_setzero_si256(), a2b = _mm256_setzero_si256();
                __m256i a3a = _mm256_setzero_si256(), a3b = _mm256_setzero_si256();
                if (use_hw64) {
                    const uint64_t (*swp)[4] = sw64;
                    const uint64_t (*pwp)[4] = pw64;
#if defined(__GNUC__) || defined(__clang__)
                    __asm__ volatile("" : "+r"(swp), "+r"(pwp));
#endif
                    for (std::size_t k = 0u; k < n_single; ++k) {
                        const uint8_t* p = job.single_ptrs[k] + i;
                        const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                        const __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32u));
                        { const __m256i c0 = _mm256_set1_epi64x(static_cast<int64_t>(swp[k][0])); a0a = _mm256_xor_si256(a0a, _mm256_gf2p8affine_epi64_epi8(xa, c0, 0)); a0b = _mm256_xor_si256(a0b, _mm256_gf2p8affine_epi64_epi8(xb, c0, 0)); }
                        { const __m256i c1 = _mm256_set1_epi64x(static_cast<int64_t>(swp[k][1])); a1a = _mm256_xor_si256(a1a, _mm256_gf2p8affine_epi64_epi8(xa, c1, 0)); a1b = _mm256_xor_si256(a1b, _mm256_gf2p8affine_epi64_epi8(xb, c1, 0)); }
                        { const __m256i c2 = _mm256_set1_epi64x(static_cast<int64_t>(swp[k][2])); a2a = _mm256_xor_si256(a2a, _mm256_gf2p8affine_epi64_epi8(xa, c2, 0)); a2b = _mm256_xor_si256(a2b, _mm256_gf2p8affine_epi64_epi8(xb, c2, 0)); }
                        { const __m256i c3 = _mm256_set1_epi64x(static_cast<int64_t>(swp[k][3])); a3a = _mm256_xor_si256(a3a, _mm256_gf2p8affine_epi64_epi8(xa, c3, 0)); a3b = _mm256_xor_si256(a3b, _mm256_gf2p8affine_epi64_epi8(xb, c3, 0)); }
                    }
                    for (std::size_t k = 0u; k < n_pair; ++k) {
                        const uint8_t* pa = job.pair_a[k] + i;
                        const uint8_t* pb = job.pair_b[k] + i;
                        {
                            const __m256i aa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa));
                            const __m256i ba = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb));
                            const __m256i va = _mm256_xor_si256(aa, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(aa, ba), vc, 0));
                            a0a = _mm256_xor_si256(a0a, _mm256_gf2p8affine_epi64_epi8(va, _mm256_set1_epi64x(static_cast<int64_t>(pwp[k][0])), 0));
                            a1a = _mm256_xor_si256(a1a, _mm256_gf2p8affine_epi64_epi8(va, _mm256_set1_epi64x(static_cast<int64_t>(pwp[k][1])), 0));
                            a2a = _mm256_xor_si256(a2a, _mm256_gf2p8affine_epi64_epi8(va, _mm256_set1_epi64x(static_cast<int64_t>(pwp[k][2])), 0));
                            a3a = _mm256_xor_si256(a3a, _mm256_gf2p8affine_epi64_epi8(va, _mm256_set1_epi64x(static_cast<int64_t>(pwp[k][3])), 0));
                        }
                        {
                            const __m256i ab = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + 32u));
                            const __m256i bb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + 32u));
                            const __m256i vb = _mm256_xor_si256(ab, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(ab, bb), vc, 0));
                            a0b = _mm256_xor_si256(a0b, _mm256_gf2p8affine_epi64_epi8(vb, _mm256_set1_epi64x(static_cast<int64_t>(pwp[k][0])), 0));
                            a1b = _mm256_xor_si256(a1b, _mm256_gf2p8affine_epi64_epi8(vb, _mm256_set1_epi64x(static_cast<int64_t>(pwp[k][1])), 0));
                            a2b = _mm256_xor_si256(a2b, _mm256_gf2p8affine_epi64_epi8(vb, _mm256_set1_epi64x(static_cast<int64_t>(pwp[k][2])), 0));
                            a3b = _mm256_xor_si256(a3b, _mm256_gf2p8affine_epi64_epi8(vb, _mm256_set1_epi64x(static_cast<int64_t>(pwp[k][3])), 0));
                        }
                    }
                } else {
                    for (std::size_t k = 0u; k < n_single; ++k) {
                        const uint8_t* p = job.single_ptrs[k] + i;
                        const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                        const __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32u));
                        const uint8_t* w = job.single_w + k * 4u;
                        { const __m256i c0 = avx2_gfni_bcast256(w[0]); a0a = _mm256_xor_si256(a0a, _mm256_gf2p8affine_epi64_epi8(xa, c0, 0)); a0b = _mm256_xor_si256(a0b, _mm256_gf2p8affine_epi64_epi8(xb, c0, 0)); }
                        { const __m256i c1 = avx2_gfni_bcast256(w[1]); a1a = _mm256_xor_si256(a1a, _mm256_gf2p8affine_epi64_epi8(xa, c1, 0)); a1b = _mm256_xor_si256(a1b, _mm256_gf2p8affine_epi64_epi8(xb, c1, 0)); }
                        { const __m256i c2 = avx2_gfni_bcast256(w[2]); a2a = _mm256_xor_si256(a2a, _mm256_gf2p8affine_epi64_epi8(xa, c2, 0)); a2b = _mm256_xor_si256(a2b, _mm256_gf2p8affine_epi64_epi8(xb, c2, 0)); }
                        { const __m256i c3 = avx2_gfni_bcast256(w[3]); a3a = _mm256_xor_si256(a3a, _mm256_gf2p8affine_epi64_epi8(xa, c3, 0)); a3b = _mm256_xor_si256(a3b, _mm256_gf2p8affine_epi64_epi8(xb, c3, 0)); }
                    }
                    for (std::size_t k = 0u; k < n_pair; ++k) {
                        const uint8_t* pa = job.pair_a[k] + i;
                        const uint8_t* pb = job.pair_b[k] + i;
                        const uint8_t* w  = job.pair_w + k * 4u;
                        {
                            const __m256i aa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa));
                            const __m256i ba = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb));
                            const __m256i va = _mm256_xor_si256(aa, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(aa, ba), vc, 0));
                            a0a = _mm256_xor_si256(a0a, _mm256_gf2p8affine_epi64_epi8(va, avx2_gfni_bcast256(w[0]), 0));
                            a1a = _mm256_xor_si256(a1a, _mm256_gf2p8affine_epi64_epi8(va, avx2_gfni_bcast256(w[1]), 0));
                            a2a = _mm256_xor_si256(a2a, _mm256_gf2p8affine_epi64_epi8(va, avx2_gfni_bcast256(w[2]), 0));
                            a3a = _mm256_xor_si256(a3a, _mm256_gf2p8affine_epi64_epi8(va, avx2_gfni_bcast256(w[3]), 0));
                        }
                        {
                            const __m256i ab = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + 32u));
                            const __m256i bb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + 32u));
                            const __m256i vb = _mm256_xor_si256(ab, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(ab, bb), vc, 0));
                            a0b = _mm256_xor_si256(a0b, _mm256_gf2p8affine_epi64_epi8(vb, avx2_gfni_bcast256(w[0]), 0));
                            a1b = _mm256_xor_si256(a1b, _mm256_gf2p8affine_epi64_epi8(vb, avx2_gfni_bcast256(w[1]), 0));
                            a2b = _mm256_xor_si256(a2b, _mm256_gf2p8affine_epi64_epi8(vb, avx2_gfni_bcast256(w[2]), 0));
                            a3b = _mm256_xor_si256(a3b, _mm256_gf2p8affine_epi64_epi8(vb, avx2_gfni_bcast256(w[3]), 0));
                        }
                    }
                }
                if (mode == 0u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[0] + i),       a0a);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[0] + i + 32u), a0b);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[1] + i),       a1a);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[1] + i + 32u), a1b);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[2] + i),       a2a);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[2] + i + 32u), a2b);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[3] + i),       a3a);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[3] + i + 32u), a3b);
                } else if (mode == 1u) {
                    if (want_nt_m1) {
                        did_nt_any = true;
                    }
                    avx2_gfni_emit_mode1_64(job, 0u, i, a0a, a0b, vinv_c, vinv_c1, want_nt_m1);
                    avx2_gfni_emit_mode1_64(job, 1u, i, a1a, a1b, vinv_c, vinv_c1, want_nt_m1);
                    avx2_gfni_emit_mode1_64(job, 2u, i, a2a, a2b, vinv_c, vinv_c1, want_nt_m1);
                    avx2_gfni_emit_mode1_64(job, 3u, i, a3a, a3b, vinv_c, vinv_c1, want_nt_m1);
                } else {
                    const __m256i o0 = _mm256_or_si256(_mm256_or_si256(a0a, a0b), _mm256_or_si256(a1a, a1b));
                    const __m256i o1 = _mm256_or_si256(_mm256_or_si256(a2a, a2b), _mm256_or_si256(a3a, a3b));
                    nz_vec = _mm256_or_si256(nz_vec, _mm256_or_si256(o0, o1));
                }
            }
            for (; len - i >= 32u; i += 32u) {
                __m256i a0 = _mm256_setzero_si256();
                __m256i a1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256();
                __m256i a3 = _mm256_setzero_si256();
                for (std::size_t k = 0u; k < n_single; ++k) {
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.single_ptrs[k] + i));
                    const uint8_t* w = job.single_w + k * 4u;
                    a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(w[0]), 0));
                    a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(w[1]), 0));
                    a2 = _mm256_xor_si256(a2, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(w[2]), 0));
                    a3 = _mm256_xor_si256(a3, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(w[3]), 0));
                }
                for (std::size_t k = 0u; k < n_pair; ++k) {
                    const __m256i aa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.pair_a[k] + i));
                    const __m256i ba = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.pair_b[k] + i));
                    const __m256i v  = _mm256_xor_si256(aa, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(aa, ba), vc, 0));
                    const uint8_t* w = job.pair_w + k * 4u;
                    a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(v, avx2_gfni_bcast256(w[0]), 0));
                    a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(v, avx2_gfni_bcast256(w[1]), 0));
                    a2 = _mm256_xor_si256(a2, _mm256_gf2p8affine_epi64_epi8(v, avx2_gfni_bcast256(w[2]), 0));
                    a3 = _mm256_xor_si256(a3, _mm256_gf2p8affine_epi64_epi8(v, avx2_gfni_bcast256(w[3]), 0));
                }
                if (mode == 0u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[0] + i), a0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[1] + i), a1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[2] + i), a2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[3] + i), a3);
                } else if (mode == 1u) {
                    const __m256i acc_v[4] = {a0, a1, a2, a3};
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        __m256i outv;
                        if (j == job.uf_slot) {
                            outv = acc_v[j];
                        } else if (job.peer_ptrs[j] != nullptr) {
                            const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.peer_ptrs[j] + i));
                            outv = (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u)
                                ? _mm256_xor_si256(pv, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(acc_v[j], pv), vinv_c, 0))
                                : _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(acc_v[j], vinv_c, 0),
                                                   _mm256_gf2p8affine_epi64_epi8(pv, vinv_c1, 0));
                        } else {
                            outv = _mm256_gf2p8affine_epi64_epi8(acc_v[j], vinv_c, 0);
                        }
                        if (want_nt_m1) {
                            did_nt_any = true;
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i), outv);
                        } else {
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i), outv);
                        }
                    }
                } else {
                    nz_vec = _mm256_or_si256(nz_vec, _mm256_or_si256(_mm256_or_si256(a0, a1), _mm256_or_si256(a2, a3)));
                }
            }
        } else {
            for (; len - i >= 32u; i += 32u) {
                __m256i acc[3] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
                for (std::size_t k = 0u; k < n_single; ++k) {
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.single_ptrs[k] + i));
                    const uint8_t* w = job.single_w + k * 4u;
                    for (uint32_t r = 0u; r < n_rows; ++r) {
                        acc[r] = _mm256_xor_si256(acc[r], _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(w[r]), 0));
                    }
                }
                for (std::size_t k = 0u; k < n_pair; ++k) {
                    const __m256i aa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.pair_a[k] + i));
                    const __m256i ba = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.pair_b[k] + i));
                    const __m256i v  = _mm256_xor_si256(aa, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(aa, ba), vc, 0));
                    const uint8_t* w = job.pair_w + k * 4u;
                    for (uint32_t r = 0u; r < n_rows; ++r) {
                        acc[r] = _mm256_xor_si256(acc[r], _mm256_gf2p8affine_epi64_epi8(v, avx2_gfni_bcast256(w[r]), 0));
                    }
                }
                if (mode == 2u) {
                    for (uint32_t r = 0u; r < n_rows; ++r) {
                        nz_vec = _mm256_or_si256(nz_vec, acc[r]);
                    }
                } else {
                    for (uint32_t r = 0u; r < n_rows; ++r) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[r] + i), acc[r]);
                    }
                }
            }
        }

        if (len - i >= 16u) {
            const __m128i vc128  = avx2_gfni_bcast128(c);
            const __m128i ic128  = avx2_gfni_bcast128(job.inv_c);
            const __m128i ic1128 = avx2_gfni_bcast128(job.inv_c_c1);
            __m128i acc128[4] = {_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128()};
            for (std::size_t k = 0u; k < n_single; ++k) {
                const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.single_ptrs[k] + i));
                const uint8_t* w = job.single_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] == 1u) acc128[r] = _mm_xor_si128(acc128[r], x);
                    else if (w[r] != 0u) acc128[r] = _mm_xor_si128(acc128[r], _mm_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast128(w[r]), 0));
                }
            }
            for (std::size_t k = 0u; k < n_pair; ++k) {
                const __m128i aa = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.pair_a[k] + i));
                const __m128i ba = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.pair_b[k] + i));
                const __m128i v  = _mm_xor_si128(aa, _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(aa, ba), vc128, 0));
                const uint8_t* w = job.pair_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] == 1u) acc128[r] = _mm_xor_si128(acc128[r], v);
                    else if (w[r] != 0u) acc128[r] = _mm_xor_si128(acc128[r], _mm_gf2p8affine_epi64_epi8(v, avx2_gfni_bcast128(w[r]), 0));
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
                        const __m128i ov = one_m
                            ? _mm_xor_si128(pv, _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(acc128[j], pv), ic128, 0))
                            : _mm_xor_si128(_mm_gf2p8affine_epi64_epi8(acc128[j], ic128, 0), _mm_gf2p8affine_epi64_epi8(pv, ic1128, 0));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), ov);
                    } else {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(job.out_ptrs[j] + i), _mm_gf2p8affine_epi64_epi8(acc128[j], ic128, 0));
                    }
                }
            } else {
                const __m128i or128 = _mm_or_si128(_mm_or_si128(acc128[0], acc128[1]), _mm_or_si128(acc128[2], acc128[3]));
                if (!_mm_testz_si128(or128, or128)) nz_s = 1u;
            }
            i += 16u;
        }
        for (; i < len; ++i) {
            uint8_t acc[4] = {0u, 0u, 0u, 0u};
            for (std::size_t k = 0u; k < n_single; ++k) {
                const uint8_t x = job.single_ptrs[k][i];
                const uint8_t* w = job.single_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ avx2_gfni_gf8_byte(w[r], x));
                }
            }
            for (std::size_t k = 0u; k < n_pair; ++k) {
                const uint8_t a = job.pair_a[k][i];
                const uint8_t b = job.pair_b[k][i];
                const uint8_t v = static_cast<uint8_t>(a ^ avx2_gfni_gf8_byte(c, static_cast<uint8_t>(a ^ b)));
                const uint8_t* w = job.pair_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ avx2_gfni_gf8_byte(w[r], v));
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
                            avx2_gfni_gf8_byte(job.inv_c, acc[j]) ^
                            avx2_gfni_gf8_byte(job.inv_c_c1, job.peer_ptrs[j][i]));
                    } else {
                        job.out_ptrs[j][i] = avx2_gfni_gf8_byte(job.inv_c, acc[j]);
                    }
                }
            } else {
                for (uint32_t r = 0u; r < n_rows; ++r) nz_s = static_cast<uint8_t>(nz_s | acc[r]);
            }
        }
        if (mode == 2u && (nz_s != 0u || _mm256_testz_si256(nz_vec, nz_vec) == 0)) {
            if (job.out_nonzero != nullptr) {
                *job.out_nonzero = 1u;
                break;
            }
        }
    }
    if (did_nt_any) {
        _mm_sfence();
    }
}

LYNX_NOINLINE void clay_sparse_matvec_4row_batch_avx2_gfni(
    const ClaySparse4RowTile* tiles,
    std::size_t               tile_count,
    std::size_t               len) noexcept {
    if (!tiles || tile_count == 0u || len == 0u) {
        return;
    }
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
        const std::size_t n_cols = t.n_cols;
        std::size_t i = 0u;
        if (t.n_rows == 4u && n_cols <= 64u) {
            const uint8_t* m_ptrs[64];
            uint8_t        m_w[64][4];
            alignas(32) uint64_t m_m64[64][4];
            std::size_t m_cnt = 0u;
            const uint8_t* s_ptrs[4][64];
            uint8_t        s_w[4][64];
            alignas(32) uint64_t s_m64[4][64];
            std::size_t s_cnt[4] = { 0u, 0u, 0u, 0u };
            for (std::size_t c = 0u; c < n_cols; ++c) {
                const uint8_t* w = t.col_w + c * 4u;
                const uint32_t nz = static_cast<uint32_t>(w[0] != 0u) +
                                    static_cast<uint32_t>(w[1] != 0u) +
                                    static_cast<uint32_t>(w[2] != 0u) +
                                    static_cast<uint32_t>(w[3] != 0u);
                if (nz == 0u) continue;
                if (nz == 1u) {
                    const uint32_t d = (w[0] != 0u) ? 0u : ((w[1] != 0u) ? 1u : ((w[2] != 0u) ? 2u : 3u));
                    const std::size_t sk = s_cnt[d]++;
                    s_ptrs[d][sk] = t.col_ptrs[c];
                    s_w[d][sk]    = w[d];
                    s_m64[d][sk]  = lynx_internal::kGf8Tables.mul_mat_11d[w[d]];
                } else {
                    m_ptrs[m_cnt]   = t.col_ptrs[c];
                    m_w[m_cnt][0]   = w[0]; m_w[m_cnt][1] = w[1];
                    m_w[m_cnt][2]   = w[2]; m_w[m_cnt][3] = w[3];
                    m_m64[m_cnt][0] = lynx_internal::kGf8Tables.mul_mat_11d[w[0]];
                    m_m64[m_cnt][1] = lynx_internal::kGf8Tables.mul_mat_11d[w[1]];
                    m_m64[m_cnt][2] = lynx_internal::kGf8Tables.mul_mat_11d[w[2]];
                    m_m64[m_cnt][3] = lynx_internal::kGf8Tables.mul_mat_11d[w[3]];
                    ++m_cnt;
                }
            }
            (void)m_w; (void)s_w;
            for (; len - i >= 32u; i += 32u) {
                __m256i a0 = _mm256_setzero_si256();
                __m256i a1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256();
                __m256i a3 = _mm256_setzero_si256();
                for (std::size_t c = 0u; c < m_cnt; ++c) {
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m_ptrs[c] + i));
                    a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(x, _mm256_set1_epi64x(static_cast<int64_t>(m_m64[c][0])), 0));
                    a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(x, _mm256_set1_epi64x(static_cast<int64_t>(m_m64[c][1])), 0));
                    a2 = _mm256_xor_si256(a2, _mm256_gf2p8affine_epi64_epi8(x, _mm256_set1_epi64x(static_cast<int64_t>(m_m64[c][2])), 0));
                    a3 = _mm256_xor_si256(a3, _mm256_gf2p8affine_epi64_epi8(x, _mm256_set1_epi64x(static_cast<int64_t>(m_m64[c][3])), 0));
                }
                for (std::size_t k = 0u; k < s_cnt[0]; ++k) {
                    a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ptrs[0][k] + i)), _mm256_set1_epi64x(static_cast<int64_t>(s_m64[0][k])), 0));
                }
                for (std::size_t k = 0u; k < s_cnt[1]; ++k) {
                    a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ptrs[1][k] + i)), _mm256_set1_epi64x(static_cast<int64_t>(s_m64[1][k])), 0));
                }
                for (std::size_t k = 0u; k < s_cnt[2]; ++k) {
                    a2 = _mm256_xor_si256(a2, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ptrs[2][k] + i)), _mm256_set1_epi64x(static_cast<int64_t>(s_m64[2][k])), 0));
                }
                for (std::size_t k = 0u; k < s_cnt[3]; ++k) {
                    a3 = _mm256_xor_si256(a3, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ptrs[3][k] + i)), _mm256_set1_epi64x(static_cast<int64_t>(s_m64[3][k])), 0));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[0] + i), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[1] + i), a1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[2] + i), a2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[3] + i), a3);
            }
        } else if (t.n_rows == 4u) {
            for (; len - i >= 32u; i += 32u) {
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
                for (std::size_t c = 0u; c < n_cols; ++c) {
                    const uint8_t* w = t.col_w + c * 4u;
                    if ((w[0] | w[1] | w[2] | w[3]) == 0u) continue;
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.col_ptrs[c] + i));
                    a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(w[0]), 0));
                    a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(w[1]), 0));
                    a2 = _mm256_xor_si256(a2, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(w[2]), 0));
                    a3 = _mm256_xor_si256(a3, _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(w[3]), 0));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[0] + i), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[1] + i), a1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[2] + i), a2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[3] + i), a3);
            }
        } else {
            for (; len - i >= 32u; i += 32u) {
                __m256i acc[3] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
                for (std::size_t c = 0u; c < n_cols; ++c) {
                    const uint8_t* w = t.col_w + c * 4u;
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.col_ptrs[c] + i));
                    for (uint32_t r = 0u; r < t.n_rows; ++r) {
                        if (w[r] != 0u) {
                            acc[r] = _mm256_xor_si256(acc[r], (w[r] == 1u) ? x : _mm256_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast256(w[r]), 0));
                        }
                    }
                }
                for (uint32_t r = 0u; r < t.n_rows; ++r) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[r] + i), acc[r]);
                }
            }
        }
        const uint32_t nr_tail = (t.n_rows <= 4u) ? t.n_rows : 4u;
        if (len - i >= 16u) {
            __m128i acc128[4] = {_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128()};
            for (std::size_t c = 0u; c < n_cols; ++c) {
                const uint8_t* w = t.col_w + c * 4u;
                if ((w[0] | w[1] | w[2] | w[3]) == 0u) continue;
                const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t.col_ptrs[c] + i));
                for (uint32_t r = 0u; r < nr_tail; ++r) {
                    if (w[r] == 1u) acc128[r] = _mm_xor_si128(acc128[r], x);
                    else if (w[r] != 0u) acc128[r] = _mm_xor_si128(acc128[r], _mm_gf2p8affine_epi64_epi8(x, avx2_gfni_bcast128(w[r]), 0));
                }
            }
            for (uint32_t r = 0u; r < nr_tail; ++r) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(t.out_ptrs[r] + i), acc128[r]);
            }
            i += 16u;
        }
        for (; i < len; ++i) {
            uint8_t acc[4] = {0u, 0u, 0u, 0u};
            for (std::size_t c = 0u; c < n_cols; ++c) {
                const uint8_t x = t.col_ptrs[c][i];
                const uint8_t* w = t.col_w + c * 4u;
                for (uint32_t r = 0u; r < nr_tail; ++r) {
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ avx2_gfni_gf8_byte(w[r], x));
                }
            }
            for (uint32_t r = 0u; r < nr_tail; ++r) {
                t.out_ptrs[r][i] = acc[r];
            }
        }
    }
}


LYNX_NOINLINE void clay_uncouple_pair_q4_avx2_gfni(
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

    const __m256i mic1 = avx2_gfni_bcast256(ic1), mc = avx2_gfni_bcast256(c);
    const __m256i mk00 = avx2_gfni_bcast256(k00), mk01 = avx2_gfni_bcast256(k01);
    const __m256i mk10 = avx2_gfni_bcast256(k10), mk11 = avx2_gfni_bcast256(k11);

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
        const bool split_4k = (len >= 256u) && ((sub_b & 4095u) == 0u);
        if (split_4k) {
            for (std::size_t j = 0u; j + 32u <= len; j += 32u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_s0 + j), _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + j)), mic1, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_s1 + j), _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + j)), mic1, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_s0 + j), _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0 + j)), mic1, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_s1 + j), _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1 + j)), mic1, 0));
            }
            if (!kf) {
                for (; i + 32u <= len; i += 32u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e0 + i), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + i)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e1 + i), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + i)));
                    const __m256i b01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v0 + i));
                    const __m256i b10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v1 + i));
                    const __m256i t   = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(b01, b10), mc, 0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e1 + i), _mm256_xor_si256(b01, t));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e0 + i), _mm256_xor_si256(b10, t));
                }
            } else {
                for (; i + 32u <= len; i += 32u) {
                    const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + i));
                    const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + i));
                    const __m256i b00 = _mm256_xor_si256(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + i)),
                        _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(vx0, mk00, 0), _mm256_gf2p8affine_epi64_epi8(vx1, mk01, 0)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e0 + i), b00);
                    const __m256i b10 = _mm256_xor_si256(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v1 + i)),
                        _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(vx0, mk10, 0), _mm256_gf2p8affine_epi64_epi8(vx1, mk11, 0)));
                    const __m256i vy0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0 + i));
                    const __m256i vy1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1 + i));
                    const __m256i b11 = _mm256_xor_si256(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + i)),
                        _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(vy0, mk10, 0), _mm256_gf2p8affine_epi64_epi8(vy1, mk11, 0)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e1 + i), b11);
                    const __m256i b01 = _mm256_xor_si256(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v0 + i)),
                        _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(vy0, mk00, 0), _mm256_gf2p8affine_epi64_epi8(vy1, mk01, 0)));
                    const __m256i t = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(b01, b10), mc, 0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e1 + i), _mm256_xor_si256(b01, t));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e0 + i), _mm256_xor_si256(b10, t));
                }
            }
        } else if (!kf) {
            for (; i + 32u <= len; i += 32u) {
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + i));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + i));
                const __m256i vy0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0 + i));
                const __m256i vy1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1 + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_s0 + i), _mm256_gf2p8affine_epi64_epi8(vx0, mic1, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_s1 + i), _mm256_gf2p8affine_epi64_epi8(vx1, mic1, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_s0 + i), _mm256_gf2p8affine_epi64_epi8(vy0, mic1, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_s1 + i), _mm256_gf2p8affine_epi64_epi8(vy1, mic1, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e0 + i), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + i)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e1 + i), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + i)));
                const __m256i b01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v0 + i));
                const __m256i b10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v1 + i));
                const __m256i t   = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(b01, b10), mc, 0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e1 + i), _mm256_xor_si256(b01, t));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e0 + i), _mm256_xor_si256(b10, t));
            }
        } else {
            for (; i + 32u <= len; i += 32u) {
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + i));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_s0 + i), _mm256_gf2p8affine_epi64_epi8(vx0, mic1, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_s1 + i), _mm256_gf2p8affine_epi64_epi8(vx1, mic1, 0));
                const __m256i b00 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + i)),
                    _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(vx0, mk00, 0), _mm256_gf2p8affine_epi64_epi8(vx1, mk01, 0)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e0 + i), b00);
                const __m256i b10 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v1 + i)),
                    _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(vx0, mk10, 0), _mm256_gf2p8affine_epi64_epi8(vx1, mk11, 0)));

                const __m256i vy0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0 + i));
                const __m256i vy1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1 + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_s0 + i), _mm256_gf2p8affine_epi64_epi8(vy0, mic1, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_s1 + i), _mm256_gf2p8affine_epi64_epi8(vy1, mic1, 0));
                const __m256i b11 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + i)),
                    _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(vy0, mk10, 0), _mm256_gf2p8affine_epi64_epi8(vy1, mk11, 0)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e1 + i), b11);
                const __m256i b01 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v0 + i)),
                    _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(vy0, mk00, 0), _mm256_gf2p8affine_epi64_epi8(vy1, mk01, 0)));

                const __m256i t = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(b01, b10), mc, 0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0_e1 + i), _mm256_xor_si256(b01, t));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1_e0 + i), _mm256_xor_si256(b10, t));
            }
        }
        for (; i < len; ++i) {
            const uint8_t bx0 = x0[i], bx1 = x1[i], by0 = y0[i], by1 = y1[i];
            d0_s0[i] = avx2_gfni_gf8_byte(ic1, bx0);
            d0_s1[i] = avx2_gfni_gf8_byte(ic1, bx1);
            d1_s0[i] = avx2_gfni_gf8_byte(ic1, by0);
            d1_s1[i] = avx2_gfni_gf8_byte(ic1, by1);
            const uint8_t b00 = kf ? static_cast<uint8_t>(u0[i] ^ avx2_gfni_gf8_byte(k00, bx0) ^ avx2_gfni_gf8_byte(k01, bx1)) : u0[i];
            const uint8_t b11 = kf ? static_cast<uint8_t>(u1[i] ^ avx2_gfni_gf8_byte(k10, by0) ^ avx2_gfni_gf8_byte(k11, by1)) : u1[i];
            const uint8_t b01 = kf ? static_cast<uint8_t>(v0[i] ^ avx2_gfni_gf8_byte(k00, by0) ^ avx2_gfni_gf8_byte(k01, by1)) : v0[i];
            const uint8_t b10 = kf ? static_cast<uint8_t>(v1[i] ^ avx2_gfni_gf8_byte(k10, bx0) ^ avx2_gfni_gf8_byte(k11, bx1)) : v1[i];
            d0_e0[i] = b00;
            d1_e1[i] = b11;
            const uint8_t t = avx2_gfni_gf8_byte(c, static_cast<uint8_t>(b01 ^ b10));
            d0_e1[i] = static_cast<uint8_t>(b01 ^ t);
            d1_e0[i] = static_cast<uint8_t>(b10 ^ t);
        }
    }
}

} // namespace lynx_clay
