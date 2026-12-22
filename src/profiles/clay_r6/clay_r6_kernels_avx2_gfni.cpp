#if defined(__x86_64__) || defined(_M_X64)
/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_kernels_avx2_gfni.cpp — Isolated x86-64 AVX2 + VEX GFNI Lynx r = 6 Kernels.
 * Uses strictly AVX2 + VEX GFNI (vgf2p8affineqb over 0x11D; 0 AVX-512, 0 VAES, 0 COMDATs).
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay_r6/clay_r6_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sse4.1,sse4.2,avx,avx2,gfni,pclmul"))), apply_to=function)
#endif

namespace lynx_clay_r6 {

namespace {

inline uint8_t avx2g_mul_b(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

inline __m256i avx2g_bcast(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<int64_t>(lynx_internal::kGf8Tables.mul_mat_11d[c]));
}

inline __m256i avx2g_mul(__m256i x, uint8_t c) noexcept {
    if (c == 0u) return _mm256_setzero_si256();
    if (c == 1u) return x;
    return _mm256_gf2p8affine_epi64_epi8(x, avx2g_bcast(c), 0);
}

inline __m256i avx2g_mulp(__m256i x, __m256i km) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(x, km, 0);
}

struct alignas(32) R6Avx2GfniMat256 {
    uint64_t q[4];
};

consteval uint8_t r6_gf8_mul_const(uint8_t a, uint8_t b) noexcept {
    uint8_t res = 0u;
    uint8_t aa  = a;
    uint8_t bb  = b;
    for (unsigned bit = 0u; bit < 8u; ++bit) {
        if ((bb & 1u) != 0u) {
            res = static_cast<uint8_t>(res ^ aa);
        }
        const bool hi = (aa & 0x80u) != 0u;
        aa = static_cast<uint8_t>(aa << 1u);
        if (hi) {
            aa = static_cast<uint8_t>(aa ^ 0x1Du);
        }
        bb = static_cast<uint8_t>(bb >> 1u);
    }
    return res;
}

consteval R6Avx2GfniMat256 r6_make_mat256_11d(uint8_t c) noexcept {
    uint8_t cols[8] = {};
    for (unsigned b = 0u; b < 8u; ++b) {
        cols[b] = r6_gf8_mul_const(c, static_cast<uint8_t>(1u << b));
    }
    uint64_t mat = 0u;
    for (unsigned out_bit = 0u; out_bit < 8u; ++out_bit) {
        uint64_t row = 0u;
        for (unsigned in_bit = 0u; in_bit < 8u; ++in_bit) {
            if (((cols[in_bit] >> out_bit) & 1u) != 0u) {
                row |= (UINT64_C(1) << in_bit);
            }
        }
        mat |= row << (8u * (7u - out_bit));
    }
    return R6Avx2GfniMat256{{mat, mat, mat, mat}};
}

enum R6XorSym10To6MatIdx : unsigned {
    kR6Mat129 = 0u,
    kR6Mat175 = 1u,
    kR6Mat210 = 2u,
    kR6Mat254 = 3u,
    kR6Mat3   = 4u,
    kR6Mat22  = 5u,
    kR6Mat191 = 6u,
    kR6Mat98  = 7u,
    kR6Mat6   = 8u,
    kR6Mat223 = 9u,
    kR6Mat5   = 10u,
    kR6Mat104 = 11u,
    kR6Mat76  = 12u,
    kR6Mat85  = 13u,
    kR6Mat160 = 14u,
    kR6Mat7   = 15u,
    kR6Mat126 = 16u
};

alignas(64) constinit const R6Avx2GfniMat256 kR6XorSym10To6Mats[17] = {
    r6_make_mat256_11d(129u),
    r6_make_mat256_11d(175u),
    r6_make_mat256_11d(210u),
    r6_make_mat256_11d(254u),
    r6_make_mat256_11d(3u),
    r6_make_mat256_11d(22u),
    r6_make_mat256_11d(191u),
    r6_make_mat256_11d(98u),
    r6_make_mat256_11d(6u),
    r6_make_mat256_11d(223u),
    r6_make_mat256_11d(5u),
    r6_make_mat256_11d(104u),
    r6_make_mat256_11d(76u),
    r6_make_mat256_11d(85u),
    r6_make_mat256_11d(160u),
    r6_make_mat256_11d(7u),
    r6_make_mat256_11d(126u)
};

} // namespace

LYNX_NOINLINE void clay_r6_xorsym_20mul_10to6_avx2_gfni(
    const uint8_t* const srcs[10],
    uint8_t* const       dsts[6],
    std::size_t          bytes,
    bool                 /*stream_out*/) noexcept {
    const uint8_t* s0p = srcs[0];
    const uint8_t* s1p = srcs[1];
    const uint8_t* s2p = srcs[2];
    const uint8_t* s3p = srcs[3];
    const uint8_t* s4p = srcs[4];
    const uint8_t* s5p = srcs[5];
    uint8_t*       d0p = dsts[0];
    uint8_t*       d1p = dsts[1];

    const R6Avx2GfniMat256* km_base = kR6XorSym10To6Mats;
    const __m256i km22  = _mm256_load_si256(reinterpret_cast<const __m256i*>(km_base + kR6Mat22));
    const __m256i km104 = _mm256_load_si256(reinterpret_cast<const __m256i*>(km_base + kR6Mat104));

    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const R6Avx2GfniMat256* km_tbl = km_base;
#if defined(__GNUC__) || defined(__clang__)
        /* Keep 32B-aligned .rodata base opaque to LICM so VEX vgf2p8affineqb
         * folds m256 memory operands directly with zero YMM spills. */
        __asm__("" : "+r"(km_tbl));
#endif
        const auto mul_idx = [km_tbl](__m256i x, unsigned idx) noexcept -> __m256i {
            return _mm256_gf2p8affine_epi64_epi8(
                x, _mm256_load_si256(reinterpret_cast<const __m256i*>(km_tbl + idx)), 0);
        };

        const __m256i y0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1p + i));
        const __m256i s0  = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0p + i)), y0);
        const __m256i y4  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[9] + i));
        const __m256i s4  = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[8] + i)), y4);
        const __m256i y04 = _mm256_xor_si256(y0, y4);
        const __m256i s04 = _mm256_xor_si256(s0, s4);

        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3p + i));
        const __m256i s1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2p + i)), y1);
        __m256i       Y  = _mm256_xor_si256(y0, y1);
        __m256i       W  = _mm256_xor_si256(s0, s1);
        __m256i       u0 = _mm256_xor_si256(y04, y1);

        const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s5p + i));
        const __m256i s2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s4p + i)), y2);
        Y = _mm256_xor_si256(Y, y2);
        W = _mm256_xor_si256(W, s2);
        __m256i u1 = _mm256_xor_si256(y04, y2);

        const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[7] + i));
        const __m256i s3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[6] + i)), y3);
        Y = _mm256_xor_si256(Y, y3);
        W = _mm256_xor_si256(W, s3);
        __m256i u2 = _mm256_xor_si256(y04, y3);

        u0 = _mm256_xor_si256(u0, _mm256_xor_si256(mul_idx(s0, kR6Mat129), mul_idx(s1, kR6Mat175)));
        u0 = _mm256_xor_si256(u0, _mm256_xor_si256(mul_idx(s2, kR6Mat210), mul_idx(s3, kR6Mat254)));
        u0 = _mm256_xor_si256(u0, _mm256_xor_si256(mul_idx(s4, kR6Mat3),   avx2g_mulp(Y, km22)));
        const __m256i v0 = _mm256_xor_si256(u0, _mm256_xor_si256(avx2g_mulp(W, km22), _mm256_xor_si256(s04, s1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0p + i), u0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1p + i), v0);

        const __m256i p191 = mul_idx(s0, kR6Mat191);
        u1 = _mm256_xor_si256(u1, _mm256_xor_si256(p191, mul_idx(s1, kR6Mat98)));
        u1 = _mm256_xor_si256(u1, _mm256_xor_si256(mul_idx(s2, kR6Mat6), mul_idx(s3, kR6Mat223)));
        u1 = _mm256_xor_si256(u1, _mm256_xor_si256(mul_idx(s4, kR6Mat5), avx2g_mulp(Y, km104)));
        const __m256i v1 = _mm256_xor_si256(u1, _mm256_xor_si256(avx2g_mulp(W, km104), _mm256_xor_si256(s04, s2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[2] + i), u1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[3] + i), v1);

        u2 = _mm256_xor_si256(u2, _mm256_xor_si256(p191, mul_idx(s1, kR6Mat76)));
        u2 = _mm256_xor_si256(u2, _mm256_xor_si256(mul_idx(s2, kR6Mat85), mul_idx(s3, kR6Mat160)));
        u2 = _mm256_xor_si256(u2, _mm256_xor_si256(mul_idx(s4, kR6Mat7),  mul_idx(Y,  kR6Mat126)));
        const __m256i v2 = _mm256_xor_si256(u2, _mm256_xor_si256(mul_idx(W, kR6Mat126), _mm256_xor_si256(s04, s3)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[4] + i), u2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[5] + i), v2);
    }
    for (; i < bytes; ++i) {
        const uint8_t y0 = s1p[i], s0 = static_cast<uint8_t>(s0p[i] ^ y0);
        const uint8_t y1 = s3p[i], s1 = static_cast<uint8_t>(s2p[i] ^ y1);
        const uint8_t y2 = s5p[i], s2 = static_cast<uint8_t>(s4p[i] ^ y2);
        const uint8_t y3 = srcs[7][i], s3 = static_cast<uint8_t>(srcs[6][i] ^ y3);
        const uint8_t y4 = srcs[9][i], s4 = static_cast<uint8_t>(srcs[8][i] ^ y4);
        const uint8_t Y = static_cast<uint8_t>(y0 ^ y1 ^ y2 ^ y3);
        const uint8_t W = static_cast<uint8_t>(s0 ^ s1 ^ s2 ^ s3);
        const uint8_t y04 = static_cast<uint8_t>(y0 ^ y4);
        const uint8_t s04 = static_cast<uint8_t>(s0 ^ s4);
        const uint8_t u0 = static_cast<uint8_t>(
            avx2g_mul_b(129u, s0) ^ avx2g_mul_b(175u, s1) ^ avx2g_mul_b(210u, s2) ^
            avx2g_mul_b(254u, s3) ^ avx2g_mul_b(3u, s4) ^ avx2g_mul_b(22u, Y) ^ y04 ^ y1);
        d0p[i] = u0;
        d1p[i] = static_cast<uint8_t>(u0 ^ avx2g_mul_b(22u, W) ^ s04 ^ s1);
        const uint8_t p191 = avx2g_mul_b(191u, s0);
        const uint8_t u1 = static_cast<uint8_t>(
            p191 ^ avx2g_mul_b(98u, s1) ^ avx2g_mul_b(6u, s2) ^
            avx2g_mul_b(223u, s3) ^ avx2g_mul_b(5u, s4) ^ avx2g_mul_b(104u, Y) ^ y04 ^ y2);
        dsts[2][i] = u1;
        dsts[3][i] = static_cast<uint8_t>(u1 ^ avx2g_mul_b(104u, W) ^ s04 ^ s2);
        const uint8_t u2 = static_cast<uint8_t>(
            p191 ^ avx2g_mul_b(76u, s1) ^ avx2g_mul_b(85u, s2) ^
            avx2g_mul_b(160u, s3) ^ avx2g_mul_b(7u, s4) ^ avx2g_mul_b(126u, Y) ^ y04 ^ y3);
        dsts[4][i] = u2;
        dsts[5][i] = static_cast<uint8_t>(u2 ^ avx2g_mul_b(126u, W) ^ s04 ^ s3);
    }
}

LYNX_NOINLINE void clay_r6_xorsym_pair_10in_avx2_gfni(
    const uint8_t* const       p_ord[10],
    uint8_t*                   out_u,
    uint8_t*                   out_v,
    std::size_t                bytes,
    const ClayR6XorSymPairOrd* desc,
    bool                       accumulate,
    bool                       /*stream_out*/) noexcept {
    const uint8_t a0 = desc->a_ord[0], a1 = desc->a_ord[1], a2 = desc->a_ord[2];
    const uint8_t a3 = desc->a_ord[3], a4 = desc->a_ord[4], lam = desc->lam;
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ord[1] + i));
        const __m256i s0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ord[0] + i)), y0);
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ord[3] + i));
        const __m256i s1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ord[2] + i)), y1);
        const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ord[5] + i));
        const __m256i s2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ord[4] + i)), y2);
        const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ord[7] + i));
        const __m256i s3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ord[6] + i)), y3);
        const __m256i y4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ord[9] + i));
        const __m256i s4 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ord[8] + i)), y4);

        const __m256i Y = _mm256_xor_si256(_mm256_xor_si256(y1, y2), _mm256_xor_si256(y3, y4));
        const __m256i W = _mm256_xor_si256(_mm256_xor_si256(s1, s2), _mm256_xor_si256(s3, s4));
        __m256i as = _mm256_xor_si256(avx2g_mul(s0, a0), avx2g_mul(s1, a1));
        as = _mm256_xor_si256(as, _mm256_xor_si256(avx2g_mul(s2, a2), avx2g_mul(s3, a3)));
        as = _mm256_xor_si256(as, avx2g_mul(s4, a4));
        __m256i u = _mm256_xor_si256(as, _mm256_xor_si256(avx2g_mul(Y, lam), _mm256_xor_si256(y0, _mm256_xor_si256(y3, y4))));
        __m256i v = _mm256_xor_si256(u,  _mm256_xor_si256(avx2g_mul(W, lam), _mm256_xor_si256(s0, _mm256_xor_si256(s3, s4))));
        if (accumulate) {
            u = _mm256_xor_si256(u, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out_u + i)));
            v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out_v + i)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_u + i), u);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_v + i), v);
    }
    for (; i < bytes; ++i) {
        const uint8_t y0 = p_ord[1][i], s0 = static_cast<uint8_t>(p_ord[0][i] ^ y0);
        const uint8_t y1 = p_ord[3][i], s1 = static_cast<uint8_t>(p_ord[2][i] ^ y1);
        const uint8_t y2 = p_ord[5][i], s2 = static_cast<uint8_t>(p_ord[4][i] ^ y2);
        const uint8_t y3 = p_ord[7][i], s3 = static_cast<uint8_t>(p_ord[6][i] ^ y3);
        const uint8_t y4 = p_ord[9][i], s4 = static_cast<uint8_t>(p_ord[8][i] ^ y4);
        const uint8_t Y  = static_cast<uint8_t>(y1 ^ y2 ^ y3 ^ y4);
        const uint8_t W  = static_cast<uint8_t>(s1 ^ s2 ^ s3 ^ s4);
        const uint8_t as = static_cast<uint8_t>(
            avx2g_mul_b(a0, s0) ^ avx2g_mul_b(a1, s1) ^ avx2g_mul_b(a2, s2) ^
            avx2g_mul_b(a3, s3) ^ avx2g_mul_b(a4, s4));
        const uint8_t u = static_cast<uint8_t>(as ^ avx2g_mul_b(lam, Y) ^ y3 ^ y4 ^ y0);
        const uint8_t v = static_cast<uint8_t>(u  ^ avx2g_mul_b(lam, W) ^ s3 ^ s4 ^ s0);
        if (accumulate) {
            out_u[i] = static_cast<uint8_t>(out_u[i] ^ u);
            out_v[i] = static_cast<uint8_t>(out_v[i] ^ v);
        } else {
            out_u[i] = u;
            out_v[i] = v;
        }
    }
}

namespace {

/*
 * 64 B paired-YMM (2-Vec) VEX GFNI matvec (branchless, <= 10 live YMMs, 0 YMM spills).
 * Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
 * Correspondence with Jeff Reid
 */
template <std::size_t kRows>
LYNX_NOINLINE void avx2g_matvec_3rows_k_impl(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t*              dst0,
    uint8_t*              dst1,
    uint8_t*              dst2,
    const uint8_t*        c0,
    const uint8_t*        c1,
    const uint8_t*        c2,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        __m256i r00 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + i))       : _mm256_setzero_si256();
        __m256i r01 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + i + 32u)) : _mm256_setzero_si256();
        __m256i r10 = (kRows >= 2u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + i))       : _mm256_setzero_si256();
        __m256i r11 = (kRows >= 2u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + i + 32u)) : _mm256_setzero_si256();
        __m256i r20 = (kRows >= 3u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst2 + i))       : _mm256_setzero_si256();
        __m256i r21 = (kRows >= 3u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst2 + i + 32u)) : _mm256_setzero_si256();

        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (kRows >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (kRows >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[c] + i));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[c] + i + 32u));
            if (k0 != 0u) {
                const __m256i m = avx2g_bcast(k0);
                r00 = _mm256_xor_si256(r00, avx2g_mulp(x0, m));
                r01 = _mm256_xor_si256(r01, avx2g_mulp(x1, m));
            }
            if constexpr (kRows >= 2u) {
                if (k1 != 0u) {
                    const __m256i m = avx2g_bcast(k1);
                    r10 = _mm256_xor_si256(r10, avx2g_mulp(x0, m));
                    r11 = _mm256_xor_si256(r11, avx2g_mulp(x1, m));
                }
            }
            if constexpr (kRows >= 3u) {
                if (k2 != 0u) {
                    const __m256i m = avx2g_bcast(k2);
                    r20 = _mm256_xor_si256(r20, avx2g_mulp(x0, m));
                    r21 = _mm256_xor_si256(r21, avx2g_mulp(x1, m));
                }
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + i), r00);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + i + 32u), r01);
        if constexpr (kRows >= 2u) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + i), r10);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + i + 32u), r11);
        }
        if constexpr (kRows >= 3u) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + i), r20);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + i + 32u), r21);
        }
    }
    for (; i + 32u <= bytes; i += 32u) {
        __m256i r0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + i)) : _mm256_setzero_si256();
        __m256i r1 = (kRows >= 2u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + i)) : _mm256_setzero_si256();
        __m256i r2 = (kRows >= 3u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst2 + i)) : _mm256_setzero_si256();
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (kRows >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (kRows >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[c] + i));
            if (k0 != 0u) r0 = _mm256_xor_si256(r0, avx2g_mulp(x, avx2g_bcast(k0)));
            if constexpr (kRows >= 2u) { if (k1 != 0u) r1 = _mm256_xor_si256(r1, avx2g_mulp(x, avx2g_bcast(k1))); }
            if constexpr (kRows >= 3u) { if (k2 != 0u) r2 = _mm256_xor_si256(r2, avx2g_mulp(x, avx2g_bcast(k2))); }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + i), r0);
        if constexpr (kRows >= 2u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + i), r1);
        if constexpr (kRows >= 3u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + i), r2);
    }
    for (; i < bytes; ++i) {
        uint8_t r0 = accumulate ? dst0[i] : 0u;
        uint8_t r1 = (kRows >= 2u && accumulate) ? dst1[i] : 0u;
        uint8_t r2 = (kRows >= 3u && accumulate) ? dst2[i] : 0u;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (kRows >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (kRows >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const uint8_t x = srcs[c][i];
            if (k0 != 0u) r0 = static_cast<uint8_t>(r0 ^ avx2g_mul_b(k0, x));
            if constexpr (kRows >= 2u) { if (k1 != 0u) r1 = static_cast<uint8_t>(r1 ^ avx2g_mul_b(k1, x)); }
            if constexpr (kRows >= 3u) { if (k2 != 0u) r2 = static_cast<uint8_t>(r2 ^ avx2g_mul_b(k2, x)); }
        }
        dst0[i] = r0;
        if constexpr (kRows >= 2u) dst1[i] = r1;
        if constexpr (kRows >= 3u) dst2[i] = r2;
    }
}

} // namespace

LYNX_NOINLINE void clay_r6_matvec_3rows_avx2_gfni(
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
    bool                  /*stream_out*/) noexcept {
    if (rows_active == 0u || bytes == 0u) return;
    if (rows_active >= 3u) {
        avx2g_matvec_3rows_k_impl<3u>(srcs, cols, dst0, dst1, dst2, c0, c1, c2, bytes, accumulate);
    } else if (rows_active == 2u) {
        avx2g_matvec_3rows_k_impl<2u>(srcs, cols, dst0, dst1, nullptr, c0, c1, nullptr, bytes, accumulate);
    } else {
        avx2g_matvec_3rows_k_impl<1u>(srcs, cols, dst0, nullptr, nullptr, c0, nullptr, nullptr, bytes, accumulate);
    }
}

LYNX_NOINLINE void clay_r6_flat_e2_twist_add_avx2_gfni(
    const uint8_t* d0,
    const uint8_t* d1,
    const uint8_t* d2,
    const uint8_t* base_src,
    uint8_t*       dst,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    const __m256i ka0 = avx2g_bcast(a0);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 32u) {
            __m256i wl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + blk + k));
            __m256i wh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + blk + 64u + k));
            if (d1 != nullptr) {
                wl = _mm256_xor_si256(wl, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + blk + k)));
                wh = _mm256_xor_si256(wh, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + blk + 64u + k)));
            }
            if (d2 != nullptr) {
                wl = _mm256_xor_si256(wl, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + blk + k)));
                wh = _mm256_xor_si256(wh, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + blk + 64u + k)));
            }
            const __m256i bl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + blk + k));
            const __m256i bh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + blk + 64u + k));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + k),       _mm256_xor_si256(bl, avx2g_mulp(wh, ka0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 64u + k), _mm256_xor_si256(bh, _mm256_xor_si256(wl, wh)));
        }
    }
}

LYNX_NOINLINE void clay_r6_flat_e4_twist_add_avx2_gfni(
    const uint8_t* const* srcs,
    std::size_t           src_count,
    const uint8_t*        base_src,
    uint8_t*              dst,
    uint8_t               c0,
    std::size_t           bytes,
    bool                  /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    const __m256i kc0 = avx2g_bcast(c0);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        for (std::size_t k = 0u; k < 64u; k += 32u) {
            __m256i x0 = _mm256_setzero_si256(), x1 = _mm256_setzero_si256();
            __m256i x2 = _mm256_setzero_si256(), x3 = _mm256_setzero_si256();
            for (std::size_t s = 0u; s < src_count; ++s) {
                const uint8_t* sp = srcs[s] + blk + k;
                x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                x1 = _mm256_xor_si256(x1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u)));
                x2 = _mm256_xor_si256(x2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 128u)));
                x3 = _mm256_xor_si256(x3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 192u)));
            }
            const __m256i r0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + blk + k)), avx2g_mulp(x3, kc0));
            const __m256i r1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + blk + 64u + k)), x0);
            const __m256i r2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + blk + 128u + k)), _mm256_xor_si256(x1, x3));
            const __m256i r3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + blk + 192u + k)), _mm256_xor_si256(x2, x3));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + k),        r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 64u  + k), r1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 128u + k), r2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 192u + k), r3);
        }
    }
}

LYNX_NOINLINE void clay_r6_e2_lincomb_128_avx2_gfni(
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
    bool                  /*stream_out*/) noexcept {
    if (rows_active == 0u || bytes == 0u) return;
    const std::size_t nr = (rows_active > 4u) ? 4u : rows_active;
    auto step_row = [](const ClayR6E2Coeff cf, __m256i xl, __m256i xh, __m256i& al, __m256i& ah) noexcept {
        const __m256i p = avx2g_mulp(xl, avx2g_bcast(cf.c0));
        al = _mm256_xor_si256(al, _mm256_xor_si256(p, avx2g_mulp(xh, avx2g_bcast(cf.c1))));
        ah = _mm256_xor_si256(ah, _mm256_xor_si256(p, avx2g_mulp(_mm256_xor_si256(xl, xh), avx2g_bcast(cf.c2))));
    };
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 32u) {
            __m256i a0l = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + blk + k))       : _mm256_setzero_si256();
            __m256i a0h = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + blk + 64u + k)) : _mm256_setzero_si256();
            __m256i a1l = (nr >= 2u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + blk + k))       : _mm256_setzero_si256();
            __m256i a1h = (nr >= 2u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + blk + 64u + k)) : _mm256_setzero_si256();
            __m256i a2l = (nr >= 3u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst2 + blk + k))       : _mm256_setzero_si256();
            __m256i a2h = (nr >= 3u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst2 + blk + 64u + k)) : _mm256_setzero_si256();
            __m256i a3l = (nr >= 4u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst3 + blk + k))       : _mm256_setzero_si256();
            __m256i a3h = (nr >= 4u && accumulate) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst3 + blk + 64u + k)) : _mm256_setzero_si256();
            for (std::size_t c = 0u; c < cols; ++c) {
                const ClayR6E2Coeff k0 = row0[c];
                const ClayR6E2Coeff k1 = (nr >= 2u) ? row1[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                const ClayR6E2Coeff k2 = (nr >= 3u) ? row2[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                const ClayR6E2Coeff k3 = (nr >= 4u) ? row3[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                if ((k0.kind | k1.kind | k2.kind | k3.kind) == 0u) continue;
                const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[c] + blk + k));
                const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[c] + blk + 64u + k));
                step_row(k0, xl, xh, a0l, a0h);
                if (nr >= 2u) step_row(k1, xl, xh, a1l, a1h);
                if (nr >= 3u) step_row(k2, xl, xh, a2l, a2h);
                if (nr >= 4u) step_row(k3, xl, xh, a3l, a3h);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + blk + k),       a0l);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + blk + 64u + k), a0h);
            if (nr >= 2u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + blk + k),       a1l);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + blk + 64u + k), a1h);
            }
            if (nr >= 3u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + blk + k),       a2l);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + blk + 64u + k), a2h);
            }
            if (nr >= 4u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst3 + blk + k),       a3l);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst3 + blk + 64u + k), a3h);
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_e2_inv_z_peel_avx2_gfni(
    const uint8_t* rhs,
    const uint8_t* diag0,
    const uint8_t* diag1,
    uint8_t*       dst,
    uint8_t        g0,
    uint8_t        g1,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m256i kg0 = avx2g_bcast(g0);
    const __m256i kg1 = avx2g_bcast(g1);
    const __m256i kia = avx2g_bcast(inv_a0);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 32u) {
            __m256i rl = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + k)),
                                          avx2g_mulp(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag0 + blk + k)), kg0));
            __m256i rh = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + 64u + k)),
                                          avx2g_mulp(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag0 + blk + 64u + k)), kg0));
            if (diag1 != nullptr) {
                rl = _mm256_xor_si256(rl, avx2g_mulp(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag1 + blk + k)), kg1));
                rh = _mm256_xor_si256(rh, avx2g_mulp(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag1 + blk + 64u + k)), kg1));
            }
            const __m256i t = avx2g_mulp(rl, kia);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + k),       _mm256_xor_si256(t, rh));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 64u + k), t);
        }
    }
}

LYNX_NOINLINE void clay_r6_e4_inv_u_peel_avx2_gfni(
    const uint8_t* rhs,
    const uint8_t* diag_f,
    uint8_t*       dst,
    uint8_t        g_pf,
    uint8_t        inv_c0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m256i kg  = avx2g_bcast(g_pf);
    const __m256i kic = avx2g_bcast(inv_c0);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        for (std::size_t k = 0u; k < 64u; k += 32u) {
            const __m256i y0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + k)),
                                                avx2g_mulp(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag_f + blk + k)), kg));
            const __m256i y1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + 64u + k)),
                                                avx2g_mulp(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag_f + blk + 64u + k)), kg));
            const __m256i y2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + 128u + k)),
                                                avx2g_mulp(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag_f + blk + 128u + k)), kg));
            const __m256i y3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + 192u + k)),
                                                avx2g_mulp(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag_f + blk + 192u + k)), kg));
            const __m256i t0 = avx2g_mulp(y0, kic);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + k),        y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 64u  + k), _mm256_xor_si256(y2, t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 128u + k), _mm256_xor_si256(y3, t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 192u + k), t0);
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_couple_tz_avx2_gfni(
    const uint8_t* sa,
    const uint8_t* sb,
    uint8_t*       da,
    uint8_t*       db,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m256i ka0 = avx2g_bcast(a0);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 32u) {
            const __m256i al = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + blk + k));
            const __m256i ah = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + blk + 64u + k));
            const __m256i bl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + blk + k));
            const __m256i bh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + blk + 64u + k));
            const __m256i dl = _mm256_xor_si256(al, bl);
            const __m256i dh = _mm256_xor_si256(ah, bh);
            const __m256i tl = avx2g_mulp(dh, ka0);
            const __m256i th = _mm256_xor_si256(dl, dh);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(da + blk + k),       _mm256_xor_si256(al, tl));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(da + blk + 64u + k), _mm256_xor_si256(ah, th));
            if (db != nullptr) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(db + blk + k),       _mm256_xor_si256(bl, tl));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(db + blk + 64u + k), _mm256_xor_si256(bh, th));
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_mixed_tz_avx2_gfni(
    const uint8_t* d_known,
    const uint8_t* b_par_known,
    uint8_t*       a_par_out,
    uint8_t*       b_dat_out,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_par*/) noexcept {
    const __m256i kia = avx2g_bcast(inv_a0);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 32u) {
            const __m256i dl  = (d_known != nullptr)
                                    ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d_known + blk + k))
                                    : _mm256_setzero_si256();
            const __m256i dh  = (d_known != nullptr)
                                    ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d_known + blk + 64u + k))
                                    : _mm256_setzero_si256();
            const __m256i bl  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_par_known + blk + k));
            const __m256i bh  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_par_known + blk + 64u + k));
            const __m256i ul  = _mm256_xor_si256(bl, dl);
            const __m256i uh  = _mm256_xor_si256(bh, dh);
            const __m256i apl = _mm256_xor_si256(dl, uh);
            const __m256i aph = _mm256_xor_si256(dh, avx2g_mulp(_mm256_xor_si256(ul, uh), kia));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(a_par_out + blk + k),       apl);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(a_par_out + blk + 64u + k), aph);
            if (b_dat_out != nullptr) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b_dat_out + blk + k),       _mm256_xor_si256(ul, apl));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b_dat_out + blk + 64u + k), _mm256_xor_si256(uh, aph));
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_offdiag_tz_avx2_gfni(
    const uint8_t* c_known,
    const uint8_t* u_peer,
    uint8_t*       dst,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m256i kia = avx2g_bcast(inv_a0);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 32u) {
            const __m256i pl = (u_peer != nullptr)
                                   ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_peer + blk + k))
                                   : _mm256_setzero_si256();
            const __m256i ph = (u_peer != nullptr)
                                   ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_peer + blk + 64u + k))
                                   : _mm256_setzero_si256();
            const __m256i dl = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_known + blk + k)), pl);
            const __m256i dh = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_known + blk + 64u + k)), ph);
            const __m256i t  = avx2g_mulp(dl, kia);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + k),       _mm256_xor_si256(pl, _mm256_xor_si256(t, dh)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 64u + k), _mm256_xor_si256(ph, t));
        }
    }
}

LYNX_NOINLINE void clay_r6_copy_stream_avx2_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    block_bytes,
    std::size_t    block_count,
    std::size_t    dst_stride,
    bool           /*stream_out*/) noexcept {
    if (block_bytes == 0u || block_count == 0u) return;
    if (block_count == 1u) {
        if (dst != src) std::memcpy(dst, src, block_bytes);
        return;
    }
    for (std::size_t b = 0u; b < block_count; ++b) {
        uint8_t* dp = dst + b * dst_stride;
        const uint8_t* sp = src + b * block_bytes;
        if (dp != sp) std::memcpy(dp, sp, block_bytes);
    }
}

namespace {

template <bool Full>
#if defined(__GNUC__) && !defined(__clang__)
// Keep GCC from duplicating the short LFSR loop and spilling live state.
__attribute__((optimize("no-thread-jumps")))
#endif
LYNX_NOINLINE void asr_rs_256(
    const uint8_t* const* srcs, std::size_t cols, uint8_t* const* dsts,
    std::size_t bytes, bool accumulate) noexcept {

    // Two independent LFSRs fill one cache line and hide the feedback latency.
    // Fold the three maps into GFNI memory operands to leave twelve YMM
    // registers for the two sets of state. The last four maps expand beta^5..2.
    alignas(32) static constexpr R6Avx2GfniMat256 maps[] = {
        r6_make_mat256_11d(206u), r6_make_mat256_11d(230u), r6_make_mat256_11d(8u),
        r6_make_mat256_11d(38u), r6_make_mat256_11d(205u), r6_make_mat256_11d(58u),
        r6_make_mat256_11d(64u)
    };
    const auto mul = [](__m256i v, unsigned idx) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __m256i r;
        __asm__("vgf2p8affineqb $0,%2,%1,%0" : "=x"(r) : "x"(v), "m"(maps[idx]));
        return r;
#else
        return avx2g_mulp(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(&maps[idx])));
#endif
    };
    for (std::size_t i = 0u; i < bytes; i += 64u) {
        alignas(64) static constexpr uint8_t zeros[64]{};
        const auto* first = reinterpret_cast<const __m256i*>(srcs[0] ? srcs[0] + i : zeros);
        auto p0 = _mm256_loadu_si256(first), q0 = _mm256_loadu_si256(first + 1);
        auto p1 = mul(p0, 0), q1 = mul(q0, 0);
        auto p2 = mul(p0, 1), q2 = mul(q0, 1);
        auto p3 = p2, q3 = q2, p4 = p1, q4 = q1, a = p0, b = q0;
        for (std::size_t c = 1; c < cols; ++c) {
            const auto* s = reinterpret_cast<const __m256i*>(srcs[c] ? srcs[c] + i : zeros);
            if (bytes - i > 256u && srcs[c]) {
                _mm_prefetch(reinterpret_cast<const char*>(srcs[c] + i + 256u), _MM_HINT_T0);
            }
            const auto step = [&](__m256i& v0, __m256i& v1, __m256i& v2,
                                  __m256i& v3, __m256i& v4, __m256i& acc, const __m256i* input) {
                const auto d = _mm256_loadu_si256(input);
                if constexpr (Full) acc = _mm256_xor_si256(mul(acc, 2), d);
                v4 = _mm256_xor_si256(v4, d);
                const auto t = mul(v4, 0);
                const auto u = mul(v4, 1);
                v3 = _mm256_xor_si256(v3, t);
                v2 = _mm256_xor_si256(v2, u);
                v1 = _mm256_xor_si256(v1, u);
                v0 = _mm256_xor_si256(v0, t);
#if defined(__GNUC__) || defined(__clang__)
                // Finish this half before allocating temporaries for the other.
                __asm__ volatile("" : "+x"(v0), "+x"(v1), "+x"(v2), "+x"(v3), "+x"(v4), "+x"(acc));
#endif
                const auto f = v4;
                v4 = v3;
                v3 = v2;
                v2 = v1;
                v1 = v0;
                v0 = f;
            };
            step(p0, p1, p2, p3, p4, a, s);
            step(q0, q1, q2, q3, q4, b, s + 1);
        }
        const auto store = [&](std::size_t r, __m256i v, __m256i w) {
            auto* dst = reinterpret_cast<__m256i*>(dsts[r] + i);
            if (accumulate) {
                v = _mm256_xor_si256(v, _mm256_loadu_si256(dst));
                w = _mm256_xor_si256(w, _mm256_loadu_si256(dst + 1));
            }
            _mm256_storeu_si256(dst, v);
            _mm256_storeu_si256(dst + 1, w);
        };
        store(0, p0, q0);
        store(1, p1, q1);
        store(2, p2, q2);
        store(3, p3, q3);
        if constexpr (Full) {
            store(4, p4, q4);
            const auto finish = [&](__m256i v0, __m256i v1, __m256i v2,
                                    __m256i v3, __m256i v4, __m256i acc) {
                const auto h = _mm256_xor_si256(mul(acc, 3), mul(v4, 4));
                const auto m = _mm256_xor_si256(mul(v3, 5), mul(v2, 6));
                const auto l = _mm256_xor_si256(mul(v1, 2), v0);
                return _mm256_xor_si256(h, _mm256_xor_si256(m, l));
            };
            store(5, finish(p0, p1, p2, p3, p4, a), finish(q0, q1, q2, q3, q4, b));
        }
    }
}

} // namespace

LYNX_NOINLINE void clay_r6_asr_rs_encode_avx2_gfni(
    const uint8_t* const* srcs, std::size_t cols, uint8_t* const* dsts,
    std::size_t rows, const uint8_t* matrix, std::size_t bytes,
    bool accumulate, bool stream_out) noexcept {
    if (cols == 0u || (bytes & 63u) != 0u || (rows != 4u && rows != 6u)) {
        clay_r6_asr_rs_encode_scalar(srcs, cols, dsts, rows, matrix, bytes, accumulate, stream_out);
    } else if (rows == 6u) {
        asr_rs_256<true>(srcs, cols, dsts, bytes, accumulate);
    } else {
        asr_rs_256<false>(srcs, cols, dsts, bytes, accumulate);
    }
}

} // namespace lynx_clay_r6

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
