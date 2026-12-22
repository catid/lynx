#if defined(__x86_64__) || defined(_M_X64)
/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_kernels_ssse3.cpp — Isolated x86-64 SSSE3 (pshufb) Lynx r = 6 Kernels.
 * Uses strictly SSE2 + SSSE3 (0 SSE4.1+, 0 AVX, 0 GFNI, 0 .init_array, 0 COMDATs).
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay_r6/clay_r6_kernels.hpp"

#include <cstring>
#include <tmmintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3"))), apply_to=function)
#endif

namespace lynx_clay_r6 {

namespace {

inline uint8_t ssse3_mul_b(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

inline __m128i ssse3_mul128(__m128i x, uint8_t c, __m128i mask0f) noexcept {
    if (c == 0u) return _mm_setzero_si128();
    if (c == 1u) return x;
    const __m128i tlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[c]));
    const __m128i thi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[c]));
    const __m128i lo  = _mm_and_si128(x, mask0f);
    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(x, 4), mask0f);
    return _mm_xor_si128(_mm_shuffle_epi8(tlo, lo), _mm_shuffle_epi8(thi, hi));
}

inline __m128i ssse3_mul128_tbl(__m128i x, __m128i tlo, __m128i thi, __m128i mask0f) noexcept {
    const __m128i lo = _mm_and_si128(x, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask0f);
    return _mm_xor_si128(_mm_shuffle_epi8(tlo, lo), _mm_shuffle_epi8(thi, hi));
}

} // namespace

LYNX_NOINLINE void clay_r6_xorsym_20mul_10to6_ssse3(
    const uint8_t* const srcs[10],
    uint8_t* const       dsts[6],
    std::size_t          bytes,
    bool                 /*stream_out*/) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[1] + i));
        const __m128i s0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[0] + i)), y0);
        const __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[3] + i));
        const __m128i s1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[2] + i)), y1);
        const __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[5] + i));
        const __m128i s2 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[4] + i)), y2);
        const __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[7] + i));
        const __m128i s3 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[6] + i)), y3);
        const __m128i y4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[9] + i));
        const __m128i s4 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[8] + i)), y4);

        const __m128i Y   = _mm_xor_si128(_mm_xor_si128(y0, y1), _mm_xor_si128(y2, y3));
        const __m128i W   = _mm_xor_si128(_mm_xor_si128(s0, s1), _mm_xor_si128(s2, s3));
        const __m128i y04 = _mm_xor_si128(y0, y4);
        const __m128i s04 = _mm_xor_si128(s0, s4);

        __m128i u0 = _mm_xor_si128(ssse3_mul128(s0, 129u, m0f), ssse3_mul128(s1, 175u, m0f));
        u0 = _mm_xor_si128(u0, _mm_xor_si128(ssse3_mul128(s2, 210u, m0f), ssse3_mul128(s3, 254u, m0f)));
        u0 = _mm_xor_si128(u0, _mm_xor_si128(ssse3_mul128(s4, 3u, m0f), ssse3_mul128(Y, 22u, m0f)));
        u0 = _mm_xor_si128(u0, _mm_xor_si128(y04, y1));
        const __m128i v0 = _mm_xor_si128(u0, _mm_xor_si128(ssse3_mul128(W, 22u, m0f), _mm_xor_si128(s04, s1)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[0] + i), u0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[1] + i), v0);

        const __m128i p191 = ssse3_mul128(s0, 191u, m0f);
        __m128i u1 = _mm_xor_si128(p191, ssse3_mul128(s1, 98u, m0f));
        u1 = _mm_xor_si128(u1, _mm_xor_si128(ssse3_mul128(s2, 6u, m0f), ssse3_mul128(s3, 223u, m0f)));
        u1 = _mm_xor_si128(u1, _mm_xor_si128(ssse3_mul128(s4, 5u, m0f), ssse3_mul128(Y, 104u, m0f)));
        u1 = _mm_xor_si128(u1, _mm_xor_si128(y04, y2));
        const __m128i v1 = _mm_xor_si128(u1, _mm_xor_si128(ssse3_mul128(W, 104u, m0f), _mm_xor_si128(s04, s2)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[2] + i), u1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[3] + i), v1);

        __m128i u2 = _mm_xor_si128(p191, ssse3_mul128(s1, 76u, m0f));
        u2 = _mm_xor_si128(u2, _mm_xor_si128(ssse3_mul128(s2, 85u, m0f), ssse3_mul128(s3, 160u, m0f)));
        u2 = _mm_xor_si128(u2, _mm_xor_si128(ssse3_mul128(s4, 7u, m0f), ssse3_mul128(Y, 126u, m0f)));
        u2 = _mm_xor_si128(u2, _mm_xor_si128(y04, y3));
        const __m128i v2 = _mm_xor_si128(u2, _mm_xor_si128(ssse3_mul128(W, 126u, m0f), _mm_xor_si128(s04, s3)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[4] + i), u2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[5] + i), v2);
    }
    for (; i < bytes; ++i) {
        const uint8_t y0 = srcs[1][i], s0 = static_cast<uint8_t>(srcs[0][i] ^ y0);
        const uint8_t y1 = srcs[3][i], s1 = static_cast<uint8_t>(srcs[2][i] ^ y1);
        const uint8_t y2 = srcs[5][i], s2 = static_cast<uint8_t>(srcs[4][i] ^ y2);
        const uint8_t y3 = srcs[7][i], s3 = static_cast<uint8_t>(srcs[6][i] ^ y3);
        const uint8_t y4 = srcs[9][i], s4 = static_cast<uint8_t>(srcs[8][i] ^ y4);
        const uint8_t Y = static_cast<uint8_t>(y0 ^ y1 ^ y2 ^ y3);
        const uint8_t W = static_cast<uint8_t>(s0 ^ s1 ^ s2 ^ s3);
        const uint8_t y04 = static_cast<uint8_t>(y0 ^ y4);
        const uint8_t s04 = static_cast<uint8_t>(s0 ^ s4);
        const uint8_t u0 = static_cast<uint8_t>(
            ssse3_mul_b(129u, s0) ^ ssse3_mul_b(175u, s1) ^ ssse3_mul_b(210u, s2) ^
            ssse3_mul_b(254u, s3) ^ ssse3_mul_b(3u, s4) ^ ssse3_mul_b(22u, Y) ^ y04 ^ y1);
        dsts[0][i] = u0;
        dsts[1][i] = static_cast<uint8_t>(u0 ^ ssse3_mul_b(22u, W) ^ s04 ^ s1);
        const uint8_t p191 = ssse3_mul_b(191u, s0);
        const uint8_t u1 = static_cast<uint8_t>(
            p191 ^ ssse3_mul_b(98u, s1) ^ ssse3_mul_b(6u, s2) ^
            ssse3_mul_b(223u, s3) ^ ssse3_mul_b(5u, s4) ^ ssse3_mul_b(104u, Y) ^ y04 ^ y2);
        dsts[2][i] = u1;
        dsts[3][i] = static_cast<uint8_t>(u1 ^ ssse3_mul_b(104u, W) ^ s04 ^ s2);
        const uint8_t u2 = static_cast<uint8_t>(
            p191 ^ ssse3_mul_b(76u, s1) ^ ssse3_mul_b(85u, s2) ^
            ssse3_mul_b(160u, s3) ^ ssse3_mul_b(7u, s4) ^ ssse3_mul_b(126u, Y) ^ y04 ^ y3);
        dsts[4][i] = u2;
        dsts[5][i] = static_cast<uint8_t>(u2 ^ ssse3_mul_b(126u, W) ^ s04 ^ s3);
    }
}

LYNX_NOINLINE void clay_r6_xorsym_pair_10in_ssse3(
    const uint8_t* const       p_ord[10],
    uint8_t*                   out_u,
    uint8_t*                   out_v,
    std::size_t                bytes,
    const ClayR6XorSymPairOrd* desc,
    bool                       accumulate,
    bool                       /*stream_out*/) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const uint8_t a0 = desc->a_ord[0], a1 = desc->a_ord[1], a2 = desc->a_ord[2];
    const uint8_t a3 = desc->a_ord[3], a4 = desc->a_ord[4], lam = desc->lam;
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ord[1] + i));
        const __m128i s0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ord[0] + i)), y0);
        const __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ord[3] + i));
        const __m128i s1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ord[2] + i)), y1);
        const __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ord[5] + i));
        const __m128i s2 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ord[4] + i)), y2);
        const __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ord[7] + i));
        const __m128i s3 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ord[6] + i)), y3);
        const __m128i y4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ord[9] + i));
        const __m128i s4 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ord[8] + i)), y4);

        const __m128i Y = _mm_xor_si128(_mm_xor_si128(y1, y2), _mm_xor_si128(y3, y4));
        const __m128i W = _mm_xor_si128(_mm_xor_si128(s1, s2), _mm_xor_si128(s3, s4));
        __m128i as = _mm_xor_si128(ssse3_mul128(s0, a0, m0f), ssse3_mul128(s1, a1, m0f));
        as = _mm_xor_si128(as, _mm_xor_si128(ssse3_mul128(s2, a2, m0f), ssse3_mul128(s3, a3, m0f)));
        as = _mm_xor_si128(as, ssse3_mul128(s4, a4, m0f));
        __m128i u = _mm_xor_si128(as, _mm_xor_si128(ssse3_mul128(Y, lam, m0f), _mm_xor_si128(y0, _mm_xor_si128(y3, y4))));
        __m128i v = _mm_xor_si128(u,  _mm_xor_si128(ssse3_mul128(W, lam, m0f), _mm_xor_si128(s0, _mm_xor_si128(s3, s4))));
        if (accumulate) {
            u = _mm_xor_si128(u, _mm_loadu_si128(reinterpret_cast<const __m128i*>(out_u + i)));
            v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(out_v + i)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_u + i), u);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_v + i), v);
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
            ssse3_mul_b(a0, s0) ^ ssse3_mul_b(a1, s1) ^ ssse3_mul_b(a2, s2) ^
            ssse3_mul_b(a3, s3) ^ ssse3_mul_b(a4, s4));
        const uint8_t u = static_cast<uint8_t>(as ^ ssse3_mul_b(lam, Y) ^ y3 ^ y4 ^ y0);
        const uint8_t v = static_cast<uint8_t>(u  ^ ssse3_mul_b(lam, W) ^ s3 ^ s4 ^ s0);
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
 * 32 B paired-XMM (2-Vec) SSSE3 pshufb matvec with hoisted nibble extraction
 * and sequential lo/hi LUT sharing (branchless, <= 14 live XMMs, 0 XMM spills).
 * Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
 * Correspondence with Jeff Reid
 */
template <std::size_t kRows>
LYNX_NOINLINE void ssse3_matvec_3rows_k_impl(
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
    const __m128i m0f = _mm_set1_epi8(0x0F);
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        __m128i r00 = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0 + i))       : _mm_setzero_si128();
        __m128i r01 = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0 + i + 16u)) : _mm_setzero_si128();
        __m128i r10 = (kRows >= 2u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst1 + i))       : _mm_setzero_si128();
        __m128i r11 = (kRows >= 2u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst1 + i + 16u)) : _mm_setzero_si128();
        __m128i r20 = (kRows >= 3u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst2 + i))       : _mm_setzero_si128();
        __m128i r21 = (kRows >= 3u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst2 + i + 16u)) : _mm_setzero_si128();

        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (kRows >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (kRows >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[c] + i));
            const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[c] + i + 16u));
            const __m128i x0_lo = _mm_and_si128(x0, m0f);
            const __m128i x0_hi = _mm_and_si128(_mm_srli_epi16(x0, 4), m0f);
            const __m128i x1_lo = _mm_and_si128(x1, m0f);
            const __m128i x1_hi = _mm_and_si128(_mm_srli_epi16(x1, 4), m0f);
            if (k0 != 0u) {
                const __m128i tlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[k0]));
                r00 = _mm_xor_si128(r00, _mm_shuffle_epi8(tlo, x0_lo));
                r01 = _mm_xor_si128(r01, _mm_shuffle_epi8(tlo, x1_lo));
                const __m128i thi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[k0]));
                r00 = _mm_xor_si128(r00, _mm_shuffle_epi8(thi, x0_hi));
                r01 = _mm_xor_si128(r01, _mm_shuffle_epi8(thi, x1_hi));
            }
            if constexpr (kRows >= 2u) {
                if (k1 != 0u) {
                    const __m128i tlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[k1]));
                    r10 = _mm_xor_si128(r10, _mm_shuffle_epi8(tlo, x0_lo));
                    r11 = _mm_xor_si128(r11, _mm_shuffle_epi8(tlo, x1_lo));
                    const __m128i thi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[k1]));
                    r10 = _mm_xor_si128(r10, _mm_shuffle_epi8(thi, x0_hi));
                    r11 = _mm_xor_si128(r11, _mm_shuffle_epi8(thi, x1_hi));
                }
            }
            if constexpr (kRows >= 3u) {
                if (k2 != 0u) {
                    const __m128i tlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[k2]));
                    r20 = _mm_xor_si128(r20, _mm_shuffle_epi8(tlo, x0_lo));
                    r21 = _mm_xor_si128(r21, _mm_shuffle_epi8(tlo, x1_lo));
                    const __m128i thi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[k2]));
                    r20 = _mm_xor_si128(r20, _mm_shuffle_epi8(thi, x0_hi));
                    r21 = _mm_xor_si128(r21, _mm_shuffle_epi8(thi, x1_hi));
                }
            }
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst0 + i), r00);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst0 + i + 16u), r01);
        if constexpr (kRows >= 2u) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1 + i), r10);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1 + i + 16u), r11);
        }
        if constexpr (kRows >= 3u) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst2 + i), r20);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst2 + i + 16u), r21);
        }
    }
    for (; i + 16u <= bytes; i += 16u) {
        __m128i r0 = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0 + i)) : _mm_setzero_si128();
        __m128i r1 = (kRows >= 2u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst1 + i)) : _mm_setzero_si128();
        __m128i r2 = (kRows >= 3u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst2 + i)) : _mm_setzero_si128();
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (kRows >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (kRows >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[c] + i));
            const __m128i x_lo = _mm_and_si128(x, m0f);
            const __m128i x_hi = _mm_and_si128(_mm_srli_epi16(x, 4), m0f);
            if (k0 != 0u) {
                r0 = _mm_xor_si128(r0, _mm_xor_si128(
                    _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[k0])), x_lo),
                    _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[k0])), x_hi)));
            }
            if constexpr (kRows >= 2u) {
                if (k1 != 0u) {
                    r1 = _mm_xor_si128(r1, _mm_xor_si128(
                        _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[k1])), x_lo),
                        _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[k1])), x_hi)));
                }
            }
            if constexpr (kRows >= 3u) {
                if (k2 != 0u) {
                    r2 = _mm_xor_si128(r2, _mm_xor_si128(
                        _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[k2])), x_lo),
                        _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[k2])), x_hi)));
                }
            }
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst0 + i), r0);
        if constexpr (kRows >= 2u) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1 + i), r1);
        if constexpr (kRows >= 3u) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst2 + i), r2);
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
            if (k0 != 0u) r0 = static_cast<uint8_t>(r0 ^ ssse3_mul_b(k0, x));
            if constexpr (kRows >= 2u) { if (k1 != 0u) r1 = static_cast<uint8_t>(r1 ^ ssse3_mul_b(k1, x)); }
            if constexpr (kRows >= 3u) { if (k2 != 0u) r2 = static_cast<uint8_t>(r2 ^ ssse3_mul_b(k2, x)); }
        }
        dst0[i] = r0;
        if constexpr (kRows >= 2u) dst1[i] = r1;
        if constexpr (kRows >= 3u) dst2[i] = r2;
    }
}

} // namespace

LYNX_NOINLINE void clay_r6_matvec_3rows_ssse3(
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
        ssse3_matvec_3rows_k_impl<3u>(srcs, cols, dst0, dst1, dst2, c0, c1, c2, bytes, accumulate);
    } else if (rows_active == 2u) {
        ssse3_matvec_3rows_k_impl<2u>(srcs, cols, dst0, dst1, nullptr, c0, c1, nullptr, bytes, accumulate);
    } else {
        ssse3_matvec_3rows_k_impl<1u>(srcs, cols, dst0, nullptr, nullptr, c0, nullptr, nullptr, bytes, accumulate);
    }
}

LYNX_NOINLINE void clay_r6_flat_e2_twist_add_ssse3(
    const uint8_t* d0,
    const uint8_t* d1,
    const uint8_t* d2,
    const uint8_t* base_src,
    uint8_t*       dst,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i tlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[a0]));
    const __m128i thi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[a0]));
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            __m128i wl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + blk + k));
            __m128i wh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + blk + 64u + k));
            if (d1 != nullptr) {
                wl = _mm_xor_si128(wl, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + blk + k)));
                wh = _mm_xor_si128(wh, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + blk + 64u + k)));
            }
            if (d2 != nullptr) {
                wl = _mm_xor_si128(wl, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d2 + blk + k)));
                wh = _mm_xor_si128(wh, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d2 + blk + 64u + k)));
            }
            const __m128i bl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + blk + k));
            const __m128i bh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + blk + 64u + k));
            const __m128i rl = _mm_xor_si128(bl, ssse3_mul128_tbl(wh, tlo, thi, m0f));
            const __m128i rh = _mm_xor_si128(bh, _mm_xor_si128(wl, wh));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + k), rl);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + 64u + k), rh);
        }
    }
}

LYNX_NOINLINE void clay_r6_flat_e4_twist_add_ssse3(
    const uint8_t* const* srcs,
    std::size_t           src_count,
    const uint8_t*        base_src,
    uint8_t*              dst,
    uint8_t               c0,
    std::size_t           bytes,
    bool                  /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i tlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[c0]));
    const __m128i thi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[c0]));
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            __m128i x0 = _mm_setzero_si128(), x1 = _mm_setzero_si128();
            __m128i x2 = _mm_setzero_si128(), x3 = _mm_setzero_si128();
            for (std::size_t s = 0u; s < src_count; ++s) {
                const uint8_t* sp = srcs[s] + blk + k;
                x0 = _mm_xor_si128(x0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp)));
                x1 = _mm_xor_si128(x1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 64u)));
                x2 = _mm_xor_si128(x2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 128u)));
                x3 = _mm_xor_si128(x3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 192u)));
            }
            const __m128i r0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + blk + k)),
                                             ssse3_mul128_tbl(x3, tlo, thi, m0f));
            const __m128i r1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + blk + 64u + k)), x0);
            const __m128i r2 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + blk + 128u + k)),
                                             _mm_xor_si128(x1, x3));
            const __m128i r3 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + blk + 192u + k)),
                                             _mm_xor_si128(x2, x3));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + k),        r0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + 64u  + k), r1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + 128u + k), r2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + 192u + k), r3);
        }
    }
}

LYNX_NOINLINE void clay_r6_e2_lincomb_128_ssse3(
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
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const std::size_t nr = (rows_active > 4u) ? 4u : rows_active;
    auto step_row = [&](const ClayR6E2Coeff cf, __m128i xl, __m128i xh, __m128i& al, __m128i& ah) noexcept {
        const __m128i p = ssse3_mul128(xl, cf.c0, m0f);
        al = _mm_xor_si128(al, p);
        ah = _mm_xor_si128(ah, p);
        al = _mm_xor_si128(al, ssse3_mul128(xh, cf.c1, m0f));
        ah = _mm_xor_si128(ah, ssse3_mul128(_mm_xor_si128(xl, xh), cf.c2, m0f));
    };
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            __m128i a0l = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0 + blk + k))       : _mm_setzero_si128();
            __m128i a0h = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0 + blk + 64u + k)) : _mm_setzero_si128();
            __m128i a1l = (nr >= 2u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst1 + blk + k))       : _mm_setzero_si128();
            __m128i a1h = (nr >= 2u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst1 + blk + 64u + k)) : _mm_setzero_si128();
            __m128i a2l = (nr >= 3u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst2 + blk + k))       : _mm_setzero_si128();
            __m128i a2h = (nr >= 3u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst2 + blk + 64u + k)) : _mm_setzero_si128();
            __m128i a3l = (nr >= 4u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst3 + blk + k))       : _mm_setzero_si128();
            __m128i a3h = (nr >= 4u && accumulate) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst3 + blk + 64u + k)) : _mm_setzero_si128();
            for (std::size_t c = 0u; c < cols; ++c) {
                const ClayR6E2Coeff k0 = row0[c];
                const ClayR6E2Coeff k1 = (nr >= 2u) ? row1[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                const ClayR6E2Coeff k2 = (nr >= 3u) ? row2[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                const ClayR6E2Coeff k3 = (nr >= 4u) ? row3[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                if ((k0.kind | k1.kind | k2.kind | k3.kind) == 0u) continue;
                const __m128i xl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[c] + blk + k));
                const __m128i xh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[c] + blk + 64u + k));
                step_row(k0, xl, xh, a0l, a0h);
                if (nr >= 2u) step_row(k1, xl, xh, a1l, a1h);
                if (nr >= 3u) step_row(k2, xl, xh, a2l, a2h);
                if (nr >= 4u) step_row(k3, xl, xh, a3l, a3h);
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst0 + blk + k),       a0l);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst0 + blk + 64u + k), a0h);
            if (nr >= 2u) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1 + blk + k),       a1l);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1 + blk + 64u + k), a1h);
            }
            if (nr >= 3u) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst2 + blk + k),       a2l);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst2 + blk + 64u + k), a2h);
            }
            if (nr >= 4u) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst3 + blk + k),       a3l);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst3 + blk + 64u + k), a3h);
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_e2_inv_z_peel_ssse3(
    const uint8_t* rhs,
    const uint8_t* diag0,
    const uint8_t* diag1,
    uint8_t*       dst,
    uint8_t        g0,
    uint8_t        g1,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i kia_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[inv_a0]));
    const __m128i kia_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[inv_a0]));
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            __m128i rl = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + blk + k)),
                                       ssse3_mul128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(diag0 + blk + k)), g0, m0f));
            __m128i rh = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + blk + 64u + k)),
                                       ssse3_mul128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(diag0 + blk + 64u + k)), g0, m0f));
            if (diag1 != nullptr) {
                rl = _mm_xor_si128(rl, ssse3_mul128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(diag1 + blk + k)), g1, m0f));
                rh = _mm_xor_si128(rh, ssse3_mul128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(diag1 + blk + 64u + k)), g1, m0f));
            }
            const __m128i t = ssse3_mul128_tbl(rl, kia_lo, kia_hi, m0f);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + k),       _mm_xor_si128(t, rh));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + 64u + k), t);
        }
    }
}

LYNX_NOINLINE void clay_r6_e4_inv_u_peel_ssse3(
    const uint8_t* rhs,
    const uint8_t* diag_f,
    uint8_t*       dst,
    uint8_t        g_pf,
    uint8_t        inv_c0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const __m128i y0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + blk + k)),
                                             ssse3_mul128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(diag_f + blk + k)), g_pf, m0f));
            const __m128i y1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + blk + 64u + k)),
                                             ssse3_mul128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(diag_f + blk + 64u + k)), g_pf, m0f));
            const __m128i y2 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + blk + 128u + k)),
                                             ssse3_mul128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(diag_f + blk + 128u + k)), g_pf, m0f));
            const __m128i y3 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + blk + 192u + k)),
                                             ssse3_mul128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(diag_f + blk + 192u + k)), g_pf, m0f));
            const __m128i t0 = ssse3_mul128(y0, inv_c0, m0f);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + k),        y1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + 64u  + k), _mm_xor_si128(y2, t0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + 128u + k), _mm_xor_si128(y3, t0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + 192u + k), t0);
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_couple_tz_ssse3(
    const uint8_t* sa,
    const uint8_t* sb,
    uint8_t*       da,
    uint8_t*       db,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i tlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[a0]));
    const __m128i thi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[a0]));
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const __m128i al = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sa + blk + k));
            const __m128i ah = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sa + blk + 64u + k));
            const __m128i bl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + blk + k));
            const __m128i bh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + blk + 64u + k));
            const __m128i dl = _mm_xor_si128(al, bl);
            const __m128i dh = _mm_xor_si128(ah, bh);
            const __m128i tl = ssse3_mul128_tbl(dh, tlo, thi, m0f);
            const __m128i th = _mm_xor_si128(dl, dh);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(da + blk + k),       _mm_xor_si128(al, tl));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(da + blk + 64u + k), _mm_xor_si128(ah, th));
            if (db != nullptr) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(db + blk + k),       _mm_xor_si128(bl, tl));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(db + blk + 64u + k), _mm_xor_si128(bh, th));
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_mixed_tz_ssse3(
    const uint8_t* d_known,
    const uint8_t* b_par_known,
    uint8_t*       a_par_out,
    uint8_t*       b_dat_out,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_par*/) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i tlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[inv_a0]));
    const __m128i thi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[inv_a0]));
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const __m128i dl  = (d_known != nullptr)
                                    ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(d_known + blk + k))
                                    : _mm_setzero_si128();
            const __m128i dh  = (d_known != nullptr)
                                    ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(d_known + blk + 64u + k))
                                    : _mm_setzero_si128();
            const __m128i bl  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_par_known + blk + k));
            const __m128i bh  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_par_known + blk + 64u + k));
            const __m128i ul  = _mm_xor_si128(bl, dl);
            const __m128i uh  = _mm_xor_si128(bh, dh);
            const __m128i apl = _mm_xor_si128(dl, uh);
            const __m128i aph = _mm_xor_si128(dh, ssse3_mul128_tbl(_mm_xor_si128(ul, uh), tlo, thi, m0f));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(a_par_out + blk + k),       apl);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(a_par_out + blk + 64u + k), aph);
            if (b_dat_out != nullptr) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(b_dat_out + blk + k),       _mm_xor_si128(ul, apl));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(b_dat_out + blk + 64u + k), _mm_xor_si128(uh, aph));
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_offdiag_tz_ssse3(
    const uint8_t* c_known,
    const uint8_t* u_peer,
    uint8_t*       dst,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i tlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[inv_a0]));
    const __m128i thi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[inv_a0]));
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const __m128i pl = (u_peer != nullptr)
                                   ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_peer + blk + k))
                                   : _mm_setzero_si128();
            const __m128i ph = (u_peer != nullptr)
                                   ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_peer + blk + 64u + k))
                                   : _mm_setzero_si128();
            const __m128i dl = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c_known + blk + k)), pl);
            const __m128i dh = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c_known + blk + 64u + k)), ph);
            const __m128i t  = ssse3_mul128_tbl(dl, tlo, thi, m0f);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + k),       _mm_xor_si128(pl, _mm_xor_si128(t, dh)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + blk + 64u + k), _mm_xor_si128(ph, t));
        }
    }
}

LYNX_NOINLINE void clay_r6_copy_stream_ssse3(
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

} // namespace lynx_clay_r6

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
