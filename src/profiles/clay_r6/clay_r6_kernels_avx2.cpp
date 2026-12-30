#if defined(__x86_64__) || defined(_M_X64)
/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_kernels_avx2.cpp — Isolated x86-64 AVX2 (vpshufb) Lynx r = 6 Kernels.
 * Uses strictly AVX2 (0 GFNI, 0 AVX-512, 0 FMA/F16C/BMI, 0 .init_array, 0 COMDATs).
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay_r6/clay_r6_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sse4.1,sse4.2,avx,avx2"))), apply_to=function)
#endif

namespace lynx_clay_r6 {

namespace {

inline uint8_t avx2_mul_b(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

inline __m256i avx2_bcast128(const uint8_t tbl[16]) noexcept {
    return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl)));
}

inline __m256i avx2_mul256(__m256i x, uint8_t c, __m256i m0f) noexcept {
    if (c == 0u) return _mm256_setzero_si256();
    if (c == 1u) return x;
    const __m256i tlo = avx2_bcast128(lynx_internal::kGf8Tables.lo[c]);
    const __m256i thi = avx2_bcast128(lynx_internal::kGf8Tables.hi[c]);
    const __m256i lo  = _mm256_and_si256(x, m0f);
    const __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f);
    return _mm256_xor_si256(_mm256_shuffle_epi8(tlo, lo), _mm256_shuffle_epi8(thi, hi));
}

inline __m256i avx2_mul256_tbl(__m256i x, __m256i tlo, __m256i thi, __m256i m0f) noexcept {
    const __m256i lo = _mm256_and_si256(x, m0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f);
    return _mm256_xor_si256(_mm256_shuffle_epi8(tlo, lo), _mm256_shuffle_epi8(thi, hi));
}

} // namespace

LYNX_NOINLINE void clay_r6_xorsym_20mul_10to6_avx2(
    const uint8_t* const srcs[10],
    uint8_t* const       dsts[6],
    std::size_t          bytes,
    bool                 /*stream_out*/) noexcept {
    const lynx_internal::Gf8NibbleTables* tbl = &lynx_internal::kGf8Tables;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const auto mul_nib_seq = [&](const __m256i lo, const __m256i hi, const uint8_t c) noexcept -> __m256i {
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+r"(tbl));
#endif
        const __m256i tlo = avx2_bcast128(tbl->lo[c]);
        __m256i res       = _mm256_shuffle_epi8(tlo, lo);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+r"(tbl));
#endif
        const __m256i thi = avx2_bcast128(tbl->hi[c]);
        res = _mm256_xor_si256(res, _mm256_shuffle_epi8(thi, hi));
        return res;
    };
    const auto mul_vec_seq = [&](const __m256i x, const uint8_t c) noexcept -> __m256i {
        const __m256i lo = _mm256_and_si256(x, m0f);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f);
        return mul_nib_seq(lo, hi, c);
    };
    const uint8_t* const* sp = srcs;
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        /* Stage A (7 muls): compute (u0, v0) and shared (Y, W) with <= 9 live YMMs. */
        __m256i Y, W;
        {
            __m256i u0, v0;
            {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(sp));
#endif
                const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[1] + i));
                const __m256i s0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[0] + i)), y0);
                Y  = y0;
                W  = s0;
                v0 = s0;
                u0 = _mm256_xor_si256(mul_vec_seq(s0, 129u), y0);
                LYNX_FORCE_VEC_REG(u0);
            }
            {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(sp));
#endif
                const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[3] + i));
                const __m256i s1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[2] + i)), y1);
                Y  = _mm256_xor_si256(Y, y1);
                W  = _mm256_xor_si256(W, s1);
                v0 = _mm256_xor_si256(v0, s1);
                u0 = _mm256_xor_si256(u0, _mm256_xor_si256(mul_vec_seq(s1, 175u), y1));
                LYNX_FORCE_VEC_REG(Y);
                LYNX_FORCE_VEC_REG(W);
                LYNX_FORCE_VEC_REG(v0);
                LYNX_FORCE_VEC_REG(u0);
            }
            {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(sp));
#endif
                const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[5] + i));
                const __m256i s2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[4] + i)), y2);
                Y  = _mm256_xor_si256(Y, y2);
                W  = _mm256_xor_si256(W, s2);
                u0 = _mm256_xor_si256(u0, mul_vec_seq(s2, 210u));
                LYNX_FORCE_VEC_REG(Y);
                LYNX_FORCE_VEC_REG(W);
                LYNX_FORCE_VEC_REG(u0);
            }
            {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(sp));
#endif
                const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[7] + i));
                const __m256i s3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[6] + i)), y3);
                Y  = _mm256_xor_si256(Y, y3);
                W  = _mm256_xor_si256(W, s3);
                u0 = _mm256_xor_si256(u0, mul_vec_seq(s3, 254u));
                LYNX_FORCE_VEC_REG(Y);
                LYNX_FORCE_VEC_REG(W);
                LYNX_FORCE_VEC_REG(u0);
            }
            {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(sp));
#endif
                const __m256i y4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[9] + i));
                const __m256i s4 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[8] + i)), y4);
                v0 = _mm256_xor_si256(v0, s4);
                u0 = _mm256_xor_si256(u0, _mm256_xor_si256(mul_vec_seq(s4, 3u), y4));
                LYNX_FORCE_VEC_REG(v0);
                LYNX_FORCE_VEC_REG(u0);
            }
            u0 = _mm256_xor_si256(u0, mul_vec_seq(Y, 22u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[0] + i), u0);
            v0 = _mm256_xor_si256(v0, _mm256_xor_si256(u0, mul_vec_seq(W, 22u)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[1] + i), v0);
        }

        /* Stage B (13 muls, sharing p191 & L1D-hot inputs): compute (u1, v1, u2, v2) with <= 12 live YMMs. */
        {
            __m256i u1, v1, u2, v2;
            {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(sp));
#endif
                const __m256i y0   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[1] + i));
                const __m256i s0   = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[0] + i)), y0);
                const __m256i p191 = _mm256_xor_si256(mul_vec_seq(s0, 191u), y0);
                u1 = p191;
                u2 = p191;
                v1 = s0;
                v2 = s0;
                LYNX_FORCE_VEC_REG(u1);
                LYNX_FORCE_VEC_REG(u2);
            }
            {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(sp));
#endif
                const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[3] + i));
                const __m256i s1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[2] + i)), y1);
                const __m256i lo = _mm256_and_si256(s1, m0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(s1, 4), m0f);
                u1 = _mm256_xor_si256(u1, mul_nib_seq(lo, hi, 98u));
                LYNX_FORCE_VEC_REG(u1);
                u2 = _mm256_xor_si256(u2, mul_nib_seq(lo, hi, 76u));
                LYNX_FORCE_VEC_REG(u2);
            }
            {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(sp));
#endif
                const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[5] + i));
                const __m256i s2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[4] + i)), y2);
                v1 = _mm256_xor_si256(v1, s2);
                u1 = _mm256_xor_si256(u1, y2);
                const __m256i lo = _mm256_and_si256(s2, m0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(s2, 4), m0f);
                u1 = _mm256_xor_si256(u1, mul_nib_seq(lo, hi, 6u));
                LYNX_FORCE_VEC_REG(v1);
                LYNX_FORCE_VEC_REG(u1);
                u2 = _mm256_xor_si256(u2, mul_nib_seq(lo, hi, 85u));
                LYNX_FORCE_VEC_REG(u2);
            }
            {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(sp));
#endif
                const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[7] + i));
                const __m256i s3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[6] + i)), y3);
                v2 = _mm256_xor_si256(v2, s3);
                u2 = _mm256_xor_si256(u2, y3);
                const __m256i lo = _mm256_and_si256(s3, m0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(s3, 4), m0f);
                u1 = _mm256_xor_si256(u1, mul_nib_seq(lo, hi, 223u));
                LYNX_FORCE_VEC_REG(u1);
                u2 = _mm256_xor_si256(u2, mul_nib_seq(lo, hi, 160u));
                LYNX_FORCE_VEC_REG(v2);
                LYNX_FORCE_VEC_REG(u2);
            }
            {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(sp));
#endif
                const __m256i y4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[9] + i));
                const __m256i s4 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[8] + i)), y4);
                v1 = _mm256_xor_si256(v1, s4);
                v2 = _mm256_xor_si256(v2, s4);
                u1 = _mm256_xor_si256(u1, y4);
                u2 = _mm256_xor_si256(u2, y4);
                const __m256i lo = _mm256_and_si256(s4, m0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(s4, 4), m0f);
                u1 = _mm256_xor_si256(u1, mul_nib_seq(lo, hi, 5u));
                LYNX_FORCE_VEC_REG(v1);
                LYNX_FORCE_VEC_REG(u1);
                u2 = _mm256_xor_si256(u2, mul_nib_seq(lo, hi, 7u));
                LYNX_FORCE_VEC_REG(v2);
                LYNX_FORCE_VEC_REG(u2);
            }
            u1 = _mm256_xor_si256(u1, mul_vec_seq(Y, 104u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[2] + i), u1);
            v1 = _mm256_xor_si256(v1, _mm256_xor_si256(u1, mul_vec_seq(W, 104u)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[3] + i), v1);

            u2 = _mm256_xor_si256(u2, mul_vec_seq(Y, 126u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[4] + i), u2);
            v2 = _mm256_xor_si256(v2, _mm256_xor_si256(u2, mul_vec_seq(W, 126u)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[5] + i), v2);
        }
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
            avx2_mul_b(129u, s0) ^ avx2_mul_b(175u, s1) ^ avx2_mul_b(210u, s2) ^
            avx2_mul_b(254u, s3) ^ avx2_mul_b(3u, s4) ^ avx2_mul_b(22u, Y) ^ y04 ^ y1);
        dsts[0][i] = u0;
        dsts[1][i] = static_cast<uint8_t>(u0 ^ avx2_mul_b(22u, W) ^ s04 ^ s1);
        const uint8_t p191 = avx2_mul_b(191u, s0);
        const uint8_t u1 = static_cast<uint8_t>(
            p191 ^ avx2_mul_b(98u, s1) ^ avx2_mul_b(6u, s2) ^
            avx2_mul_b(223u, s3) ^ avx2_mul_b(5u, s4) ^ avx2_mul_b(104u, Y) ^ y04 ^ y2);
        dsts[2][i] = u1;
        dsts[3][i] = static_cast<uint8_t>(u1 ^ avx2_mul_b(104u, W) ^ s04 ^ s2);
        const uint8_t u2 = static_cast<uint8_t>(
            p191 ^ avx2_mul_b(76u, s1) ^ avx2_mul_b(85u, s2) ^
            avx2_mul_b(160u, s3) ^ avx2_mul_b(7u, s4) ^ avx2_mul_b(126u, Y) ^ y04 ^ y3);
        dsts[4][i] = u2;
        dsts[5][i] = static_cast<uint8_t>(u2 ^ avx2_mul_b(126u, W) ^ s04 ^ s3);
    }
}

LYNX_NOINLINE void clay_r6_xorsym_pair_10in_avx2(
    const uint8_t* const       p_ord[10],
    uint8_t*                   out_u,
    uint8_t*                   out_v,
    std::size_t                bytes,
    const ClayR6XorSymPairOrd* desc,
    bool                       accumulate,
    bool                       /*stream_out*/) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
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
        __m256i as = _mm256_xor_si256(avx2_mul256(s0, a0, m0f), avx2_mul256(s1, a1, m0f));
        as = _mm256_xor_si256(as, _mm256_xor_si256(avx2_mul256(s2, a2, m0f), avx2_mul256(s3, a3, m0f)));
        as = _mm256_xor_si256(as, avx2_mul256(s4, a4, m0f));
        __m256i u = _mm256_xor_si256(as, _mm256_xor_si256(avx2_mul256(Y, lam, m0f), _mm256_xor_si256(y0, _mm256_xor_si256(y3, y4))));
        __m256i v = _mm256_xor_si256(u,  _mm256_xor_si256(avx2_mul256(W, lam, m0f), _mm256_xor_si256(s0, _mm256_xor_si256(s3, s4))));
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
            avx2_mul_b(a0, s0) ^ avx2_mul_b(a1, s1) ^ avx2_mul_b(a2, s2) ^
            avx2_mul_b(a3, s3) ^ avx2_mul_b(a4, s4));
        const uint8_t u = static_cast<uint8_t>(as ^ avx2_mul_b(lam, Y) ^ y3 ^ y4 ^ y0);
        const uint8_t v = static_cast<uint8_t>(u  ^ avx2_mul_b(lam, W) ^ s3 ^ s4 ^ s0);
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
 * 64 B paired-YMM (2-Vec) AVX2 vpshufb matvec with hoisted nibble extraction
 * and sequential lo/hi LUT sharing (branchless, <= 14 live YMMs, 0 YMM spills).
 * Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
 * Correspondence with Jeff Reid
 */
template <std::size_t kRows>
LYNX_NOINLINE void avx2_matvec_3rows_k_impl(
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
    const __m256i m0f = _mm256_set1_epi8(0x0F);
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
            const __m256i x0_lo = _mm256_and_si256(x0, m0f);
            const __m256i x0_hi = _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f);
            const __m256i x1_lo = _mm256_and_si256(x1, m0f);
            const __m256i x1_hi = _mm256_and_si256(_mm256_srli_epi16(x1, 4), m0f);
            if (k0 != 0u) {
                const __m256i tlo = avx2_bcast128(lynx_internal::kGf8Tables.lo[k0]);
                r00 = _mm256_xor_si256(r00, _mm256_shuffle_epi8(tlo, x0_lo));
                r01 = _mm256_xor_si256(r01, _mm256_shuffle_epi8(tlo, x1_lo));
                const __m256i thi = avx2_bcast128(lynx_internal::kGf8Tables.hi[k0]);
                r00 = _mm256_xor_si256(r00, _mm256_shuffle_epi8(thi, x0_hi));
                r01 = _mm256_xor_si256(r01, _mm256_shuffle_epi8(thi, x1_hi));
            }
            if constexpr (kRows >= 2u) {
                if (k1 != 0u) {
                    const __m256i tlo = avx2_bcast128(lynx_internal::kGf8Tables.lo[k1]);
                    r10 = _mm256_xor_si256(r10, _mm256_shuffle_epi8(tlo, x0_lo));
                    r11 = _mm256_xor_si256(r11, _mm256_shuffle_epi8(tlo, x1_lo));
                    const __m256i thi = avx2_bcast128(lynx_internal::kGf8Tables.hi[k1]);
                    r10 = _mm256_xor_si256(r10, _mm256_shuffle_epi8(thi, x0_hi));
                    r11 = _mm256_xor_si256(r11, _mm256_shuffle_epi8(thi, x1_hi));
                }
            }
            if constexpr (kRows >= 3u) {
                if (k2 != 0u) {
                    const __m256i tlo = avx2_bcast128(lynx_internal::kGf8Tables.lo[k2]);
                    r20 = _mm256_xor_si256(r20, _mm256_shuffle_epi8(tlo, x0_lo));
                    r21 = _mm256_xor_si256(r21, _mm256_shuffle_epi8(tlo, x1_lo));
                    const __m256i thi = avx2_bcast128(lynx_internal::kGf8Tables.hi[k2]);
                    r20 = _mm256_xor_si256(r20, _mm256_shuffle_epi8(thi, x0_hi));
                    r21 = _mm256_xor_si256(r21, _mm256_shuffle_epi8(thi, x1_hi));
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
            const __m256i x_lo = _mm256_and_si256(x, m0f);
            const __m256i x_hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f);
            if (k0 != 0u) {
                r0 = _mm256_xor_si256(r0, _mm256_xor_si256(
                    _mm256_shuffle_epi8(avx2_bcast128(lynx_internal::kGf8Tables.lo[k0]), x_lo),
                    _mm256_shuffle_epi8(avx2_bcast128(lynx_internal::kGf8Tables.hi[k0]), x_hi)));
            }
            if constexpr (kRows >= 2u) {
                if (k1 != 0u) {
                    r1 = _mm256_xor_si256(r1, _mm256_xor_si256(
                        _mm256_shuffle_epi8(avx2_bcast128(lynx_internal::kGf8Tables.lo[k1]), x_lo),
                        _mm256_shuffle_epi8(avx2_bcast128(lynx_internal::kGf8Tables.hi[k1]), x_hi)));
                }
            }
            if constexpr (kRows >= 3u) {
                if (k2 != 0u) {
                    r2 = _mm256_xor_si256(r2, _mm256_xor_si256(
                        _mm256_shuffle_epi8(avx2_bcast128(lynx_internal::kGf8Tables.lo[k2]), x_lo),
                        _mm256_shuffle_epi8(avx2_bcast128(lynx_internal::kGf8Tables.hi[k2]), x_hi)));
                }
            }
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
            if (k0 != 0u) r0 = static_cast<uint8_t>(r0 ^ avx2_mul_b(k0, x));
            if constexpr (kRows >= 2u) { if (k1 != 0u) r1 = static_cast<uint8_t>(r1 ^ avx2_mul_b(k1, x)); }
            if constexpr (kRows >= 3u) { if (k2 != 0u) r2 = static_cast<uint8_t>(r2 ^ avx2_mul_b(k2, x)); }
        }
        dst0[i] = r0;
        if constexpr (kRows >= 2u) dst1[i] = r1;
        if constexpr (kRows >= 3u) dst2[i] = r2;
    }
}

} // namespace

LYNX_NOINLINE void clay_r6_matvec_3rows_avx2(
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
        avx2_matvec_3rows_k_impl<3u>(srcs, cols, dst0, dst1, dst2, c0, c1, c2, bytes, accumulate);
    } else if (rows_active == 2u) {
        avx2_matvec_3rows_k_impl<2u>(srcs, cols, dst0, dst1, nullptr, c0, c1, nullptr, bytes, accumulate);
    } else {
        avx2_matvec_3rows_k_impl<1u>(srcs, cols, dst0, nullptr, nullptr, c0, nullptr, nullptr, bytes, accumulate);
    }
}

LYNX_NOINLINE void clay_r6_flat_e2_twist_add_avx2(
    const uint8_t* d0,
    const uint8_t* d1,
    const uint8_t* d2,
    const uint8_t* base_src,
    uint8_t*       dst,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i tlo = avx2_bcast128(lynx_internal::kGf8Tables.lo[a0]);
    const __m256i thi = avx2_bcast128(lynx_internal::kGf8Tables.hi[a0]);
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
            const __m256i rl = _mm256_xor_si256(bl, avx2_mul256_tbl(wh, tlo, thi, m0f));
            const __m256i rh = _mm256_xor_si256(bh, _mm256_xor_si256(wl, wh));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + k),       rl);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 64u + k), rh);
        }
    }
}

LYNX_NOINLINE void clay_r6_flat_e4_twist_add_avx2(
    const uint8_t* const* srcs,
    std::size_t           src_count,
    const uint8_t*        base_src,
    uint8_t*              dst,
    uint8_t               c0,
    std::size_t           bytes,
    bool                  /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i tlo = avx2_bcast128(lynx_internal::kGf8Tables.lo[c0]);
    const __m256i thi = avx2_bcast128(lynx_internal::kGf8Tables.hi[c0]);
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
            const __m256i r0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + blk + k)),
                                                avx2_mul256_tbl(x3, tlo, thi, m0f));
            const __m256i r1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + blk + 64u + k)), x0);
            const __m256i r2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + blk + 128u + k)),
                                                _mm256_xor_si256(x1, x3));
            const __m256i r3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + blk + 192u + k)),
                                                _mm256_xor_si256(x2, x3));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + k),        r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 64u  + k), r1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 128u + k), r2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 192u + k), r3);
        }
    }
}

LYNX_NOINLINE void clay_r6_e2_lincomb_128_avx2(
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
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const std::size_t nr = (rows_active > 4u) ? 4u : rows_active;
    auto step_row = [&](const ClayR6E2Coeff cf, __m256i xl, __m256i xh, __m256i& al, __m256i& ah) noexcept {
        const __m256i p = avx2_mul256(xl, cf.c0, m0f);
        al = _mm256_xor_si256(al, p);
        ah = _mm256_xor_si256(ah, p);
        al = _mm256_xor_si256(al, avx2_mul256(xh, cf.c1, m0f));
        ah = _mm256_xor_si256(ah, avx2_mul256(_mm256_xor_si256(xl, xh), cf.c2, m0f));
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

LYNX_NOINLINE void clay_r6_e2_inv_z_peel_avx2(
    const uint8_t* rhs,
    const uint8_t* diag0,
    const uint8_t* diag1,
    uint8_t*       dst,
    uint8_t        g0,
    uint8_t        g1,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i tlo = avx2_bcast128(lynx_internal::kGf8Tables.lo[inv_a0]);
    const __m256i thi = avx2_bcast128(lynx_internal::kGf8Tables.hi[inv_a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 32u) {
            __m256i rl = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + k)),
                                          avx2_mul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag0 + blk + k)), g0, m0f));
            __m256i rh = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + 64u + k)),
                                          avx2_mul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag0 + blk + 64u + k)), g0, m0f));
            if (diag1 != nullptr) {
                rl = _mm256_xor_si256(rl, avx2_mul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag1 + blk + k)), g1, m0f));
                rh = _mm256_xor_si256(rh, avx2_mul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag1 + blk + 64u + k)), g1, m0f));
            }
            const __m256i t = avx2_mul256_tbl(rl, tlo, thi, m0f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + k),       _mm256_xor_si256(t, rh));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 64u + k), t);
        }
    }
}

LYNX_NOINLINE void clay_r6_e4_inv_u_peel_avx2(
    const uint8_t* rhs,
    const uint8_t* diag_f,
    uint8_t*       dst,
    uint8_t        g_pf,
    uint8_t        inv_c0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        for (std::size_t k = 0u; k < 64u; k += 32u) {
            const __m256i y0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + k)),
                                                avx2_mul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag_f + blk + k)), g_pf, m0f));
            const __m256i y1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + 64u + k)),
                                                avx2_mul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag_f + blk + 64u + k)), g_pf, m0f));
            const __m256i y2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + 128u + k)),
                                                avx2_mul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag_f + blk + 128u + k)), g_pf, m0f));
            const __m256i y3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + blk + 192u + k)),
                                                avx2_mul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(diag_f + blk + 192u + k)), g_pf, m0f));
            const __m256i t0 = avx2_mul256(y0, inv_c0, m0f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + k),        y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 64u  + k), _mm256_xor_si256(y2, t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 128u + k), _mm256_xor_si256(y3, t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 192u + k), t0);
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_couple_tz_avx2(
    const uint8_t* sa,
    const uint8_t* sb,
    uint8_t*       da,
    uint8_t*       db,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i tlo = avx2_bcast128(lynx_internal::kGf8Tables.lo[a0]);
    const __m256i thi = avx2_bcast128(lynx_internal::kGf8Tables.hi[a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 32u) {
            const __m256i al = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + blk + k));
            const __m256i ah = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + blk + 64u + k));
            const __m256i bl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + blk + k));
            const __m256i bh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + blk + 64u + k));
            const __m256i dl = _mm256_xor_si256(al, bl);
            const __m256i dh = _mm256_xor_si256(ah, bh);
            const __m256i tl = avx2_mul256_tbl(dh, tlo, thi, m0f);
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

LYNX_NOINLINE void clay_r6_shared16_peel_mixed_tz_avx2(
    const uint8_t* d_known,
    const uint8_t* b_par_known,
    uint8_t*       a_par_out,
    uint8_t*       b_dat_out,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_par*/) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i tlo = avx2_bcast128(lynx_internal::kGf8Tables.lo[inv_a0]);
    const __m256i thi = avx2_bcast128(lynx_internal::kGf8Tables.hi[inv_a0]);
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
            const __m256i aph = _mm256_xor_si256(dh, avx2_mul256_tbl(_mm256_xor_si256(ul, uh), tlo, thi, m0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(a_par_out + blk + k),       apl);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(a_par_out + blk + 64u + k), aph);
            if (b_dat_out != nullptr) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b_dat_out + blk + k),       _mm256_xor_si256(ul, apl));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b_dat_out + blk + 64u + k), _mm256_xor_si256(uh, aph));
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_offdiag_tz_avx2(
    const uint8_t* c_known,
    const uint8_t* u_peer,
    uint8_t*       dst,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i tlo = avx2_bcast128(lynx_internal::kGf8Tables.lo[inv_a0]);
    const __m256i thi = avx2_bcast128(lynx_internal::kGf8Tables.hi[inv_a0]);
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
            const __m256i t  = avx2_mul256_tbl(dl, tlo, thi, m0f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + k),       _mm256_xor_si256(pl, _mm256_xor_si256(t, dh)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + blk + 64u + k), _mm256_xor_si256(ph, t));
        }
    }
}

LYNX_NOINLINE void clay_r6_copy_stream_avx2(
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
