#if defined(__aarch64__) || defined(_M_ARM64)
/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_kernels_neon.cpp — Isolated ARMv8.0-A NEON Lynx r = 6 Kernels.
 * Uses strictly baseline ARMv8.0-A AdvSIMD (vqtbl1q_u8, veorq_u8, vandq_u8,
 * vshrq_n_u8); 0 SVE, 0 Crypto-PMULL64, 0 SHA3/EOR3, 0 Q-register spills,
 * 0 .init_array, 0 COMDATs.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay_r6/clay_r6_kernels.hpp"

#include "kernels/neon_xor.hpp"
#include <cstring>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__) && defined(LYNX_ARM_SHA3_LEAF)
#pragma clang attribute push(__attribute__((target("sha3"))), apply_to=function)
#endif

namespace lynx_clay_r6 {
#if defined(LYNX_ARM_SHA3_LEAF)
namespace arm_sha3 {
#endif

namespace {

inline uint8_t neon_mul_b(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

inline uint8x16_t neon_mul128(uint8x16_t x, uint8_t c, uint8x16_t m0f) noexcept {
    if (c == 0u) return vdupq_n_u8(0u);
    if (c == 1u) return x;
    const uint8x16_t tlo = vld1q_u8(lynx_internal::kGf8Tables.lo[c]);
    const uint8x16_t thi = vld1q_u8(lynx_internal::kGf8Tables.hi[c]);
    const uint8x16_t lo  = vandq_u8(x, m0f);
    const uint8x16_t hi  = vshrq_n_u8(x, 4);
    return veorq_u8(vqtbl1q_u8(tlo, lo), vqtbl1q_u8(thi, hi));
}

inline uint8x16_t neon_mul128_tbl(uint8x16_t x, uint8x16_t tlo, uint8x16_t thi, uint8x16_t m0f) noexcept {
    const uint8x16_t lo = vandq_u8(x, m0f);
    const uint8x16_t hi = vshrq_n_u8(x, 4);
    return veorq_u8(vqtbl1q_u8(tlo, lo), vqtbl1q_u8(thi, hi));
}

inline uint8x16_t neon_madd128_nib(uint8x16_t acc, uint8x16_t x_lo, uint8x16_t x_hi, uint8x16_t tlo, uint8x16_t thi) noexcept {
    return neon_xor3(acc, vqtbl1q_u8(tlo, x_lo), vqtbl1q_u8(thi, x_hi));
}

// Accumulate one source into three Vandermonde rows. Keep only the
// current column's tables live alongside the ten input vectors.
template <unsigned A, unsigned B, unsigned C>
inline void madd_column(uint8x16_t x, uint8x16_t& a, uint8x16_t& b, uint8x16_t& c) noexcept {
    const auto lo = vandq_u8(x, vdupq_n_u8(15));
    const auto hi = vshrq_n_u8(x, 4);
    const auto* t = &lynx_internal::kGf8Tables;
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    __asm__ volatile("" : "+r"(t) : "w"(x));
#endif
    a = neon_madd128_nib(a, lo, hi, vld1q_u8(t->lo[A]), vld1q_u8(t->hi[A]));
    if constexpr (B == C) {
        const auto term = neon_mul128_tbl(x, vld1q_u8(t->lo[B]), vld1q_u8(t->hi[B]), vdupq_n_u8(15));
        b = veorq_u8(b, term);
        c = veorq_u8(c, term);
    } else {
        b = neon_madd128_nib(b, lo, hi, vld1q_u8(t->lo[B]), vld1q_u8(t->hi[B]));
        c = neon_madd128_nib(c, lo, hi, vld1q_u8(t->lo[C]), vld1q_u8(t->hi[C]));
    }
    LYNX_FORCE_VEC_REG(a);
    LYNX_FORCE_VEC_REG(b);
    LYNX_FORCE_VEC_REG(c);
}

} // namespace

LYNX_NOINLINE void clay_r6_xorsym_20mul_10to6_neon(
    const uint8_t* const srcs[10],
    uint8_t* const       dsts[6],
    std::size_t          bytes,
    bool                 /*stream_out*/) noexcept {
    std::size_t i = 0;
    for (; bytes - i >= 16; i += 16) {
        const auto y0 = vld1q_u8(srcs[1] + i);
        const auto y1 = vld1q_u8(srcs[3] + i);
        const auto y2 = vld1q_u8(srcs[5] + i);
        const auto y3 = vld1q_u8(srcs[7] + i);
        const auto y4 = vld1q_u8(srcs[9] + i);
        const auto s0 = veorq_u8(y0, vld1q_u8(srcs[0] + i));
        const auto s1 = veorq_u8(y1, vld1q_u8(srcs[2] + i));
        const auto s2 = veorq_u8(y2, vld1q_u8(srcs[4] + i));
        const auto s3 = veorq_u8(y3, vld1q_u8(srcs[6] + i));
        const auto s4 = veorq_u8(y4, vld1q_u8(srcs[8] + i));
        const auto Y = veorq_u8(veorq_u8(y0, y1), veorq_u8(y2, y3));
        const auto W = veorq_u8(veorq_u8(s0, s1), veorq_u8(s2, s3));

        const auto y04 = veorq_u8(y0, y4);
        auto a = veorq_u8(y04, y1), b = veorq_u8(y04, y2), c = veorq_u8(y04, y3);
        madd_column<129, 191, 191>(s0, a, b, c);
        madd_column<175,  98,  76>(s1, a, b, c);
        madd_column<210,   6,  85>(s2, a, b, c);
        madd_column<254, 223, 160>(s3, a, b, c);
        madd_column<  3,   5,   7>(s4, a, b, c);
        madd_column< 22, 104, 126>(Y, a, b, c);
        vst1q_u8(dsts[0] + i, a);
        vst1q_u8(dsts[2] + i, b);
        vst1q_u8(dsts[4] + i, c);
        const auto s04 = veorq_u8(s0, s4);
        a = neon_xor3(a, s04, s1);
        b = neon_xor3(b, s04, s2);
        c = neon_xor3(c, s04, s3);
        madd_column<22, 104, 126>(W, a, b, c);
        vst1q_u8(dsts[1] + i, a);
        vst1q_u8(dsts[3] + i, b);
        vst1q_u8(dsts[5] + i, c);
    }
    if (i != bytes) {
        const uint8_t* in[10];
        uint8_t* out[6];
        for (unsigned j = 0; j < 10; ++j) {
            const uint8_t* pj = srcs[j] + i;
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+r"(pj));
#endif
            in[j] = pj;
        }
        for (unsigned j = 0; j < 6; ++j) {
            uint8_t* qj = dsts[j] + i;
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+r"(qj));
#endif
            out[j] = qj;
        }
        clay_r6_xorsym_20mul_10to6_scalar(in, out, bytes - i, false);
    }
}

LYNX_NOINLINE void clay_r6_xorsym_pair_10in_neon(
    const uint8_t* const       p_ord[10],
    uint8_t*                   out_u,
    uint8_t*                   out_v,
    std::size_t                bytes,
    const ClayR6XorSymPairOrd* desc,
    bool                       accumulate,
    bool                       /*stream_out*/) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8_t a0 = desc->a_ord[0], a1 = desc->a_ord[1], a2 = desc->a_ord[2];
    const uint8_t a3 = desc->a_ord[3], a4 = desc->a_ord[4], lam = desc->lam;
    const auto lo_a0 = vld1q_u8(lynx_internal::kGf8Tables.lo[a0]);
    const auto hi_a0 = vld1q_u8(lynx_internal::kGf8Tables.hi[a0]);
    const auto lo_a1 = vld1q_u8(lynx_internal::kGf8Tables.lo[a1]);
    const auto hi_a1 = vld1q_u8(lynx_internal::kGf8Tables.hi[a1]);
    const auto lo_a2 = vld1q_u8(lynx_internal::kGf8Tables.lo[a2]);
    const auto hi_a2 = vld1q_u8(lynx_internal::kGf8Tables.hi[a2]);
    const auto lo_a3 = vld1q_u8(lynx_internal::kGf8Tables.lo[a3]);
    const auto hi_a3 = vld1q_u8(lynx_internal::kGf8Tables.hi[a3]);
    const auto lo_a4 = vld1q_u8(lynx_internal::kGf8Tables.lo[a4]);
    const auto hi_a4 = vld1q_u8(lynx_internal::kGf8Tables.hi[a4]);
    const auto lo_lam = vld1q_u8(lynx_internal::kGf8Tables.lo[lam]);
    const auto hi_lam = vld1q_u8(lynx_internal::kGf8Tables.hi[lam]);
    auto step = [&](std::size_t i) noexcept LYNX_NEON_ALWAYS_INLINE {
        const uint8x16_t y0 = vld1q_u8(p_ord[1] + i);
        const uint8x16_t s0 = veorq_u8(vld1q_u8(p_ord[0] + i), y0);
        const uint8x16_t y1 = vld1q_u8(p_ord[3] + i);
        const uint8x16_t s1 = veorq_u8(vld1q_u8(p_ord[2] + i), y1);
        const uint8x16_t y2 = vld1q_u8(p_ord[5] + i);
        const uint8x16_t s2 = veorq_u8(vld1q_u8(p_ord[4] + i), y2);
        const uint8x16_t y3 = vld1q_u8(p_ord[7] + i);
        const uint8x16_t s3 = veorq_u8(vld1q_u8(p_ord[6] + i), y3);
        const uint8x16_t y4 = vld1q_u8(p_ord[9] + i);
        const uint8x16_t s4 = veorq_u8(vld1q_u8(p_ord[8] + i), y4);

        const uint8x16_t Y = veorq_u8(veorq_u8(y1, y2), veorq_u8(y3, y4));
        const uint8x16_t W = veorq_u8(veorq_u8(s1, s2), veorq_u8(s3, s4));
        uint8x16_t as = veorq_u8(neon_mul128_tbl(s0, lo_a0, hi_a0, m0f), neon_mul128_tbl(s1, lo_a1, hi_a1, m0f));
        as = veorq_u8(as, veorq_u8(neon_mul128_tbl(s2, lo_a2, hi_a2, m0f), neon_mul128_tbl(s3, lo_a3, hi_a3, m0f)));
        as = veorq_u8(as, neon_mul128_tbl(s4, lo_a4, hi_a4, m0f));
        LYNX_FORCE_VEC_REG(as);
        uint8x16_t u = veorq_u8(as, veorq_u8(neon_mul128_tbl(Y, lo_lam, hi_lam, m0f), neon_xor3(y0, y3, y4)));
        uint8x16_t v = veorq_u8(u,  veorq_u8(neon_mul128_tbl(W, lo_lam, hi_lam, m0f), neon_xor3(s0, s3, s4)));
        if (accumulate) {
            u = veorq_u8(u, vld1q_u8(out_u + i));
            v = veorq_u8(v, vld1q_u8(out_v + i));
        }
        vst1q_u8(out_u + i, u);
        vst1q_u8(out_v + i, v);
    };
    std::size_t i = 0;
    for (; bytes - i >= 32; i += 32) {
        step(i);
        LYNX_COMPILER_BARRIER();
        step(i + 16);
    }
    if (bytes - i >= 16) {
        step(i);
        i += 16;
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
            neon_mul_b(a0, s0) ^ neon_mul_b(a1, s1) ^ neon_mul_b(a2, s2) ^
            neon_mul_b(a3, s3) ^ neon_mul_b(a4, s4));
        const uint8_t u = static_cast<uint8_t>(as ^ neon_mul_b(lam, Y) ^ y3 ^ y4 ^ y0);
        const uint8_t v = static_cast<uint8_t>(u  ^ neon_mul_b(lam, W) ^ s3 ^ s4 ^ s0);
        if (accumulate) {
            out_u[i] = static_cast<uint8_t>(out_u[i] ^ u);
            out_v[i] = static_cast<uint8_t>(out_v[i] ^ v);
        } else {
            out_u[i] = u;
            out_v[i] = v;
        }
    }
}

/*
 * 32 B paired-NEON (2-Vec) baseline ARMv8.0-A vqtbl1q_u8 matvec with hoisted
 * nibble extraction & 16 B tail (branchless, <= 16 Q regs, 0 Q spills).
 * Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
 * Correspondence with Jeff Reid
 */
LYNX_NOINLINE void clay_r6_matvec_3rows_neon(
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
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        uint8x16_t r00 = accumulate ? vld1q_u8(dst0 + i)       : vdupq_n_u8(0u);
        uint8x16_t r01 = accumulate ? vld1q_u8(dst0 + i + 16u) : vdupq_n_u8(0u);
        uint8x16_t r10 = (accumulate && rows_active >= 2u) ? vld1q_u8(dst1 + i)       : vdupq_n_u8(0u);
        uint8x16_t r11 = (accumulate && rows_active >= 2u) ? vld1q_u8(dst1 + i + 16u) : vdupq_n_u8(0u);
        uint8x16_t r20 = (accumulate && rows_active >= 3u) ? vld1q_u8(dst2 + i)       : vdupq_n_u8(0u);
        uint8x16_t r21 = (accumulate && rows_active >= 3u) ? vld1q_u8(dst2 + i + 16u) : vdupq_n_u8(0u);

        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const uint8x16_t x0 = vld1q_u8(srcs[c] + i);
            const uint8x16_t x1 = vld1q_u8(srcs[c] + i + 16u);
            const uint8x16_t x0_lo = vandq_u8(x0, m0f);
            const uint8x16_t x0_hi = vshrq_n_u8(x0, 4);
            const uint8x16_t x1_lo = vandq_u8(x1, m0f);
            const uint8x16_t x1_hi = vshrq_n_u8(x1, 4);
            if (k0 != 0u) {
                const uint8x16_t lo0 = vld1q_u8(lynx_internal::kGf8Tables.lo[k0]);
                const uint8x16_t hi0 = vld1q_u8(lynx_internal::kGf8Tables.hi[k0]);
                r00 = neon_madd128_nib(r00, x0_lo, x0_hi, lo0, hi0);
                r01 = neon_madd128_nib(r01, x1_lo, x1_hi, lo0, hi0);
            }
            if (rows_active >= 2u && k1 != 0u) {
                const uint8x16_t lo1 = vld1q_u8(lynx_internal::kGf8Tables.lo[k1]);
                const uint8x16_t hi1 = vld1q_u8(lynx_internal::kGf8Tables.hi[k1]);
                r10 = neon_madd128_nib(r10, x0_lo, x0_hi, lo1, hi1);
                r11 = neon_madd128_nib(r11, x1_lo, x1_hi, lo1, hi1);
            }
            if (rows_active >= 3u && k2 != 0u) {
                const uint8x16_t lo2 = vld1q_u8(lynx_internal::kGf8Tables.lo[k2]);
                const uint8x16_t hi2 = vld1q_u8(lynx_internal::kGf8Tables.hi[k2]);
                r20 = neon_madd128_nib(r20, x0_lo, x0_hi, lo2, hi2);
                r21 = neon_madd128_nib(r21, x1_lo, x1_hi, lo2, hi2);
            }
        }
        vst1q_u8(dst0 + i, r00); vst1q_u8(dst0 + i + 16u, r01);
        if (rows_active >= 2u) { vst1q_u8(dst1 + i, r10); vst1q_u8(dst1 + i + 16u, r11); }
        if (rows_active >= 3u) { vst1q_u8(dst2 + i, r20); vst1q_u8(dst2 + i + 16u, r21); }
    }
    for (; i + 16u <= bytes; i += 16u) {
        uint8x16_t r0 = accumulate ? vld1q_u8(dst0 + i) : vdupq_n_u8(0u);
        uint8x16_t r1 = (accumulate && rows_active >= 2u) ? vld1q_u8(dst1 + i) : vdupq_n_u8(0u);
        uint8x16_t r2 = (accumulate && rows_active >= 3u) ? vld1q_u8(dst2 + i) : vdupq_n_u8(0u);
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const uint8x16_t x = vld1q_u8(srcs[c] + i);
            const uint8x16_t x_lo = vandq_u8(x, m0f);
            const uint8x16_t x_hi = vshrq_n_u8(x, 4);
            if (k0 != 0u) r0 = neon_madd128_nib(r0, x_lo, x_hi, vld1q_u8(lynx_internal::kGf8Tables.lo[k0]), vld1q_u8(lynx_internal::kGf8Tables.hi[k0]));
            if (rows_active >= 2u && k1 != 0u) r1 = neon_madd128_nib(r1, x_lo, x_hi, vld1q_u8(lynx_internal::kGf8Tables.lo[k1]), vld1q_u8(lynx_internal::kGf8Tables.hi[k1]));
            if (rows_active >= 3u && k2 != 0u) r2 = neon_madd128_nib(r2, x_lo, x_hi, vld1q_u8(lynx_internal::kGf8Tables.lo[k2]), vld1q_u8(lynx_internal::kGf8Tables.hi[k2]));
        }
        vst1q_u8(dst0 + i, r0);
        if (rows_active >= 2u) vst1q_u8(dst1 + i, r1);
        if (rows_active >= 3u) vst1q_u8(dst2 + i, r2);
    }
    for (; i < bytes; ++i) {
        uint8_t r0 = accumulate ? dst0[i] : 0u;
        uint8_t r1 = (accumulate && rows_active >= 2u) ? dst1[i] : 0u;
        uint8_t r2 = (accumulate && rows_active >= 3u) ? dst2[i] : 0u;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const uint8_t x = srcs[c][i];
            if (k0 != 0u) r0 = static_cast<uint8_t>(r0 ^ neon_mul_b(k0, x));
            if (k1 != 0u) r1 = static_cast<uint8_t>(r1 ^ neon_mul_b(k1, x));
            if (k2 != 0u) r2 = static_cast<uint8_t>(r2 ^ neon_mul_b(k2, x));
        }
        dst0[i] = r0;
        if (rows_active >= 2u) dst1[i] = r1;
        if (rows_active >= 3u) dst2[i] = r2;
    }
}

namespace {

/*
 * 32 B paired-NEON (2-Vec) baseline ARMv8.0-A vqtbl1q_u8 Augmented Self-Reciprocal RS
 * (ASR-RS, r = 6) 3-constant LFSR (12 state + 6 pinned LUTs + 1 mask + 6 working <= 25 Q regs, 0 spills).
 * Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
 * Correspondence with Jeff Reid
 */
template <bool kFull6>
LYNX_NOINLINE void neon_asr_rs_encode_impl(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t* const*       dsts,
    std::size_t           rows_out,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo1 = vld1q_u8(lynx_internal::kGf8Tables.lo[206u]);
    const uint8x16_t hi1 = vld1q_u8(lynx_internal::kGf8Tables.hi[206u]);
    const uint8x16_t lo2 = vld1q_u8(lynx_internal::kGf8Tables.lo[230u]);
    const uint8x16_t hi2 = vld1q_u8(lynx_internal::kGf8Tables.hi[230u]);
    const uint8x16_t lob = vld1q_u8(lynx_internal::kGf8Tables.lo[8u]);
    const uint8x16_t hib = vld1q_u8(lynx_internal::kGf8Tables.hi[8u]);

    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        uint8x16_t p0a = vdupq_n_u8(0u), p0b = vdupq_n_u8(0u);
        uint8x16_t p1a = vdupq_n_u8(0u), p1b = vdupq_n_u8(0u);
        uint8x16_t p2a = vdupq_n_u8(0u), p2b = vdupq_n_u8(0u);
        uint8x16_t p3a = vdupq_n_u8(0u), p3b = vdupq_n_u8(0u);
        uint8x16_t p4a = vdupq_n_u8(0u), p4b = vdupq_n_u8(0u);
        uint8x16_t aa  = vdupq_n_u8(0u), ab  = vdupq_n_u8(0u);

        alignas(16) static constexpr uint8_t kZero32[32]{};
        if (((i & 63u) == 0u) && (i + 64u < bytes)) {
            for (std::size_t c = 0u; c < cols; ++c) {
                const uint8_t* sp = srcs[c];
                if (sp != nullptr) {
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(sp + i + 64u, 0, 3);
#elif defined(_MSC_VER) && defined(_M_ARM64)
                    __prefetch(sp + i + 64u);
#endif
                }
            }
        }
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t* sp = srcs[c];
            const uint8_t* rp = (sp != nullptr) ? (sp + i) : kZero32;
            {
                const uint8x16_t da  = vld1q_u8(rp);
                if constexpr (kFull6) {
                    aa = neon_madd128_nib(da, vandq_u8(aa, m0f), vshrq_n_u8(aa, 4), lob, hib);
                }
                const uint8x16_t fa  = veorq_u8(da, p4a);
                const uint8x16_t fal = vandq_u8(fa, m0f), fah = vshrq_n_u8(fa, 4);
                const uint8x16_t t1a = veorq_u8(vqtbl1q_u8(lo1, fal), vqtbl1q_u8(hi1, fah));
                const uint8x16_t t2a = veorq_u8(vqtbl1q_u8(lo2, fal), vqtbl1q_u8(hi2, fah));
                p4a = veorq_u8(p3a, t1a); p3a = veorq_u8(p2a, t2a);
                p2a = veorq_u8(p1a, t2a); p1a = veorq_u8(p0a, t1a);
                p0a = fa;
            }
            {
                const uint8x16_t db  = vld1q_u8(rp + 16u);
                if constexpr (kFull6) {
                    ab = neon_madd128_nib(db, vandq_u8(ab, m0f), vshrq_n_u8(ab, 4), lob, hib);
                }
                const uint8x16_t fb  = veorq_u8(db, p4b);
                const uint8x16_t fbl = vandq_u8(fb, m0f), fbh = vshrq_n_u8(fb, 4);
                const uint8x16_t t1b = veorq_u8(vqtbl1q_u8(lo1, fbl), vqtbl1q_u8(hi1, fbh));
                const uint8x16_t t2b = veorq_u8(vqtbl1q_u8(lo2, fbl), vqtbl1q_u8(hi2, fbh));
                p4b = veorq_u8(p3b, t1b); p3b = veorq_u8(p2b, t2b);
                p2b = veorq_u8(p1b, t2b); p1b = veorq_u8(p0b, t1b);
                p0b = fb;
            }
        }
        uint8x16_t p5a = vdupq_n_u8(0u), p5b = vdupq_n_u8(0u);
        if constexpr (kFull6) {
            /* Horner evaluation of C_5(beta): reuses pinned lob/hib (0 extra Q-reg LUTs). */
            p5a = veorq_u8(neon_mul128_tbl(aa,  lob, hib, m0f), p4a);
            p5b = veorq_u8(neon_mul128_tbl(ab,  lob, hib, m0f), p4b);
            p5a = veorq_u8(neon_mul128_tbl(p5a, lob, hib, m0f), p3a);
            p5b = veorq_u8(neon_mul128_tbl(p5b, lob, hib, m0f), p3b);
            p5a = veorq_u8(neon_mul128_tbl(p5a, lob, hib, m0f), p2a);
            p5b = veorq_u8(neon_mul128_tbl(p5b, lob, hib, m0f), p2b);
            p5a = veorq_u8(neon_mul128_tbl(p5a, lob, hib, m0f), p1a);
            p5b = veorq_u8(neon_mul128_tbl(p5b, lob, hib, m0f), p1b);
            p5a = veorq_u8(neon_mul128_tbl(p5a, lob, hib, m0f), p0a);
            p5b = veorq_u8(neon_mul128_tbl(p5b, lob, hib, m0f), p0b);
        }
        if (accumulate) {
            p0a = veorq_u8(p0a, vld1q_u8(dsts[0] + i)); p0b = veorq_u8(p0b, vld1q_u8(dsts[0] + i + 16u));
            p1a = veorq_u8(p1a, vld1q_u8(dsts[1] + i)); p1b = veorq_u8(p1b, vld1q_u8(dsts[1] + i + 16u));
            p2a = veorq_u8(p2a, vld1q_u8(dsts[2] + i)); p2b = veorq_u8(p2b, vld1q_u8(dsts[2] + i + 16u));
            p3a = veorq_u8(p3a, vld1q_u8(dsts[3] + i)); p3b = veorq_u8(p3b, vld1q_u8(dsts[3] + i + 16u));
            if constexpr (kFull6) {
                p4a = veorq_u8(p4a, vld1q_u8(dsts[4] + i)); p4b = veorq_u8(p4b, vld1q_u8(dsts[4] + i + 16u));
                p5a = veorq_u8(p5a, vld1q_u8(dsts[5] + i)); p5b = veorq_u8(p5b, vld1q_u8(dsts[5] + i + 16u));
            }
        }
        vst1q_u8(dsts[0] + i, p0a); vst1q_u8(dsts[0] + i + 16u, p0b);
        vst1q_u8(dsts[1] + i, p1a); vst1q_u8(dsts[1] + i + 16u, p1b);
        vst1q_u8(dsts[2] + i, p2a); vst1q_u8(dsts[2] + i + 16u, p2b);
        vst1q_u8(dsts[3] + i, p3a); vst1q_u8(dsts[3] + i + 16u, p3b);
        if constexpr (kFull6) {
            vst1q_u8(dsts[4] + i, p4a); vst1q_u8(dsts[4] + i + 16u, p4b);
            vst1q_u8(dsts[5] + i, p5a); vst1q_u8(dsts[5] + i + 16u, p5b);
        }
    }
    for (; i + 16u <= bytes; i += 16u) {
        uint8x16_t p0 = vdupq_n_u8(0u), p1 = vdupq_n_u8(0u);
        uint8x16_t p2 = vdupq_n_u8(0u), p3 = vdupq_n_u8(0u);
        uint8x16_t p4 = vdupq_n_u8(0u), aa = vdupq_n_u8(0u);
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t* sp = srcs[c];
            const uint8x16_t d  = (sp != nullptr) ? vld1q_u8(sp + i) : vdupq_n_u8(0u);
            const uint8x16_t f  = veorq_u8(d, p4);
            const uint8x16_t fl = vandq_u8(f, m0f), fh = vshrq_n_u8(f, 4);
            const uint8x16_t t1 = veorq_u8(vqtbl1q_u8(lo1, fl), vqtbl1q_u8(hi1, fh));
            const uint8x16_t t2 = veorq_u8(vqtbl1q_u8(lo2, fl), vqtbl1q_u8(hi2, fh));
            p4 = veorq_u8(p3, t1); p3 = veorq_u8(p2, t2);
            p2 = veorq_u8(p1, t2); p1 = veorq_u8(p0, t1);
            p0 = f;
            if constexpr (kFull6) aa = neon_madd128_nib(d, vandq_u8(aa, m0f), vshrq_n_u8(aa, 4), lob, hib);
        }
        uint8x16_t p5 = vdupq_n_u8(0u);
        if constexpr (kFull6) {
            p5 = veorq_u8(neon_mul128_tbl(aa, lob, hib, m0f), p4);
            p5 = veorq_u8(neon_mul128_tbl(p5, lob, hib, m0f), p3);
            p5 = veorq_u8(neon_mul128_tbl(p5, lob, hib, m0f), p2);
            p5 = veorq_u8(neon_mul128_tbl(p5, lob, hib, m0f), p1);
            p5 = veorq_u8(neon_mul128_tbl(p5, lob, hib, m0f), p0);
        }
        if (accumulate) {
            p0 = veorq_u8(p0, vld1q_u8(dsts[0] + i)); p1 = veorq_u8(p1, vld1q_u8(dsts[1] + i));
            p2 = veorq_u8(p2, vld1q_u8(dsts[2] + i)); p3 = veorq_u8(p3, vld1q_u8(dsts[3] + i));
            if constexpr (kFull6) { p4 = veorq_u8(p4, vld1q_u8(dsts[4] + i)); p5 = veorq_u8(p5, vld1q_u8(dsts[5] + i)); }
        }
        vst1q_u8(dsts[0] + i, p0); vst1q_u8(dsts[1] + i, p1);
        vst1q_u8(dsts[2] + i, p2); vst1q_u8(dsts[3] + i, p3);
        if constexpr (kFull6) { vst1q_u8(dsts[4] + i, p4); vst1q_u8(dsts[5] + i, p5); }
    }
    for (; i < bytes; ++i) {
        uint8_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, acc = 0u;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t d  = (srcs[c] != nullptr) ? srcs[c][i] : 0u;
            const uint8_t f  = static_cast<uint8_t>(d ^ p4);
            const uint8_t t1 = neon_mul_b(206u, f);
            const uint8_t t2 = neon_mul_b(230u, f);
            p4 = static_cast<uint8_t>(p3 ^ t1); p3 = static_cast<uint8_t>(p2 ^ t2);
            p2 = static_cast<uint8_t>(p1 ^ t2); p1 = static_cast<uint8_t>(p0 ^ t1);
            p0 = f;
            if constexpr (kFull6) acc = static_cast<uint8_t>(neon_mul_b(8u, acc) ^ d);
        }
        uint8_t out[6] = {p0, p1, p2, p3, p4, 0u};
        if constexpr (kFull6) {
            out[5] = static_cast<uint8_t>(
                neon_mul_b(38u, acc) ^ neon_mul_b(205u, p4) ^ neon_mul_b(58u, p3) ^
                neon_mul_b(64u, p2)  ^ neon_mul_b(8u, p1)   ^ p0);
        }
        for (std::size_t r = 0u; r < rows_out; ++r) {
            dsts[r][i] = accumulate ? static_cast<uint8_t>(dsts[r][i] ^ out[r]) : out[r];
        }
    }
}

} // namespace

LYNX_NOINLINE void clay_r6_asr_rs_encode_neon(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t* const*       dsts,
    std::size_t           rows_out,
    const uint8_t*        G_mat,
    std::size_t           bytes,
    bool                  accumulate,
    bool                  stream_out) noexcept {
    if (rows_out == 0u || bytes == 0u) return;
    if (rows_out == 6u) {
        neon_asr_rs_encode_impl<true>(srcs, cols, dsts, 6u, bytes, accumulate);
    } else if (rows_out == 4u) {
        neon_asr_rs_encode_impl<false>(srcs, cols, dsts, 4u, bytes, accumulate);
    } else {
        clay_r6_asr_rs_encode_scalar(srcs, cols, dsts, rows_out, G_mat, bytes, accumulate, stream_out);
    }
}

LYNX_NOINLINE void clay_r6_flat_e2_twist_add_neon(
    const uint8_t* d0,
    const uint8_t* d1,
    const uint8_t* d2,
    const uint8_t* base_src,
    uint8_t*       dst,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t tlo = vld1q_u8(lynx_internal::kGf8Tables.lo[a0]);
    const uint8x16_t thi = vld1q_u8(lynx_internal::kGf8Tables.hi[a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            uint8x16_t wl = vld1q_u8(d0 + blk + k);
            uint8x16_t wh = vld1q_u8(d0 + blk + 64u + k);
            if (d1 != nullptr) {
                wl = veorq_u8(wl, vld1q_u8(d1 + blk + k));
                wh = veorq_u8(wh, vld1q_u8(d1 + blk + 64u + k));
            }
            if (d2 != nullptr) {
                wl = veorq_u8(wl, vld1q_u8(d2 + blk + k));
                wh = veorq_u8(wh, vld1q_u8(d2 + blk + 64u + k));
            }
            vst1q_u8(dst + blk + k,       veorq_u8(vld1q_u8(bp + blk + k), neon_mul128_tbl(wh, tlo, thi, m0f)));
            vst1q_u8(dst + blk + 64u + k, veorq_u8(vld1q_u8(bp + blk + 64u + k), veorq_u8(wl, wh)));
        }
    }
}

LYNX_NOINLINE void clay_r6_flat_e4_twist_add_neon(
    const uint8_t* const* srcs,
    std::size_t           src_count,
    const uint8_t*        base_src,
    uint8_t*              dst,
    uint8_t               c0,
    std::size_t           bytes,
    bool                  /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t tlo = vld1q_u8(lynx_internal::kGf8Tables.lo[c0]);
    const uint8x16_t thi = vld1q_u8(lynx_internal::kGf8Tables.hi[c0]);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            uint8x16_t x0 = vdupq_n_u8(0u), x1 = vdupq_n_u8(0u);
            uint8x16_t x2 = vdupq_n_u8(0u), x3 = vdupq_n_u8(0u);
            for (std::size_t s = 0u; s < src_count; ++s) {
                const uint8_t* sp = srcs[s] + blk + k;
                x0 = veorq_u8(x0, vld1q_u8(sp));
                x1 = veorq_u8(x1, vld1q_u8(sp + 64u));
                x2 = veorq_u8(x2, vld1q_u8(sp + 128u));
                x3 = veorq_u8(x3, vld1q_u8(sp + 192u));
            }
            const uint8x16_t r0 = veorq_u8(vld1q_u8(bp + blk + k),        neon_mul128_tbl(x3, tlo, thi, m0f));
            const uint8x16_t r1 = veorq_u8(vld1q_u8(bp + blk + 64u  + k), x0);
            const uint8x16_t r2 = veorq_u8(vld1q_u8(bp + blk + 128u + k), veorq_u8(x1, x3));
            const uint8x16_t r3 = veorq_u8(vld1q_u8(bp + blk + 192u + k), veorq_u8(x2, x3));
            vst1q_u8(dst + blk + k,        r0);
            vst1q_u8(dst + blk + 64u  + k, r1);
            vst1q_u8(dst + blk + 128u + k, r2);
            vst1q_u8(dst + blk + 192u + k, r3);
        }
    }
}

LYNX_NOINLINE void clay_r6_e2_lincomb_128_neon(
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
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const std::size_t nr = (rows_active > 4u) ? 4u : rows_active;
    auto step_row = [&](const ClayR6E2Coeff cf, uint8x16_t xl, uint8x16_t xh, uint8x16_t xy, uint8x16_t& al, uint8x16_t& ah) noexcept {
        const uint8x16_t p = neon_mul128(xl, cf.c0, m0f);
        al = veorq_u8(al, veorq_u8(p, neon_mul128(xh, cf.c1, m0f)));
        ah = veorq_u8(ah, veorq_u8(p, neon_mul128(xy, cf.c2, m0f)));
    };
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            uint8x16_t a0l = accumulate ? vld1q_u8(dst0 + blk + k)       : vdupq_n_u8(0u);
            uint8x16_t a0h = accumulate ? vld1q_u8(dst0 + blk + 64u + k) : vdupq_n_u8(0u);
            uint8x16_t a1l = (nr >= 2u && accumulate) ? vld1q_u8(dst1 + blk + k)       : vdupq_n_u8(0u);
            uint8x16_t a1h = (nr >= 2u && accumulate) ? vld1q_u8(dst1 + blk + 64u + k) : vdupq_n_u8(0u);
            uint8x16_t a2l = (nr >= 3u && accumulate) ? vld1q_u8(dst2 + blk + k)       : vdupq_n_u8(0u);
            uint8x16_t a2h = (nr >= 3u && accumulate) ? vld1q_u8(dst2 + blk + 64u + k) : vdupq_n_u8(0u);
            uint8x16_t a3l = (nr >= 4u && accumulate) ? vld1q_u8(dst3 + blk + k)       : vdupq_n_u8(0u);
            uint8x16_t a3h = (nr >= 4u && accumulate) ? vld1q_u8(dst3 + blk + 64u + k) : vdupq_n_u8(0u);

            for (std::size_t c = 0u; c < cols; ++c) {
                const ClayR6E2Coeff k0 = row0[c];
                const ClayR6E2Coeff k1 = (nr >= 2u) ? row1[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                const ClayR6E2Coeff k2 = (nr >= 3u) ? row2[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                const ClayR6E2Coeff k3 = (nr >= 4u) ? row3[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                if ((k0.kind | k1.kind | k2.kind | k3.kind) == 0u) continue;
                const uint8x16_t xl = vld1q_u8(srcs[c] + blk + k);
                const uint8x16_t xh = vld1q_u8(srcs[c] + blk + 64u + k);
                const uint8x16_t xy = veorq_u8(xl, xh);
                step_row(k0, xl, xh, xy, a0l, a0h);
                if (nr >= 2u) step_row(k1, xl, xh, xy, a1l, a1h);
                if (nr >= 3u) step_row(k2, xl, xh, xy, a2l, a2h);
                if (nr >= 4u) step_row(k3, xl, xh, xy, a3l, a3h);
            }

            vst1q_u8(dst0 + blk + k,       a0l);
            vst1q_u8(dst0 + blk + 64u + k, a0h);
            if (nr >= 2u) {
                vst1q_u8(dst1 + blk + k,       a1l);
                vst1q_u8(dst1 + blk + 64u + k, a1h);
            }
            if (nr >= 3u) {
                vst1q_u8(dst2 + blk + k,       a2l);
                vst1q_u8(dst2 + blk + 64u + k, a2h);
            }
            if (nr >= 4u) {
                vst1q_u8(dst3 + blk + k,       a3l);
                vst1q_u8(dst3 + blk + 64u + k, a3h);
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_e2_inv_z_peel_neon(
    const uint8_t* rhs,
    const uint8_t* diag0,
    const uint8_t* diag1,
    uint8_t*       dst,
    uint8_t        g0,
    uint8_t        g1,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t tlo = vld1q_u8(lynx_internal::kGf8Tables.lo[inv_a0]);
    const uint8x16_t thi = vld1q_u8(lynx_internal::kGf8Tables.hi[inv_a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            uint8x16_t rl = veorq_u8(vld1q_u8(rhs + blk + k),       neon_mul128(vld1q_u8(diag0 + blk + k),       g0, m0f));
            uint8x16_t rh = veorq_u8(vld1q_u8(rhs + blk + 64u + k), neon_mul128(vld1q_u8(diag0 + blk + 64u + k), g0, m0f));
            if (diag1 != nullptr) {
                rl = veorq_u8(rl, neon_mul128(vld1q_u8(diag1 + blk + k),       g1, m0f));
                rh = veorq_u8(rh, neon_mul128(vld1q_u8(diag1 + blk + 64u + k), g1, m0f));
            }
            const uint8x16_t t = neon_mul128_tbl(rl, tlo, thi, m0f);
            vst1q_u8(dst + blk + k,       veorq_u8(t, rh));
            vst1q_u8(dst + blk + 64u + k, t);
        }
    }
}

LYNX_NOINLINE void clay_r6_e4_inv_u_peel_neon(
    const uint8_t* rhs,
    const uint8_t* diag_f,
    uint8_t*       dst,
    uint8_t        g_pf,
    uint8_t        inv_c0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const uint8x16_t y0 = veorq_u8(vld1q_u8(rhs + blk + k),        neon_mul128(vld1q_u8(diag_f + blk + k),        g_pf, m0f));
            const uint8x16_t y1 = veorq_u8(vld1q_u8(rhs + blk + 64u  + k), neon_mul128(vld1q_u8(diag_f + blk + 64u  + k), g_pf, m0f));
            const uint8x16_t y2 = veorq_u8(vld1q_u8(rhs + blk + 128u + k), neon_mul128(vld1q_u8(diag_f + blk + 128u + k), g_pf, m0f));
            const uint8x16_t y3 = veorq_u8(vld1q_u8(rhs + blk + 192u + k), neon_mul128(vld1q_u8(diag_f + blk + 192u + k), g_pf, m0f));
            const uint8x16_t t0 = neon_mul128(y0, inv_c0, m0f);
            vst1q_u8(dst + blk + k,        y1);
            vst1q_u8(dst + blk + 64u  + k, veorq_u8(y2, t0));
            vst1q_u8(dst + blk + 128u + k, veorq_u8(y3, t0));
            vst1q_u8(dst + blk + 192u + k, t0);
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_couple_tz_neon(
    const uint8_t* sa,
    const uint8_t* sb,
    uint8_t*       da,
    uint8_t*       db,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t tlo = vld1q_u8(lynx_internal::kGf8Tables.lo[a0]);
    const uint8x16_t thi = vld1q_u8(lynx_internal::kGf8Tables.hi[a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const uint8x16_t al = vld1q_u8(sa + blk + k);
            const uint8x16_t ah = vld1q_u8(sa + blk + 64u + k);
            const uint8x16_t bl = vld1q_u8(sb + blk + k);
            const uint8x16_t bh = vld1q_u8(sb + blk + 64u + k);
            const uint8x16_t dl = veorq_u8(al, bl);
            const uint8x16_t dh = veorq_u8(ah, bh);
            const uint8x16_t tl = neon_mul128_tbl(dh, tlo, thi, m0f);
            const uint8x16_t th = veorq_u8(dl, dh);
            vst1q_u8(da + blk + k,       veorq_u8(al, tl));
            vst1q_u8(da + blk + 64u + k, veorq_u8(ah, th));
            if (db != nullptr) {
                vst1q_u8(db + blk + k,       veorq_u8(bl, tl));
                vst1q_u8(db + blk + 64u + k, veorq_u8(bh, th));
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_mixed_tz_neon(
    const uint8_t* d_known,
    const uint8_t* b_par_known,
    uint8_t*       a_par_out,
    uint8_t*       b_dat_out,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_par*/) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t tlo = vld1q_u8(lynx_internal::kGf8Tables.lo[inv_a0]);
    const uint8x16_t thi = vld1q_u8(lynx_internal::kGf8Tables.hi[inv_a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const uint8x16_t dl  = (d_known != nullptr) ? vld1q_u8(d_known + blk + k)       : vdupq_n_u8(0u);
            const uint8x16_t dh  = (d_known != nullptr) ? vld1q_u8(d_known + blk + 64u + k) : vdupq_n_u8(0u);
            const uint8x16_t bl  = vld1q_u8(b_par_known + blk + k);
            const uint8x16_t bh  = vld1q_u8(b_par_known + blk + 64u + k);
            const uint8x16_t ul  = veorq_u8(bl, dl);
            const uint8x16_t uh  = veorq_u8(bh, dh);
            const uint8x16_t apl = veorq_u8(dl, uh);
            const uint8x16_t aph = veorq_u8(dh, neon_mul128_tbl(veorq_u8(ul, uh), tlo, thi, m0f));
            vst1q_u8(a_par_out + blk + k,       apl);
            vst1q_u8(a_par_out + blk + 64u + k, aph);
            if (b_dat_out != nullptr) {
                vst1q_u8(b_dat_out + blk + k,       veorq_u8(ul, apl));
                vst1q_u8(b_dat_out + blk + 64u + k, veorq_u8(uh, aph));
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_offdiag_tz_neon(
    const uint8_t* c_known,
    const uint8_t* u_peer,
    uint8_t*       dst,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t tlo = vld1q_u8(lynx_internal::kGf8Tables.lo[inv_a0]);
    const uint8x16_t thi = vld1q_u8(lynx_internal::kGf8Tables.hi[inv_a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const uint8x16_t pl = (u_peer != nullptr) ? vld1q_u8(u_peer + blk + k)       : vdupq_n_u8(0u);
            const uint8x16_t ph = (u_peer != nullptr) ? vld1q_u8(u_peer + blk + 64u + k) : vdupq_n_u8(0u);
            const uint8x16_t dl = veorq_u8(vld1q_u8(c_known + blk + k),       pl);
            const uint8x16_t dh = veorq_u8(vld1q_u8(c_known + blk + 64u + k), ph);
            const uint8x16_t t  = neon_mul128_tbl(dl, tlo, thi, m0f);
            vst1q_u8(dst + blk + k,       neon_xor3(pl, t, dh));
            vst1q_u8(dst + blk + 64u + k, veorq_u8(ph, t));
        }
    }
}

LYNX_NOINLINE void clay_r6_copy_stream_neon(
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

#if defined(LYNX_ARM_SHA3_LEAF)
} // namespace arm_sha3
#endif
} // namespace lynx_clay_r6

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__) && defined(LYNX_ARM_SHA3_LEAF)
#pragma clang attribute pop
#endif
#endif
