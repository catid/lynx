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

#include <arm_neon.h>
#include <cstring>

namespace lynx_clay_r6 {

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

} // namespace

namespace {

LYNX_NOINLINE void neon_xorsym_canon_pair(
    const uint8_t* const srcs[10],
    uint8_t*             out_u,
    uint8_t*             out_v,
    std::size_t          bytes,
    uint8_t              c0,
    uint8_t              c1,
    uint8_t              c2,
    uint8_t              c3,
    uint8_t              c4,
    uint8_t              clam,
    uint32_t             pick_idx) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    std::size_t i = 0u;
    if (bytes >= 16u) {
        const uint8x16_t lo0 = vld1q_u8(lynx_internal::kGf8Tables.lo[c0]),   hi0 = vld1q_u8(lynx_internal::kGf8Tables.hi[c0]);
        const uint8x16_t lo1 = vld1q_u8(lynx_internal::kGf8Tables.lo[c1]),   hi1 = vld1q_u8(lynx_internal::kGf8Tables.hi[c1]);
        const uint8x16_t lo2 = vld1q_u8(lynx_internal::kGf8Tables.lo[c2]),   hi2 = vld1q_u8(lynx_internal::kGf8Tables.hi[c2]);
        const uint8x16_t lol = vld1q_u8(lynx_internal::kGf8Tables.lo[clam]), hil = vld1q_u8(lynx_internal::kGf8Tables.hi[clam]);

        for (; i + 16u <= bytes; i += 16u) {
            const uint8x16_t y0 = vld1q_u8(srcs[1] + i);
            const uint8x16_t s0 = veorq_u8(vld1q_u8(srcs[0] + i), y0);
            const uint8x16_t y1 = vld1q_u8(srcs[3] + i);
            const uint8x16_t s1 = veorq_u8(vld1q_u8(srcs[2] + i), y1);
            const uint8x16_t y2 = vld1q_u8(srcs[5] + i);
            const uint8x16_t s2 = veorq_u8(vld1q_u8(srcs[4] + i), y2);
            const uint8x16_t y3 = vld1q_u8(srcs[7] + i);
            const uint8x16_t s3 = veorq_u8(vld1q_u8(srcs[6] + i), y3);

            const uint8x16_t Y  = veorq_u8(veorq_u8(y0, y1), veorq_u8(y2, y3));
            const uint8x16_t W  = veorq_u8(veorq_u8(s0, s1), veorq_u8(s2, s3));
            const uint8x16_t yp = (pick_idx == 1u) ? y1 : ((pick_idx == 2u) ? y2 : y3);
            const uint8x16_t sp = (pick_idx == 1u) ? s1 : ((pick_idx == 2u) ? s2 : s3);

            uint8x16_t acc = veorq_u8(neon_mul128_tbl(s0, lo0, hi0, m0f), neon_mul128_tbl(s1, lo1, hi1, m0f));
            acc = veorq_u8(acc, veorq_u8(neon_mul128_tbl(s2, lo2, hi2, m0f), neon_mul128_tbl(s3, vld1q_u8(lynx_internal::kGf8Tables.lo[c3]), vld1q_u8(lynx_internal::kGf8Tables.hi[c3]), m0f)));

            const uint8x16_t y4 = vld1q_u8(srcs[9] + i);
            const uint8x16_t s4 = veorq_u8(vld1q_u8(srcs[8] + i), y4);
            acc = veorq_u8(acc, veorq_u8(neon_mul128_tbl(s4, vld1q_u8(lynx_internal::kGf8Tables.lo[c4]), vld1q_u8(lynx_internal::kGf8Tables.hi[c4]), m0f), neon_mul128_tbl(Y, lol, hil, m0f)));
            const uint8x16_t u = veorq_u8(acc, veorq_u8(y0, veorq_u8(y4, yp)));
            const uint8x16_t v = veorq_u8(u, veorq_u8(neon_mul128_tbl(W, lol, hil, m0f), veorq_u8(s0, veorq_u8(s4, sp))));
            vst1q_u8(out_u + i, u);
            vst1q_u8(out_v + i, v);
        }
    }
    for (; i < bytes; ++i) {
        const uint8_t y0 = srcs[1][i], s0 = static_cast<uint8_t>(srcs[0][i] ^ y0);
        const uint8_t y1 = srcs[3][i], s1 = static_cast<uint8_t>(srcs[2][i] ^ y1);
        const uint8_t y2 = srcs[5][i], s2 = static_cast<uint8_t>(srcs[4][i] ^ y2);
        const uint8_t y3 = srcs[7][i], s3 = static_cast<uint8_t>(srcs[6][i] ^ y3);
        const uint8_t y4 = srcs[9][i], s4 = static_cast<uint8_t>(srcs[8][i] ^ y4);
        const uint8_t Y  = static_cast<uint8_t>(y0 ^ y1 ^ y2 ^ y3);
        const uint8_t W  = static_cast<uint8_t>(s0 ^ s1 ^ s2 ^ s3);
        const uint8_t yp = (pick_idx == 1u) ? y1 : ((pick_idx == 2u) ? y2 : y3);
        const uint8_t sp = (pick_idx == 1u) ? s1 : ((pick_idx == 2u) ? s2 : s3);
        const uint8_t u  = static_cast<uint8_t>(
            neon_mul_b(c0, s0) ^ neon_mul_b(c1, s1) ^ neon_mul_b(c2, s2) ^
            neon_mul_b(c3, s3) ^ neon_mul_b(c4, s4) ^ neon_mul_b(clam, Y) ^ y0 ^ y4 ^ yp);
        out_u[i] = u;
        out_v[i] = static_cast<uint8_t>(u ^ neon_mul_b(clam, W) ^ s0 ^ s4 ^ sp);
    }
}

} // namespace

LYNX_NOINLINE void clay_r6_xorsym_20mul_10to6_neon(
    const uint8_t* const srcs[10],
    uint8_t* const       dsts[6],
    std::size_t          bytes,
    bool                 /*stream_out*/) noexcept {
    neon_xorsym_canon_pair(srcs, dsts[0], dsts[1], bytes, 129u, 175u, 210u, 254u, 3u, 22u,  1u);
    neon_xorsym_canon_pair(srcs, dsts[2], dsts[3], bytes, 191u,  98u,   6u, 223u, 5u, 104u, 2u);
    neon_xorsym_canon_pair(srcs, dsts[4], dsts[5], bytes, 191u,  76u,  85u, 160u, 7u, 126u, 3u);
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
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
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
        uint8x16_t as = veorq_u8(neon_mul128(s0, a0, m0f), neon_mul128(s1, a1, m0f));
        as = veorq_u8(as, veorq_u8(neon_mul128(s2, a2, m0f), neon_mul128(s3, a3, m0f)));
        as = veorq_u8(as, neon_mul128(s4, a4, m0f));
        uint8x16_t u = veorq_u8(as, veorq_u8(neon_mul128(Y, lam, m0f), veorq_u8(y0, veorq_u8(y3, y4))));
        uint8x16_t v = veorq_u8(u,  veorq_u8(neon_mul128(W, lam, m0f), veorq_u8(s0, veorq_u8(s3, s4))));
        if (accumulate) {
            u = veorq_u8(u, vld1q_u8(out_u + i));
            v = veorq_u8(v, vld1q_u8(out_v + i));
        }
        vst1q_u8(out_u + i, u);
        vst1q_u8(out_v + i, v);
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
            if (k0 != 0u) {
                const uint8x16_t lo0 = vld1q_u8(lynx_internal::kGf8Tables.lo[k0]);
                const uint8x16_t hi0 = vld1q_u8(lynx_internal::kGf8Tables.hi[k0]);
                r00 = veorq_u8(r00, neon_mul128_tbl(x0, lo0, hi0, m0f));
                r01 = veorq_u8(r01, neon_mul128_tbl(x1, lo0, hi0, m0f));
            }
            if (rows_active >= 2u && k1 != 0u) {
                const uint8x16_t lo1 = vld1q_u8(lynx_internal::kGf8Tables.lo[k1]);
                const uint8x16_t hi1 = vld1q_u8(lynx_internal::kGf8Tables.hi[k1]);
                r10 = veorq_u8(r10, neon_mul128_tbl(x0, lo1, hi1, m0f));
                r11 = veorq_u8(r11, neon_mul128_tbl(x1, lo1, hi1, m0f));
            }
            if (rows_active >= 3u && k2 != 0u) {
                const uint8x16_t lo2 = vld1q_u8(lynx_internal::kGf8Tables.lo[k2]);
                const uint8x16_t hi2 = vld1q_u8(lynx_internal::kGf8Tables.hi[k2]);
                r20 = veorq_u8(r20, neon_mul128_tbl(x0, lo2, hi2, m0f));
                r21 = veorq_u8(r21, neon_mul128_tbl(x1, lo2, hi2, m0f));
            }
        }
        vst1q_u8(dst0 + i, r00); vst1q_u8(dst0 + i + 16u, r01);
        if (rows_active >= 2u) { vst1q_u8(dst1 + i, r10); vst1q_u8(dst1 + i + 16u, r11); }
        if (rows_active >= 3u) { vst1q_u8(dst2 + i, r20); vst1q_u8(dst2 + i + 16u, r21); }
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
            vst1q_u8(dst + blk + k,       veorq_u8(pl, veorq_u8(t, dh)));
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

} // namespace lynx_clay_r6
