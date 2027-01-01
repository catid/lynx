#if defined(__aarch64__) || defined(_M_ARM64)
/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_neon.cpp — Isolated ARM64 NEON Clay Coupled-Pair Kernels.
 * Uses strictly ARMv8.0-A AdvSIMD (vqtbl1q_u8, veorq_u8, vaddq_u8, vshrq_n_s8);
 * zero unguarded ARMv8.2+ EOR3/SHA3/SVE instructions.
 */

#if defined(LYNX_SVE2)
#include "../../lynx_sve2.hpp"
#endif
#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include "kernels/neon_xor.hpp"
#include <cstring>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__) && defined(LYNX_ARM_SHA3_LEAF)
#pragma clang attribute push(__attribute__((target("sha3"))), apply_to=function)
#endif

namespace lynx_clay {
#if defined(LYNX_ARM_SHA3_LEAF)
namespace arm_sha3 {
#endif

namespace {

#if defined(__GNUC__) || defined(__clang__)
#if defined(__clang__)
#define LYNX_CLAY_LAMBDA_TAIL __attribute__((always_inline)) noexcept
#elif defined(__GNUC__)
#define LYNX_CLAY_LAMBDA_TAIL noexcept __attribute__((always_inline))
#else
#define LYNX_CLAY_LAMBDA_TAIL noexcept
#endif
#define LYNX_CLAY_FORCEINLINE __attribute__((always_inline)) inline
#define LYNX_CLAY_NEON_FENCE(P) __asm__ volatile("" : "+r"(P))
#else
#define LYNX_CLAY_LAMBDA_TAIL noexcept
#define LYNX_CLAY_FORCEINLINE inline
#define LYNX_CLAY_NEON_FENCE(P) ((void)0)
#endif

LYNX_CLAY_FORCEINLINE uint8_t neon_gf8_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

LYNX_CLAY_FORCEINLINE uint8_t neon_xtime_byte(uint8_t x) noexcept {
    const uint8_t hi = static_cast<uint8_t>((x & 0x80u) ? 0x1Du : 0x00u);
    return static_cast<uint8_t>((x << 1u) ^ hi);
}

LYNX_CLAY_FORCEINLINE uint8x16_t neon_xtime_vec(uint8x16_t d, uint8x16_t poly) noexcept {
    const uint8x16_t sh  = vaddq_u8(d, d);
    const uint8x16_t msk = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(d), 7));
    return veorq_u8(sh, vandq_u8(msk, poly));
}

LYNX_CLAY_FORCEINLINE uint8x16_t neon_load_lo(uint8_t c) noexcept {
    return vld1q_u8(lynx_internal::kGf8Tables.lo[c]);
}

LYNX_CLAY_FORCEINLINE uint8x16_t neon_load_hi(uint8_t c) noexcept {
    return vld1q_u8(lynx_internal::kGf8Tables.hi[c]);
}

LYNX_CLAY_FORCEINLINE uint8x16_t neon_mul_vec(
    uint8x16_t x,
    uint8x16_t lo_tbl,
    uint8x16_t hi_tbl,
    uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo = vandq_u8(x, mask_0f);
    const uint8x16_t hi = vshrq_n_u8(x, 4);
    return veorq_u8(vqtbl1q_u8(lo_tbl, lo), vqtbl1q_u8(hi_tbl, hi));
}

inline void neon_scale_one(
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
        const uint8x16_t poly = vdupq_n_u8(0x1Du);
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const uint8x16_t vx = vld1q_u8(src + i);
            vst1q_u8(out + i, neon_xtime_vec(vx, poly));
        }
        for (; i < bytes; ++i) {
            out[i] = neon_xtime_byte(src[i]);
        }
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
#if defined(LYNX_SVE2)
    if (bytes >= 256 && lynx_sve2::available())
        return lynx_sve2::multiply(out, src, bytes, lynx_internal::kGf8Tables.lo[c],
                                   lynx_internal::kGf8Tables.hi[c], false);
#endif
    const uint8x16_t lo_tbl  = neon_load_lo(c);
    const uint8x16_t hi_tbl  = neon_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const uint8x16_t vx = vld1q_u8(src + i);
        vst1q_u8(out + i, neon_mul_vec(vx, lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < bytes; ++i) {
        out[i] = neon_gf8_byte(c, src[i]);
    }
}

} // namespace

LYNX_NOINLINE void clay_couple_pair_neon(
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
            const uint8x16_t va = vld1q_u8(a + i);
            const uint8x16_t vb = vld1q_u8(b + i);
            vst1q_u8(out_a + i, va);
            vst1q_u8(out_b + i, vb);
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
            const uint8x16_t va = vld1q_u8(a + i);
            const uint8x16_t vb = vld1q_u8(b + i);
            vst1q_u8(out_a + i, vb);
            vst1q_u8(out_b + i, va);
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
        const uint8x16_t poly = vdupq_n_u8(0x1Du);
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const uint8x16_t va = vld1q_u8(a + i);
            const uint8x16_t vb = vld1q_u8(b + i);
            const uint8x16_t u  = neon_xtime_vec(veorq_u8(va, vb), poly);
            vst1q_u8(out_a + i, veorq_u8(va, u));
            vst1q_u8(out_b + i, veorq_u8(vb, u));
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = neon_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out_a[i] = static_cast<uint8_t>(va ^ u);
            out_b[i] = static_cast<uint8_t>(vb ^ u);
        }
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_tbl  = neon_load_lo(c);
    const uint8x16_t hi_tbl  = neon_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const uint8x16_t va = vld1q_u8(a + i);
        const uint8x16_t vb = vld1q_u8(b + i);
        const uint8x16_t u  = neon_mul_vec(veorq_u8(va, vb), lo_tbl, hi_tbl, mask_0f);
        vst1q_u8(out_a + i, veorq_u8(va, u));
        vst1q_u8(out_b + i, veorq_u8(vb, u));
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = neon_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out_a[i] = static_cast<uint8_t>(va ^ u);
        out_b[i] = static_cast<uint8_t>(vb ^ u);
    }
}

LYNX_NOINLINE void clay_couple_one_neon(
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
        const uint8x16_t poly = vdupq_n_u8(0x1Du);
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const uint8x16_t va = vld1q_u8(a + i);
            const uint8x16_t vb = vld1q_u8(b + i);
            const uint8x16_t u  = neon_xtime_vec(veorq_u8(va, vb), poly);
            vst1q_u8(out + i, veorq_u8(va, u));
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = neon_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out[i] = static_cast<uint8_t>(va ^ u);
        }
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_tbl  = neon_load_lo(c);
    const uint8x16_t hi_tbl  = neon_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const uint8x16_t va = vld1q_u8(a + i);
        const uint8x16_t vb = vld1q_u8(b + i);
        const uint8x16_t u  = neon_mul_vec(veorq_u8(va, vb), lo_tbl, hi_tbl, mask_0f);
        vst1q_u8(out + i, veorq_u8(va, u));
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = neon_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out[i] = static_cast<uint8_t>(va ^ u);
    }
}

LYNX_NOINLINE void clay_lincomb2_neon(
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
        neon_scale_one(out, src1, c1, bytes);
        return;
    }
    if (c1 == 0u) {
        neon_scale_one(out, src0, c0, bytes);
        return;
    }
    if (c0 == 1u && c1 == 1u) {
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const uint8x16_t v0 = vld1q_u8(src0 + i);
            const uint8x16_t v1 = vld1q_u8(src1 + i);
            vst1q_u8(out + i, veorq_u8(v0, v1));
        }
        for (; i < bytes; ++i) {
            out[i] = static_cast<uint8_t>(src0[i] ^ src1[i]);
        }
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo0     = neon_load_lo(c0);
    const uint8x16_t hi0     = neon_load_hi(c0);
    const uint8x16_t lo1     = neon_load_lo(c1);
    const uint8x16_t hi1     = neon_load_hi(c1);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const uint8x16_t x0 = vld1q_u8(src0 + i);
        const uint8x16_t x1 = vld1q_u8(src1 + i);
        const uint8x16_t p0 = neon_mul_vec(x0, lo0, hi0, mask_0f);
        const uint8x16_t p1 = neon_mul_vec(x1, lo1, hi1, mask_0f);
        vst1q_u8(out + i, veorq_u8(p0, p1));
    }
    for (; i < bytes; ++i) {
        const uint8_t x0 = src0[i];
        const uint8_t x1 = src1[i];
        out[i] = static_cast<uint8_t>(neon_gf8_byte(c0, x0) ^ neon_gf8_byte(c1, x1));
    }
}

namespace {

LYNX_CLAY_FORCEINLINE uint8x16_t neon_muladd_nibs(
    uint8x16_t acc,
    uint8x16_t x,
    uint8x16_t x_lo,
    uint8x16_t x_hi,
    uint8_t    w) noexcept {
    if (w == 0u) {
        return acc;
    }
    if (w == 1u) {
        return veorq_u8(acc, x);
    }
    return neon_xor3(acc, vqtbl1q_u8(neon_load_lo(w), x_lo),
                          vqtbl1q_u8(neon_load_hi(w), x_hi));
}

inline uint8_t neon_gf_inv(uint8_t x) noexcept {
    if (x <= 1u) return x;
    const uint8_t x2   = neon_gf8_byte(x, x);
    const uint8_t x4   = neon_gf8_byte(x2, x2);
    const uint8_t x8   = neon_gf8_byte(x4, x4);
    const uint8_t x16  = neon_gf8_byte(x8, x8);
    const uint8_t x32  = neon_gf8_byte(x16, x16);
    const uint8_t x64  = neon_gf8_byte(x32, x32);
    const uint8_t x128 = neon_gf8_byte(x64, x64);
    return neon_gf8_byte(x2, neon_gf8_byte(x4, neon_gf8_byte(x8, neon_gf8_byte(x16, neon_gf8_byte(x32, neon_gf8_byte(x64, x128))))));
}

inline bool neon_is_xor_conv1(const uint8_t h[4][4]) noexcept {
    return (h[0][0] == h[1][1] && h[0][0] == h[2][2] && h[0][0] == h[3][3]) &&
           (h[0][1] == h[1][0] && h[0][1] == h[2][3] && h[0][1] == h[3][2]) &&
           (h[0][2] == h[2][0] && h[0][2] == h[1][3] && h[0][2] == h[3][1]) &&
           (h[0][3] == h[3][0] && h[0][3] == h[1][2] && h[0][3] == h[2][1]) &&
           (static_cast<uint8_t>(h[0][0] ^ h[0][1] ^ h[0][2] ^ h[0][3]) == 1u);
}

inline bool neon_is_col_scaled_xorconv1(
    const uint8_t h[4][4],
    uint8_t       out_v[4],
    uint8_t       out_d[4]) noexcept {
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (h[r][j] == 0u) return false;
        }
    }
    const uint8_t inv_h00 = neon_gf_inv(h[0][0]);
    const uint8_t dr[4] = {
        1u,
        neon_gf8_byte(h[1][1], inv_h00),
        neon_gf8_byte(h[2][2], inv_h00),
        neon_gf8_byte(h[3][3], inv_h00)
    };
    const uint8_t d0 = static_cast<uint8_t>(
        h[0][0] ^ neon_gf8_byte(h[0][1], neon_gf_inv(dr[1])) ^
        neon_gf8_byte(h[0][2], neon_gf_inv(dr[2])) ^ neon_gf8_byte(h[0][3], neon_gf_inv(dr[3])));
    if (d0 == 0u) return false;
    for (uint32_t j = 0u; j < 4u; ++j) {
        out_d[j] = neon_gf8_byte(d0, dr[j]);
        out_v[j] = neon_gf8_byte(h[0][j], neon_gf_inv(out_d[j]));
    }
    if (static_cast<uint8_t>(out_v[0] ^ out_v[1] ^ out_v[2] ^ out_v[3]) != 1u) return false;
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (neon_gf8_byte(out_v[r ^ j], out_d[j]) != h[r][j]) return false;
        }
    }
    return true;
}

LYNX_CLAY_FORCEINLINE void neon_couple_pair_vecs(
    uint8x16_t va, uint8x16_t vb, uint8_t c,
    uint8x16_t poly, uint8x16_t lo_c, uint8x16_t hi_c, uint8x16_t mask_0f,
    uint8x16_t& oa, uint8x16_t& ob) noexcept {
    const uint8x16_t d = veorq_u8(va, vb);
    const uint8x16_t t = (c == 0x02u) ? neon_xtime_vec(d, poly) : neon_mul_vec(d, lo_c, hi_c, mask_0f);
    oa = veorq_u8(va, t);
    ob = veorq_u8(vb, t);
#if defined(__clang__)
    __asm__ volatile("" : "+w"(oa), "+w"(ob));
#endif
}

LYNX_CLAY_FORCEINLINE void neon_project5_plane(
    uint8_t* bp_u, std::size_t len, std::size_t i, bool accum,
    uint8x16_t x0, uint8x16_t x1, uint8x16_t x2, uint8x16_t x3,
    uint8x16_t lo_B, uint8x16_t hi_B,
    uint8x16_t lo_C, uint8x16_t hi_C,
    uint8x16_t lo_D, uint8x16_t hi_D,
    uint8x16_t mask_0f) noexcept {
    const uint8x16_t u  = veorq_u8(x1, x3);
    const uint8x16_t v  = veorq_u8(x2, x3);
    const uint8x16_t s  = veorq_u8(veorq_u8(x0, x2), u);
    const uint8x16_t sl = vandq_u8(s, mask_0f);
    const uint8x16_t sh = vshrq_n_u8(s, 4);
    const uint8x16_t p  = veorq_u8(vqtbl1q_u8(lo_B, sl), vqtbl1q_u8(hi_B, sh));
    const uint8x16_t q  = veorq_u8(vqtbl1q_u8(lo_C, sl), vqtbl1q_u8(hi_C, sh));
    const uint8x16_t ds = veorq_u8(vqtbl1q_u8(lo_D, sl), vqtbl1q_u8(hi_D, sh));
    const uint8x16_t bv = neon_mul_vec(v, lo_B, hi_B, mask_0f);
    const uint8x16_t cu = neon_mul_vec(u, lo_C, hi_C, mask_0f);
    const uint8x16_t w  = veorq_u8(veorq_u8(bv, cu), ds);
    uint8x16_t y0 = veorq_u8(x0, veorq_u8(veorq_u8(p, q), w));
    uint8x16_t y1 = neon_xor3(x1, p, w);
    uint8x16_t y2 = neon_xor3(x2, q, w);
    uint8x16_t y3 = veorq_u8(x3, w);
    if (accum) {
        y0 = veorq_u8(y0, vld1q_u8(bp_u + 0u * len + i));
        y1 = veorq_u8(y1, vld1q_u8(bp_u + 1u * len + i));
        y2 = veorq_u8(y2, vld1q_u8(bp_u + 2u * len + i));
        y3 = veorq_u8(y3, vld1q_u8(bp_u + 3u * len + i));
    }
    vst1q_u8(bp_u + 0u * len + i, y0);
    vst1q_u8(bp_u + 1u * len + i, y1);
    vst1q_u8(bp_u + 2u * len + i, y2);
    vst1q_u8(bp_u + 3u * len + i, y3);
}

LYNX_CLAY_FORCEINLINE uint8x16_t neon_muladd_nibs_tbl(
    uint8x16_t acc,
    uint8x16_t x,
    uint8x16_t x_lo,
    uint8x16_t x_hi,
    uint8_t    c,
    const lynx_internal::Gf8NibbleTables* tbl) noexcept {
    if (c == 0u) return acc;
    if (c == 1u) return veorq_u8(acc, x);
    LYNX_CLAY_NEON_FENCE(tbl);
    uint8x16_t res = neon_xor3(acc, vqtbl1q_u8(vld1q_u8(tbl->lo[c]), x_lo),
                                    vqtbl1q_u8(vld1q_u8(tbl->hi[c]), x_hi));
#if defined(__clang__)
    __asm__ volatile("" : "+w"(res));
#endif
    return res;
}

// Work on one output plane at a time. Its four rows stay in L1 while
// each column reuses the same eight tables over the entire strip.
// Off-diagonal entries couple the two source planes before projection.
LYNX_NOINLINE void neon_plane_rc4_strip(
    uint8_t* dst, std::size_t len, bool accum, uint32_t u,
    const uint8_t* const (*in)[4], const uint8_t h[4][4], uint8_t c,
    const lynx_internal::Gf8NibbleTables* tbl) noexcept {
    const uint8x16_t mask = vdupq_n_u8(15);
    const uint8x16_t lc = neon_load_lo(c), hc = neon_load_hi(c);
    const std::size_t end = len & ~std::size_t{15};
    for (std::size_t base = 0; base < end;) {
        const std::size_t stop = end - base > 2048 ? base + 2048 : end;
        for (uint32_t j = 0; j < 4; j += 2) {
            // Pair the diagonal with its neighbour first.
            const uint32_t left = u ^ j, right = left ^ 1u;
            const uint8_t* a = in[u][left];
            const uint8_t* b = in[u][right];
            const uint8_t* at = in[left][u];
            const uint8_t* bt = in[right][u];
            const uint8x16_t xl0 = vld1q_u8(tbl->lo[h[0][left]]), xh0 = vld1q_u8(tbl->hi[h[0][left]]);
            const uint8x16_t xl1 = vld1q_u8(tbl->lo[h[1][left]]), xh1 = vld1q_u8(tbl->hi[h[1][left]]);
            const uint8x16_t xl2 = vld1q_u8(tbl->lo[h[2][left]]), xh2 = vld1q_u8(tbl->hi[h[2][left]]);
            const uint8x16_t xl3 = vld1q_u8(tbl->lo[h[3][left]]), xh3 = vld1q_u8(tbl->hi[h[3][left]]);
            const uint8x16_t yl0 = vld1q_u8(tbl->lo[h[0][right]]), yh0 = vld1q_u8(tbl->hi[h[0][right]]);
            const uint8x16_t yl1 = vld1q_u8(tbl->lo[h[1][right]]), yh1 = vld1q_u8(tbl->hi[h[1][right]]);
            const uint8x16_t yl2 = vld1q_u8(tbl->lo[h[2][right]]), yh2 = vld1q_u8(tbl->hi[h[2][right]]);
            const uint8x16_t yl3 = vld1q_u8(tbl->lo[h[3][right]]), yh3 = vld1q_u8(tbl->hi[h[3][right]]);
            auto pair = [&]<bool diagonal, bool update>() LYNX_CLAY_LAMBDA_TAIL {
                auto project = [&](std::size_t i) LYNX_CLAY_LAMBDA_TAIL {
                    auto couple = [&](const uint8_t* s, const uint8_t* t) LYNX_CLAY_LAMBDA_TAIL {
                        const uint8x16_t x = vld1q_u8(s + i);
                        const uint8x16_t d = veorq_u8(x, vld1q_u8(t + i));
                        return veorq_u8(x, neon_mul_vec(d, lc, hc, mask));
                    };
                    const uint8x16_t x = diagonal ? vld1q_u8(a + i) : couple(a, at);
                    const uint8x16_t y = couple(b, bt);
                    const uint8x16_t xl = vandq_u8(x, mask), xh = vshrq_n_u8(x, 4);
                    const uint8x16_t yl = vandq_u8(y, mask), yh = vshrq_n_u8(y, 4);
                    auto write = [&](uint8_t* p, uint8x16_t l, uint8x16_t r,
                                     uint8x16_t v, uint8x16_t w) LYNX_CLAY_LAMBDA_TAIL {
                        const uint8x16_t z = update ? vld1q_u8(p) : vdupq_n_u8(0);
                        uint8x16_t d = neon_xor3(z, vqtbl1q_u8(l, xl), vqtbl1q_u8(r, xh));
#if defined(LYNX_ARM_SHA3_LEAF) && defined(__GNUC__)
                        // Finish the first ternary XOR before keeping more lookup results live.
                        __asm__ volatile("" : "+w"(d));
#endif
                        vst1q_u8(p, neon_xor3(d, vqtbl1q_u8(v, yl), vqtbl1q_u8(w, yh)));
                    };
                    write(dst + 0 * len + i, xl0, xh0, yl0, yh0);
                    write(dst + 1 * len + i, xl1, xh1, yl1, yh1);
                    write(dst + 2 * len + i, xl2, xh2, yl2, yh2);
                    write(dst + 3 * len + i, xl3, xh3, yl3, yh3);
                };
                std::size_t i = base;
                for (; stop - i >= 32; i += 32) {
                    project(i);
                    project(i + 16);
                }
                if (i < stop) project(i);
            };
            if (j != 0) pair.template operator()<false, true>();
            else if (accum) pair.template operator()<true, true>();
            else pair.template operator()<true, false>();
        }
        base = stop;
    }
}

LYNX_CLAY_FORCEINLINE void neon_plane_rc4_col(
    uint8x16_t& a0, uint8x16_t& a1, uint8x16_t& a2, uint8x16_t& a3,
    uint8x16_t vx, uint32_t j,
    const uint8_t h_grp[4][4], uint8x16_t mask_0f,
    const lynx_internal::Gf8NibbleTables* tbl) noexcept {
    const uint8x16_t x_lo = vandq_u8(vx, mask_0f);
    const uint8x16_t x_hi = vshrq_n_u8(vx, 4);
    a0 = neon_muladd_nibs_tbl(a0, vx, x_lo, x_hi, h_grp[0][j], tbl);
    a1 = neon_muladd_nibs_tbl(a1, vx, x_lo, x_hi, h_grp[1][j], tbl);
    a2 = neon_muladd_nibs_tbl(a2, vx, x_lo, x_hi, h_grp[2][j], tbl);
    a3 = neon_muladd_nibs_tbl(a3, vx, x_lo, x_hi, h_grp[3][j], tbl);
}

LYNX_CLAY_FORCEINLINE void neon_plane_rc4(
    uint8_t* bp_u, std::size_t len, std::size_t i, bool accum,
    uint8x16_t v0, uint8x16_t v1, uint8x16_t v2, uint8x16_t v3,
    const uint8_t h_grp[4][4], uint8x16_t zero, uint8x16_t mask_0f,
    const lynx_internal::Gf8NibbleTables* tbl) noexcept {
    uint8x16_t a0 = accum ? vld1q_u8(bp_u + 0u * len + i) : zero;
    uint8x16_t a1 = accum ? vld1q_u8(bp_u + 1u * len + i) : zero;
    uint8x16_t a2 = accum ? vld1q_u8(bp_u + 2u * len + i) : zero;
    uint8x16_t a3 = accum ? vld1q_u8(bp_u + 3u * len + i) : zero;
    neon_plane_rc4_col(a0, a1, a2, a3, v0, 0u, h_grp, mask_0f, tbl);
    neon_plane_rc4_col(a0, a1, a2, a3, v1, 1u, h_grp, mask_0f, tbl);
    neon_plane_rc4_col(a0, a1, a2, a3, v2, 2u, h_grp, mask_0f, tbl);
    neon_plane_rc4_col(a0, a1, a2, a3, v3, 3u, h_grp, mask_0f, tbl);
    vst1q_u8(bp_u + 0u * len + i, a0);
    vst1q_u8(bp_u + 1u * len + i, a1);
    vst1q_u8(bp_u + 2u * len + i, a2);
    vst1q_u8(bp_u + 3u * len + i, a3);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize", "no-tree-slp-vectorize")))
#endif
LYNX_NOINLINE void neon_encode_group_q4_scalar_tail(
    const ClayEncodeGroupQ4Args* args,
    const uint8_t* const         in_p[4][4],
    uint8_t* const               bp_u[4],
    std::size_t                  i,
    std::size_t                  len,
    uint32_t                     real_cnt,
    bool                         accum,
    uint8_t                      c) noexcept {
    for (; i < len; ++i) {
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
                acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ neon_gf8_byte(args->h_grp[r][u], x));
            }
        }
        for (uint32_t u = 1u; u < 4u; ++u) {
            for (uint32_t j = 0u; j < u; ++j) {
                if (j >= real_cnt) continue;
                const uint8_t x = in_p[u][j][i];
                if (u < real_cnt) {
                    const uint8_t y  = in_p[j][u][i];
                    const uint8_t t  = neon_gf8_byte(c, static_cast<uint8_t>(x ^ y));
                    const uint8_t b1 = static_cast<uint8_t>(x ^ t);
                    const uint8_t b2 = static_cast<uint8_t>(y ^ t);
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ neon_gf8_byte(args->h_grp[r][j], b1));
                        acc[j][r] = static_cast<uint8_t>(acc[j][r] ^ neon_gf8_byte(args->h_grp[r][u], b2));
                    }
                } else {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ neon_gf8_byte(args->h_grp_c1[r][j], x));
                        acc[j][r] = static_cast<uint8_t>(acc[j][r] ^ neon_gf8_byte(args->h_grp_c[r][u], x));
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

LYNX_NOINLINE std::size_t neon_encode_group_q4_simd_fiber(
    const ClayEncodeGroupQ4Args*          args,
    const uint8_t* const                  (*in_p)[4],
    uint8_t* const                        bp_u[4],
    std::size_t                           len,
    uint32_t                              real_cnt,
    bool                                  accum,
    uint8_t                               c,
    bool                                  use_xc,
    bool                                  xc_col,
    uint8_t                               b_c,
    uint8_t                               c_c,
    uint8_t                               d_c,
    const uint8_t                         cs_d[4],
    const lynx_internal::Gf8NibbleTables* tbl) noexcept {
    std::size_t i = 0u;

                const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
                const uint8x16_t zero    = vdupq_n_u8(0x00u);
                const uint8x16_t poly    = vdupq_n_u8(0x1Du);
                const uint8x16_t lo_c    = neon_load_lo(c);
                const uint8x16_t hi_c    = neon_load_hi(c);
                if (real_cnt == 4u && use_xc && !xc_col) {
                    const uint8x16_t lo_B = neon_load_lo(b_c), hi_B = neon_load_hi(b_c);
                    const uint8x16_t lo_C = neon_load_lo(c_c), hi_C = neon_load_hi(c_c);
                    const uint8x16_t lo_D = neon_load_lo(d_c), hi_D = neon_load_hi(d_c);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                    for (; len - i >= 16u; i += 16u) {
                        uint8x16_t u10, u01, u20, u02, u30, u03;
                        neon_couple_pair_vecs(vld1q_u8(in_p[1][0] + i), vld1q_u8(in_p[0][1] + i), c, poly, lo_c, hi_c, mask_0f, u10, u01);
                        neon_couple_pair_vecs(vld1q_u8(in_p[2][0] + i), vld1q_u8(in_p[0][2] + i), c, poly, lo_c, hi_c, mask_0f, u20, u02);
                        neon_couple_pair_vecs(vld1q_u8(in_p[3][0] + i), vld1q_u8(in_p[0][3] + i), c, poly, lo_c, hi_c, mask_0f, u30, u03);
                        const uint8x16_t d00 = vld1q_u8(in_p[0][0] + i);
                        neon_project5_plane(bp_u[0], len, i, accum, d00, u01, u02, u03, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                        LYNX_CLAY_NEON_FENCE(in_p);

                        uint8x16_t u21, u12, u31, u13;
                        neon_couple_pair_vecs(vld1q_u8(in_p[2][1] + i), vld1q_u8(in_p[1][2] + i), c, poly, lo_c, hi_c, mask_0f, u21, u12);
                        neon_couple_pair_vecs(vld1q_u8(in_p[3][1] + i), vld1q_u8(in_p[1][3] + i), c, poly, lo_c, hi_c, mask_0f, u31, u13);
                        const uint8x16_t d11 = vld1q_u8(in_p[1][1] + i);
                        neon_project5_plane(bp_u[1], len, i, accum, u10, d11, u12, u13, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                        LYNX_CLAY_NEON_FENCE(in_p);

                        uint8x16_t u32, u23;
                        neon_couple_pair_vecs(vld1q_u8(in_p[3][2] + i), vld1q_u8(in_p[2][3] + i), c, poly, lo_c, hi_c, mask_0f, u32, u23);
                        const uint8x16_t d22 = vld1q_u8(in_p[2][2] + i);
                        const uint8x16_t d33 = vld1q_u8(in_p[3][3] + i);
                        neon_project5_plane(bp_u[2], len, i, accum, u20, u21, d22, u23, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                        neon_project5_plane(bp_u[3], len, i, accum, u30, u31, u32, d33, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                    }
                } else if (real_cnt == 4u && xc_col) {
                    const uint8x16_t lo_B = neon_load_lo(b_c), hi_B = neon_load_hi(b_c);
                    const uint8x16_t lo_C = neon_load_lo(c_c), hi_C = neon_load_hi(c_c);
                    const uint8x16_t lo_D = neon_load_lo(d_c), hi_D = neon_load_hi(d_c);
                    auto scale_col = [&](uint8x16_t v, uint8_t dc) noexcept -> uint8x16_t {
                        LYNX_CLAY_NEON_FENCE(tbl);
                        uint8x16_t res = neon_mul_vec(v, vld1q_u8(tbl->lo[dc]), vld1q_u8(tbl->hi[dc]), mask_0f);
#if defined(__clang__)
                        __asm__ volatile("" : "+w"(res));
#endif
                        return res;
                    };

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                    for (; len - i >= 16u; i += 16u) {
                        LYNX_CLAY_NEON_FENCE(tbl);
                        uint8x16_t u10, u01, u20, u02, u30, u03;
                        neon_couple_pair_vecs(vld1q_u8(in_p[1][0] + i), vld1q_u8(in_p[0][1] + i), c, poly, lo_c, hi_c, mask_0f, u10, u01);
                        neon_couple_pair_vecs(vld1q_u8(in_p[2][0] + i), vld1q_u8(in_p[0][2] + i), c, poly, lo_c, hi_c, mask_0f, u20, u02);
                        neon_couple_pair_vecs(vld1q_u8(in_p[3][0] + i), vld1q_u8(in_p[0][3] + i), c, poly, lo_c, hi_c, mask_0f, u30, u03);
                        uint8x16_t d00 = scale_col(vld1q_u8(in_p[0][0] + i), cs_d[0]);
                        u10 = scale_col(u10, cs_d[0]);
                        u20 = scale_col(u20, cs_d[0]);
                        u30 = scale_col(u30, cs_d[0]);
                        u01 = scale_col(u01, cs_d[1]);
                        u02 = scale_col(u02, cs_d[2]);
                        u03 = scale_col(u03, cs_d[3]);
                        neon_project5_plane(bp_u[0], len, i, accum, d00, u01, u02, u03, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                        LYNX_CLAY_NEON_FENCE(in_p);

                        uint8x16_t u21, u12, u31, u13;
                        neon_couple_pair_vecs(vld1q_u8(in_p[2][1] + i), vld1q_u8(in_p[1][2] + i), c, poly, lo_c, hi_c, mask_0f, u21, u12);
                        neon_couple_pair_vecs(vld1q_u8(in_p[3][1] + i), vld1q_u8(in_p[1][3] + i), c, poly, lo_c, hi_c, mask_0f, u31, u13);
                        uint8x16_t d11 = scale_col(vld1q_u8(in_p[1][1] + i), cs_d[1]);
                        u21 = scale_col(u21, cs_d[1]);
                        u31 = scale_col(u31, cs_d[1]);
                        u12 = scale_col(u12, cs_d[2]);
                        u13 = scale_col(u13, cs_d[3]);
                        neon_project5_plane(bp_u[1], len, i, accum, u10, d11, u12, u13, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                        LYNX_CLAY_NEON_FENCE(in_p);

                        uint8x16_t u32, u23;
                        neon_couple_pair_vecs(vld1q_u8(in_p[3][2] + i), vld1q_u8(in_p[2][3] + i), c, poly, lo_c, hi_c, mask_0f, u32, u23);
                        uint8x16_t d22 = scale_col(vld1q_u8(in_p[2][2] + i), cs_d[2]);
                        u32 = scale_col(u32, cs_d[2]);
                        u23 = scale_col(u23, cs_d[3]);
                        uint8x16_t d33 = scale_col(vld1q_u8(in_p[3][3] + i), cs_d[3]);
                        neon_project5_plane(bp_u[2], len, i, accum, u20, u21, d22, u23, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                        neon_project5_plane(bp_u[3], len, i, accum, u30, u31, u32, d33, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
                    }
                } else if (real_cnt == 4u && len >= 256u) {
                    for (uint32_t u = 0; u < 4; ++u)
                        neon_plane_rc4_strip(bp_u[u], len, accum, u, in_p, args->h_grp, c, tbl);
                    i = len & ~std::size_t{15};
                } else if (real_cnt == 4u) {

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                    for (; len - i >= 16u; i += 16u) {
                        LYNX_CLAY_NEON_FENCE(tbl);
                        uint8x16_t u10, u01, u20, u02, u30, u03;
                        neon_couple_pair_vecs(vld1q_u8(in_p[1][0] + i), vld1q_u8(in_p[0][1] + i), c, poly, lo_c, hi_c, mask_0f, u10, u01);
                        neon_couple_pair_vecs(vld1q_u8(in_p[2][0] + i), vld1q_u8(in_p[0][2] + i), c, poly, lo_c, hi_c, mask_0f, u20, u02);
                        neon_couple_pair_vecs(vld1q_u8(in_p[3][0] + i), vld1q_u8(in_p[0][3] + i), c, poly, lo_c, hi_c, mask_0f, u30, u03);
                        const uint8x16_t d00 = vld1q_u8(in_p[0][0] + i);
                        neon_plane_rc4(bp_u[0], len, i, accum, d00, u01, u02, u03, args->h_grp, zero, mask_0f, tbl);
                        LYNX_CLAY_NEON_FENCE(in_p);

                        uint8x16_t u21, u12, u31, u13;
                        neon_couple_pair_vecs(vld1q_u8(in_p[2][1] + i), vld1q_u8(in_p[1][2] + i), c, poly, lo_c, hi_c, mask_0f, u21, u12);
                        neon_couple_pair_vecs(vld1q_u8(in_p[3][1] + i), vld1q_u8(in_p[1][3] + i), c, poly, lo_c, hi_c, mask_0f, u31, u13);
                        const uint8x16_t d11 = vld1q_u8(in_p[1][1] + i);
                        neon_plane_rc4(bp_u[1], len, i, accum, u10, d11, u12, u13, args->h_grp, zero, mask_0f, tbl);
                        LYNX_CLAY_NEON_FENCE(in_p);

                        uint8x16_t u32, u23;
                        neon_couple_pair_vecs(vld1q_u8(in_p[3][2] + i), vld1q_u8(in_p[2][3] + i), c, poly, lo_c, hi_c, mask_0f, u32, u23);
                        const uint8x16_t d22 = vld1q_u8(in_p[2][2] + i);
                        const uint8x16_t d33 = vld1q_u8(in_p[3][3] + i);
                        neon_plane_rc4(bp_u[2], len, i, accum, u20, u21, d22, u23, args->h_grp, zero, mask_0f, tbl);
                        neon_plane_rc4(bp_u[3], len, i, accum, u30, u31, u32, d33, args->h_grp, zero, mask_0f, tbl);
                    }
                } else {

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                    for (; len - i >= 16u; i += 16u) {
                        /* Register-direct partial/shortened group (0 stack fb[12]!). */
#if defined(__clang__)
                        #pragma clang loop unroll(disable)
#endif
                        for (uint32_t u = 0u; u < 4u; ++u) {
                            uint8x16_t a0 = accum ? vld1q_u8(bp_u[u] + 0u * len + i) : zero;
                            uint8x16_t a1 = accum ? vld1q_u8(bp_u[u] + 1u * len + i) : zero;
                            uint8x16_t a2 = accum ? vld1q_u8(bp_u[u] + 2u * len + i) : zero;
                            uint8x16_t a3 = accum ? vld1q_u8(bp_u[u] + 3u * len + i) : zero;
#if defined(__clang__)
                            #pragma clang loop unroll(disable)
#endif
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                uint8x16_t vx;
                                uint8_t w0, w1, w2, w3;
                                if (j < real_cnt && u < real_cnt) {
                                    if (j == u) {
                                        vx = vld1q_u8(in_p[u][j] + i);
                                    } else {
                                        const uint8x16_t va = vld1q_u8(in_p[u][j] + i);
                                        const uint8x16_t vb = vld1q_u8(in_p[j][u] + i);
                                        const uint8x16_t d  = veorq_u8(va, vb);
                                        const uint8x16_t t  = (c == 0x02u) ? neon_xtime_vec(d, poly) : neon_mul_vec(d, lo_c, hi_c, mask_0f);
                                        vx = veorq_u8(va, t);
                                    }
                                    w0 = args->h_grp[0][j]; w1 = args->h_grp[1][j];
                                    w2 = args->h_grp[2][j]; w3 = args->h_grp[3][j];
                                } else if (j < real_cnt && u >= real_cnt) {
                                    vx = vld1q_u8(in_p[u][j] + i);
                                    w0 = args->h_grp_c1[0][j]; w1 = args->h_grp_c1[1][j];
                                    w2 = args->h_grp_c1[2][j]; w3 = args->h_grp_c1[3][j];
                                } else if (j >= real_cnt && u < real_cnt) {
                                    vx = vld1q_u8(in_p[j][u] + i);
                                    w0 = args->h_grp_c[0][j]; w1 = args->h_grp_c[1][j];
                                    w2 = args->h_grp_c[2][j]; w3 = args->h_grp_c[3][j];
                                } else {
                                    continue;
                                }
                                const uint8x16_t x_lo = vandq_u8(vx, mask_0f);
                                const uint8x16_t x_hi = vshrq_n_u8(vx, 4);
                                a0 = neon_muladd_nibs_tbl(a0, vx, x_lo, x_hi, w0, tbl);
                                a1 = neon_muladd_nibs_tbl(a1, vx, x_lo, x_hi, w1, tbl);
                                a2 = neon_muladd_nibs_tbl(a2, vx, x_lo, x_hi, w2, tbl);
                                a3 = neon_muladd_nibs_tbl(a3, vx, x_lo, x_hi, w3, tbl);
                            }
                            vst1q_u8(bp_u[u] + 0u * len + i, a0);
                            vst1q_u8(bp_u[u] + 1u * len + i, a1);
                            vst1q_u8(bp_u[u] + 2u * len + i, a2);
                            vst1q_u8(bp_u[u] + 3u * len + i, a3);
                        }
                    }
                }

    return i;
}

} // namespace

LYNX_NOINLINE void clay_encode_group_q4_neon(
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

    const bool has_perm = ((args->slot_perm[0] | args->slot_perm[1] |
                            args->slot_perm[2] | args->slot_perm[3]) != 0u);
    uint32_t sp0 = (has_perm ? static_cast<uint32_t>(args->slot_perm[0]) : 0u) * s;
    uint32_t sp1 = (has_perm ? static_cast<uint32_t>(args->slot_perm[1]) : 1u) * s;
    uint32_t sp2 = (has_perm ? static_cast<uint32_t>(args->slot_perm[2]) : 2u) * s;
    uint32_t sp3 = (has_perm ? static_cast<uint32_t>(args->slot_perm[3]) : 3u) * s;
    LYNX_CLAY_NEON_FENCE(sp0);
    LYNX_CLAY_NEON_FENCE(sp1);
    LYNX_CLAY_NEON_FENCE(sp2);
    LYNX_CLAY_NEON_FENCE(sp3);

    const bool xc1 = (real_cnt == 4u) && neon_is_xor_conv1(args->h_grp);
    uint8_t cs_v[4]{}, cs_d[4]{};
    const bool xc_col = (!xc1 && real_cnt == 4u) && neon_is_col_scaled_xorconv1(args->h_grp, cs_v, cs_d);
    const bool use_xc = xc1 || xc_col;
    const uint8_t b_c = xc_col ? static_cast<uint8_t>(cs_v[1] ^ cs_v[3]) : static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]);
    const uint8_t c_c = xc_col ? static_cast<uint8_t>(cs_v[2] ^ cs_v[3]) : static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]);
    const uint8_t d_c = xc_col ? cs_v[3] : args->h_grp[0][3];
    const lynx_internal::Gf8NibbleTables* tbl = &lynx_internal::kGf8Tables;

    const uint32_t n_fib_tot  = alpha >> 2u;
    const uint32_t fib_beg    = args->fiber_begin;
    const uint32_t fib_end    = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    const bool     compact_bp = ((args->reserved0 & 1u) != 0u);

#if defined(__clang__)
    #pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        {
            uint32_t base = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
            LYNX_CLAY_NEON_FENCE(base);
            const uint32_t z0 = base + sp0, z1 = base + sp1, z2 = base + sp2, z3 = base + sp3;
            auto get_zf = [&](uint32_t u) noexcept -> uint32_t {
                return (u == 0u) ? z0 : ((u == 1u) ? z1 : ((u == 2u) ? z2 : z3));
            };
            const uint8_t* in_p[4][4];
            for (uint32_t j = real_cnt; j < 4u; ++j) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint8_t* np = nullptr;
                    LYNX_CLAY_NEON_FENCE(np);
                    in_p[u][j] = np;
                }
            }
            for (uint32_t j = 0u; j < real_cnt; ++j) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint32_t zu = get_zf(u);
                    const uint32_t z_orig = (args->plane_map != nullptr)
                                                ? static_cast<uint32_t>(args->plane_map[zu])
                                                : zu;
                    const uint32_t pslot = static_cast<uint32_t>(args->l2p_ptrs[j][z_orig]);
                    const uint8_t* ptr = (args->data_ptrs[j] != nullptr)
                                             ? (args->data_ptrs[j] + static_cast<std::size_t>(pslot) * sub_b)
                                             : (args->subpkt_ptrs[j][pslot] + args->subpkt_off);
                    LYNX_CLAY_NEON_FENCE(ptr);
                    in_p[u][j] = ptr;
                }
            }
            uint8_t* bp_u[4];
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t slot_u = has_perm ? static_cast<uint32_t>(args->slot_perm[u]) : u;
                const uint32_t bp_idx = compact_bp ? ((fidx - fib_beg) * 4u + slot_u) : get_zf(u);
                uint8_t* bp_ptr = args->b_par + static_cast<std::size_t>(bp_idx) * 4u * len;
                LYNX_CLAY_NEON_FENCE(bp_ptr);
                bp_u[u] = bp_ptr;
            }

            std::size_t i = 0u;
            if (len >= 16u) {
                i = neon_encode_group_q4_simd_fiber(
                    args, in_p, bp_u, len, real_cnt, accum, c,
                    use_xc, xc_col, b_c, c_c, d_c, cs_d, tbl);
            }
            if (i < len) {
                neon_encode_group_q4_scalar_tail(args, in_p, bp_u, i, len, real_cnt, accum, c);
            }
        }
    }
}

LYNX_NOINLINE void clay_uncouple_parity_q4_neon(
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
                    neon_scale_one(dst, src, args->row_scale[u], len);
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
                        neon_scale_one(out1, bp1, args->row_scale[j], len);
                        neon_scale_one(out2, bp2, args->row_scale[u], len);
                        clay_couple_pair_neon(out1, out2, out1, out2, c, len);
                    }
                }
                continue;
            }
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint8_t* dst = args->parity_ptrs[u] +
                    static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
                const uint8_t* src = args->b_par +
                    (static_cast<std::size_t>(bp_z[u]) * 4u + u) * len;
                std::memcpy(dst, src, len);
            }
            const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
            const uint8x16_t poly    = vdupq_n_u8(0x1Du);
            const uint8x16_t lo_c    = neon_load_lo(c);
            const uint8x16_t hi_c    = neon_load_hi(c);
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
                    std::size_t i = 0u;
                    for (; len - i >= 16u; i += 16u) {
                        const uint8x16_t va = vld1q_u8(bp1 + i);
                        const uint8x16_t vb = vld1q_u8(bp2 + i);
                        const uint8x16_t d  = veorq_u8(va, vb);
                        const uint8x16_t t  = (c == 0x02u)
                                                  ? neon_xtime_vec(d, poly)
                                                  : neon_mul_vec(d, lo_c, hi_c, mask_0f);
                        vst1q_u8(out1 + i, veorq_u8(va, t));
                        vst1q_u8(out2 + i, veorq_u8(vb, t));
                    }
                    for (; i < len; ++i) {
                        const uint8_t va = bp1[i];
                        const uint8_t vb = bp2[i];
                        const uint8_t t  = neon_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
                        out1[i] = static_cast<uint8_t>(va ^ t);
                        out2[i] = static_cast<uint8_t>(vb ^ t);
                    }
                }
            }
        }
    }
}


namespace {
// Copy the invariant descriptors once per batch. Keeping this outside the
// fiber loop lets the compiler stream them directly between the two arrays.
LYNX_NOINLINE void neon_init_fused_q4(const ClayEncodeFusedPairQ4Args& args,
                                      ClayEncodeGroupQ4Args* groups,
                                      ClayUncoupleParityQ4Args& uncouple,
                                      uint8_t* buf) noexcept {
    for (uint32_t i = 0; i < args.n_grps; ++i) {
        groups[i] = *args.grps[i];
        groups[i].b_par = buf;
        if (i != 0u) groups[i].accumulate = 1u;
        groups[i].reserved0 |= 1u;
    }
    if (args.uncouple) {
        uncouple = *args.uncouple;
        uncouple.b_par = buf;
        uncouple.reserved[0] |= 1u;
    }
}
} // namespace

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize", "no-tree-slp-vectorize")))
#endif
LYNX_NOINLINE void clay_encode_fused_pair_q4_neon(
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

    ClayEncodeGroupQ4Args lg_arr[3];
    ClayUncoupleParityQ4Args lu;
    neon_init_fused_q4(*fargs, lg_arr, lu, fbuf);
    const uint8_t base_nt = fargs->uncouple ? fargs->uncouple->use_nt_stores : 0u;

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
                const ClayEncodeGroupQ4Args* gsrc = fargs->grps[gi];
                ClayEncodeGroupQ4Args&       lg   = lg_arr[gi];
                for (uint32_t j = 0u; j < lg.real_cnt; ++j) {
                    const uint8_t* dp = (gsrc->data_ptrs[j] != nullptr) ? (gsrc->data_ptrs[j] + off) : nullptr;
                    LYNX_CLAY_NEON_FENCE(dp);
                    lg.data_ptrs[j] = dp;
                }
                lg.subpkt_off  = gsrc->subpkt_off + off;
                lg.len         = slen;
                lg.fiber_begin = fidx;
                lg.fiber_end   = fidx + 1u;
                (clay_encode_group_q4_neon)(&lg);
            }
            if (fargs->uncouple != nullptr) {
                const ClayUncoupleParityQ4Args* usrc = fargs->uncouple;
                for (uint32_t u = 0u; u < 4u; ++u) {
                    uint8_t* pp = usrc->parity_ptrs[u] + off;
                    LYNX_CLAY_NEON_FENCE(pp);
                    lu.parity_ptrs[u] = pp;
                }
                lu.len           = slen;
                lu.use_nt_stores = (base_nt != 0u && (off & 63u) == 0u && (slen & 63u) == 0u) ? 1u : 0u;
                lu.fiber_begin   = fidx;
                lu.fiber_end     = fidx + 1u;
                (clay_uncouple_parity_q4_neon)(&lu);
            } else if (fargs->verify_nonzero != nullptr) {
                uint64_t nz = 0u;
                const std::size_t tot = (slen <= kSub) ? (16u * slen) : (16u * kSub);
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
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

LYNX_NOINLINE void clay_couple_matvec_r4_batch_neon(
    const ClayCoupleMatvecR4Args* jobs,
    std::size_t                   job_count) noexcept {
    if (!jobs || job_count == 0u) {
        return;
    }

    for (std::size_t ji = 0u; ji < job_count; ++ji) {
        const ClayCoupleMatvecR4Args& job = jobs[ji];
        const std::size_t len    = job.len;
        const uint32_t    n_rows = job.n_rows;
        if (len == 0u || n_rows == 0u || n_rows > 4u) {
            continue;
        }
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t zero    = vdupq_n_u8(0x00u);
        const uint8x16_t poly    = vdupq_n_u8(0x1Du);
        const uint8_t    c      = job.coupling_c;
        const uint8x16_t lo_c   = neon_load_lo(c);
        const uint8x16_t hi_c   = neon_load_hi(c);
        const uint8x16_t lo_ic  = neon_load_lo(job.inv_c);
        const uint8x16_t hi_ic  = neon_load_hi(job.inv_c);
        const uint8x16_t lo_ic1 = neon_load_lo(job.inv_c_c1);
        const uint8x16_t hi_ic1 = neon_load_hi(job.inv_c_c1);
        const uint8_t    mode   = job.uncouple_mode;
        if (mode == 3u && n_rows == 4u) {
            std::size_t i = 0u;
            for (; len - i >= 16u; i += 16u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint8x16_t bv = vld1q_u8(job.single_ptrs[j] + i);
                    if (j == job.uf_slot) {
                        vst1q_u8(job.out_ptrs[j] + i, bv);
                    } else if (job.peer_ptrs[j] != nullptr) {
                        const uint8x16_t pv = vld1q_u8(job.peer_ptrs[j] + i);
                        if (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u) {
                            vst1q_u8(job.out_ptrs[j] + i, veorq_u8(pv, neon_mul_vec(veorq_u8(bv, pv), lo_ic, hi_ic, mask_0f)));
                        } else {
                            const uint8x16_t p0 = neon_mul_vec(bv, lo_ic, hi_ic, mask_0f);
                            const uint8x16_t p1 = neon_mul_vec(pv, lo_ic1, hi_ic1, mask_0f);
                            vst1q_u8(job.out_ptrs[j] + i, veorq_u8(p0, p1));
                        }
                    } else {
                        vst1q_u8(job.out_ptrs[j] + i, neon_mul_vec(bv, lo_ic, hi_ic, mask_0f));
                    }
                }
            }
            for (; i < len; ++i) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint8_t bv = job.single_ptrs[j][i];
                    if (j == job.uf_slot) {
                        job.out_ptrs[j][i] = bv;
                    } else if (job.peer_ptrs[j] != nullptr) {
                        job.out_ptrs[j][i] = static_cast<uint8_t>(
                            neon_gf8_byte(job.inv_c, bv) ^ neon_gf8_byte(job.inv_c_c1, job.peer_ptrs[j][i]));
                    } else {
                        job.out_ptrs[j][i] = neon_gf8_byte(job.inv_c, bv);
                    }
                }
            }
            continue;
        }
        uint8x16_t       nz_vec = zero;
        uint8_t          nz_s   = 0u;

        std::size_t i = 0u;
        for (; len - i >= 16u; i += 16u) {
            uint8x16_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const uint8x16_t x    = vld1q_u8(job.single_ptrs[k] + i);
                const uint8x16_t x_lo = vandq_u8(x, mask_0f);
                const uint8x16_t x_hi = vshrq_n_u8(x, 4);
                const uint8_t*   w    = job.single_w + k * 4u;
                a0 = neon_muladd_nibs(a0, x, x_lo, x_hi, w[0]);
                if (n_rows > 1u) a1 = neon_muladd_nibs(a1, x, x_lo, x_hi, w[1]);
                if (n_rows > 2u) a2 = neon_muladd_nibs(a2, x, x_lo, x_hi, w[2]);
                if (n_rows > 3u) a3 = neon_muladd_nibs(a3, x, x_lo, x_hi, w[3]);
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                const uint8x16_t aa   = vld1q_u8(job.pair_a[k] + i);
                const uint8x16_t ba   = vld1q_u8(job.pair_b[k] + i);
                const uint8x16_t d    = veorq_u8(aa, ba);
                const uint8x16_t t    = (c == 0x02u)
                                            ? neon_xtime_vec(d, poly)
                                            : neon_mul_vec(d, lo_c, hi_c, mask_0f);
                const uint8x16_t v    = veorq_u8(aa, t);
                const uint8x16_t v_lo = vandq_u8(v, mask_0f);
                const uint8x16_t v_hi = vshrq_n_u8(v, 4);
                const uint8_t*   w    = job.pair_w + k * 4u;
                a0 = neon_muladd_nibs(a0, v, v_lo, v_hi, w[0]);
                if (n_rows > 1u) a1 = neon_muladd_nibs(a1, v, v_lo, v_hi, w[1]);
                if (n_rows > 2u) a2 = neon_muladd_nibs(a2, v, v_lo, v_hi, w[2]);
                if (n_rows > 3u) a3 = neon_muladd_nibs(a3, v, v_lo, v_hi, w[3]);
            }
            if (mode == 0u) {
                vst1q_u8(job.out_ptrs[0] + i, a0);
                if (n_rows > 1u) vst1q_u8(job.out_ptrs[1] + i, a1);
                if (n_rows > 2u) vst1q_u8(job.out_ptrs[2] + i, a2);
                if (n_rows > 3u) vst1q_u8(job.out_ptrs[3] + i, a3);
            } else if (mode == 1u) {
                auto store_mode1_slot = [&](uint32_t j, uint8x16_t av) LYNX_CLAY_LAMBDA_TAIL {
                    if (j == job.uf_slot) {
                        vst1q_u8(job.out_ptrs[j] + i, av);
                    } else if (job.peer_ptrs[j] != nullptr) {
                        const uint8x16_t pv = vld1q_u8(job.peer_ptrs[j] + i);
                        if (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u) {
                            vst1q_u8(job.out_ptrs[j] + i, veorq_u8(pv, neon_mul_vec(veorq_u8(av, pv), lo_ic, hi_ic, mask_0f)));
                        } else {
                            const uint8x16_t p0 = neon_mul_vec(av, lo_ic, hi_ic, mask_0f);
                            const uint8x16_t p1 = neon_mul_vec(pv, lo_ic1, hi_ic1, mask_0f);
                            vst1q_u8(job.out_ptrs[j] + i, veorq_u8(p0, p1));
                        }
                    } else {
                        vst1q_u8(job.out_ptrs[j] + i, neon_mul_vec(av, lo_ic, hi_ic, mask_0f));
                    }
                };
                store_mode1_slot(0u, a0);
                store_mode1_slot(1u, a1);
                store_mode1_slot(2u, a2);
                store_mode1_slot(3u, a3);
            } else {
                nz_vec = vorrq_u8(nz_vec, vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3)));
            }
        }
        for (; i < len; ++i) {
            uint8_t acc[4] = {0u, 0u, 0u, 0u};
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const uint8_t x = job.single_ptrs[k][i];
                const uint8_t* w = job.single_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r)
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ neon_gf8_byte(w[r], x));
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                const uint8_t a = job.pair_a[k][i];
                const uint8_t b = job.pair_b[k][i];
                const uint8_t v = static_cast<uint8_t>(a ^ neon_gf8_byte(c, static_cast<uint8_t>(a ^ b)));
                const uint8_t* w = job.pair_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r)
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ neon_gf8_byte(w[r], v));
            }
            if (mode == 0u) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t r = 0u; r < n_rows; ++r) job.out_ptrs[r][i] = acc[r];
            } else if (mode == 1u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (j == job.uf_slot) {
                        job.out_ptrs[j][i] = acc[j];
                    } else if (job.peer_ptrs[j] != nullptr) {
                        job.out_ptrs[j][i] = static_cast<uint8_t>(
                            neon_gf8_byte(job.inv_c, acc[j]) ^
                            neon_gf8_byte(job.inv_c_c1, job.peer_ptrs[j][i]));
                    } else {
                        job.out_ptrs[j][i] = neon_gf8_byte(job.inv_c, acc[j]);
                    }
                }
            } else {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t r = 0u; r < n_rows; ++r) nz_s = static_cast<uint8_t>(nz_s | acc[r]);
            }
        }
        if (mode == 2u && (nz_s != 0u || vmaxvq_u8(nz_vec) != 0u)) {
            if (job.out_nonzero != nullptr) {
                *job.out_nonzero = 1u;
                return;
            }
        }
    }
}

LYNX_NOINLINE void clay_sparse_matvec_4row_batch_neon(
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
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t zero    = vdupq_n_u8(0x00u);
        const uint32_t n_rows = t.n_rows;
        std::size_t i = 0u;
        for (; len - i >= 16u; i += 16u) {
            uint8x16_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (std::size_t c = 0u; c < t.n_cols; ++c) {
                const uint8_t* w = t.col_w + c * 4u;
                const uint8_t w_or = static_cast<uint8_t>(
                    w[0] | ((n_rows > 1u) ? w[1] : 0u) |
                    ((n_rows > 2u) ? w[2] : 0u) | ((n_rows > 3u) ? w[3] : 0u));
                if (w_or == 0u) continue;
                const uint8x16_t x = vld1q_u8(t.col_ptrs[c] + i);
                if (w_or == 1u) {
                    if (w[0] != 0u) a0 = veorq_u8(a0, x);
                    if (n_rows > 1u && w[1] != 0u) a1 = veorq_u8(a1, x);
                    if (n_rows > 2u && w[2] != 0u) a2 = veorq_u8(a2, x);
                    if (n_rows > 3u && w[3] != 0u) a3 = veorq_u8(a3, x);
                    continue;
                }
                const uint8x16_t x_lo = vandq_u8(x, mask_0f);
                const uint8x16_t x_hi = vshrq_n_u8(x, 4);
                a0 = neon_muladd_nibs(a0, x, x_lo, x_hi, w[0]);
                if (n_rows > 1u) a1 = neon_muladd_nibs(a1, x, x_lo, x_hi, w[1]);
                if (n_rows > 2u) a2 = neon_muladd_nibs(a2, x, x_lo, x_hi, w[2]);
                if (n_rows > 3u) a3 = neon_muladd_nibs(a3, x, x_lo, x_hi, w[3]);
            }
            vst1q_u8(t.out_ptrs[0] + i, a0);
            if (n_rows > 1u) vst1q_u8(t.out_ptrs[1] + i, a1);
            if (n_rows > 2u) vst1q_u8(t.out_ptrs[2] + i, a2);
            if (n_rows > 3u) vst1q_u8(t.out_ptrs[3] + i, a3);
        }
        for (; i < len; ++i) {
            uint8_t acc[4] = {0u, 0u, 0u, 0u};
            for (std::size_t c = 0u; c < t.n_cols; ++c) {
                const uint8_t* w = t.col_w + c * 4u;
                const uint8_t w_or = static_cast<uint8_t>(
                    w[0] | ((n_rows > 1u) ? w[1] : 0u) |
                    ((n_rows > 2u) ? w[2] : 0u) | ((n_rows > 3u) ? w[3] : 0u));
                if (w_or == 0u) continue;
                const uint8_t x = t.col_ptrs[c][i];
                for (uint32_t r = 0u; r < n_rows; ++r)
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ neon_gf8_byte(w[r], x));
            }
            for (uint32_t r = 0u; r < n_rows; ++r) t.out_ptrs[r][i] = acc[r];
        }
    }
}


LYNX_NOINLINE void clay_uncouple_pair_q4_neon(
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

    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_ic1  = neon_load_lo(ic1), hi_ic1 = neon_load_hi(ic1);
    const uint8x16_t lo_c    = neon_load_lo(c),   hi_c   = neon_load_hi(c);
    const uint8x16_t lo_k00  = neon_load_lo(k00), hi_k00 = neon_load_hi(k00);
    const uint8x16_t lo_k01  = neon_load_lo(k01), hi_k01 = neon_load_hi(k01);
    const uint8x16_t lo_k10  = neon_load_lo(k10), hi_k10 = neon_load_hi(k10);
    const uint8x16_t lo_k11  = neon_load_lo(k11), hi_k11 = neon_load_hi(k11);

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
        for (; i + 16u <= len; i += 16u) {
            const uint8x16_t vx0 = vld1q_u8(x0 + i), vx1 = vld1q_u8(x1 + i);
            const uint8x16_t vy0 = vld1q_u8(y0 + i), vy1 = vld1q_u8(y1 + i);
            vst1q_u8(d0_s0 + i, neon_mul_vec(vx0, lo_ic1, hi_ic1, mask_0f));
            vst1q_u8(d0_s1 + i, neon_mul_vec(vx1, lo_ic1, hi_ic1, mask_0f));
            vst1q_u8(d1_s0 + i, neon_mul_vec(vy0, lo_ic1, hi_ic1, mask_0f));
            vst1q_u8(d1_s1 + i, neon_mul_vec(vy1, lo_ic1, hi_ic1, mask_0f));
            if (!kf) {
                vst1q_u8(d0_e0 + i, vld1q_u8(u0 + i));
                vst1q_u8(d1_e1 + i, vld1q_u8(u1 + i));
                const uint8x16_t b01 = vld1q_u8(v0 + i), b10 = vld1q_u8(v1 + i);
                const uint8x16_t t   = neon_mul_vec(veorq_u8(b01, b10), lo_c, hi_c, mask_0f);
                vst1q_u8(d0_e1 + i, veorq_u8(b01, t));
                vst1q_u8(d1_e0 + i, veorq_u8(b10, t));
            } else {
                const uint8x16_t b00 = veorq_u8(vld1q_u8(u0 + i), veorq_u8(neon_mul_vec(vx0, lo_k00, hi_k00, mask_0f), neon_mul_vec(vx1, lo_k01, hi_k01, mask_0f)));
                const uint8x16_t b11 = veorq_u8(vld1q_u8(u1 + i), veorq_u8(neon_mul_vec(vy0, lo_k10, hi_k10, mask_0f), neon_mul_vec(vy1, lo_k11, hi_k11, mask_0f)));
                vst1q_u8(d0_e0 + i, b00);
                vst1q_u8(d1_e1 + i, b11);
                const uint8x16_t b01 = veorq_u8(vld1q_u8(v0 + i), veorq_u8(neon_mul_vec(vy0, lo_k00, hi_k00, mask_0f), neon_mul_vec(vy1, lo_k01, hi_k01, mask_0f)));
                const uint8x16_t b10 = veorq_u8(vld1q_u8(v1 + i), veorq_u8(neon_mul_vec(vx0, lo_k10, hi_k10, mask_0f), neon_mul_vec(vx1, lo_k11, hi_k11, mask_0f)));
                const uint8x16_t t   = neon_mul_vec(veorq_u8(b01, b10), lo_c, hi_c, mask_0f);
                vst1q_u8(d0_e1 + i, veorq_u8(b01, t));
                vst1q_u8(d1_e0 + i, veorq_u8(b10, t));
            }
        }
        for (; i < len; ++i) {
            const uint8_t bx0 = x0[i], bx1 = x1[i], by0 = y0[i], by1 = y1[i];
            d0_s0[i] = neon_gf8_byte(ic1, bx0);
            d0_s1[i] = neon_gf8_byte(ic1, bx1);
            d1_s0[i] = neon_gf8_byte(ic1, by0);
            d1_s1[i] = neon_gf8_byte(ic1, by1);
            const uint8_t b00 = kf ? static_cast<uint8_t>(u0[i] ^ neon_gf8_byte(k00, bx0) ^ neon_gf8_byte(k01, bx1)) : u0[i];
            const uint8_t b11 = kf ? static_cast<uint8_t>(u1[i] ^ neon_gf8_byte(k10, by0) ^ neon_gf8_byte(k11, by1)) : u1[i];
            const uint8_t b01 = kf ? static_cast<uint8_t>(v0[i] ^ neon_gf8_byte(k00, by0) ^ neon_gf8_byte(k01, by1)) : v0[i];
            const uint8_t b10 = kf ? static_cast<uint8_t>(v1[i] ^ neon_gf8_byte(k10, bx0) ^ neon_gf8_byte(k11, bx1)) : v1[i];
            d0_e0[i] = b00;
            d1_e1[i] = b11;
            const uint8_t t = neon_gf8_byte(c, static_cast<uint8_t>(b01 ^ b10));
            d0_e1[i] = static_cast<uint8_t>(b01 ^ t);
            d1_e0[i] = static_cast<uint8_t>(b10 ^ t);
        }
    }
}

#undef LYNX_CLAY_NEON_FENCE
#undef LYNX_CLAY_LAMBDA_TAIL
#undef LYNX_CLAY_FORCEINLINE

#if defined(LYNX_ARM_SHA3_LEAF)
} // namespace arm_sha3
#endif
} // namespace lynx_clay

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__) && defined(LYNX_ARM_SHA3_LEAF)
#pragma clang attribute pop
#endif
#endif
