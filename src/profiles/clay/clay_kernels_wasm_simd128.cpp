/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_wasm_simd128.cpp — Isolated WebAssembly SIMD128 Clay Coupled-Pair Kernels.
 * Scoped flags: -msimd128
 * Uses 4x-unrolled 64B wasm_i8x16_swizzle split-nibble GF(2^8) MACs,
 * involutory T_2 coupling (xtime), and wasm_v128_any_true syndrome verification.
 * Zero COMDATs, zero .init_array, zero heap allocations.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#if defined(__wasm__) && defined(__wasm_simd128__) && defined(LYNX_HAS_WASM_SIMD128_KERNELS)
#include <wasm_simd128.h>
#endif
#include <cstring>

namespace lynx_clay {

#if defined(__wasm__) && defined(__wasm_simd128__) && defined(LYNX_HAS_WASM_SIMD128_KERNELS)

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_CLAY_WASM_INLINE __attribute__((always_inline)) inline
#else
#define LYNX_CLAY_WASM_INLINE inline
#endif

LYNX_CLAY_WASM_INLINE uint8_t wasm_gf8_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

LYNX_CLAY_WASM_INLINE uint8_t wasm_xtime_byte(uint8_t x) noexcept {
    const uint8_t hi = static_cast<uint8_t>((x & 0x80u) ? 0x1Du : 0x00u);
    return static_cast<uint8_t>((x << 1u) ^ hi);
}

LYNX_CLAY_WASM_INLINE v128_t wasm_xor3(v128_t a, v128_t b, v128_t c) noexcept {
    return wasm_v128_xor(a, wasm_v128_xor(b, c));
}

LYNX_CLAY_WASM_INLINE v128_t wasm_hi_nib(v128_t x, v128_t mask_0f) noexcept {
    return wasm_v128_and(wasm_u16x8_shr(x, 4), mask_0f);
}

LYNX_CLAY_WASM_INLINE v128_t wasm_xtime_vec(v128_t d, v128_t poly) noexcept {
    const v128_t sh  = wasm_i8x16_add(d, d);
    const v128_t msk = wasm_i8x16_lt(d, wasm_i8x16_splat(0));
    return wasm_v128_xor(sh, wasm_v128_and(msk, poly));
}

LYNX_CLAY_WASM_INLINE v128_t wasm_load_lo(uint8_t c) noexcept {
    return wasm_v128_load(lynx_internal::kGf8Tables.lo[c]);
}

LYNX_CLAY_WASM_INLINE v128_t wasm_load_hi(uint8_t c) noexcept {
    return wasm_v128_load(lynx_internal::kGf8Tables.hi[c]);
}

LYNX_CLAY_WASM_INLINE v128_t wasm_swizzle_nib(v128_t tbl, v128_t nib_0_15) noexcept {
#if defined(__wasm_relaxed_simd__)
    return wasm_i8x16_relaxed_swizzle(tbl, nib_0_15);
#else
    return wasm_i8x16_swizzle(tbl, nib_0_15);
#endif
}

LYNX_CLAY_WASM_INLINE v128_t wasm_mul_vec(
    v128_t x,
    v128_t lo_tbl,
    v128_t hi_tbl,
    v128_t mask_0f) noexcept {
    const v128_t lo = wasm_v128_and(x, mask_0f);
    const v128_t hi = wasm_hi_nib(x, mask_0f);
    return wasm_v128_xor(wasm_swizzle_nib(lo_tbl, lo), wasm_swizzle_nib(hi_tbl, hi));
}

inline void wasm_scale_one(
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
        const v128_t poly = wasm_i8x16_splat(0x1D);
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const v128_t x0 = wasm_v128_load(src + i);
            const v128_t x1 = wasm_v128_load(src + i + 16u);
            const v128_t x2 = wasm_v128_load(src + i + 32u);
            const v128_t x3 = wasm_v128_load(src + i + 48u);
            wasm_v128_store(out + i,       wasm_xtime_vec(x0, poly));
            wasm_v128_store(out + i + 16u, wasm_xtime_vec(x1, poly));
            wasm_v128_store(out + i + 32u, wasm_xtime_vec(x2, poly));
            wasm_v128_store(out + i + 48u, wasm_xtime_vec(x3, poly));
        }
        for (; bytes - i >= 16u; i += 16u) {
            wasm_v128_store(out + i, wasm_xtime_vec(wasm_v128_load(src + i), poly));
        }
        for (; i < bytes; ++i) {
            out[i] = wasm_xtime_byte(src[i]);
        }
        return;
    }
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    const v128_t lo_tbl  = wasm_load_lo(c);
    const v128_t hi_tbl  = wasm_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const v128_t x0 = wasm_v128_load(src + i);
        const v128_t x1 = wasm_v128_load(src + i + 16u);
        const v128_t x2 = wasm_v128_load(src + i + 32u);
        const v128_t x3 = wasm_v128_load(src + i + 48u);
        wasm_v128_store(out + i,       wasm_mul_vec(x0, lo_tbl, hi_tbl, mask_0f));
        wasm_v128_store(out + i + 16u, wasm_mul_vec(x1, lo_tbl, hi_tbl, mask_0f));
        wasm_v128_store(out + i + 32u, wasm_mul_vec(x2, lo_tbl, hi_tbl, mask_0f));
        wasm_v128_store(out + i + 48u, wasm_mul_vec(x3, lo_tbl, hi_tbl, mask_0f));
    }
    for (; bytes - i >= 16u; i += 16u) {
        wasm_v128_store(out + i, wasm_mul_vec(wasm_v128_load(src + i), lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < bytes; ++i) {
        out[i] = wasm_gf8_byte(c, src[i]);
    }
}

LYNX_CLAY_WASM_INLINE v128_t wasm_muladd_nibs(
    v128_t  acc,
    v128_t  x,
    v128_t  x_lo,
    v128_t  x_hi,
    uint8_t w) noexcept {
    if (w == 0u) return acc;
    if (w == 1u) return wasm_v128_xor(acc, x);
    return wasm_xor3(acc, wasm_swizzle_nib(wasm_load_lo(w), x_lo),
                          wasm_swizzle_nib(wasm_load_hi(w), x_hi));
}

inline uint8_t wasm_gf_inv(uint8_t x) noexcept {
    if (x <= 1u) return x;
    const uint8_t x2   = wasm_gf8_byte(x, x);
    const uint8_t x4   = wasm_gf8_byte(x2, x2);
    const uint8_t x8   = wasm_gf8_byte(x4, x4);
    const uint8_t x16  = wasm_gf8_byte(x8, x8);
    const uint8_t x32  = wasm_gf8_byte(x16, x16);
    const uint8_t x64  = wasm_gf8_byte(x32, x32);
    const uint8_t x128 = wasm_gf8_byte(x64, x64);
    return wasm_gf8_byte(x2, wasm_gf8_byte(x4, wasm_gf8_byte(x8, wasm_gf8_byte(x16, wasm_gf8_byte(x32, wasm_gf8_byte(x64, x128))))));
}

inline bool wasm_is_xor_conv1(const uint8_t h[4][4]) noexcept {
    return (h[0][0] == h[1][1] && h[0][0] == h[2][2] && h[0][0] == h[3][3]) &&
           (h[0][1] == h[1][0] && h[0][1] == h[2][3] && h[0][1] == h[3][2]) &&
           (h[0][2] == h[2][0] && h[0][2] == h[1][3] && h[0][2] == h[3][1]) &&
           (h[0][3] == h[3][0] && h[0][3] == h[1][2] && h[0][3] == h[2][1]) &&
           (static_cast<uint8_t>(h[0][0] ^ h[0][1] ^ h[0][2] ^ h[0][3]) == 1u);
}

inline bool wasm_is_col_scaled_xorconv1(
    const uint8_t h[4][4],
    uint8_t       out_v[4],
    uint8_t       out_d[4]) noexcept {
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (h[r][j] == 0u) return false;
        }
    }
    const uint8_t inv_h00 = wasm_gf_inv(h[0][0]);
    const uint8_t dr[4] = {
        1u,
        wasm_gf8_byte(h[1][1], inv_h00),
        wasm_gf8_byte(h[2][2], inv_h00),
        wasm_gf8_byte(h[3][3], inv_h00)
    };
    const uint8_t d0 = static_cast<uint8_t>(
        h[0][0] ^ wasm_gf8_byte(h[0][1], wasm_gf_inv(dr[1])) ^
        wasm_gf8_byte(h[0][2], wasm_gf_inv(dr[2])) ^ wasm_gf8_byte(h[0][3], wasm_gf_inv(dr[3])));
    if (d0 == 0u) return false;
    for (uint32_t j = 0u; j < 4u; ++j) {
        out_d[j] = wasm_gf8_byte(d0, dr[j]);
        out_v[j] = wasm_gf8_byte(h[0][j], wasm_gf_inv(out_d[j]));
    }
    if (static_cast<uint8_t>(out_v[0] ^ out_v[1] ^ out_v[2] ^ out_v[3]) != 1u) return false;
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (wasm_gf8_byte(out_v[r ^ j], out_d[j]) != h[r][j]) return false;
        }
    }
    return true;
}

LYNX_CLAY_WASM_INLINE void wasm_couple_pair_vecs(
    v128_t va, v128_t vb, uint8_t c,
    v128_t poly, v128_t lo_c, v128_t hi_c, v128_t mask_0f,
    v128_t& oa, v128_t& ob) noexcept {
    const v128_t d = wasm_v128_xor(va, vb);
    const v128_t t = (c == 0x02u) ? wasm_xtime_vec(d, poly) : wasm_mul_vec(d, lo_c, hi_c, mask_0f);
    oa = wasm_v128_xor(va, t);
    ob = wasm_v128_xor(vb, t);
}

LYNX_CLAY_WASM_INLINE void wasm_project5_plane(
    uint8_t* bp_u, std::size_t len, std::size_t i, bool accum,
    v128_t x0, v128_t x1, v128_t x2, v128_t x3,
    v128_t lo_B, v128_t hi_B,
    v128_t lo_C, v128_t hi_C,
    v128_t lo_D, v128_t hi_D,
    v128_t mask_0f) noexcept {
    const v128_t u  = wasm_v128_xor(x1, x3);
    const v128_t v  = wasm_v128_xor(x2, x3);
    const v128_t s  = wasm_v128_xor(wasm_v128_xor(x0, x2), u);
    const v128_t sl = wasm_v128_and(s, mask_0f);
    const v128_t sh = wasm_hi_nib(s, mask_0f);
    const v128_t p  = wasm_v128_xor(wasm_i8x16_swizzle(lo_B, sl), wasm_i8x16_swizzle(hi_B, sh));
    const v128_t q  = wasm_v128_xor(wasm_i8x16_swizzle(lo_C, sl), wasm_i8x16_swizzle(hi_C, sh));
    const v128_t ds = wasm_v128_xor(wasm_i8x16_swizzle(lo_D, sl), wasm_i8x16_swizzle(hi_D, sh));
    const v128_t bv = wasm_mul_vec(v, lo_B, hi_B, mask_0f);
    const v128_t cu = wasm_mul_vec(u, lo_C, hi_C, mask_0f);
    const v128_t w  = wasm_v128_xor(wasm_v128_xor(bv, cu), ds);
    v128_t y0 = wasm_v128_xor(x0, wasm_v128_xor(wasm_v128_xor(p, q), w));
    v128_t y1 = wasm_xor3(x1, p, w);
    v128_t y2 = wasm_xor3(x2, q, w);
    v128_t y3 = wasm_v128_xor(x3, w);
    if (accum) {
        y0 = wasm_v128_xor(y0, wasm_v128_load(bp_u + 0u * len + i));
        y1 = wasm_v128_xor(y1, wasm_v128_load(bp_u + 1u * len + i));
        y2 = wasm_v128_xor(y2, wasm_v128_load(bp_u + 2u * len + i));
        y3 = wasm_v128_xor(y3, wasm_v128_load(bp_u + 3u * len + i));
    }
    wasm_v128_store(bp_u + 0u * len + i, y0);
    wasm_v128_store(bp_u + 1u * len + i, y1);
    wasm_v128_store(bp_u + 2u * len + i, y2);
    wasm_v128_store(bp_u + 3u * len + i, y3);
}

LYNX_CLAY_WASM_INLINE v128_t wasm_muladd_nibs_tbl(
    v128_t  acc,
    v128_t  x,
    v128_t  x_lo,
    v128_t  x_hi,
    uint8_t c,
    const lynx_internal::Gf8NibbleTables* tbl) noexcept {
    if (c == 0u) return acc;
    if (c == 1u) return wasm_v128_xor(acc, x);
    return wasm_xor3(acc, wasm_i8x16_swizzle(wasm_v128_load(tbl->lo[c]), x_lo),
                          wasm_i8x16_swizzle(wasm_v128_load(tbl->hi[c]), x_hi));
}

LYNX_CLAY_WASM_INLINE void wasm_plane_rc4_col(
    v128_t& a0, v128_t& a1, v128_t& a2, v128_t& a3,
    v128_t vx, uint32_t j,
    const uint8_t h_grp[4][4], v128_t mask_0f,
    const lynx_internal::Gf8NibbleTables* tbl) noexcept {
    const v128_t x_lo = wasm_v128_and(vx, mask_0f);
    const v128_t x_hi = wasm_hi_nib(vx, mask_0f);
    a0 = wasm_muladd_nibs_tbl(a0, vx, x_lo, x_hi, h_grp[0][j], tbl);
    a1 = wasm_muladd_nibs_tbl(a1, vx, x_lo, x_hi, h_grp[1][j], tbl);
    a2 = wasm_muladd_nibs_tbl(a2, vx, x_lo, x_hi, h_grp[2][j], tbl);
    a3 = wasm_muladd_nibs_tbl(a3, vx, x_lo, x_hi, h_grp[3][j], tbl);
}

LYNX_CLAY_WASM_INLINE void wasm_plane_rc4(
    uint8_t* bp_u, std::size_t len, std::size_t i, bool accum,
    v128_t v0, v128_t v1, v128_t v2, v128_t v3,
    const uint8_t h_grp[4][4], v128_t zero, v128_t mask_0f,
    const lynx_internal::Gf8NibbleTables* tbl) noexcept {
    v128_t a0 = accum ? wasm_v128_load(bp_u + 0u * len + i) : zero;
    v128_t a1 = accum ? wasm_v128_load(bp_u + 1u * len + i) : zero;
    v128_t a2 = accum ? wasm_v128_load(bp_u + 2u * len + i) : zero;
    v128_t a3 = accum ? wasm_v128_load(bp_u + 3u * len + i) : zero;
    wasm_plane_rc4_col(a0, a1, a2, a3, v0, 0u, h_grp, mask_0f, tbl);
    wasm_plane_rc4_col(a0, a1, a2, a3, v1, 1u, h_grp, mask_0f, tbl);
    wasm_plane_rc4_col(a0, a1, a2, a3, v2, 2u, h_grp, mask_0f, tbl);
    wasm_plane_rc4_col(a0, a1, a2, a3, v3, 3u, h_grp, mask_0f, tbl);
    wasm_v128_store(bp_u + 0u * len + i, a0);
    wasm_v128_store(bp_u + 1u * len + i, a1);
    wasm_v128_store(bp_u + 2u * len + i, a2);
    wasm_v128_store(bp_u + 3u * len + i, a3);
}

LYNX_NOINLINE void wasm_encode_group_q4_scalar_tail(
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
                acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ wasm_gf8_byte(args->h_grp[r][u], x));
            }
        }
        for (uint32_t u = 1u; u < 4u; ++u) {
            for (uint32_t j = 0u; j < u; ++j) {
                if (j >= real_cnt) continue;
                const uint8_t x = in_p[u][j][i];
                if (u < real_cnt) {
                    const uint8_t y  = in_p[j][u][i];
                    const uint8_t t  = wasm_gf8_byte(c, static_cast<uint8_t>(x ^ y));
                    const uint8_t b1 = static_cast<uint8_t>(x ^ t);
                    const uint8_t b2 = static_cast<uint8_t>(y ^ t);
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ wasm_gf8_byte(args->h_grp[r][j], b1));
                        acc[j][r] = static_cast<uint8_t>(acc[j][r] ^ wasm_gf8_byte(args->h_grp[r][u], b2));
                    }
                } else {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ wasm_gf8_byte(args->h_grp_c1[r][j], x));
                        acc[j][r] = static_cast<uint8_t>(acc[j][r] ^ wasm_gf8_byte(args->h_grp_c[r][u], x));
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

LYNX_NOINLINE std::size_t wasm_encode_group_q4_simd_fiber(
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
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    const v128_t zero    = wasm_i8x16_splat(0);
    const v128_t poly    = wasm_i8x16_splat(0x1D);
    const v128_t lo_c    = wasm_load_lo(c);
    const v128_t hi_c    = wasm_load_hi(c);

    if (real_cnt == 4u && use_xc && !xc_col) {
        const v128_t lo_B = wasm_load_lo(b_c), hi_B = wasm_load_hi(b_c);
        const v128_t lo_C = wasm_load_lo(c_c), hi_C = wasm_load_hi(c_c);
        const v128_t lo_D = wasm_load_lo(d_c), hi_D = wasm_load_hi(d_c);
        for (; len - i >= 16u; i += 16u) {
            v128_t u10, u01, u20, u02, u30, u03;
            wasm_couple_pair_vecs(wasm_v128_load(in_p[1][0] + i), wasm_v128_load(in_p[0][1] + i), c, poly, lo_c, hi_c, mask_0f, u10, u01);
            wasm_couple_pair_vecs(wasm_v128_load(in_p[2][0] + i), wasm_v128_load(in_p[0][2] + i), c, poly, lo_c, hi_c, mask_0f, u20, u02);
            wasm_couple_pair_vecs(wasm_v128_load(in_p[3][0] + i), wasm_v128_load(in_p[0][3] + i), c, poly, lo_c, hi_c, mask_0f, u30, u03);
            const v128_t d00 = wasm_v128_load(in_p[0][0] + i);
            wasm_project5_plane(bp_u[0], len, i, accum, d00, u01, u02, u03, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);

            v128_t u21, u12, u31, u13;
            wasm_couple_pair_vecs(wasm_v128_load(in_p[2][1] + i), wasm_v128_load(in_p[1][2] + i), c, poly, lo_c, hi_c, mask_0f, u21, u12);
            wasm_couple_pair_vecs(wasm_v128_load(in_p[3][1] + i), wasm_v128_load(in_p[1][3] + i), c, poly, lo_c, hi_c, mask_0f, u31, u13);
            const v128_t d11 = wasm_v128_load(in_p[1][1] + i);
            wasm_project5_plane(bp_u[1], len, i, accum, u10, d11, u12, u13, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);

            v128_t u32, u23;
            wasm_couple_pair_vecs(wasm_v128_load(in_p[3][2] + i), wasm_v128_load(in_p[2][3] + i), c, poly, lo_c, hi_c, mask_0f, u32, u23);
            const v128_t d22 = wasm_v128_load(in_p[2][2] + i);
            const v128_t d33 = wasm_v128_load(in_p[3][3] + i);
            wasm_project5_plane(bp_u[2], len, i, accum, u20, u21, d22, u23, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
            wasm_project5_plane(bp_u[3], len, i, accum, u30, u31, u32, d33, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
        }
    } else if (real_cnt == 4u && xc_col) {
        const v128_t lo_B = wasm_load_lo(b_c), hi_B = wasm_load_hi(b_c);
        const v128_t lo_C = wasm_load_lo(c_c), hi_C = wasm_load_hi(c_c);
        const v128_t lo_D = wasm_load_lo(d_c), hi_D = wasm_load_hi(d_c);
        auto scale_col = [&](v128_t v, uint8_t dc) noexcept -> v128_t {
            return wasm_mul_vec(v, wasm_v128_load(tbl->lo[dc]), wasm_v128_load(tbl->hi[dc]), mask_0f);
        };
        for (; len - i >= 16u; i += 16u) {
            v128_t u10, u01, u20, u02, u30, u03;
            wasm_couple_pair_vecs(wasm_v128_load(in_p[1][0] + i), wasm_v128_load(in_p[0][1] + i), c, poly, lo_c, hi_c, mask_0f, u10, u01);
            wasm_couple_pair_vecs(wasm_v128_load(in_p[2][0] + i), wasm_v128_load(in_p[0][2] + i), c, poly, lo_c, hi_c, mask_0f, u20, u02);
            wasm_couple_pair_vecs(wasm_v128_load(in_p[3][0] + i), wasm_v128_load(in_p[0][3] + i), c, poly, lo_c, hi_c, mask_0f, u30, u03);
            const v128_t d00 = scale_col(wasm_v128_load(in_p[0][0] + i), cs_d[0]);
            u10 = scale_col(u10, cs_d[0]);
            u20 = scale_col(u20, cs_d[0]);
            u30 = scale_col(u30, cs_d[0]);
            u01 = scale_col(u01, cs_d[1]);
            u02 = scale_col(u02, cs_d[2]);
            u03 = scale_col(u03, cs_d[3]);
            wasm_project5_plane(bp_u[0], len, i, accum, d00, u01, u02, u03, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);

            v128_t u21, u12, u31, u13;
            wasm_couple_pair_vecs(wasm_v128_load(in_p[2][1] + i), wasm_v128_load(in_p[1][2] + i), c, poly, lo_c, hi_c, mask_0f, u21, u12);
            wasm_couple_pair_vecs(wasm_v128_load(in_p[3][1] + i), wasm_v128_load(in_p[1][3] + i), c, poly, lo_c, hi_c, mask_0f, u31, u13);
            const v128_t d11 = scale_col(wasm_v128_load(in_p[1][1] + i), cs_d[1]);
            u21 = scale_col(u21, cs_d[1]);
            u31 = scale_col(u31, cs_d[1]);
            u12 = scale_col(u12, cs_d[2]);
            u13 = scale_col(u13, cs_d[3]);
            wasm_project5_plane(bp_u[1], len, i, accum, u10, d11, u12, u13, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);

            v128_t u32, u23;
            wasm_couple_pair_vecs(wasm_v128_load(in_p[3][2] + i), wasm_v128_load(in_p[2][3] + i), c, poly, lo_c, hi_c, mask_0f, u32, u23);
            const v128_t d22 = scale_col(wasm_v128_load(in_p[2][2] + i), cs_d[2]);
            u32 = scale_col(u32, cs_d[2]);
            u23 = scale_col(u23, cs_d[3]);
            const v128_t d33 = scale_col(wasm_v128_load(in_p[3][3] + i), cs_d[3]);
            wasm_project5_plane(bp_u[2], len, i, accum, u20, u21, d22, u23, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
            wasm_project5_plane(bp_u[3], len, i, accum, u30, u31, u32, d33, lo_B, hi_B, lo_C, hi_C, lo_D, hi_D, mask_0f);
        }
    } else if (real_cnt == 4u) {
        for (; len - i >= 16u; i += 16u) {
            v128_t u10, u01, u20, u02, u30, u03;
            wasm_couple_pair_vecs(wasm_v128_load(in_p[1][0] + i), wasm_v128_load(in_p[0][1] + i), c, poly, lo_c, hi_c, mask_0f, u10, u01);
            wasm_couple_pair_vecs(wasm_v128_load(in_p[2][0] + i), wasm_v128_load(in_p[0][2] + i), c, poly, lo_c, hi_c, mask_0f, u20, u02);
            wasm_couple_pair_vecs(wasm_v128_load(in_p[3][0] + i), wasm_v128_load(in_p[0][3] + i), c, poly, lo_c, hi_c, mask_0f, u30, u03);
            const v128_t d00 = wasm_v128_load(in_p[0][0] + i);
            wasm_plane_rc4(bp_u[0], len, i, accum, d00, u01, u02, u03, args->h_grp, zero, mask_0f, tbl);

            v128_t u21, u12, u31, u13;
            wasm_couple_pair_vecs(wasm_v128_load(in_p[2][1] + i), wasm_v128_load(in_p[1][2] + i), c, poly, lo_c, hi_c, mask_0f, u21, u12);
            wasm_couple_pair_vecs(wasm_v128_load(in_p[3][1] + i), wasm_v128_load(in_p[1][3] + i), c, poly, lo_c, hi_c, mask_0f, u31, u13);
            const v128_t d11 = wasm_v128_load(in_p[1][1] + i);
            wasm_plane_rc4(bp_u[1], len, i, accum, u10, d11, u12, u13, args->h_grp, zero, mask_0f, tbl);

            v128_t u32, u23;
            wasm_couple_pair_vecs(wasm_v128_load(in_p[3][2] + i), wasm_v128_load(in_p[2][3] + i), c, poly, lo_c, hi_c, mask_0f, u32, u23);
            const v128_t d22 = wasm_v128_load(in_p[2][2] + i);
            const v128_t d33 = wasm_v128_load(in_p[3][3] + i);
            wasm_plane_rc4(bp_u[2], len, i, accum, u20, u21, d22, u23, args->h_grp, zero, mask_0f, tbl);
            wasm_plane_rc4(bp_u[3], len, i, accum, u30, u31, u32, d33, args->h_grp, zero, mask_0f, tbl);
        }
    } else {
        for (; len - i >= 16u; i += 16u) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                v128_t a0 = accum ? wasm_v128_load(bp_u[u] + 0u * len + i) : zero;
                v128_t a1 = accum ? wasm_v128_load(bp_u[u] + 1u * len + i) : zero;
                v128_t a2 = accum ? wasm_v128_load(bp_u[u] + 2u * len + i) : zero;
                v128_t a3 = accum ? wasm_v128_load(bp_u[u] + 3u * len + i) : zero;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    v128_t vx;
                    uint8_t w0, w1, w2, w3;
                    if (j < real_cnt && u < real_cnt) {
                        if (j == u) {
                            vx = wasm_v128_load(in_p[u][j] + i);
                        } else {
                            const v128_t va = wasm_v128_load(in_p[u][j] + i);
                            const v128_t vb = wasm_v128_load(in_p[j][u] + i);
                            const v128_t d  = wasm_v128_xor(va, vb);
                            const v128_t t  = (c == 0x02u) ? wasm_xtime_vec(d, poly) : wasm_mul_vec(d, lo_c, hi_c, mask_0f);
                            vx = wasm_v128_xor(va, t);
                        }
                        w0 = args->h_grp[0][j]; w1 = args->h_grp[1][j];
                        w2 = args->h_grp[2][j]; w3 = args->h_grp[3][j];
                    } else if (j < real_cnt && u >= real_cnt) {
                        vx = wasm_v128_load(in_p[u][j] + i);
                        w0 = args->h_grp_c1[0][j]; w1 = args->h_grp_c1[1][j];
                        w2 = args->h_grp_c1[2][j]; w3 = args->h_grp_c1[3][j];
                    } else if (j >= real_cnt && u < real_cnt) {
                        vx = wasm_v128_load(in_p[j][u] + i);
                        w0 = args->h_grp_c[0][j]; w1 = args->h_grp_c[1][j];
                        w2 = args->h_grp_c[2][j]; w3 = args->h_grp_c[3][j];
                    } else {
                        continue;
                    }
                    const v128_t x_lo = wasm_v128_and(vx, mask_0f);
                    const v128_t x_hi = wasm_hi_nib(vx, mask_0f);
                    a0 = wasm_muladd_nibs_tbl(a0, vx, x_lo, x_hi, w0, tbl);
                    a1 = wasm_muladd_nibs_tbl(a1, vx, x_lo, x_hi, w1, tbl);
                    a2 = wasm_muladd_nibs_tbl(a2, vx, x_lo, x_hi, w2, tbl);
                    a3 = wasm_muladd_nibs_tbl(a3, vx, x_lo, x_hi, w3, tbl);
                }
                wasm_v128_store(bp_u[u] + 0u * len + i, a0);
                wasm_v128_store(bp_u[u] + 1u * len + i, a1);
                wasm_v128_store(bp_u[u] + 2u * len + i, a2);
                wasm_v128_store(bp_u[u] + 3u * len + i, a3);
            }
        }
    }
    return i;
}

#undef LYNX_CLAY_WASM_INLINE

} // namespace

LYNX_NOINLINE void clay_couple_pair_wasm_simd128(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c == 0x00u) {
        if (out_a == a && out_b == b) return;
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const v128_t va0 = wasm_v128_load(a + i),       vb0 = wasm_v128_load(b + i);
            const v128_t va1 = wasm_v128_load(a + i + 16u), vb1 = wasm_v128_load(b + i + 16u);
            const v128_t va2 = wasm_v128_load(a + i + 32u), vb2 = wasm_v128_load(b + i + 32u);
            const v128_t va3 = wasm_v128_load(a + i + 48u), vb3 = wasm_v128_load(b + i + 48u);
            wasm_v128_store(out_a + i, va0);       wasm_v128_store(out_b + i, vb0);
            wasm_v128_store(out_a + i + 16u, va1); wasm_v128_store(out_b + i + 16u, vb1);
            wasm_v128_store(out_a + i + 32u, va2); wasm_v128_store(out_b + i + 32u, vb2);
            wasm_v128_store(out_a + i + 48u, va3); wasm_v128_store(out_b + i + 48u, vb3);
        }
        for (; bytes - i >= 16u; i += 16u) {
            const v128_t va = wasm_v128_load(a + i), vb = wasm_v128_load(b + i);
            wasm_v128_store(out_a + i, va);
            wasm_v128_store(out_b + i, vb);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i], vb = b[i];
            out_a[i] = va; out_b[i] = vb;
        }
        return;
    }
    if (c == 0x01u) {
        if (out_a == b && out_b == a) return;
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const v128_t va0 = wasm_v128_load(a + i),       vb0 = wasm_v128_load(b + i);
            const v128_t va1 = wasm_v128_load(a + i + 16u), vb1 = wasm_v128_load(b + i + 16u);
            const v128_t va2 = wasm_v128_load(a + i + 32u), vb2 = wasm_v128_load(b + i + 32u);
            const v128_t va3 = wasm_v128_load(a + i + 48u), vb3 = wasm_v128_load(b + i + 48u);
            wasm_v128_store(out_a + i, vb0);       wasm_v128_store(out_b + i, va0);
            wasm_v128_store(out_a + i + 16u, vb1); wasm_v128_store(out_b + i + 16u, va1);
            wasm_v128_store(out_a + i + 32u, vb2); wasm_v128_store(out_b + i + 32u, va2);
            wasm_v128_store(out_a + i + 48u, vb3); wasm_v128_store(out_b + i + 48u, va3);
        }
        for (; bytes - i >= 16u; i += 16u) {
            const v128_t va = wasm_v128_load(a + i), vb = wasm_v128_load(b + i);
            wasm_v128_store(out_a + i, vb);
            wasm_v128_store(out_b + i, va);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i], vb = b[i];
            out_a[i] = vb; out_b[i] = va;
        }
        return;
    }
    if (c == 0x02u) {
        const v128_t poly = wasm_i8x16_splat(0x1D);
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const v128_t va0 = wasm_v128_load(a + i),       vb0 = wasm_v128_load(b + i);
            const v128_t va1 = wasm_v128_load(a + i + 16u), vb1 = wasm_v128_load(b + i + 16u);
            const v128_t va2 = wasm_v128_load(a + i + 32u), vb2 = wasm_v128_load(b + i + 32u);
            const v128_t va3 = wasm_v128_load(a + i + 48u), vb3 = wasm_v128_load(b + i + 48u);
            const v128_t u0  = wasm_xtime_vec(wasm_v128_xor(va0, vb0), poly);
            const v128_t u1  = wasm_xtime_vec(wasm_v128_xor(va1, vb1), poly);
            const v128_t u2  = wasm_xtime_vec(wasm_v128_xor(va2, vb2), poly);
            const v128_t u3  = wasm_xtime_vec(wasm_v128_xor(va3, vb3), poly);
            wasm_v128_store(out_a + i,       wasm_v128_xor(va0, u0)); wasm_v128_store(out_b + i,       wasm_v128_xor(vb0, u0));
            wasm_v128_store(out_a + i + 16u, wasm_v128_xor(va1, u1)); wasm_v128_store(out_b + i + 16u, wasm_v128_xor(vb1, u1));
            wasm_v128_store(out_a + i + 32u, wasm_v128_xor(va2, u2)); wasm_v128_store(out_b + i + 32u, wasm_v128_xor(vb2, u2));
            wasm_v128_store(out_a + i + 48u, wasm_v128_xor(va3, u3)); wasm_v128_store(out_b + i + 48u, wasm_v128_xor(vb3, u3));
        }
        for (; bytes - i >= 16u; i += 16u) {
            const v128_t va = wasm_v128_load(a + i), vb = wasm_v128_load(b + i);
            const v128_t u  = wasm_xtime_vec(wasm_v128_xor(va, vb), poly);
            wasm_v128_store(out_a + i, wasm_v128_xor(va, u));
            wasm_v128_store(out_b + i, wasm_v128_xor(vb, u));
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i], vb = b[i];
            const uint8_t u  = wasm_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out_a[i] = static_cast<uint8_t>(va ^ u);
            out_b[i] = static_cast<uint8_t>(vb ^ u);
        }
        return;
    }
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    const v128_t lo_tbl  = wasm_load_lo(c);
    const v128_t hi_tbl  = wasm_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const v128_t va0 = wasm_v128_load(a + i),       vb0 = wasm_v128_load(b + i);
        const v128_t va1 = wasm_v128_load(a + i + 16u), vb1 = wasm_v128_load(b + i + 16u);
        const v128_t va2 = wasm_v128_load(a + i + 32u), vb2 = wasm_v128_load(b + i + 32u);
        const v128_t va3 = wasm_v128_load(a + i + 48u), vb3 = wasm_v128_load(b + i + 48u);
        const v128_t u0  = wasm_mul_vec(wasm_v128_xor(va0, vb0), lo_tbl, hi_tbl, mask_0f);
        const v128_t u1  = wasm_mul_vec(wasm_v128_xor(va1, vb1), lo_tbl, hi_tbl, mask_0f);
        const v128_t u2  = wasm_mul_vec(wasm_v128_xor(va2, vb2), lo_tbl, hi_tbl, mask_0f);
        const v128_t u3  = wasm_mul_vec(wasm_v128_xor(va3, vb3), lo_tbl, hi_tbl, mask_0f);
        wasm_v128_store(out_a + i,       wasm_v128_xor(va0, u0)); wasm_v128_store(out_b + i,       wasm_v128_xor(vb0, u0));
        wasm_v128_store(out_a + i + 16u, wasm_v128_xor(va1, u1)); wasm_v128_store(out_b + i + 16u, wasm_v128_xor(vb1, u1));
        wasm_v128_store(out_a + i + 32u, wasm_v128_xor(va2, u2)); wasm_v128_store(out_b + i + 32u, wasm_v128_xor(vb2, u2));
        wasm_v128_store(out_a + i + 48u, wasm_v128_xor(va3, u3)); wasm_v128_store(out_b + i + 48u, wasm_v128_xor(vb3, u3));
    }
    for (; bytes - i >= 16u; i += 16u) {
        const v128_t va = wasm_v128_load(a + i), vb = wasm_v128_load(b + i);
        const v128_t u  = wasm_mul_vec(wasm_v128_xor(va, vb), lo_tbl, hi_tbl, mask_0f);
        wasm_v128_store(out_a + i, wasm_v128_xor(va, u));
        wasm_v128_store(out_b + i, wasm_v128_xor(vb, u));
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i], vb = b[i];
        const uint8_t u  = wasm_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out_a[i] = static_cast<uint8_t>(va ^ u);
        out_b[i] = static_cast<uint8_t>(vb ^ u);
    }
}

LYNX_NOINLINE void clay_couple_one_wasm_simd128(
    uint8_t*       out,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c == 0x00u) {
        if (out != a) std::memmove(out, a, bytes);
        return;
    }
    if (c == 0x01u) {
        if (out != b) std::memmove(out, b, bytes);
        return;
    }
    if (c == 0x02u) {
        const v128_t poly = wasm_i8x16_splat(0x1D);
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const v128_t va0 = wasm_v128_load(a + i),       vb0 = wasm_v128_load(b + i);
            const v128_t va1 = wasm_v128_load(a + i + 16u), vb1 = wasm_v128_load(b + i + 16u);
            const v128_t va2 = wasm_v128_load(a + i + 32u), vb2 = wasm_v128_load(b + i + 32u);
            const v128_t va3 = wasm_v128_load(a + i + 48u), vb3 = wasm_v128_load(b + i + 48u);
            wasm_v128_store(out + i,       wasm_v128_xor(va0, wasm_xtime_vec(wasm_v128_xor(va0, vb0), poly)));
            wasm_v128_store(out + i + 16u, wasm_v128_xor(va1, wasm_xtime_vec(wasm_v128_xor(va1, vb1), poly)));
            wasm_v128_store(out + i + 32u, wasm_v128_xor(va2, wasm_xtime_vec(wasm_v128_xor(va2, vb2), poly)));
            wasm_v128_store(out + i + 48u, wasm_v128_xor(va3, wasm_xtime_vec(wasm_v128_xor(va3, vb3), poly)));
        }
        for (; bytes - i >= 16u; i += 16u) {
            const v128_t va = wasm_v128_load(a + i), vb = wasm_v128_load(b + i);
            wasm_v128_store(out + i, wasm_v128_xor(va, wasm_xtime_vec(wasm_v128_xor(va, vb), poly)));
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i], vb = b[i];
            out[i] = static_cast<uint8_t>(va ^ wasm_xtime_byte(static_cast<uint8_t>(va ^ vb)));
        }
        return;
    }
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    const v128_t lo_tbl  = wasm_load_lo(c);
    const v128_t hi_tbl  = wasm_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const v128_t va0 = wasm_v128_load(a + i),       vb0 = wasm_v128_load(b + i);
        const v128_t va1 = wasm_v128_load(a + i + 16u), vb1 = wasm_v128_load(b + i + 16u);
        const v128_t va2 = wasm_v128_load(a + i + 32u), vb2 = wasm_v128_load(b + i + 32u);
        const v128_t va3 = wasm_v128_load(a + i + 48u), vb3 = wasm_v128_load(b + i + 48u);
        wasm_v128_store(out + i,       wasm_v128_xor(va0, wasm_mul_vec(wasm_v128_xor(va0, vb0), lo_tbl, hi_tbl, mask_0f)));
        wasm_v128_store(out + i + 16u, wasm_v128_xor(va1, wasm_mul_vec(wasm_v128_xor(va1, vb1), lo_tbl, hi_tbl, mask_0f)));
        wasm_v128_store(out + i + 32u, wasm_v128_xor(va2, wasm_mul_vec(wasm_v128_xor(va2, vb2), lo_tbl, hi_tbl, mask_0f)));
        wasm_v128_store(out + i + 48u, wasm_v128_xor(va3, wasm_mul_vec(wasm_v128_xor(va3, vb3), lo_tbl, hi_tbl, mask_0f)));
    }
    for (; bytes - i >= 16u; i += 16u) {
        const v128_t va = wasm_v128_load(a + i), vb = wasm_v128_load(b + i);
        wasm_v128_store(out + i, wasm_v128_xor(va, wasm_mul_vec(wasm_v128_xor(va, vb), lo_tbl, hi_tbl, mask_0f)));
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i], vb = b[i];
        out[i] = static_cast<uint8_t>(va ^ wasm_gf8_byte(c, static_cast<uint8_t>(va ^ vb)));
    }
}

LYNX_NOINLINE void clay_lincomb2_wasm_simd128(
    uint8_t*       out,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c0 == 0u) { wasm_scale_one(out, src1, c1, bytes); return; }
    if (c1 == 0u) { wasm_scale_one(out, src0, c0, bytes); return; }
    if (c0 == 1u && c1 == 1u) {
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            wasm_v128_store(out + i,       wasm_v128_xor(wasm_v128_load(src0 + i),       wasm_v128_load(src1 + i)));
            wasm_v128_store(out + i + 16u, wasm_v128_xor(wasm_v128_load(src0 + i + 16u), wasm_v128_load(src1 + i + 16u)));
            wasm_v128_store(out + i + 32u, wasm_v128_xor(wasm_v128_load(src0 + i + 32u), wasm_v128_load(src1 + i + 32u)));
            wasm_v128_store(out + i + 48u, wasm_v128_xor(wasm_v128_load(src0 + i + 48u), wasm_v128_load(src1 + i + 48u)));
        }
        for (; bytes - i >= 16u; i += 16u) {
            wasm_v128_store(out + i, wasm_v128_xor(wasm_v128_load(src0 + i), wasm_v128_load(src1 + i)));
        }
        for (; i < bytes; ++i) out[i] = static_cast<uint8_t>(src0[i] ^ src1[i]);
        return;
    }
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    const v128_t lo0 = wasm_load_lo(c0), hi0 = wasm_load_hi(c0);
    const v128_t lo1 = wasm_load_lo(c1), hi1 = wasm_load_hi(c1);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const v128_t p0 = wasm_v128_xor(wasm_mul_vec(wasm_v128_load(src0 + i),       lo0, hi0, mask_0f),
                                        wasm_mul_vec(wasm_v128_load(src1 + i),       lo1, hi1, mask_0f));
        const v128_t p1 = wasm_v128_xor(wasm_mul_vec(wasm_v128_load(src0 + i + 16u), lo0, hi0, mask_0f),
                                        wasm_mul_vec(wasm_v128_load(src1 + i + 16u), lo1, hi1, mask_0f));
        const v128_t p2 = wasm_v128_xor(wasm_mul_vec(wasm_v128_load(src0 + i + 32u), lo0, hi0, mask_0f),
                                        wasm_mul_vec(wasm_v128_load(src1 + i + 32u), lo1, hi1, mask_0f));
        const v128_t p3 = wasm_v128_xor(wasm_mul_vec(wasm_v128_load(src0 + i + 48u), lo0, hi0, mask_0f),
                                        wasm_mul_vec(wasm_v128_load(src1 + i + 48u), lo1, hi1, mask_0f));
        wasm_v128_store(out + i,       p0);
        wasm_v128_store(out + i + 16u, p1);
        wasm_v128_store(out + i + 32u, p2);
        wasm_v128_store(out + i + 48u, p3);
    }
    for (; bytes - i >= 16u; i += 16u) {
        wasm_v128_store(out + i, wasm_v128_xor(
            wasm_mul_vec(wasm_v128_load(src0 + i), lo0, hi0, mask_0f),
            wasm_mul_vec(wasm_v128_load(src1 + i), lo1, hi1, mask_0f)));
    }
    for (; i < bytes; ++i) {
        out[i] = static_cast<uint8_t>(wasm_gf8_byte(c0, src0[i]) ^ wasm_gf8_byte(c1, src1[i]));
    }
}

LYNX_NOINLINE void clay_encode_group_q4_wasm_simd128(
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
    const uint32_t sp0 = (has_perm ? static_cast<uint32_t>(args->slot_perm[0]) : 0u) * s;
    const uint32_t sp1 = (has_perm ? static_cast<uint32_t>(args->slot_perm[1]) : 1u) * s;
    const uint32_t sp2 = (has_perm ? static_cast<uint32_t>(args->slot_perm[2]) : 2u) * s;
    const uint32_t sp3 = (has_perm ? static_cast<uint32_t>(args->slot_perm[3]) : 3u) * s;

    const bool xc1 = (real_cnt == 4u) && wasm_is_xor_conv1(args->h_grp);
    uint8_t cs_v[4]{}, cs_d[4]{};
    const bool xc_col = (!xc1 && real_cnt == 4u) && wasm_is_col_scaled_xorconv1(args->h_grp, cs_v, cs_d);
    const bool use_xc = xc1 || xc_col;
    const uint8_t b_c = xc_col ? static_cast<uint8_t>(cs_v[1] ^ cs_v[3]) : static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]);
    const uint8_t c_c = xc_col ? static_cast<uint8_t>(cs_v[2] ^ cs_v[3]) : static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]);
    const uint8_t d_c = xc_col ? cs_v[3] : args->h_grp[0][3];
    const lynx_internal::Gf8NibbleTables* tbl = &lynx_internal::kGf8Tables;

    const uint32_t n_fib_tot  = alpha >> 2u;
    const uint32_t fib_beg    = args->fiber_begin;
    const uint32_t fib_end    = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    const bool     compact_bp = ((args->reserved0 & 1u) != 0u);

    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        const uint32_t base = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
        const uint32_t z0 = base + sp0, z1 = base + sp1, z2 = base + sp2, z3 = base + sp3;
        auto get_zf = [&](uint32_t u) noexcept -> uint32_t {
            return (u == 0u) ? z0 : ((u == 1u) ? z1 : ((u == 2u) ? z2 : z3));
        };
        const uint8_t* in_p[4][4]{};
        for (uint32_t j = 0u; j < real_cnt; ++j) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t zu = get_zf(u);
                const uint32_t z_orig = (args->plane_map != nullptr)
                                            ? static_cast<uint32_t>(args->plane_map[zu])
                                            : zu;
                const uint32_t pslot = static_cast<uint32_t>(args->l2p_ptrs[j][z_orig]);
                in_p[u][j] = (args->data_ptrs[j] != nullptr)
                                 ? (args->data_ptrs[j] + static_cast<std::size_t>(pslot) * sub_b)
                                 : (args->subpkt_ptrs[j][pslot] + args->subpkt_off);
            }
        }
        uint8_t* bp_u[4];
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t slot_u = has_perm ? static_cast<uint32_t>(args->slot_perm[u]) : u;
            const uint32_t bp_idx = compact_bp ? ((fidx - fib_beg) * 4u + slot_u) : get_zf(u);
            bp_u[u] = args->b_par + static_cast<std::size_t>(bp_idx) * 4u * len;
        }

        std::size_t i = 0u;
        if (len >= 16u) {
            i = wasm_encode_group_q4_simd_fiber(
                args, in_p, bp_u, len, real_cnt, accum, c,
                use_xc, xc_col, b_c, c_c, d_c, cs_d, tbl);
        }
        if (i < len) {
            wasm_encode_group_q4_scalar_tail(args, in_p, bp_u, i, len, real_cnt, accum, c);
        }
    }
}

LYNX_NOINLINE void clay_uncouple_parity_q4_wasm_simd128(
    const ClayUncoupleParityQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->alpha < 4u || args->dim_stride == 0u) return;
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
                uint8_t* dst = args->parity_ptrs[u] + static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
                const uint8_t* src = args->b_par + (static_cast<std::size_t>(bp_z[u]) * 4u + u) * len;
                wasm_scale_one(dst, src, args->row_scale[u], len);
            }
            for (uint32_t u = 1u; u < 4u; ++u) {
                for (uint32_t j = 0u; j < u; ++j) {
                    uint8_t* out1 = args->parity_ptrs[j] + static_cast<std::size_t>(args->l2p_ptrs[j][z_f[u]]) * sub_b;
                    uint8_t* out2 = args->parity_ptrs[u] + static_cast<std::size_t>(args->l2p_ptrs[u][z_f[j]]) * sub_b;
                    const uint8_t* bp1 = args->b_par + (static_cast<std::size_t>(bp_z[u]) * 4u + j) * len;
                    const uint8_t* bp2 = args->b_par + (static_cast<std::size_t>(bp_z[j]) * 4u + u) * len;
                    wasm_scale_one(out1, bp1, args->row_scale[j], len);
                    wasm_scale_one(out2, bp2, args->row_scale[u], len);
                    clay_couple_pair_wasm_simd128(out1, out2, out1, out2, c, len);
                }
            }
            continue;
        }
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint8_t* dst = args->parity_ptrs[u] + static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
            const uint8_t* src = args->b_par + (static_cast<std::size_t>(bp_z[u]) * 4u + u) * len;
            std::memcpy(dst, src, len);
        }
        for (uint32_t u = 1u; u < 4u; ++u) {
            for (uint32_t j = 0u; j < u; ++j) {
                uint8_t* out1 = args->parity_ptrs[j] + static_cast<std::size_t>(args->l2p_ptrs[j][z_f[u]]) * sub_b;
                uint8_t* out2 = args->parity_ptrs[u] + static_cast<std::size_t>(args->l2p_ptrs[u][z_f[j]]) * sub_b;
                const uint8_t* bp1 = args->b_par + (static_cast<std::size_t>(bp_z[u]) * 4u + j) * len;
                const uint8_t* bp2 = args->b_par + (static_cast<std::size_t>(bp_z[j]) * 4u + u) * len;
                clay_couple_pair_wasm_simd128(out1, out2, bp1, bp2, c, len);
            }
        }
    }
}

LYNX_NOINLINE void clay_encode_fused_pair_q4_wasm_simd128(
    const ClayEncodeFusedPairQ4Args* fargs) noexcept {
    if (!fargs || fargs->n_grps == 0u || fargs->n_grps > 3u || !fargs->grps[0]) return;
    const ClayEncodeGroupQ4Args* g0 = fargs->grps[0];
    const std::size_t full_len = g0->len;
    const uint32_t    alpha    = g0->alpha;
    const uint32_t    s        = g0->dim_stride;
    if (full_len == 0u || alpha < 4u || s == 0u) return;

    const uint32_t n_fib_tot = alpha >> 2u;
    const uint32_t fib_beg   = g0->fiber_begin;
    const uint32_t fib_end   = (g0->fiber_end == 0u || g0->fiber_end > n_fib_tot) ? n_fib_tot : g0->fiber_end;
    if (fib_beg >= fib_end) return;

    const uint32_t step = 4u * s;
    constexpr std::size_t kSub = 128u;
    alignas(64) uint8_t fbuf[16u * kSub];

    ClayEncodeGroupQ4Args lg_arr[3];
    auto init_lg = [&](uint32_t gi) noexcept {
        lg_arr[gi]            = *fargs->grps[gi];
        lg_arr[gi].b_par      = fbuf;
        lg_arr[gi].accumulate = (gi == 0u) ? g0->accumulate : 1u;
        lg_arr[gi].reserved0  = static_cast<uint8_t>(lg_arr[gi].reserved0 | 1u);
    };
    init_lg(0u);
    if (fargs->n_grps > 1u) init_lg(1u);
    if (fargs->n_grps > 2u) init_lg(2u);

    ClayUncoupleParityQ4Args lu;
    uint8_t base_nt = 0u;
    if (fargs->uncouple != nullptr) {
        lu             = *fargs->uncouple;
        base_nt        = lu.use_nt_stores;
        lu.b_par       = fbuf;
        lu.reserved[0] = static_cast<uint8_t>(lu.reserved[0] | 1u);
    }

    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        if (fargs->verify_nonzero != nullptr && *fargs->verify_nonzero != 0u) return;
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
                    lg.data_ptrs[j] = (gsrc->data_ptrs[j] != nullptr) ? (gsrc->data_ptrs[j] + off) : nullptr;
                }
                lg.subpkt_off  = gsrc->subpkt_off + off;
                lg.len         = slen;
                lg.fiber_begin = fidx;
                lg.fiber_end   = fidx + 1u;
                clay_encode_group_q4_wasm_simd128(&lg);
            }
            if (fargs->uncouple != nullptr) {
                const ClayUncoupleParityQ4Args* usrc = fargs->uncouple;
                for (uint32_t u = 0u; u < 4u; ++u) {
                    lu.parity_ptrs[u] = usrc->parity_ptrs[u] + off;
                }
                lu.len           = slen;
                lu.use_nt_stores = (base_nt != 0u && (off & 63u) == 0u && (slen & 63u) == 0u) ? 1u : 0u;
                lu.fiber_begin   = fidx;
                lu.fiber_end     = fidx + 1u;
                clay_uncouple_parity_q4_wasm_simd128(&lu);
            } else if (fargs->verify_nonzero != nullptr) {
                v128_t nz_v = wasm_i8x16_splat(0);
                const std::size_t tot = (slen <= kSub) ? (16u * slen) : (16u * kSub);
                std::size_t k = 0u;
                for (; k + 16u <= tot; k += 16u) {
                    nz_v = wasm_v128_or(nz_v, wasm_v128_load(fbuf + k));
                }
                uint8_t nz_b = 0u;
                for (; k < tot; ++k) nz_b = static_cast<uint8_t>(nz_b | fbuf[k]);
                if (nz_b != 0u || wasm_v128_any_true(nz_v)) {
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

LYNX_NOINLINE void clay_couple_matvec_r4_batch_wasm_simd128(
    const ClayCoupleMatvecR4Args* jobs,
    std::size_t                   job_count) noexcept {
    if (!jobs || job_count == 0u) return;

    for (std::size_t ji = 0u; ji < job_count; ++ji) {
        const ClayCoupleMatvecR4Args& job = jobs[ji];
        const std::size_t len    = job.len;
        const uint32_t    n_rows = job.n_rows;
        if (len == 0u || n_rows == 0u || n_rows > 4u) continue;

        const v128_t  mask_0f = wasm_i8x16_splat(0x0F);
        const v128_t  zero    = wasm_i8x16_splat(0);
        const v128_t  poly    = wasm_i8x16_splat(0x1D);
        const uint8_t c       = job.coupling_c;
        const v128_t  lo_c    = wasm_load_lo(c),          hi_c   = wasm_load_hi(c);
        const v128_t  lo_ic   = wasm_load_lo(job.inv_c),  hi_ic  = wasm_load_hi(job.inv_c);
        const v128_t  lo_ic1  = wasm_load_lo(job.inv_c_c1), hi_ic1 = wasm_load_hi(job.inv_c_c1);
        const uint8_t mode    = job.uncouple_mode;

        if (mode == 3u && n_rows == 4u) {
            std::size_t i = 0u;
            for (; len - i >= 16u; i += 16u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const v128_t bv = wasm_v128_load(job.single_ptrs[j] + i);
                    if (j == job.uf_slot) {
                        wasm_v128_store(job.out_ptrs[j] + i, bv);
                    } else if (job.peer_ptrs[j] != nullptr) {
                        const v128_t pv = wasm_v128_load(job.peer_ptrs[j] + i);
                        if (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u) {
                            wasm_v128_store(job.out_ptrs[j] + i, wasm_v128_xor(pv, wasm_mul_vec(wasm_v128_xor(bv, pv), lo_ic, hi_ic, mask_0f)));
                        } else {
                            wasm_v128_store(job.out_ptrs[j] + i, wasm_v128_xor(wasm_mul_vec(bv, lo_ic, hi_ic, mask_0f),
                                                                               wasm_mul_vec(pv, lo_ic1, hi_ic1, mask_0f)));
                        }
                    } else {
                        wasm_v128_store(job.out_ptrs[j] + i, wasm_mul_vec(bv, lo_ic, hi_ic, mask_0f));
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
                            wasm_gf8_byte(job.inv_c, bv) ^ wasm_gf8_byte(job.inv_c_c1, job.peer_ptrs[j][i]));
                    } else {
                        job.out_ptrs[j][i] = wasm_gf8_byte(job.inv_c, bv);
                    }
                }
            }
            continue;
        }

        v128_t  nz_vec = zero;
        uint8_t nz_s   = 0u;
        std::size_t i = 0u;
        for (; len - i >= 16u; i += 16u) {
            v128_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const v128_t   x    = wasm_v128_load(job.single_ptrs[k] + i);
                const v128_t   x_lo = wasm_v128_and(x, mask_0f);
                const v128_t   x_hi = wasm_hi_nib(x, mask_0f);
                const uint8_t* w    = job.single_w + k * 4u;
                a0 = wasm_muladd_nibs(a0, x, x_lo, x_hi, w[0]);
                if (n_rows > 1u) a1 = wasm_muladd_nibs(a1, x, x_lo, x_hi, w[1]);
                if (n_rows > 2u) a2 = wasm_muladd_nibs(a2, x, x_lo, x_hi, w[2]);
                if (n_rows > 3u) a3 = wasm_muladd_nibs(a3, x, x_lo, x_hi, w[3]);
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                const v128_t   aa   = wasm_v128_load(job.pair_a[k] + i);
                const v128_t   ba   = wasm_v128_load(job.pair_b[k] + i);
                const v128_t   d    = wasm_v128_xor(aa, ba);
                const v128_t   t    = (c == 0x02u) ? wasm_xtime_vec(d, poly) : wasm_mul_vec(d, lo_c, hi_c, mask_0f);
                const v128_t   v    = wasm_v128_xor(aa, t);
                const v128_t   v_lo = wasm_v128_and(v, mask_0f);
                const v128_t   v_hi = wasm_hi_nib(v, mask_0f);
                const uint8_t* w    = job.pair_w + k * 4u;
                a0 = wasm_muladd_nibs(a0, v, v_lo, v_hi, w[0]);
                if (n_rows > 1u) a1 = wasm_muladd_nibs(a1, v, v_lo, v_hi, w[1]);
                if (n_rows > 2u) a2 = wasm_muladd_nibs(a2, v, v_lo, v_hi, w[2]);
                if (n_rows > 3u) a3 = wasm_muladd_nibs(a3, v, v_lo, v_hi, w[3]);
            }
            if (mode == 0u) {
                wasm_v128_store(job.out_ptrs[0] + i, a0);
                if (n_rows > 1u) wasm_v128_store(job.out_ptrs[1] + i, a1);
                if (n_rows > 2u) wasm_v128_store(job.out_ptrs[2] + i, a2);
                if (n_rows > 3u) wasm_v128_store(job.out_ptrs[3] + i, a3);
            } else if (mode == 1u) {
                auto store_mode1_slot = [&](uint32_t j, v128_t av) noexcept {
                    if (j == job.uf_slot) {
                        wasm_v128_store(job.out_ptrs[j] + i, av);
                    } else if (job.peer_ptrs[j] != nullptr) {
                        const v128_t pv = wasm_v128_load(job.peer_ptrs[j] + i);
                        if (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u) {
                            wasm_v128_store(job.out_ptrs[j] + i, wasm_v128_xor(pv, wasm_mul_vec(wasm_v128_xor(av, pv), lo_ic, hi_ic, mask_0f)));
                        } else {
                            wasm_v128_store(job.out_ptrs[j] + i, wasm_v128_xor(wasm_mul_vec(av, lo_ic, hi_ic, mask_0f),
                                                                               wasm_mul_vec(pv, lo_ic1, hi_ic1, mask_0f)));
                        }
                    } else {
                        wasm_v128_store(job.out_ptrs[j] + i, wasm_mul_vec(av, lo_ic, hi_ic, mask_0f));
                    }
                };
                store_mode1_slot(0u, a0);
                store_mode1_slot(1u, a1);
                store_mode1_slot(2u, a2);
                store_mode1_slot(3u, a3);
            } else {
                nz_vec = wasm_v128_or(nz_vec, wasm_v128_or(wasm_v128_or(a0, a1), wasm_v128_or(a2, a3)));
            }
        }
        for (; i < len; ++i) {
            uint8_t acc[4] = {0u, 0u, 0u, 0u};
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const uint8_t x = job.single_ptrs[k][i];
                const uint8_t* w = job.single_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r)
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ wasm_gf8_byte(w[r], x));
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                const uint8_t a = job.pair_a[k][i];
                const uint8_t b = job.pair_b[k][i];
                const uint8_t v = static_cast<uint8_t>(a ^ wasm_gf8_byte(c, static_cast<uint8_t>(a ^ b)));
                const uint8_t* w = job.pair_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r)
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ wasm_gf8_byte(w[r], v));
            }
            if (mode == 0u) {
                for (uint32_t r = 0u; r < n_rows; ++r) job.out_ptrs[r][i] = acc[r];
            } else if (mode == 1u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (j == job.uf_slot) {
                        job.out_ptrs[j][i] = acc[j];
                    } else if (job.peer_ptrs[j] != nullptr) {
                        job.out_ptrs[j][i] = static_cast<uint8_t>(
                            wasm_gf8_byte(job.inv_c, acc[j]) ^
                            wasm_gf8_byte(job.inv_c_c1, job.peer_ptrs[j][i]));
                    } else {
                        job.out_ptrs[j][i] = wasm_gf8_byte(job.inv_c, acc[j]);
                    }
                }
            } else {
                for (uint32_t r = 0u; r < n_rows; ++r) nz_s = static_cast<uint8_t>(nz_s | acc[r]);
            }
        }
        if (mode == 2u && (nz_s != 0u || wasm_v128_any_true(nz_vec))) {
            if (job.out_nonzero != nullptr) {
                *job.out_nonzero = 1u;
                return;
            }
        }
    }
}

LYNX_NOINLINE void clay_sparse_matvec_4row_batch_wasm_simd128(
    const ClaySparse4RowTile* tiles,
    std::size_t               tile_count,
    std::size_t               len) noexcept {
    if (!tiles || tile_count == 0u || len == 0u) return;

    for (std::size_t ti = 0u; ti < tile_count; ++ti) {
        const ClaySparse4RowTile& t = tiles[ti];
        if (t.n_rows == 0u || t.n_rows > 4u) continue;
        if (t.n_cols == 0u) {
            for (uint32_t r = 0u; r < t.n_rows; ++r) std::memset(t.out_ptrs[r], 0, len);
            continue;
        }
        const v128_t   mask_0f = wasm_i8x16_splat(0x0F);
        const v128_t   zero    = wasm_i8x16_splat(0);
        const uint32_t n_rows  = t.n_rows;
        std::size_t i = 0u;
        for (; len - i >= 16u; i += 16u) {
            v128_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (std::size_t c = 0u; c < t.n_cols; ++c) {
                const uint8_t* w = t.col_w + c * 4u;
                const uint8_t w_or = static_cast<uint8_t>(
                    w[0] | ((n_rows > 1u) ? w[1] : 0u) |
                    ((n_rows > 2u) ? w[2] : 0u) | ((n_rows > 3u) ? w[3] : 0u));
                if (w_or == 0u) continue;
                const v128_t x = wasm_v128_load(t.col_ptrs[c] + i);
                if (w_or == 1u) {
                    if (w[0] != 0u) a0 = wasm_v128_xor(a0, x);
                    if (n_rows > 1u && w[1] != 0u) a1 = wasm_v128_xor(a1, x);
                    if (n_rows > 2u && w[2] != 0u) a2 = wasm_v128_xor(a2, x);
                    if (n_rows > 3u && w[3] != 0u) a3 = wasm_v128_xor(a3, x);
                    continue;
                }
                const v128_t x_lo = wasm_v128_and(x, mask_0f);
                const v128_t x_hi = wasm_hi_nib(x, mask_0f);
                a0 = wasm_muladd_nibs(a0, x, x_lo, x_hi, w[0]);
                if (n_rows > 1u) a1 = wasm_muladd_nibs(a1, x, x_lo, x_hi, w[1]);
                if (n_rows > 2u) a2 = wasm_muladd_nibs(a2, x, x_lo, x_hi, w[2]);
                if (n_rows > 3u) a3 = wasm_muladd_nibs(a3, x, x_lo, x_hi, w[3]);
            }
            wasm_v128_store(t.out_ptrs[0] + i, a0);
            if (n_rows > 1u) wasm_v128_store(t.out_ptrs[1] + i, a1);
            if (n_rows > 2u) wasm_v128_store(t.out_ptrs[2] + i, a2);
            if (n_rows > 3u) wasm_v128_store(t.out_ptrs[3] + i, a3);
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
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ wasm_gf8_byte(w[r], x));
            }
            for (uint32_t r = 0u; r < n_rows; ++r) t.out_ptrs[r][i] = acc[r];
        }
    }
}

LYNX_NOINLINE void clay_uncouple_pair_q4_wasm_simd128(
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

    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    const v128_t lo_ic1  = wasm_load_lo(ic1), hi_ic1 = wasm_load_hi(ic1);
    const v128_t lo_c    = wasm_load_lo(c),   hi_c   = wasm_load_hi(c);
    const v128_t lo_k00  = wasm_load_lo(k00), hi_k00 = wasm_load_hi(k00);
    const v128_t lo_k01  = wasm_load_lo(k01), hi_k01 = wasm_load_hi(k01);
    const v128_t lo_k10  = wasm_load_lo(k10), hi_k10 = wasm_load_hi(k10);
    const v128_t lo_k11  = wasm_load_lo(k11), hi_k11 = wasm_load_hi(k11);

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
            const v128_t vx0 = wasm_v128_load(x0 + i), vx1 = wasm_v128_load(x1 + i);
            const v128_t vy0 = wasm_v128_load(y0 + i), vy1 = wasm_v128_load(y1 + i);
            wasm_v128_store(d0_s0 + i, wasm_mul_vec(vx0, lo_ic1, hi_ic1, mask_0f));
            wasm_v128_store(d0_s1 + i, wasm_mul_vec(vx1, lo_ic1, hi_ic1, mask_0f));
            wasm_v128_store(d1_s0 + i, wasm_mul_vec(vy0, lo_ic1, hi_ic1, mask_0f));
            wasm_v128_store(d1_s1 + i, wasm_mul_vec(vy1, lo_ic1, hi_ic1, mask_0f));
            if (!kf) {
                wasm_v128_store(d0_e0 + i, wasm_v128_load(u0 + i));
                wasm_v128_store(d1_e1 + i, wasm_v128_load(u1 + i));
                const v128_t b01 = wasm_v128_load(v0 + i), b10 = wasm_v128_load(v1 + i);
                const v128_t t   = wasm_mul_vec(wasm_v128_xor(b01, b10), lo_c, hi_c, mask_0f);
                wasm_v128_store(d0_e1 + i, wasm_v128_xor(b01, t));
                wasm_v128_store(d1_e0 + i, wasm_v128_xor(b10, t));
            } else {
                const v128_t b00 = wasm_v128_xor(wasm_v128_load(u0 + i), wasm_v128_xor(wasm_mul_vec(vx0, lo_k00, hi_k00, mask_0f), wasm_mul_vec(vx1, lo_k01, hi_k01, mask_0f)));
                const v128_t b11 = wasm_v128_xor(wasm_v128_load(u1 + i), wasm_v128_xor(wasm_mul_vec(vy0, lo_k10, hi_k10, mask_0f), wasm_mul_vec(vy1, lo_k11, hi_k11, mask_0f)));
                wasm_v128_store(d0_e0 + i, b00);
                wasm_v128_store(d1_e1 + i, b11);
                const v128_t b01 = wasm_v128_xor(wasm_v128_load(v0 + i), wasm_v128_xor(wasm_mul_vec(vy0, lo_k00, hi_k00, mask_0f), wasm_mul_vec(vy1, lo_k01, hi_k01, mask_0f)));
                const v128_t b10 = wasm_v128_xor(wasm_v128_load(v1 + i), wasm_v128_xor(wasm_mul_vec(vx0, lo_k10, hi_k10, mask_0f), wasm_mul_vec(vx1, lo_k11, hi_k11, mask_0f)));
                const v128_t t   = wasm_mul_vec(wasm_v128_xor(b01, b10), lo_c, hi_c, mask_0f);
                wasm_v128_store(d0_e1 + i, wasm_v128_xor(b01, t));
                wasm_v128_store(d1_e0 + i, wasm_v128_xor(b10, t));
            }
        }
        for (; i < len; ++i) {
            const uint8_t bx0 = x0[i], bx1 = x1[i], by0 = y0[i], by1 = y1[i];
            d0_s0[i] = wasm_gf8_byte(ic1, bx0);
            d0_s1[i] = wasm_gf8_byte(ic1, bx1);
            d1_s0[i] = wasm_gf8_byte(ic1, by0);
            d1_s1[i] = wasm_gf8_byte(ic1, by1);
            const uint8_t b00 = kf ? static_cast<uint8_t>(u0[i] ^ wasm_gf8_byte(k00, bx0) ^ wasm_gf8_byte(k01, bx1)) : u0[i];
            const uint8_t b11 = kf ? static_cast<uint8_t>(u1[i] ^ wasm_gf8_byte(k10, by0) ^ wasm_gf8_byte(k11, by1)) : u1[i];
            const uint8_t b01 = kf ? static_cast<uint8_t>(v0[i] ^ wasm_gf8_byte(k00, by0) ^ wasm_gf8_byte(k01, by1)) : v0[i];
            const uint8_t b10 = kf ? static_cast<uint8_t>(v1[i] ^ wasm_gf8_byte(k10, bx0) ^ wasm_gf8_byte(k11, bx1)) : v1[i];
            d0_e0[i] = b00;
            d1_e1[i] = b11;
            const uint8_t t = wasm_gf8_byte(c, static_cast<uint8_t>(b01 ^ b10));
            d0_e1[i] = static_cast<uint8_t>(b01 ^ t);
            d1_e0[i] = static_cast<uint8_t>(b10 ^ t);
        }
    }
}

#endif /* LYNX_HAS_WASM_SIMD128_KERNELS */

} // namespace lynx_clay
