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
    const uint8_t hi = static_cast<uint8_t>((x & 0x80u) ? 0x1Bu : 0x00u);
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
        const __m256i poly = _mm256_set1_epi8(0x1B);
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
        const __m256i poly = _mm256_set1_epi8(0x1B);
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
        const __m256i poly = _mm256_set1_epi8(0x1B);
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

inline __m256i avx2_muladd_nibs(
    __m256i acc,
    __m256i x,
    __m256i x_lo,
    __m256i x_hi,
    uint8_t w) noexcept {
    if (w == 0u) {
        return acc;
    }
    if (w == 1u) {
        return _mm256_xor_si256(acc, x);
    }
    const __m256i p = _mm256_xor_si256(
        _mm256_shuffle_epi8(avx2_load_lo256(w), x_lo),
        _mm256_shuffle_epi8(avx2_load_hi256(w), x_hi));
    return _mm256_xor_si256(acc, p);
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
    const __m256i     zero     = _mm256_setzero_si256();
    const __m256i     poly     = _mm256_set1_epi8(0x1B);
    const __m256i     lo_c     = avx2_load_lo256(c);
    const __m256i     hi_c     = avx2_load_hi256(c);

    alignas(32) uint8_t fb[12][32];
    const bool     has_perm = ((args->slot_perm[0] | args->slot_perm[1] |
                                args->slot_perm[2] | args->slot_perm[3]) != 0u);
    const uint32_t sp[4]    = {
        (has_perm ? static_cast<uint32_t>(args->slot_perm[0]) : 0u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[1]) : 1u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[2]) : 2u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[3]) : 3u) * s
    };

    for (uint32_t hi = 0u; hi < alpha; hi += step) {
        for (uint32_t lo = 0u; lo < s; ++lo) {
            const uint32_t base = hi + lo;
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
                bp_u[u] = args->b_par + static_cast<std::size_t>(z_f[u]) * 4u * len;
            }

            std::size_t i = 0u;
            for (; len - i >= 32u; i += 32u) {
                uint32_t fb_idx[4][4]{};
                uint32_t fslot = 0u;
                for (uint32_t u = 1u; u < real_cnt; ++u) {
                    for (uint32_t j = 0u; j < u; ++j) {
                        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[u][j] + i));
                        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[j][u] + i));
                        const __m256i d  = _mm256_xor_si256(va, vb);
                        const __m256i t  = (c == 0x02u)
                                               ? avx2_xtime_vec256(d, zero, poly)
                                               : avx2_mul_vec256(d, lo_c, hi_c, mask_0f);
                        fb_idx[u][j] = fslot;
                        _mm256_store_si256(reinterpret_cast<__m256i*>(fb[fslot++]), _mm256_xor_si256(va, t));
                        fb_idx[j][u] = fslot;
                        _mm256_store_si256(reinterpret_cast<__m256i*>(fb[fslot++]), _mm256_xor_si256(vb, t));
                    }
                }
                for (uint32_t u = 0u; u < 4u; ++u) {
                    __m256i a0 = accum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u[u] + 0u * len + i)) : zero;
                    __m256i a1 = accum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u[u] + 1u * len + i)) : zero;
                    __m256i a2 = accum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u[u] + 2u * len + i)) : zero;
                    __m256i a3 = accum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u[u] + 3u * len + i)) : zero;

                    for (uint32_t j = 0u; j < 4u; ++j) {
                        __m256i vx;
                        uint8_t w0, w1, w2, w3;
                        if (j < real_cnt && u < real_cnt) {
                            vx = (j == u)
                                     ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[u][j] + i))
                                     : _mm256_load_si256(reinterpret_cast<const __m256i*>(fb[fb_idx[u][j]]));
                            w0 = args->h_grp[0][j]; w1 = args->h_grp[1][j];
                            w2 = args->h_grp[2][j]; w3 = args->h_grp[3][j];
                        } else if (j < real_cnt && u >= real_cnt) {
                            vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[u][j] + i));
                            w0 = args->h_grp_c1[0][j]; w1 = args->h_grp_c1[1][j];
                            w2 = args->h_grp_c1[2][j]; w3 = args->h_grp_c1[3][j];
                        } else if (j >= real_cnt && u < real_cnt) {
                            vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p[j][u] + i));
                            w0 = args->h_grp_c[0][j]; w1 = args->h_grp_c[1][j];
                            w2 = args->h_grp_c[2][j]; w3 = args->h_grp_c[3][j];
                        } else {
                            continue;
                        }
                        const __m256i x_lo = _mm256_and_si256(vx, mask_0f);
                        const __m256i x_hi = _mm256_and_si256(_mm256_srli_epi16(vx, 4), mask_0f);
                        a0 = avx2_muladd_nibs(a0, vx, x_lo, x_hi, w0);
                        a1 = avx2_muladd_nibs(a1, vx, x_lo, x_hi, w1);
                        a2 = avx2_muladd_nibs(a2, vx, x_lo, x_hi, w2);
                        a3 = avx2_muladd_nibs(a3, vx, x_lo, x_hi, w3);
                    }
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u[u] + 0u * len + i), a0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u[u] + 1u * len + i), a1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u[u] + 2u * len + i), a2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u[u] + 3u * len + i), a3);
                }
            }
            for (; i < len; ++i) {
                uint8_t acc[4][4];
                if (accum) {
                    for (uint32_t u = 0u; u < 4u; ++u)
                        for (uint32_t r = 0u; r < 4u; ++r)
                            acc[u][r] = bp_u[u][r * len + i];
                } else {
                    std::memset(acc, 0, sizeof(acc));
                }
                for (uint32_t u = 0u; u < real_cnt; ++u) {
                    const uint8_t x = in_p[u][u][i];
                    for (uint32_t r = 0u; r < 4u; ++r)
                        acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ avx2_gf8_byte(args->h_grp[r][u], x));
                }
                for (uint32_t u = 1u; u < 4u; ++u) {
                    for (uint32_t j = 0u; j < u; ++j) {
                        if (j >= real_cnt) continue;
                        const uint8_t x = in_p[u][j][i];
                        if (u < real_cnt) {
                            const uint8_t y  = in_p[j][u][i];
                            const uint8_t t  = avx2_gf8_byte(c, static_cast<uint8_t>(x ^ y));
                            const uint8_t b1 = static_cast<uint8_t>(x ^ t);
                            const uint8_t b2 = static_cast<uint8_t>(y ^ t);
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ avx2_gf8_byte(args->h_grp[r][j], b1));
                                acc[j][r] = static_cast<uint8_t>(acc[j][r] ^ avx2_gf8_byte(args->h_grp[r][u], b2));
                            }
                        } else {
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ avx2_gf8_byte(args->h_grp_c1[r][j], x));
                                acc[j][r] = static_cast<uint8_t>(acc[j][r] ^ avx2_gf8_byte(args->h_grp_c[r][u], x));
                            }
                        }
                    }
                }
                for (uint32_t u = 0u; u < 4u; ++u)
                    for (uint32_t r = 0u; r < 4u; ++r)
                        bp_u[u][r * len + i] = acc[u][r];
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
    const __m256i     zero    = _mm256_setzero_si256();
    const __m256i     poly    = _mm256_set1_epi8(0x1B);
    const __m256i     lo_c    = avx2_load_lo256(c);
    const __m256i     hi_c    = avx2_load_hi256(c);

    for (uint32_t hi = 0u; hi < alpha; hi += step) {
        for (uint32_t lo = 0u; lo < s; ++lo) {
            const uint32_t z_f[4] = {
                hi + lo,
                hi + lo + s,
                hi + lo + 2u * s,
                hi + lo + 3u * s
            };
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint8_t* dst = args->parity_ptrs[u] +
                    static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
                const uint8_t* src = args->b_par +
                    (static_cast<std::size_t>(z_f[u]) * 4u + u) * len;
                std::memcpy(dst, src, len);
            }
            for (uint32_t u = 1u; u < 4u; ++u) {
                for (uint32_t j = 0u; j < u; ++j) {
                    uint8_t* out1 = args->parity_ptrs[j] +
                        static_cast<std::size_t>(args->l2p_ptrs[j][z_f[u]]) * sub_b;
                    uint8_t* out2 = args->parity_ptrs[u] +
                        static_cast<std::size_t>(args->l2p_ptrs[u][z_f[j]]) * sub_b;
                    const uint8_t* bp1 = args->b_par +
                        (static_cast<std::size_t>(z_f[u]) * 4u + j) * len;
                    const uint8_t* bp2 = args->b_par +
                        (static_cast<std::size_t>(z_f[j]) * 4u + u) * len;
                    std::size_t i = 0u;
                    for (; len - i >= 32u; i += 32u) {
                        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + i));
                        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 + i));
                        const __m256i d  = _mm256_xor_si256(va, vb);
                        const __m256i t  = (c == 0x02u)
                                               ? avx2_xtime_vec256(d, zero, poly)
                                               : avx2_mul_vec256(d, lo_c, hi_c, mask_0f);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + i), _mm256_xor_si256(va, t));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out2 + i), _mm256_xor_si256(vb, t));
                    }
                    for (; i < len; ++i) {
                        const uint8_t va = bp1[i];
                        const uint8_t vb = bp2[i];
                        const uint8_t t  = avx2_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
                        out1[i] = static_cast<uint8_t>(va ^ t);
                        out2[i] = static_cast<uint8_t>(vb ^ t);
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
    const __m256i poly    = _mm256_set1_epi8(0x1B);

    for (std::size_t ji = 0u; ji < job_count; ++ji) {
        const ClayCoupleMatvecR4Args& job = jobs[ji];
        const std::size_t len    = job.len;
        const uint32_t    n_rows = job.n_rows;
        if (len == 0u || n_rows == 0u || n_rows > 4u) {
            continue;
        }
        const uint8_t c      = job.coupling_c;
        const __m256i lo_c   = avx2_load_lo256(c);
        const __m256i hi_c   = avx2_load_hi256(c);
        const __m256i lo_ic  = avx2_load_lo256(job.inv_c);
        const __m256i hi_ic  = avx2_load_hi256(job.inv_c);
        const __m256i lo_ic1 = avx2_load_lo256(job.inv_c_c1);
        const __m256i hi_ic1 = avx2_load_hi256(job.inv_c_c1);
        const uint8_t mode   = job.uncouple_mode;
        if (mode == 3u && n_rows == 4u) {
            std::size_t i = 0u;
            for (; len - i >= 32u; i += 32u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.single_ptrs[j] + i));
                    if (j == job.uf_slot) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i), bv);
                    } else if (job.peer_ptrs[j] != nullptr) {
                        const __m256i p0 = avx2_mul_vec256(bv, lo_ic, hi_ic, mask_0f);
                        const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.peer_ptrs[j] + i));
                        const __m256i p1 = avx2_mul_vec256(pv, lo_ic1, hi_ic1, mask_0f);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i), _mm256_xor_si256(p0, p1));
                    } else {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i),
                            avx2_mul_vec256(bv, lo_ic, hi_ic, mask_0f));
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
                            avx2_gf8_byte(job.inv_c, bv) ^ avx2_gf8_byte(job.inv_c_c1, job.peer_ptrs[j][i]));
                    } else {
                        job.out_ptrs[j][i] = avx2_gf8_byte(job.inv_c, bv);
                    }
                }
            }
            continue;
        }
        __m256i       nz_vec = zero;
        uint8_t       nz_s   = 0u;

        std::size_t i = 0u;
        for (; len - i >= 32u; i += 32u) {
            __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const __m256i x    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.single_ptrs[k] + i));
                const __m256i x_lo = _mm256_and_si256(x, mask_0f);
                const __m256i x_hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
                const uint8_t* w   = job.single_w + k * 4u;
                a0 = avx2_muladd_nibs(a0, x, x_lo, x_hi, w[0]);
                if (n_rows > 1u) a1 = avx2_muladd_nibs(a1, x, x_lo, x_hi, w[1]);
                if (n_rows > 2u) a2 = avx2_muladd_nibs(a2, x, x_lo, x_hi, w[2]);
                if (n_rows > 3u) a3 = avx2_muladd_nibs(a3, x, x_lo, x_hi, w[3]);
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                const __m256i aa   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.pair_a[k] + i));
                const __m256i ba   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.pair_b[k] + i));
                const __m256i d    = _mm256_xor_si256(aa, ba);
                const __m256i t    = (c == 0x02u)
                                         ? avx2_xtime_vec256(d, zero, poly)
                                         : avx2_mul_vec256(d, lo_c, hi_c, mask_0f);
                const __m256i v    = _mm256_xor_si256(aa, t);
                const __m256i v_lo = _mm256_and_si256(v, mask_0f);
                const __m256i v_hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
                const uint8_t* w   = job.pair_w + k * 4u;
                a0 = avx2_muladd_nibs(a0, v, v_lo, v_hi, w[0]);
                if (n_rows > 1u) a1 = avx2_muladd_nibs(a1, v, v_lo, v_hi, w[1]);
                if (n_rows > 2u) a2 = avx2_muladd_nibs(a2, v, v_lo, v_hi, w[2]);
                if (n_rows > 3u) a3 = avx2_muladd_nibs(a3, v, v_lo, v_hi, w[3]);
            }
            if (mode == 0u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[0] + i), a0);
                if (n_rows > 1u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[1] + i), a1);
                if (n_rows > 2u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[2] + i), a2);
                if (n_rows > 3u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[3] + i), a3);
            } else if (mode == 1u) {
                const __m256i acc_v[4] = {a0, a1, a2, a3};
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (j == job.uf_slot) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i), acc_v[j]);
                    } else if (job.peer_ptrs[j] != nullptr) {
                        const __m256i p0 = avx2_mul_vec256(acc_v[j], lo_ic, hi_ic, mask_0f);
                        const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.peer_ptrs[j] + i));
                        const __m256i p1 = avx2_mul_vec256(pv, lo_ic1, hi_ic1, mask_0f);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i), _mm256_xor_si256(p0, p1));
                    } else {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i),
                            avx2_mul_vec256(acc_v[j], lo_ic, hi_ic, mask_0f));
                    }
                }
            } else {
                nz_vec = _mm256_or_si256(nz_vec, _mm256_or_si256(_mm256_or_si256(a0, a1), _mm256_or_si256(a2, a3)));
            }
        }
        for (; i < len; ++i) {
            uint8_t acc[4] = {0u, 0u, 0u, 0u};
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const uint8_t x = job.single_ptrs[k][i];
                const uint8_t* w = job.single_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r)
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ avx2_gf8_byte(w[r], x));
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                const uint8_t a = job.pair_a[k][i];
                const uint8_t b = job.pair_b[k][i];
                const uint8_t v = static_cast<uint8_t>(a ^ avx2_gf8_byte(c, static_cast<uint8_t>(a ^ b)));
                const uint8_t* w = job.pair_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r)
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ avx2_gf8_byte(w[r], v));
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
    const __m256i zero    = _mm256_setzero_si256();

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
        std::size_t i = 0u;
        for (; len - i >= 32u; i += 32u) {
            __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (std::size_t c = 0u; c < t.n_cols; ++c) {
                const __m256i x    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.col_ptrs[c] + i));
                const __m256i x_lo = _mm256_and_si256(x, mask_0f);
                const __m256i x_hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
                const uint8_t* w   = t.col_w + c * 4u;
                a0 = avx2_muladd_nibs(a0, x, x_lo, x_hi, w[0]);
                if (n_rows > 1u) a1 = avx2_muladd_nibs(a1, x, x_lo, x_hi, w[1]);
                if (n_rows > 2u) a2 = avx2_muladd_nibs(a2, x, x_lo, x_hi, w[2]);
                if (n_rows > 3u) a3 = avx2_muladd_nibs(a3, x, x_lo, x_hi, w[3]);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[0] + i), a0);
            if (n_rows > 1u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[1] + i), a1);
            if (n_rows > 2u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[2] + i), a2);
            if (n_rows > 3u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[3] + i), a3);
        }
        for (; i < len; ++i) {
            uint8_t acc[4] = {0u, 0u, 0u, 0u};
            for (std::size_t c = 0u; c < t.n_cols; ++c) {
                const uint8_t x = t.col_ptrs[c][i];
                const uint8_t* w = t.col_w + c * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r)
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ avx2_gf8_byte(w[r], x));
            }
            for (uint32_t r = 0u; r < n_rows; ++r) t.out_ptrs[r][i] = acc[r];
        }
    }
}

} // namespace lynx_clay
