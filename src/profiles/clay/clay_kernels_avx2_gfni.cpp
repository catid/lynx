/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_avx2_gfni.cpp — Isolated x86-64 AVX2+GFNI Clay Coupled-Pair Kernels.
 * Uses strictly VEX-encoded AVX2 + VEX vgf2p8mulb (0 EVEX, 0 ZMM, 0 FMA, 0 vpclmul).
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
    return _mm256_set1_epi8(static_cast<char>(c));
}

inline __m128i avx2_gfni_bcast128(uint8_t c) noexcept {
    return _mm_set1_epi8(static_cast<char>(c));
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
            _mm256_gf2p8mul_epi8(vx, vc256));
    }
    if (bytes - i >= 16u) {
        const __m128i vc128 = avx2_gfni_bcast128(c);
        const __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(out + i),
            _mm_gf2p8mul_epi8(vx, vc128));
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
        const __m256i u  = _mm256_gf2p8mul_epi8(_mm256_xor_si256(va, vb), vc256);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_a + i), _mm256_xor_si256(va, u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_b + i), _mm256_xor_si256(vb, u));
    }
    if (bytes - i >= 16u) {
        const __m128i vc128 = avx2_gfni_bcast128(c);
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i u  = _mm_gf2p8mul_epi8(_mm_xor_si128(va, vb), vc128);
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
        const __m256i u  = _mm256_gf2p8mul_epi8(_mm256_xor_si256(va, vb), vc256);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(va, u));
    }
    if (bytes - i >= 16u) {
        const __m128i vc128 = avx2_gfni_bcast128(c);
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i u  = _mm_gf2p8mul_epi8(_mm_xor_si128(va, vb), vc128);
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
        const __m256i p0 = _mm256_gf2p8mul_epi8(x0, vc0);
        const __m256i p1 = _mm256_gf2p8mul_epi8(x1, vc1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(p0, p1));
    }
    if (bytes - i >= 16u) {
        const __m128i s0 = avx2_gfni_bcast128(c0);
        const __m128i s1 = avx2_gfni_bcast128(c1);
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + i));
        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + i));
        const __m128i p0 = _mm_gf2p8mul_epi8(x0, s0);
        const __m128i p1 = _mm_gf2p8mul_epi8(x1, s1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_xor_si128(p0, p1));
        i += 16u;
    }
    for (; i < bytes; ++i) {
        const uint8_t x0 = src0[i];
        const uint8_t x1 = src1[i];
        out[i] = static_cast<uint8_t>(avx2_gfni_gf8_byte(c0, x0) ^ avx2_gfni_gf8_byte(c1, x1));
    }
}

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
                        const __m256i t  = _mm256_gf2p8mul_epi8(_mm256_xor_si256(va, vb), vc256);
                        fb_idx[u][j] = fslot;
                        _mm256_store_si256(reinterpret_cast<__m256i*>(fb[fslot++]), _mm256_xor_si256(va, t));
                        fb_idx[j][u] = fslot;
                        _mm256_store_si256(reinterpret_cast<__m256i*>(fb[fslot++]), _mm256_xor_si256(vb, t));
                    }
                }
                for (uint32_t u = 0u; u < 4u; ++u) {
                    __m256i a0 = accum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u[u] + 0u * len + i)) : _mm256_setzero_si256();
                    __m256i a1 = accum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u[u] + 1u * len + i)) : _mm256_setzero_si256();
                    __m256i a2 = accum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u[u] + 2u * len + i)) : _mm256_setzero_si256();
                    __m256i a3 = accum ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp_u[u] + 3u * len + i)) : _mm256_setzero_si256();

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
                        a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(vx, avx2_gfni_bcast256(w0)));
                        a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(vx, avx2_gfni_bcast256(w1)));
                        a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(vx, avx2_gfni_bcast256(w2)));
                        a3 = _mm256_xor_si256(a3, _mm256_gf2p8mul_epi8(vx, avx2_gfni_bcast256(w3)));
                    }
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u[u] + 0u * len + i), a0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u[u] + 1u * len + i), a1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u[u] + 2u * len + i), a2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp_u[u] + 3u * len + i), a3);
                }
            }

            /* Scalar tail (< 32B). */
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
                if (want_nt && ((reinterpret_cast<std::uintptr_t>(dst) & 31u) == 0u)) {
                    did_nt = true;
                    for (std::size_t i = 0u; i < len; i += 32u) {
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
                        (static_cast<std::size_t>(z_f[u]) * 4u + j) * len;
                    const uint8_t* bp2 = args->b_par +
                        (static_cast<std::size_t>(z_f[j]) * 4u + u) * len;
                    const bool nt_pair = want_nt &&
                        ((reinterpret_cast<std::uintptr_t>(out1) & 31u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(out2) & 31u) == 0u);
                    if (nt_pair) {
                        did_nt = true;
                        for (std::size_t i = 0u; i < len; i += 32u) {
                            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + i));
                            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 + i));
                            const __m256i t  = _mm256_gf2p8mul_epi8(_mm256_xor_si256(va, vb), vc256);
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(out1 + i), _mm256_xor_si256(va, t));
                            _mm256_stream_si256(reinterpret_cast<__m256i*>(out2 + i), _mm256_xor_si256(vb, t));
                        }
                    } else {
                        std::size_t i = 0u;
                        for (; len - i >= 32u; i += 32u) {
                            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + i));
                            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 + i));
                            const __m256i t  = _mm256_gf2p8mul_epi8(_mm256_xor_si256(va, vb), vc256);
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + i), _mm256_xor_si256(va, t));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out2 + i), _mm256_xor_si256(vb, t));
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
    if (did_nt) {
        _mm_sfence();
    }
}

LYNX_NOINLINE void clay_couple_matvec_r4_batch_avx2_gfni(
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
        const uint8_t     c        = job.coupling_c;
        const __m256i     vc       = avx2_gfni_bcast256(c);
        const std::size_t n_single = job.n_single;
        const std::size_t n_pair   = job.n_pair;
        const uint8_t     mode     = job.uncouple_mode;
        const __m256i     vinv_c   = avx2_gfni_bcast256(job.inv_c);
        const __m256i     vinv_c1  = avx2_gfni_bcast256(job.inv_c_c1);

        if (mode == 3u && n_rows == 4u) {
            std::size_t i = 0u;
            for (; len - i >= 32u; i += 32u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.single_ptrs[j] + i));
                    if (j == job.uf_slot) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i), bv);
                    } else if (job.peer_ptrs[j] != nullptr) {
                        const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.peer_ptrs[j] + i));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i),
                            _mm256_xor_si256(_mm256_gf2p8mul_epi8(bv, vinv_c),
                                             _mm256_gf2p8mul_epi8(pv, vinv_c1)));
                    } else {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i),
                            _mm256_gf2p8mul_epi8(bv, vinv_c));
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
                            avx2_gfni_gf8_byte(job.inv_c, bv) ^
                            avx2_gfni_gf8_byte(job.inv_c_c1, job.peer_ptrs[j][i]));
                    } else {
                        job.out_ptrs[j][i] = avx2_gfni_gf8_byte(job.inv_c, bv);
                    }
                }
            }
            continue;
        }

        __m256i nz_vec = _mm256_setzero_si256();
        uint8_t nz_s   = 0u;
        std::size_t i  = 0u;

        if (n_rows == 4u) {
            for (; len - i >= 32u; i += 32u) {
                __m256i a0 = _mm256_setzero_si256();
                __m256i a1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256();
                __m256i a3 = _mm256_setzero_si256();
                for (std::size_t k = 0u; k < n_single; ++k) {
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.single_ptrs[k] + i));
                    const uint8_t* w = job.single_w + k * 4u;
                    a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(x, avx2_gfni_bcast256(w[0])));
                    a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(x, avx2_gfni_bcast256(w[1])));
                    a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(x, avx2_gfni_bcast256(w[2])));
                    a3 = _mm256_xor_si256(a3, _mm256_gf2p8mul_epi8(x, avx2_gfni_bcast256(w[3])));
                }
                for (std::size_t k = 0u; k < n_pair; ++k) {
                    const __m256i aa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.pair_a[k] + i));
                    const __m256i ba = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.pair_b[k] + i));
                    const __m256i v  = _mm256_xor_si256(aa, _mm256_gf2p8mul_epi8(_mm256_xor_si256(aa, ba), vc));
                    const uint8_t* w = job.pair_w + k * 4u;
                    a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(v, avx2_gfni_bcast256(w[0])));
                    a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(v, avx2_gfni_bcast256(w[1])));
                    a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(v, avx2_gfni_bcast256(w[2])));
                    a3 = _mm256_xor_si256(a3, _mm256_gf2p8mul_epi8(v, avx2_gfni_bcast256(w[3])));
                }
                if (mode == 0u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[0] + i), a0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[1] + i), a1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[2] + i), a2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[3] + i), a3);
                } else if (mode == 1u) {
                    const __m256i acc_v[4] = {a0, a1, a2, a3};
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        if (j == job.uf_slot) {
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i), acc_v[j]);
                        } else if (job.peer_ptrs[j] != nullptr) {
                            const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.peer_ptrs[j] + i));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i),
                                _mm256_xor_si256(_mm256_gf2p8mul_epi8(acc_v[j], vinv_c),
                                                 _mm256_gf2p8mul_epi8(pv, vinv_c1)));
                        } else {
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(job.out_ptrs[j] + i),
                                _mm256_gf2p8mul_epi8(acc_v[j], vinv_c));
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
                        acc[r] = _mm256_xor_si256(acc[r], _mm256_gf2p8mul_epi8(x, avx2_gfni_bcast256(w[r])));
                    }
                }
                for (std::size_t k = 0u; k < n_pair; ++k) {
                    const __m256i aa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.pair_a[k] + i));
                    const __m256i ba = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(job.pair_b[k] + i));
                    const __m256i v  = _mm256_xor_si256(aa, _mm256_gf2p8mul_epi8(_mm256_xor_si256(aa, ba), vc));
                    const uint8_t* w = job.pair_w + k * 4u;
                    for (uint32_t r = 0u; r < n_rows; ++r) {
                        acc[r] = _mm256_xor_si256(acc[r], _mm256_gf2p8mul_epi8(v, avx2_gfni_bcast256(w[r])));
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
                return;
            }
        }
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
        if (t.n_rows == 4u) {
            for (; len - i >= 64u; i += 64u) {
                __m256i a0a = _mm256_setzero_si256(), a0b = _mm256_setzero_si256();
                __m256i a1a = _mm256_setzero_si256(), a1b = _mm256_setzero_si256();
                __m256i a2a = _mm256_setzero_si256(), a2b = _mm256_setzero_si256();
                __m256i a3a = _mm256_setzero_si256(), a3b = _mm256_setzero_si256();
                for (std::size_t c = 0u; c < n_cols; ++c) {
                    const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.col_ptrs[c] + i));
                    const __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.col_ptrs[c] + i + 32u));
                    const uint8_t* w = t.col_w + c * 4u;
                    const __m256i c0 = avx2_gfni_bcast256(w[0]);
                    const __m256i c1 = avx2_gfni_bcast256(w[1]);
                    const __m256i c2 = avx2_gfni_bcast256(w[2]);
                    const __m256i c3 = avx2_gfni_bcast256(w[3]);
                    a0a = _mm256_xor_si256(a0a, _mm256_gf2p8mul_epi8(xa, c0));
                    a0b = _mm256_xor_si256(a0b, _mm256_gf2p8mul_epi8(xb, c0));
                    a1a = _mm256_xor_si256(a1a, _mm256_gf2p8mul_epi8(xa, c1));
                    a1b = _mm256_xor_si256(a1b, _mm256_gf2p8mul_epi8(xb, c1));
                    a2a = _mm256_xor_si256(a2a, _mm256_gf2p8mul_epi8(xa, c2));
                    a2b = _mm256_xor_si256(a2b, _mm256_gf2p8mul_epi8(xb, c2));
                    a3a = _mm256_xor_si256(a3a, _mm256_gf2p8mul_epi8(xa, c3));
                    a3b = _mm256_xor_si256(a3b, _mm256_gf2p8mul_epi8(xb, c3));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[0] + i), a0a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[0] + i + 32u), a0b);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[1] + i), a1a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[1] + i + 32u), a1b);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[2] + i), a2a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[2] + i + 32u), a2b);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[3] + i), a3a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[3] + i + 32u), a3b);
            }
            for (; len - i >= 32u; i += 32u) {
                __m256i a0 = _mm256_setzero_si256();
                __m256i a1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256();
                __m256i a3 = _mm256_setzero_si256();
                for (std::size_t c = 0u; c < n_cols; ++c) {
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.col_ptrs[c] + i));
                    const uint8_t* w = t.col_w + c * 4u;
                    a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(x, avx2_gfni_bcast256(w[0])));
                    a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(x, avx2_gfni_bcast256(w[1])));
                    a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(x, avx2_gfni_bcast256(w[2])));
                    a3 = _mm256_xor_si256(a3, _mm256_gf2p8mul_epi8(x, avx2_gfni_bcast256(w[3])));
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
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.col_ptrs[c] + i));
                    const uint8_t* w = t.col_w + c * 4u;
                    for (uint32_t r = 0u; r < t.n_rows; ++r) {
                        acc[r] = _mm256_xor_si256(acc[r], _mm256_gf2p8mul_epi8(x, avx2_gfni_bcast256(w[r])));
                    }
                }
                for (uint32_t r = 0u; r < t.n_rows; ++r) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.out_ptrs[r] + i), acc[r]);
                }
            }
        }
        for (; i < len; ++i) {
            uint8_t acc[4] = {0u, 0u, 0u, 0u};
            for (std::size_t c = 0u; c < n_cols; ++c) {
                const uint8_t x = t.col_ptrs[c][i];
                const uint8_t* w = t.col_w + c * 4u;
                for (uint32_t r = 0u; r < t.n_rows; ++r) {
                    if (w[r] != 0u) acc[r] = static_cast<uint8_t>(acc[r] ^ avx2_gfni_gf8_byte(w[r], x));
                }
            }
            for (uint32_t r = 0u; r < t.n_rows; ++r) {
                t.out_ptrs[r][i] = acc[r];
            }
        }
    }
}

} // namespace lynx_clay
