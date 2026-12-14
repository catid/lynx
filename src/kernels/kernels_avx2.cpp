/*
 * kernels_avx2.cpp — Isolated x86-64 AVX2 SIMD Kernel Leaf.
 * Uses strictly AVX2 (vpshufb split-nibble); 0 GFNI, 0 PCLMUL, 0 FMA, 0 EVEX.
 */

#include "core/lynx_internal.hpp"

#include <cstring>
#include <immintrin.h>

namespace lynx_internal {

namespace {

inline uint8_t avx2_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

inline __m256i avx2_load_lo256(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(
        reinterpret_cast<const __m128i*>(kGf8Tables.lo[c]));
    return _mm256_broadcastsi128_si256(t);
}

inline __m256i avx2_load_hi256(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(
        reinterpret_cast<const __m128i*>(kGf8Tables.hi[c]));
    return _mm256_broadcastsi128_si256(t);
}

inline __m256i avx2_gf8_mul_vec256(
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

inline __m256i avx2_gf16_deint_mask256() noexcept {
    return _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
}

inline void avx2_gf16_tail(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        k0,
    uint8_t        k1b,
    uint8_t        k01,
    std::size_t    start,
    std::size_t    end,
    bool           add_to_dst) noexcept {
    for (std::size_t i = start; i < end; i += 2u) {
        const uint8_t x0 = src[i];
        const uint8_t x1 = src[i + 1u];
        const uint8_t t0 = avx2_gf8_scalar_byte(k0, x0);
        const uint8_t t1 = avx2_gf8_scalar_byte(k1b, x1);
        const uint8_t t2 = avx2_gf8_scalar_byte(k01, static_cast<uint8_t>(x0 ^ x1));
        const uint8_t y0 = static_cast<uint8_t>(t0 ^ t1);
        const uint8_t y1 = static_cast<uint8_t>(t2 ^ t0);
        if (add_to_dst) {
            dst[i]      = static_cast<uint8_t>(dst[i] ^ y0);
            dst[i + 1u] = static_cast<uint8_t>(dst[i + 1u] ^ y1);
        } else {
            dst[i]      = y0;
            dst[i + 1u] = y1;
        }
    }
}

constexpr std::size_t kAvx2StripBytes = 4096u;

} // namespace

LYNX_NOINLINE void xor_avx2(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i vd = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(vd, vs));
    }
    if (i + 16u <= bytes) {
        const __m128i vd = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i vs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(vd, vs));
        i += 16u;
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

LYNX_NOINLINE void xor_diff_avx2(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(va, vb));
    }
    if (i + 16u <= bytes) {
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(va, vb));
        i += 16u;
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

LYNX_NOINLINE void gf8_mul_avx2(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (coeff == 0u) {
        std::memset(dst, 0, bytes);
        return;
    }
    if (coeff == 1u) {
        if (dst != src) {
            std::memmove(dst, src, bytes);
        }
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo_tbl  = avx2_load_lo256(coeff);
    const __m256i hi_tbl  = avx2_load_hi256(coeff);
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(dst + i),
            avx2_gf8_mul_vec256(vx, lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < bytes; ++i) {
        dst[i] = avx2_gf8_scalar_byte(coeff, src[i]);
    }
}

LYNX_NOINLINE void gf8_muladd_avx2(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_avx2(dst, src, bytes);
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo_tbl  = avx2_load_lo256(coeff);
    const __m256i hi_tbl  = avx2_load_hi256(coeff);
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i vd = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i vp = avx2_gf8_mul_vec256(vx, lo_tbl, hi_tbl, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(vd, vp));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ avx2_gf8_scalar_byte(coeff, src[i]));
    }
}

LYNX_NOINLINE void gf8_muladd_2way_avx2(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo0 = avx2_load_lo256(c0);
    const __m256i hi0 = avx2_load_hi256(c0);
    const __m256i lo1 = avx2_load_lo256(c1);
    const __m256i hi1 = avx2_load_hi256(c1);
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i));
        const __m256i vd = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i p0 = avx2_gf8_mul_vec256(v0, lo0, hi0, mask_0f);
        const __m256i p1 = avx2_gf8_mul_vec256(v1, lo1, hi1, mask_0f);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(vd, _mm256_xor_si256(p0, p1)));
    }
    for (; i < bytes; ++i) {
        const uint8_t p0 = avx2_gf8_scalar_byte(c0, src0[i]);
        const uint8_t p1 = avx2_gf8_scalar_byte(c1, src1[i]);
        dst[i] = static_cast<uint8_t>(dst[i] ^ p0 ^ p1);
    }
}

LYNX_NOINLINE void gf8_muladd_4way_avx2(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    const uint8_t* src2,
    uint8_t        c2,
    const uint8_t* src3,
    uint8_t        c3,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo0 = avx2_load_lo256(c0);
    const __m256i hi0 = avx2_load_hi256(c0);
    const __m256i lo1 = avx2_load_lo256(c1);
    const __m256i hi1 = avx2_load_hi256(c1);
    const __m256i lo2 = avx2_load_lo256(c2);
    const __m256i hi2 = avx2_load_hi256(c2);
    const __m256i lo3 = avx2_load_lo256(c3);
    const __m256i hi3 = avx2_load_hi256(c3);
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src2 + i));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src3 + i));
        __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        acc = _mm256_xor_si256(acc, avx2_gf8_mul_vec256(v0, lo0, hi0, mask_0f));
        acc = _mm256_xor_si256(acc, avx2_gf8_mul_vec256(v1, lo1, hi1, mask_0f));
        acc = _mm256_xor_si256(acc, avx2_gf8_mul_vec256(v2, lo2, hi2, mask_0f));
        acc = _mm256_xor_si256(acc, avx2_gf8_mul_vec256(v3, lo3, hi3, mask_0f));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), acc);
    }
    for (; i < bytes; ++i) {
        const uint8_t p0 = avx2_gf8_scalar_byte(c0, src0[i]);
        const uint8_t p1 = avx2_gf8_scalar_byte(c1, src1[i]);
        const uint8_t p2 = avx2_gf8_scalar_byte(c2, src2[i]);
        const uint8_t p3 = avx2_gf8_scalar_byte(c3, src3[i]);
        dst[i] = static_cast<uint8_t>(dst[i] ^ p0 ^ p1 ^ p2 ^ p3);
    }
}

LYNX_NOINLINE void gf8_matvec_avx2(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (rows == 0u || bytes == 0u) {
        return;
    }
    if (cols == 0u) {
        if (!accumulate) {
            for (std::size_t r = 0u; r < rows; ++r) {
                std::memset(outputs[r], 0, bytes);
            }
        }
        return;
    }

    const __m256i mask_0f = _mm256_set1_epi8(0x0F);

    for (std::size_t off = 0u; off < bytes; off += kAvx2StripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kAvx2StripBytes) ? rem : kAvx2StripBytes;
        const std::size_t vec_end = len & ~std::size_t(31u);

        std::size_t r = 0u;
        for (; r + 4u <= rows; r += 4u) {
            const uint8_t* const row0 = matrix + (r + 0u) * cols;
            const uint8_t* const row1 = matrix + (r + 1u) * cols;
            const uint8_t* const row2 = matrix + (r + 2u) * cols;
            const uint8_t* const row3 = matrix + (r + 3u) * cols;
            uint8_t* const out0 = outputs[r + 0u] + off;
            uint8_t* const out1 = outputs[r + 1u] + off;
            uint8_t* const out2 = outputs[r + 2u] + off;
            uint8_t* const out3 = outputs[r + 3u] + off;

            for (std::size_t i = 0u; i < vec_end; i += 32u) {
                __m256i acc0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + i)) : _mm256_setzero_si256();
                __m256i acc1 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out1 + i)) : _mm256_setzero_si256();
                __m256i acc2 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out2 + i)) : _mm256_setzero_si256();
                __m256i acc3 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out3 + i)) : _mm256_setzero_si256();

                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    const uint8_t c1 = row1[c];
                    const uint8_t c2 = row2[c];
                    const uint8_t c3 = row3[c];
                    if ((c0 | c1 | c2 | c3) == 0u) {
                        continue;
                    }
                    const __m256i vx = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(inputs[c] + off + i));
                    const __m256i lo = _mm256_and_si256(vx, mask_0f);
                    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(vx, 4), mask_0f);
                    if (c0 != 0u) {
                        acc0 = _mm256_xor_si256(acc0, (c0 == 1u) ? vx :
                            _mm256_xor_si256(_mm256_shuffle_epi8(avx2_load_lo256(c0), lo),
                                             _mm256_shuffle_epi8(avx2_load_hi256(c0), hi)));
                    }
                    if (c1 != 0u) {
                        acc1 = _mm256_xor_si256(acc1, (c1 == 1u) ? vx :
                            _mm256_xor_si256(_mm256_shuffle_epi8(avx2_load_lo256(c1), lo),
                                             _mm256_shuffle_epi8(avx2_load_hi256(c1), hi)));
                    }
                    if (c2 != 0u) {
                        acc2 = _mm256_xor_si256(acc2, (c2 == 1u) ? vx :
                            _mm256_xor_si256(_mm256_shuffle_epi8(avx2_load_lo256(c2), lo),
                                             _mm256_shuffle_epi8(avx2_load_hi256(c2), hi)));
                    }
                    if (c3 != 0u) {
                        acc3 = _mm256_xor_si256(acc3, (c3 == 1u) ? vx :
                            _mm256_xor_si256(_mm256_shuffle_epi8(avx2_load_lo256(c3), lo),
                                             _mm256_shuffle_epi8(avx2_load_hi256(c3), hi)));
                    }
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + i), acc0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + i), acc1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out2 + i), acc2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out3 + i), acc3);
            }

            for (std::size_t i = vec_end; i < len; ++i) {
                uint8_t a0 = accumulate ? out0[i] : 0u;
                uint8_t a1 = accumulate ? out1[i] : 0u;
                uint8_t a2 = accumulate ? out2[i] : 0u;
                uint8_t a3 = accumulate ? out3[i] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    const uint8_t c1 = row1[c];
                    const uint8_t c2 = row2[c];
                    const uint8_t c3 = row3[c];
                    if ((c0 | c1 | c2 | c3) == 0u) continue;
                    const uint8_t x = inputs[c][off + i];
                    if (c0 != 0u) a0 = static_cast<uint8_t>(a0 ^ avx2_gf8_scalar_byte(c0, x));
                    if (c1 != 0u) a1 = static_cast<uint8_t>(a1 ^ avx2_gf8_scalar_byte(c1, x));
                    if (c2 != 0u) a2 = static_cast<uint8_t>(a2 ^ avx2_gf8_scalar_byte(c2, x));
                    if (c3 != 0u) a3 = static_cast<uint8_t>(a3 ^ avx2_gf8_scalar_byte(c3, x));
                }
                out0[i] = a0;
                out1[i] = a1;
                out2[i] = a2;
                out3[i] = a3;
            }
        }

        for (; r < rows; ++r) {
            const uint8_t* const row0 = matrix + r * cols;
            uint8_t* const out0 = outputs[r] + off;
            for (std::size_t i = 0u; i < vec_end; i += 32u) {
                __m256i acc0 = accumulate
                    ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + i))
                    : _mm256_setzero_si256();
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    if (c0 == 0u) continue;
                    const __m256i vx = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(inputs[c] + off + i));
                    const __m256i p0 = (c0 == 1u)
                        ? vx
                        : avx2_gf8_mul_vec256(vx, avx2_load_lo256(c0), avx2_load_hi256(c0), mask_0f);
                    acc0 = _mm256_xor_si256(acc0, p0);
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + i), acc0);
            }
            for (std::size_t i = vec_end; i < len; ++i) {
                uint8_t a0 = accumulate ? out0[i] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    if (row0[c] != 0u) {
                        a0 = static_cast<uint8_t>(a0 ^ avx2_gf8_scalar_byte(row0[c], inputs[c][off + i]));
                    }
                }
                out0[i] = a0;
            }
        }
    }
}

LYNX_NOINLINE void gf16_mul_avx2(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) {
        return;
    }
    if (coeff == 0u) {
        std::memset(dst, 0, n);
        return;
    }
    if (coeff == 1u) {
        if (dst != src) {
            std::memmove(dst, src, n);
        }
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);

    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i deint   = avx2_gf16_deint_mask256();
    const __m256i lo_k0   = avx2_load_lo256(k0);
    const __m256i hi_k0   = avx2_load_hi256(k0);
    const __m256i lo_k1b  = avx2_load_lo256(k1b);
    const __m256i hi_k1b  = avx2_load_hi256(k1b);
    const __m256i lo_k01  = avx2_load_lo256(k01);
    const __m256i hi_k01  = avx2_load_hi256(k01);

    std::size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m256i v0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i v1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i s0  = _mm256_shuffle_epi8(v0, deint);
        const __m256i s1  = _mm256_shuffle_epi8(v1, deint);
        const __m256i x0  = _mm256_unpacklo_epi64(s0, s1);
        const __m256i x1  = _mm256_unpackhi_epi64(s0, s1);
        const __m256i x01 = _mm256_xor_si256(x0, x1);

        const __m256i t0 = avx2_gf8_mul_vec256(x0, lo_k0, hi_k0, mask_0f);
        const __m256i t1 = avx2_gf8_mul_vec256(x1, lo_k1b, hi_k1b, mask_0f);
        const __m256i t2 = avx2_gf8_mul_vec256(x01, lo_k01, hi_k01, mask_0f);

        const __m256i y0 = _mm256_xor_si256(t0, t1);
        const __m256i y1 = _mm256_xor_si256(t2, t0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_unpacklo_epi8(y0, y1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_unpackhi_epi8(y0, y1));
    }
    avx2_gf16_tail(dst, src, k0, k1b, k01, i, n, false);
}

LYNX_NOINLINE void gf16_muladd_avx2(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_avx2(dst, src, n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);

    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i deint   = avx2_gf16_deint_mask256();
    const __m256i lo_k0   = avx2_load_lo256(k0);
    const __m256i hi_k0   = avx2_load_hi256(k0);
    const __m256i lo_k1b  = avx2_load_lo256(k1b);
    const __m256i hi_k1b  = avx2_load_hi256(k1b);
    const __m256i lo_k01  = avx2_load_lo256(k01);
    const __m256i hi_k01  = avx2_load_hi256(k01);

    std::size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m256i v0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i v1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i s0  = _mm256_shuffle_epi8(v0, deint);
        const __m256i s1  = _mm256_shuffle_epi8(v1, deint);
        const __m256i x0  = _mm256_unpacklo_epi64(s0, s1);
        const __m256i x1  = _mm256_unpackhi_epi64(s0, s1);
        const __m256i x01 = _mm256_xor_si256(x0, x1);

        const __m256i t0 = avx2_gf8_mul_vec256(x0, lo_k0, hi_k0, mask_0f);
        const __m256i t1 = avx2_gf8_mul_vec256(x1, lo_k1b, hi_k1b, mask_0f);
        const __m256i t2 = avx2_gf8_mul_vec256(x01, lo_k01, hi_k01, mask_0f);

        const __m256i y0 = _mm256_xor_si256(t0, t1);
        const __m256i y1 = _mm256_xor_si256(t2, t0);
        const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d0, _mm256_unpacklo_epi8(y0, y1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(d1, _mm256_unpackhi_epi8(y0, y1)));
    }
    avx2_gf16_tail(dst, src, k0, k1b, k01, i, n, true);
}

LYNX_NOINLINE void gf16_matvec_avx2(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (rows == 0u || n == 0u) {
        return;
    }
    if (cols == 0u) {
        if (!accumulate) {
            for (std::size_t r = 0u; r < rows; ++r) {
                std::memset(outputs[r], 0, n);
            }
        }
        return;
    }

    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i deint   = avx2_gf16_deint_mask256();

    for (std::size_t off = 0u; off < n; off += kAvx2StripBytes) {
        const std::size_t rem = n - off;
        const std::size_t len = (rem < kAvx2StripBytes) ? rem : kAvx2StripBytes;
        const std::size_t vec_end = len & ~std::size_t(63u);

        std::size_t r = 0u;
        for (; r + 2u <= rows; r += 2u) {
            const uint16_t* const row0 = matrix + r * cols;
            const uint16_t* const row1 = matrix + (r + 1u) * cols;
            uint8_t* const out0 = outputs[r] + off;
            uint8_t* const out1 = outputs[r + 1u] + off;

            for (std::size_t i = 0u; i < vec_end; i += 64u) {
                __m256i acc0_lo = _mm256_setzero_si256();
                __m256i acc0_hi = _mm256_setzero_si256();
                __m256i acc1_lo = _mm256_setzero_si256();
                __m256i acc1_hi = _mm256_setzero_si256();

                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf0 = row0[c];
                    const uint16_t cf1 = row1[c];
                    if ((cf0 | cf1) == 0u) continue;

                    const uint8_t* const in_p = inputs[c] + off + i;
                    const __m256i s0 = _mm256_shuffle_epi8(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p)), deint);
                    const __m256i s1 = _mm256_shuffle_epi8(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p + 32u)), deint);
                    const __m256i x0  = _mm256_unpacklo_epi64(s0, s1);
                    const __m256i x1  = _mm256_unpackhi_epi64(s0, s1);
                    const __m256i x01 = _mm256_xor_si256(x0, x1);

                    if (cf0 != 0u) {
                        if (cf0 == 1u) {
                            acc0_lo = _mm256_xor_si256(acc0_lo, x0);
                            acc0_hi = _mm256_xor_si256(acc0_hi, x1);
                        } else {
                            const uint8_t k0  = static_cast<uint8_t>(cf0 & 0xFFu);
                            const uint8_t k1  = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
                            const uint8_t k1b = kGf8Tables.x20[k1];
                            const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                            const __m256i t0 = avx2_gf8_mul_vec256(x0, avx2_load_lo256(k0), avx2_load_hi256(k0), mask_0f);
                            const __m256i t1 = avx2_gf8_mul_vec256(x1, avx2_load_lo256(k1b), avx2_load_hi256(k1b), mask_0f);
                            const __m256i t2 = avx2_gf8_mul_vec256(x01, avx2_load_lo256(k01), avx2_load_hi256(k01), mask_0f);
                            acc0_lo = _mm256_xor_si256(acc0_lo, _mm256_xor_si256(t0, t1));
                            acc0_hi = _mm256_xor_si256(acc0_hi, _mm256_xor_si256(t2, t0));
                        }
                    }
                    if (cf1 != 0u) {
                        if (cf1 == 1u) {
                            acc1_lo = _mm256_xor_si256(acc1_lo, x0);
                            acc1_hi = _mm256_xor_si256(acc1_hi, x1);
                        } else {
                            const uint8_t k0  = static_cast<uint8_t>(cf1 & 0xFFu);
                            const uint8_t k1  = static_cast<uint8_t>((cf1 >> 8u) & 0xFFu);
                            const uint8_t k1b = kGf8Tables.x20[k1];
                            const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                            const __m256i t0 = avx2_gf8_mul_vec256(x0, avx2_load_lo256(k0), avx2_load_hi256(k0), mask_0f);
                            const __m256i t1 = avx2_gf8_mul_vec256(x1, avx2_load_lo256(k1b), avx2_load_hi256(k1b), mask_0f);
                            const __m256i t2 = avx2_gf8_mul_vec256(x01, avx2_load_lo256(k01), avx2_load_hi256(k01), mask_0f);
                            acc1_lo = _mm256_xor_si256(acc1_lo, _mm256_xor_si256(t0, t1));
                            acc1_hi = _mm256_xor_si256(acc1_hi, _mm256_xor_si256(t2, t0));
                        }
                    }
                }

                __m256i r0a = _mm256_unpacklo_epi8(acc0_lo, acc0_hi);
                __m256i r0b = _mm256_unpackhi_epi8(acc0_lo, acc0_hi);
                __m256i r1a = _mm256_unpacklo_epi8(acc1_lo, acc1_hi);
                __m256i r1b = _mm256_unpackhi_epi8(acc1_lo, acc1_hi);
                if (accumulate) {
                    r0a = _mm256_xor_si256(r0a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + i)));
                    r0b = _mm256_xor_si256(r0b, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + i + 32u)));
                    r1a = _mm256_xor_si256(r1a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out1 + i)));
                    r1b = _mm256_xor_si256(r1b, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out1 + i + 32u)));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + i), r0a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + i + 32u), r0b);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + i), r1a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + i + 32u), r1b);
            }

            for (std::size_t i = vec_end; i < len; i += 2u) {
                uint8_t a0_lo = accumulate ? out0[i] : 0u;
                uint8_t a0_hi = accumulate ? out0[i + 1u] : 0u;
                uint8_t a1_lo = accumulate ? out1[i] : 0u;
                uint8_t a1_hi = accumulate ? out1[i + 1u] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf0 = row0[c];
                    const uint16_t cf1 = row1[c];
                    if ((cf0 | cf1) == 0u) continue;
                    const uint8_t x0 = inputs[c][off + i];
                    const uint8_t x1 = inputs[c][off + i + 1u];
                    const uint8_t x01 = static_cast<uint8_t>(x0 ^ x1);
                    if (cf0 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf0 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
                        const uint8_t t0 = avx2_gf8_scalar_byte(k0, x0);
                        const uint8_t t1 = avx2_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                        const uint8_t t2 = avx2_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), x01);
                        a0_lo = static_cast<uint8_t>(a0_lo ^ t0 ^ t1);
                        a0_hi = static_cast<uint8_t>(a0_hi ^ t2 ^ t0);
                    }
                    if (cf1 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf1 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf1 >> 8u) & 0xFFu);
                        const uint8_t t0 = avx2_gf8_scalar_byte(k0, x0);
                        const uint8_t t1 = avx2_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                        const uint8_t t2 = avx2_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), x01);
                        a1_lo = static_cast<uint8_t>(a1_lo ^ t0 ^ t1);
                        a1_hi = static_cast<uint8_t>(a1_hi ^ t2 ^ t0);
                    }
                }
                out0[i] = a0_lo; out0[i + 1u] = a0_hi;
                out1[i] = a1_lo; out1[i + 1u] = a1_hi;
            }
        }

        for (; r < rows; ++r) {
            const uint16_t* const row0 = matrix + r * cols;
            uint8_t* const out0 = outputs[r] + off;
            for (std::size_t i = 0u; i < vec_end; i += 64u) {
                __m256i acc_lo = _mm256_setzero_si256();
                __m256i acc_hi = _mm256_setzero_si256();
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf = row0[c];
                    if (cf == 0u) continue;
                    const uint8_t* const in_p = inputs[c] + off + i;
                    const __m256i s0 = _mm256_shuffle_epi8(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p)), deint);
                    const __m256i s1 = _mm256_shuffle_epi8(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_p + 32u)), deint);
                    const __m256i x0 = _mm256_unpacklo_epi64(s0, s1);
                    const __m256i x1 = _mm256_unpackhi_epi64(s0, s1);
                    if (cf == 1u) {
                        acc_lo = _mm256_xor_si256(acc_lo, x0);
                        acc_hi = _mm256_xor_si256(acc_hi, x1);
                    } else {
                        const uint8_t k0  = static_cast<uint8_t>(cf & 0xFFu);
                        const uint8_t k1  = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                        const uint8_t k1b = kGf8Tables.x20[k1];
                        const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                        const __m256i x01 = _mm256_xor_si256(x0, x1);
                        const __m256i t0 = avx2_gf8_mul_vec256(x0, avx2_load_lo256(k0), avx2_load_hi256(k0), mask_0f);
                        const __m256i t1 = avx2_gf8_mul_vec256(x1, avx2_load_lo256(k1b), avx2_load_hi256(k1b), mask_0f);
                        const __m256i t2 = avx2_gf8_mul_vec256(x01, avx2_load_lo256(k01), avx2_load_hi256(k01), mask_0f);
                        acc_lo = _mm256_xor_si256(acc_lo, _mm256_xor_si256(t0, t1));
                        acc_hi = _mm256_xor_si256(acc_hi, _mm256_xor_si256(t2, t0));
                    }
                }
                __m256i r0a = _mm256_unpacklo_epi8(acc_lo, acc_hi);
                __m256i r0b = _mm256_unpackhi_epi8(acc_lo, acc_hi);
                if (accumulate) {
                    r0a = _mm256_xor_si256(r0a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + i)));
                    r0b = _mm256_xor_si256(r0b, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + i + 32u)));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + i), r0a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + i + 32u), r0b);
            }
            for (std::size_t i = vec_end; i < len; i += 2u) {
                uint8_t a0 = accumulate ? out0[i] : 0u;
                uint8_t a1 = accumulate ? out0[i + 1u] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf = row0[c];
                    if (cf == 0u) continue;
                    const uint8_t x0 = inputs[c][off + i];
                    const uint8_t x1 = inputs[c][off + i + 1u];
                    const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                    const uint8_t k1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                    const uint8_t t0 = avx2_gf8_scalar_byte(k0, x0);
                    const uint8_t t1 = avx2_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                    const uint8_t t2 = avx2_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), static_cast<uint8_t>(x0 ^ x1));
                    a0 = static_cast<uint8_t>(a0 ^ t0 ^ t1);
                    a1 = static_cast<uint8_t>(a1 ^ t2 ^ t0);
                }
                out0[i] = a0; out0[i + 1u] = a1;
            }
        }
    }
}

} // namespace lynx_internal
