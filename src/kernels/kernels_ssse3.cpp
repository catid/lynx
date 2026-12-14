/*
 * kernels_ssse3.cpp — Isolated x86-64 SSSE3 SIMD Kernel Leaf.
 * Uses strictly SSE2 + SSSE3 (pshufb); 0 SSE4.x, 0 PCLMUL, 0 VEX/AVX, 0 EVEX.
 */

#include "core/lynx_internal.hpp"

#include <cstring>
#include <tmmintrin.h>

namespace lynx_internal {

namespace {

inline uint8_t ssse3_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

inline __m128i ssse3_load_lo(uint8_t c) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[c]));
}

inline __m128i ssse3_load_hi(uint8_t c) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[c]));
}

inline __m128i ssse3_gf8_mul_vec(
    __m128i x,
    __m128i lo_tbl,
    __m128i hi_tbl,
    __m128i mask_0f) noexcept {
    const __m128i lo = _mm_and_si128(x, mask_0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo), _mm_shuffle_epi8(hi_tbl, hi));
}

inline __m128i ssse3_gf16_deint_mask() noexcept {
    return _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
}

inline void ssse3_gf16_tail(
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
        const uint8_t t0 = ssse3_gf8_scalar_byte(k0, x0);
        const uint8_t t1 = ssse3_gf8_scalar_byte(k1b, x1);
        const uint8_t t2 = ssse3_gf8_scalar_byte(k01, static_cast<uint8_t>(x0 ^ x1));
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

constexpr std::size_t kSsse3StripBytes = 4096u;

} // namespace

LYNX_NOINLINE void xor_ssse3(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const __m128i vd = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i vs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(vd, vs));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

LYNX_NOINLINE void xor_diff_ssse3(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(va, vb));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

LYNX_NOINLINE void gf8_mul_ssse3(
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
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i lo_tbl  = ssse3_load_lo(coeff);
    const __m128i hi_tbl  = ssse3_load_hi(coeff);
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(dst + i),
            ssse3_gf8_mul_vec(vx, lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < bytes; ++i) {
        dst[i] = ssse3_gf8_scalar_byte(coeff, src[i]);
    }
}

LYNX_NOINLINE void gf8_muladd_ssse3(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_ssse3(dst, src, bytes);
        return;
    }
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i lo_tbl  = ssse3_load_lo(coeff);
    const __m128i hi_tbl  = ssse3_load_hi(coeff);
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i vd = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i vp = ssse3_gf8_mul_vec(vx, lo_tbl, hi_tbl, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(vd, vp));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ ssse3_gf8_scalar_byte(coeff, src[i]));
    }
}

LYNX_NOINLINE void gf8_muladd_2way_ssse3(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i lo0 = ssse3_load_lo(c0);
    const __m128i hi0 = ssse3_load_hi(c0);
    const __m128i lo1 = ssse3_load_lo(c1);
    const __m128i hi1 = ssse3_load_hi(c1);
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + i));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + i));
        const __m128i vd = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i p0 = ssse3_gf8_mul_vec(v0, lo0, hi0, mask_0f);
        const __m128i p1 = ssse3_gf8_mul_vec(v1, lo1, hi1, mask_0f);
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(dst + i),
            _mm_xor_si128(vd, _mm_xor_si128(p0, p1)));
    }
    for (; i < bytes; ++i) {
        const uint8_t p0 = ssse3_gf8_scalar_byte(c0, src0[i]);
        const uint8_t p1 = ssse3_gf8_scalar_byte(c1, src1[i]);
        dst[i] = static_cast<uint8_t>(dst[i] ^ p0 ^ p1);
    }
}

LYNX_NOINLINE void gf8_muladd_4way_ssse3(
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
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i lo0 = ssse3_load_lo(c0);
    const __m128i hi0 = ssse3_load_hi(c0);
    const __m128i lo1 = ssse3_load_lo(c1);
    const __m128i hi1 = ssse3_load_hi(c1);
    const __m128i lo2 = ssse3_load_lo(c2);
    const __m128i hi2 = ssse3_load_hi(c2);
    const __m128i lo3 = ssse3_load_lo(c3);
    const __m128i hi3 = ssse3_load_hi(c3);
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + i));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + i));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src2 + i));
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src3 + i));
        __m128i acc = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        acc = _mm_xor_si128(acc, ssse3_gf8_mul_vec(v0, lo0, hi0, mask_0f));
        acc = _mm_xor_si128(acc, ssse3_gf8_mul_vec(v1, lo1, hi1, mask_0f));
        acc = _mm_xor_si128(acc, ssse3_gf8_mul_vec(v2, lo2, hi2, mask_0f));
        acc = _mm_xor_si128(acc, ssse3_gf8_mul_vec(v3, lo3, hi3, mask_0f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), acc);
    }
    for (; i < bytes; ++i) {
        const uint8_t p0 = ssse3_gf8_scalar_byte(c0, src0[i]);
        const uint8_t p1 = ssse3_gf8_scalar_byte(c1, src1[i]);
        const uint8_t p2 = ssse3_gf8_scalar_byte(c2, src2[i]);
        const uint8_t p3 = ssse3_gf8_scalar_byte(c3, src3[i]);
        dst[i] = static_cast<uint8_t>(dst[i] ^ p0 ^ p1 ^ p2 ^ p3);
    }
}

LYNX_NOINLINE void gf8_matvec_ssse3(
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

    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    for (std::size_t off = 0u; off < bytes; off += kSsse3StripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kSsse3StripBytes) ? rem : kSsse3StripBytes;
        const std::size_t vec_end = len & ~std::size_t(15u);

        std::size_t r = 0u;
        for (; r + 2u <= rows; r += 2u) {
            const uint8_t* const row0 = matrix + r * cols;
            const uint8_t* const row1 = matrix + (r + 1u) * cols;
            uint8_t* const out0 = outputs[r] + off;
            uint8_t* const out1 = outputs[r + 1u] + off;

            for (std::size_t i = 0u; i < vec_end; i += 16u) {
                __m128i acc0 = accumulate
                    ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(out0 + i))
                    : _mm_setzero_si128();
                __m128i acc1 = accumulate
                    ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(out1 + i))
                    : _mm_setzero_si128();

                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    const uint8_t c1 = row1[c];
                    if ((c0 | c1) == 0u) {
                        continue;
                    }
                    const __m128i vx = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(inputs[c] + off + i));
                    const __m128i lo = _mm_and_si128(vx, mask_0f);
                    const __m128i hi = _mm_and_si128(_mm_srli_epi16(vx, 4), mask_0f);
                    if (c0 != 0u) {
                        const __m128i p0 = (c0 == 1u)
                            ? vx
                            : _mm_xor_si128(
                                _mm_shuffle_epi8(ssse3_load_lo(c0), lo),
                                _mm_shuffle_epi8(ssse3_load_hi(c0), hi));
                        acc0 = _mm_xor_si128(acc0, p0);
                    }
                    if (c1 != 0u) {
                        const __m128i p1 = (c1 == 1u)
                            ? vx
                            : _mm_xor_si128(
                                _mm_shuffle_epi8(ssse3_load_lo(c1), lo),
                                _mm_shuffle_epi8(ssse3_load_hi(c1), hi));
                        acc1 = _mm_xor_si128(acc1, p1);
                    }
                }
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out0 + i), acc0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out1 + i), acc1);
            }

            for (std::size_t i = vec_end; i < len; ++i) {
                uint8_t a0 = accumulate ? out0[i] : 0u;
                uint8_t a1 = accumulate ? out1[i] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    const uint8_t c1 = row1[c];
                    if ((c0 | c1) == 0u) continue;
                    const uint8_t x = inputs[c][off + i];
                    if (c0 != 0u) a0 = static_cast<uint8_t>(a0 ^ ssse3_gf8_scalar_byte(c0, x));
                    if (c1 != 0u) a1 = static_cast<uint8_t>(a1 ^ ssse3_gf8_scalar_byte(c1, x));
                }
                out0[i] = a0;
                out1[i] = a1;
            }
        }

        for (; r < rows; ++r) {
            const uint8_t* const row0 = matrix + r * cols;
            uint8_t* const out0 = outputs[r] + off;
            for (std::size_t i = 0u; i < vec_end; i += 16u) {
                __m128i acc0 = accumulate
                    ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(out0 + i))
                    : _mm_setzero_si128();
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    if (c0 == 0u) continue;
                    const __m128i vx = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(inputs[c] + off + i));
                    const __m128i p0 = (c0 == 1u)
                        ? vx
                        : ssse3_gf8_mul_vec(vx, ssse3_load_lo(c0), ssse3_load_hi(c0), mask_0f);
                    acc0 = _mm_xor_si128(acc0, p0);
                }
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out0 + i), acc0);
            }
            for (std::size_t i = vec_end; i < len; ++i) {
                uint8_t a0 = accumulate ? out0[i] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    if (row0[c] != 0u) {
                        a0 = static_cast<uint8_t>(a0 ^ ssse3_gf8_scalar_byte(row0[c], inputs[c][off + i]));
                    }
                }
                out0[i] = a0;
            }
        }
    }
}

LYNX_NOINLINE void gf16_mul_ssse3(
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

    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i deint   = ssse3_gf16_deint_mask();
    const __m128i lo_k0   = ssse3_load_lo(k0);
    const __m128i hi_k0   = ssse3_load_hi(k0);
    const __m128i lo_k1b  = ssse3_load_lo(k1b);
    const __m128i hi_k1b  = ssse3_load_hi(k1b);
    const __m128i lo_k01  = ssse3_load_lo(k01);
    const __m128i hi_k01  = ssse3_load_hi(k01);

    std::size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m128i v0  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i v1  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u));
        const __m128i s0  = _mm_shuffle_epi8(v0, deint);
        const __m128i s1  = _mm_shuffle_epi8(v1, deint);
        const __m128i x0  = _mm_unpacklo_epi64(s0, s1);
        const __m128i x1  = _mm_unpackhi_epi64(s0, s1);
        const __m128i x01 = _mm_xor_si128(x0, x1);

        const __m128i t0 = ssse3_gf8_mul_vec(x0, lo_k0, hi_k0, mask_0f);
        const __m128i t1 = ssse3_gf8_mul_vec(x1, lo_k1b, hi_k1b, mask_0f);
        const __m128i t2 = ssse3_gf8_mul_vec(x01, lo_k01, hi_k01, mask_0f);

        const __m128i y0 = _mm_xor_si128(t0, t1);
        const __m128i y1 = _mm_xor_si128(t2, t0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_unpacklo_epi8(y0, y1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), _mm_unpackhi_epi8(y0, y1));
    }
    ssse3_gf16_tail(dst, src, k0, k1b, k01, i, n, false);
}

LYNX_NOINLINE void gf16_muladd_ssse3(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_ssse3(dst, src, n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);

    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i deint   = ssse3_gf16_deint_mask();
    const __m128i lo_k0   = ssse3_load_lo(k0);
    const __m128i hi_k0   = ssse3_load_hi(k0);
    const __m128i lo_k1b  = ssse3_load_lo(k1b);
    const __m128i hi_k1b  = ssse3_load_hi(k1b);
    const __m128i lo_k01  = ssse3_load_lo(k01);
    const __m128i hi_k01  = ssse3_load_hi(k01);

    std::size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m128i v0  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i v1  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u));
        const __m128i s0  = _mm_shuffle_epi8(v0, deint);
        const __m128i s1  = _mm_shuffle_epi8(v1, deint);
        const __m128i x0  = _mm_unpacklo_epi64(s0, s1);
        const __m128i x1  = _mm_unpackhi_epi64(s0, s1);
        const __m128i x01 = _mm_xor_si128(x0, x1);

        const __m128i t0 = ssse3_gf8_mul_vec(x0, lo_k0, hi_k0, mask_0f);
        const __m128i t1 = ssse3_gf8_mul_vec(x1, lo_k1b, hi_k1b, mask_0f);
        const __m128i t2 = ssse3_gf8_mul_vec(x01, lo_k01, hi_k01, mask_0f);

        const __m128i y0 = _mm_xor_si128(t0, t1);
        const __m128i y1 = _mm_xor_si128(t2, t0);
        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16u));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d0, _mm_unpacklo_epi8(y0, y1)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), _mm_xor_si128(d1, _mm_unpackhi_epi8(y0, y1)));
    }
    ssse3_gf16_tail(dst, src, k0, k1b, k01, i, n, true);
}

LYNX_NOINLINE void gf16_matvec_ssse3(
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

    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i deint   = ssse3_gf16_deint_mask();

    for (std::size_t off = 0u; off < n; off += kSsse3StripBytes) {
        const std::size_t rem = n - off;
        const std::size_t len = (rem < kSsse3StripBytes) ? rem : kSsse3StripBytes;
        const std::size_t vec_end = len & ~std::size_t(31u);

        for (std::size_t r = 0u; r < rows; ++r) {
            const uint16_t* const row = matrix + r * cols;
            uint8_t* const out = outputs[r] + off;

            for (std::size_t i = 0u; i < vec_end; i += 32u) {
                __m128i acc_lo = _mm_setzero_si128();
                __m128i acc_hi = _mm_setzero_si128();

                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t coeff = row[c];
                    if (coeff == 0u) continue;
                    const uint8_t* const in_p = inputs[c] + off + i;
                    const __m128i s0 = _mm_shuffle_epi8(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p)), deint);
                    const __m128i s1 = _mm_shuffle_epi8(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_p + 16u)), deint);
                    const __m128i x0 = _mm_unpacklo_epi64(s0, s1);
                    const __m128i x1 = _mm_unpackhi_epi64(s0, s1);

                    if (coeff == 1u) {
                        acc_lo = _mm_xor_si128(acc_lo, x0);
                        acc_hi = _mm_xor_si128(acc_hi, x1);
                        continue;
                    }
                    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
                    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
                    const uint8_t k1b = kGf8Tables.x20[k1];
                    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                    const __m128i x01 = _mm_xor_si128(x0, x1);

                    const __m128i t0 = ssse3_gf8_mul_vec(x0, ssse3_load_lo(k0), ssse3_load_hi(k0), mask_0f);
                    const __m128i t1 = ssse3_gf8_mul_vec(x1, ssse3_load_lo(k1b), ssse3_load_hi(k1b), mask_0f);
                    const __m128i t2 = ssse3_gf8_mul_vec(x01, ssse3_load_lo(k01), ssse3_load_hi(k01), mask_0f);
                    acc_lo = _mm_xor_si128(acc_lo, _mm_xor_si128(t0, t1));
                    acc_hi = _mm_xor_si128(acc_hi, _mm_xor_si128(t2, t0));
                }

                __m128i r0 = _mm_unpacklo_epi8(acc_lo, acc_hi);
                __m128i r1 = _mm_unpackhi_epi8(acc_lo, acc_hi);
                if (accumulate) {
                    r0 = _mm_xor_si128(r0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(out + i)));
                    r1 = _mm_xor_si128(r1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(out + i + 16u)));
                }
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), r0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 16u), r1);
            }

            for (std::size_t i = vec_end; i < len; i += 2u) {
                uint8_t a0 = accumulate ? out[i] : 0u;
                uint8_t a1 = accumulate ? out[i + 1u] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t coeff = row[c];
                    if (coeff == 0u) continue;
                    const uint8_t x0 = inputs[c][off + i];
                    const uint8_t x1 = inputs[c][off + i + 1u];
                    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
                    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
                    const uint8_t k1b = kGf8Tables.x20[k1];
                    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                    const uint8_t t0 = ssse3_gf8_scalar_byte(k0, x0);
                    const uint8_t t1 = ssse3_gf8_scalar_byte(k1b, x1);
                    const uint8_t t2 = ssse3_gf8_scalar_byte(k01, static_cast<uint8_t>(x0 ^ x1));
                    a0 = static_cast<uint8_t>(a0 ^ t0 ^ t1);
                    a1 = static_cast<uint8_t>(a1 ^ t2 ^ t0);
                }
                out[i]      = a0;
                out[i + 1u] = a1;
            }
        }
    }
}

} // namespace lynx_internal
