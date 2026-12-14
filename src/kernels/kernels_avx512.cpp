/*
 * kernels_avx512.cpp — Isolated x86-64 AVX-512 (F+BW+VL+DQ) SIMD Kernel Leaf.
 * Uses strictly AVX-512F/BW/VL/DQ (vpshufb + vpternlogd); 0 GFNI, 0 PCLMUL,
 * 0 VBMI/VBMI2/CD/FMA/F16C, 0 ZMM spills.
 */

#include "core/lynx_internal.hpp"

#include <cstring>
#include <immintrin.h>

namespace lynx_internal {

namespace {

inline uint8_t avx512_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

inline __mmask64 avx512_tail_mask(std::size_t rem) noexcept {
    /* Caller guarantees 1 <= rem <= 63. */
    return static_cast<__mmask64>((UINT64_C(1) << rem) - UINT64_C(1));
}

inline __m512i avx512_load_lo512(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[c]));
    return _mm512_broadcast_i32x4(t);
}

inline __m512i avx512_load_hi512(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[c]));
    return _mm512_broadcast_i32x4(t);
}

inline __m512i avx512_gf8_mul_vec512(
    __m512i x,
    __m512i lo_tbl,
    __m512i hi_tbl,
    __m512i mask_0f) noexcept {
    const __m512i lo = _mm512_and_si512(x, mask_0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    return _mm512_xor_si512(
        _mm512_shuffle_epi8(lo_tbl, lo),
        _mm512_shuffle_epi8(hi_tbl, hi));
}

inline __m512i avx512_gf8_muladd_vec512(
    __m512i acc,
    __m512i x,
    __m512i lo_tbl,
    __m512i hi_tbl,
    __m512i mask_0f) noexcept {
    const __m512i lo = _mm512_and_si512(x, mask_0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    return _mm512_ternarylogic_epi32(
        acc,
        _mm512_shuffle_epi8(lo_tbl, lo),
        _mm512_shuffle_epi8(hi_tbl, hi),
        0x96);
}

inline __m512i avx512_deint_mask512() noexcept {
    const __m128i m = _mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    return _mm512_broadcast_i32x4(m);
}

inline void avx512_gf16_tail(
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
        const uint8_t t0 = avx512_gf8_scalar_byte(k0, x0);
        const uint8_t t1 = avx512_gf8_scalar_byte(k1b, x1);
        const uint8_t t2 = avx512_gf8_scalar_byte(k01, static_cast<uint8_t>(x0 ^ x1));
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

constexpr std::size_t kAvx512StripBytes = 4096u;

} // namespace

LYNX_NOINLINE void xor_avx512(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i vd = _mm512_loadu_si512(dst + i);
        const __m512i vs = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(vd, vs));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        const __m512i vd = _mm512_maskz_loadu_epi8(m, dst + i);
        const __m512i vs = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(vd, vs));
    }
}

LYNX_NOINLINE void xor_diff_avx512(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(va, vb));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        const __m512i va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i vb = _mm512_maskz_loadu_epi8(m, b + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(va, vb));
    }
}

LYNX_NOINLINE void gf8_mul_avx512(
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
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo_tbl  = avx512_load_lo512(coeff);
    const __m512i hi_tbl  = avx512_load_hi512(coeff);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i vx = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, avx512_gf8_mul_vec512(vx, lo_tbl, hi_tbl, mask_0f));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        const __m512i vx = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, avx512_gf8_mul_vec512(vx, lo_tbl, hi_tbl, mask_0f));
    }
}

LYNX_NOINLINE void gf8_muladd_avx512(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_avx512(dst, src, bytes);
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo_tbl  = avx512_load_lo512(coeff);
    const __m512i hi_tbl  = avx512_load_hi512(coeff);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i vx = _mm512_loadu_si512(src + i);
        const __m512i vd = _mm512_loadu_si512(dst + i);
        _mm512_storeu_si512(dst + i, avx512_gf8_muladd_vec512(vd, vx, lo_tbl, hi_tbl, mask_0f));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        const __m512i vx = _mm512_maskz_loadu_epi8(m, src + i);
        const __m512i vd = _mm512_maskz_loadu_epi8(m, dst + i);
        _mm512_mask_storeu_epi8(dst + i, m, avx512_gf8_muladd_vec512(vd, vx, lo_tbl, hi_tbl, mask_0f));
    }
}

LYNX_NOINLINE void gf8_muladd_2way_avx512(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo0 = avx512_load_lo512(c0);
    const __m512i hi0 = avx512_load_hi512(c0);
    const __m512i lo1 = avx512_load_lo512(c1);
    const __m512i hi1 = avx512_load_hi512(c1);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i v0 = _mm512_loadu_si512(src0 + i);
        const __m512i v1 = _mm512_loadu_si512(src1 + i);
        __m512i acc = _mm512_loadu_si512(dst + i);
        acc = avx512_gf8_muladd_vec512(acc, v0, lo0, hi0, mask_0f);
        acc = avx512_gf8_muladd_vec512(acc, v1, lo1, hi1, mask_0f);
        _mm512_storeu_si512(dst + i, acc);
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        const __m512i v0 = _mm512_maskz_loadu_epi8(m, src0 + i);
        const __m512i v1 = _mm512_maskz_loadu_epi8(m, src1 + i);
        __m512i acc = _mm512_maskz_loadu_epi8(m, dst + i);
        acc = avx512_gf8_muladd_vec512(acc, v0, lo0, hi0, mask_0f);
        acc = avx512_gf8_muladd_vec512(acc, v1, lo1, hi1, mask_0f);
        _mm512_mask_storeu_epi8(dst + i, m, acc);
    }
}

LYNX_NOINLINE void gf8_muladd_4way_avx512(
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
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo0 = avx512_load_lo512(c0);
    const __m512i hi0 = avx512_load_hi512(c0);
    const __m512i lo1 = avx512_load_lo512(c1);
    const __m512i hi1 = avx512_load_hi512(c1);
    const __m512i lo2 = avx512_load_lo512(c2);
    const __m512i hi2 = avx512_load_hi512(c2);
    const __m512i lo3 = avx512_load_lo512(c3);
    const __m512i hi3 = avx512_load_hi512(c3);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i v0 = _mm512_loadu_si512(src0 + i);
        const __m512i v1 = _mm512_loadu_si512(src1 + i);
        const __m512i v2 = _mm512_loadu_si512(src2 + i);
        const __m512i v3 = _mm512_loadu_si512(src3 + i);
        __m512i acc = _mm512_loadu_si512(dst + i);
        acc = avx512_gf8_muladd_vec512(acc, v0, lo0, hi0, mask_0f);
        acc = avx512_gf8_muladd_vec512(acc, v1, lo1, hi1, mask_0f);
        acc = avx512_gf8_muladd_vec512(acc, v2, lo2, hi2, mask_0f);
        acc = avx512_gf8_muladd_vec512(acc, v3, lo3, hi3, mask_0f);
        _mm512_storeu_si512(dst + i, acc);
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        const __m512i v0 = _mm512_maskz_loadu_epi8(m, src0 + i);
        const __m512i v1 = _mm512_maskz_loadu_epi8(m, src1 + i);
        const __m512i v2 = _mm512_maskz_loadu_epi8(m, src2 + i);
        const __m512i v3 = _mm512_maskz_loadu_epi8(m, src3 + i);
        __m512i acc = _mm512_maskz_loadu_epi8(m, dst + i);
        acc = avx512_gf8_muladd_vec512(acc, v0, lo0, hi0, mask_0f);
        acc = avx512_gf8_muladd_vec512(acc, v1, lo1, hi1, mask_0f);
        acc = avx512_gf8_muladd_vec512(acc, v2, lo2, hi2, mask_0f);
        acc = avx512_gf8_muladd_vec512(acc, v3, lo3, hi3, mask_0f);
        _mm512_mask_storeu_epi8(dst + i, m, acc);
    }
}

LYNX_NOINLINE void gf8_matvec_avx512(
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

    const __m512i mask_0f = _mm512_set1_epi8(0x0F);

    for (std::size_t off = 0u; off < bytes; off += kAvx512StripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kAvx512StripBytes) ? rem : kAvx512StripBytes;
        const std::size_t vec_end = len & ~std::size_t(63u);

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

            for (std::size_t i = 0u; i < vec_end; i += 64u) {
                __m512i acc0 = accumulate ? _mm512_loadu_si512(out0 + i) : _mm512_setzero_si512();
                __m512i acc1 = accumulate ? _mm512_loadu_si512(out1 + i) : _mm512_setzero_si512();
                __m512i acc2 = accumulate ? _mm512_loadu_si512(out2 + i) : _mm512_setzero_si512();
                __m512i acc3 = accumulate ? _mm512_loadu_si512(out3 + i) : _mm512_setzero_si512();

                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    const uint8_t c1 = row1[c];
                    const uint8_t c2 = row2[c];
                    const uint8_t c3 = row3[c];
                    if ((c0 | c1 | c2 | c3) == 0u) continue;
                    const __m512i vx = _mm512_loadu_si512(inputs[c] + off + i);
                    const __m512i lo = _mm512_and_si512(vx, mask_0f);
                    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(vx, 4), mask_0f);
                    if (c0 != 0u) {
                        acc0 = (c0 == 1u) ? _mm512_xor_si512(acc0, vx)
                            : _mm512_ternarylogic_epi32(
                                acc0,
                                _mm512_shuffle_epi8(avx512_load_lo512(c0), lo),
                                _mm512_shuffle_epi8(avx512_load_hi512(c0), hi),
                                0x96);
                    }
                    if (c1 != 0u) {
                        acc1 = (c1 == 1u) ? _mm512_xor_si512(acc1, vx)
                            : _mm512_ternarylogic_epi32(
                                acc1,
                                _mm512_shuffle_epi8(avx512_load_lo512(c1), lo),
                                _mm512_shuffle_epi8(avx512_load_hi512(c1), hi),
                                0x96);
                    }
                    if (c2 != 0u) {
                        acc2 = (c2 == 1u) ? _mm512_xor_si512(acc2, vx)
                            : _mm512_ternarylogic_epi32(
                                acc2,
                                _mm512_shuffle_epi8(avx512_load_lo512(c2), lo),
                                _mm512_shuffle_epi8(avx512_load_hi512(c2), hi),
                                0x96);
                    }
                    if (c3 != 0u) {
                        acc3 = (c3 == 1u) ? _mm512_xor_si512(acc3, vx)
                            : _mm512_ternarylogic_epi32(
                                acc3,
                                _mm512_shuffle_epi8(avx512_load_lo512(c3), lo),
                                _mm512_shuffle_epi8(avx512_load_hi512(c3), hi),
                                0x96);
                    }
                }
                _mm512_storeu_si512(out0 + i, acc0);
                _mm512_storeu_si512(out1 + i, acc1);
                _mm512_storeu_si512(out2 + i, acc2);
                _mm512_storeu_si512(out3 + i, acc3);
            }

            if (vec_end < len) {
                const __mmask64 m = avx512_tail_mask(len - vec_end);
                __m512i acc0 = accumulate ? _mm512_maskz_loadu_epi8(m, out0 + vec_end) : _mm512_setzero_si512();
                __m512i acc1 = accumulate ? _mm512_maskz_loadu_epi8(m, out1 + vec_end) : _mm512_setzero_si512();
                __m512i acc2 = accumulate ? _mm512_maskz_loadu_epi8(m, out2 + vec_end) : _mm512_setzero_si512();
                __m512i acc3 = accumulate ? _mm512_maskz_loadu_epi8(m, out3 + vec_end) : _mm512_setzero_si512();
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    const uint8_t c1 = row1[c];
                    const uint8_t c2 = row2[c];
                    const uint8_t c3 = row3[c];
                    if ((c0 | c1 | c2 | c3) == 0u) continue;
                    const __m512i vx = _mm512_maskz_loadu_epi8(m, inputs[c] + off + vec_end);
                    const __m512i lo = _mm512_and_si512(vx, mask_0f);
                    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(vx, 4), mask_0f);
                    if (c0 != 0u) {
                        acc0 = _mm512_ternarylogic_epi32(
                            acc0,
                            _mm512_shuffle_epi8(avx512_load_lo512(c0), lo),
                            _mm512_shuffle_epi8(avx512_load_hi512(c0), hi),
                            0x96);
                    }
                    if (c1 != 0u) {
                        acc1 = _mm512_ternarylogic_epi32(
                            acc1,
                            _mm512_shuffle_epi8(avx512_load_lo512(c1), lo),
                            _mm512_shuffle_epi8(avx512_load_hi512(c1), hi),
                            0x96);
                    }
                    if (c2 != 0u) {
                        acc2 = _mm512_ternarylogic_epi32(
                            acc2,
                            _mm512_shuffle_epi8(avx512_load_lo512(c2), lo),
                            _mm512_shuffle_epi8(avx512_load_hi512(c2), hi),
                            0x96);
                    }
                    if (c3 != 0u) {
                        acc3 = _mm512_ternarylogic_epi32(
                            acc3,
                            _mm512_shuffle_epi8(avx512_load_lo512(c3), lo),
                            _mm512_shuffle_epi8(avx512_load_hi512(c3), hi),
                            0x96);
                    }
                }
                _mm512_mask_storeu_epi8(out0 + vec_end, m, acc0);
                _mm512_mask_storeu_epi8(out1 + vec_end, m, acc1);
                _mm512_mask_storeu_epi8(out2 + vec_end, m, acc2);
                _mm512_mask_storeu_epi8(out3 + vec_end, m, acc3);
            }
        }

        for (; r < rows; ++r) {
            const uint8_t* const row0 = matrix + r * cols;
            uint8_t* const out0 = outputs[r] + off;
            for (std::size_t i = 0u; i < vec_end; i += 64u) {
                __m512i acc0 = accumulate ? _mm512_loadu_si512(out0 + i) : _mm512_setzero_si512();
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    if (c0 == 0u) continue;
                    const __m512i vx = _mm512_loadu_si512(inputs[c] + off + i);
                    acc0 = (c0 == 1u)
                        ? _mm512_xor_si512(acc0, vx)
                        : avx512_gf8_muladd_vec512(acc0, vx, avx512_load_lo512(c0), avx512_load_hi512(c0), mask_0f);
                }
                _mm512_storeu_si512(out0 + i, acc0);
            }
            if (vec_end < len) {
                const __mmask64 m = avx512_tail_mask(len - vec_end);
                __m512i acc0 = accumulate ? _mm512_maskz_loadu_epi8(m, out0 + vec_end) : _mm512_setzero_si512();
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    if (c0 == 0u) continue;
                    const __m512i vx = _mm512_maskz_loadu_epi8(m, inputs[c] + off + vec_end);
                    acc0 = (c0 == 1u)
                        ? _mm512_xor_si512(acc0, vx)
                        : avx512_gf8_muladd_vec512(acc0, vx, avx512_load_lo512(c0), avx512_load_hi512(c0), mask_0f);
                }
                _mm512_mask_storeu_epi8(out0 + vec_end, m, acc0);
            }
        }
    }
}

LYNX_NOINLINE void gf16_mul_avx512(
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

    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i deint   = avx512_deint_mask512();
    const __m512i lo_k0   = avx512_load_lo512(k0);
    const __m512i hi_k0   = avx512_load_hi512(k0);
    const __m512i lo_k1b  = avx512_load_lo512(k1b);
    const __m512i hi_k1b  = avx512_load_hi512(k1b);
    const __m512i lo_k01  = avx512_load_lo512(k01);
    const __m512i hi_k01  = avx512_load_hi512(k01);

    std::size_t i = 0u;
    for (; i + 128u <= n; i += 128u) {
        const __m512i s0  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), deint);
        const __m512i s1  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), deint);
        const __m512i x0  = _mm512_unpacklo_epi64(s0, s1);
        const __m512i x1  = _mm512_unpackhi_epi64(s0, s1);
        const __m512i x01 = _mm512_xor_si512(x0, x1);

        const __m512i t0 = avx512_gf8_mul_vec512(x0, lo_k0, hi_k0, mask_0f);
        const __m512i t1 = avx512_gf8_mul_vec512(x1, lo_k1b, hi_k1b, mask_0f);
        const __m512i t2 = avx512_gf8_mul_vec512(x01, lo_k01, hi_k01, mask_0f);

        const __m512i y0 = _mm512_xor_si512(t0, t1);
        const __m512i y1 = _mm512_xor_si512(t2, t0);
        _mm512_storeu_si512(dst + i, _mm512_unpacklo_epi8(y0, y1));
        _mm512_storeu_si512(dst + i + 64u, _mm512_unpackhi_epi8(y0, y1));
    }
    avx512_gf16_tail(dst, src, k0, k1b, k01, i, n, false);
}

LYNX_NOINLINE void gf16_muladd_avx512(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_avx512(dst, src, n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);

    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i deint   = avx512_deint_mask512();
    const __m512i lo_k0   = avx512_load_lo512(k0);
    const __m512i hi_k0   = avx512_load_hi512(k0);
    const __m512i lo_k1b  = avx512_load_lo512(k1b);
    const __m512i hi_k1b  = avx512_load_hi512(k1b);
    const __m512i lo_k01  = avx512_load_lo512(k01);
    const __m512i hi_k01  = avx512_load_hi512(k01);

    std::size_t i = 0u;
    for (; i + 128u <= n; i += 128u) {
        const __m512i s0  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), deint);
        const __m512i s1  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), deint);
        const __m512i x0  = _mm512_unpacklo_epi64(s0, s1);
        const __m512i x1  = _mm512_unpackhi_epi64(s0, s1);
        const __m512i x01 = _mm512_xor_si512(x0, x1);

        const __m512i t0 = avx512_gf8_mul_vec512(x0, lo_k0, hi_k0, mask_0f);
        const __m512i t1 = avx512_gf8_mul_vec512(x1, lo_k1b, hi_k1b, mask_0f);
        const __m512i t2 = avx512_gf8_mul_vec512(x01, lo_k01, hi_k01, mask_0f);

        const __m512i y0 = _mm512_xor_si512(t0, t1);
        const __m512i y1 = _mm512_xor_si512(t2, t0);
        const __m512i d0 = _mm512_loadu_si512(dst + i);
        const __m512i d1 = _mm512_loadu_si512(dst + i + 64u);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(d0, _mm512_unpacklo_epi8(y0, y1)));
        _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(d1, _mm512_unpackhi_epi8(y0, y1)));
    }
    avx512_gf16_tail(dst, src, k0, k1b, k01, i, n, true);
}

LYNX_NOINLINE void gf16_matvec_avx512(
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

    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i deint   = avx512_deint_mask512();

    for (std::size_t off = 0u; off < n; off += kAvx512StripBytes) {
        const std::size_t rem = n - off;
        const std::size_t len = (rem < kAvx512StripBytes) ? rem : kAvx512StripBytes;
        const std::size_t vec_end = len & ~std::size_t(127u);

        std::size_t r = 0u;
        for (; r + 2u <= rows; r += 2u) {
            const uint16_t* const row0 = matrix + r * cols;
            const uint16_t* const row1 = matrix + (r + 1u) * cols;
            uint8_t* const out0 = outputs[r] + off;
            uint8_t* const out1 = outputs[r + 1u] + off;

            for (std::size_t i = 0u; i < vec_end; i += 128u) {
                __m512i acc0_lo = _mm512_setzero_si512();
                __m512i acc0_hi = _mm512_setzero_si512();
                __m512i acc1_lo = _mm512_setzero_si512();
                __m512i acc1_hi = _mm512_setzero_si512();

                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf0 = row0[c];
                    const uint16_t cf1 = row1[c];
                    if ((cf0 | cf1) == 0u) continue;

                    const uint8_t* const in_p = inputs[c] + off + i;
                    const __m512i s0  = _mm512_shuffle_epi8(_mm512_loadu_si512(in_p), deint);
                    const __m512i s1  = _mm512_shuffle_epi8(_mm512_loadu_si512(in_p + 64u), deint);
                    const __m512i x0  = _mm512_unpacklo_epi64(s0, s1);
                    const __m512i x1  = _mm512_unpackhi_epi64(s0, s1);
                    const __m512i x01 = _mm512_xor_si512(x0, x1);

                    if (cf0 != 0u) {
                        if (cf0 == 1u) {
                            acc0_lo = _mm512_xor_si512(acc0_lo, x0);
                            acc0_hi = _mm512_xor_si512(acc0_hi, x1);
                        } else {
                            const uint8_t k0  = static_cast<uint8_t>(cf0 & 0xFFu);
                            const uint8_t k1  = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
                            const uint8_t k1b = kGf8Tables.x20[k1];
                            const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                            const __m512i t0 = avx512_gf8_mul_vec512(x0, avx512_load_lo512(k0), avx512_load_hi512(k0), mask_0f);
                            const __m512i t1 = avx512_gf8_mul_vec512(x1, avx512_load_lo512(k1b), avx512_load_hi512(k1b), mask_0f);
                            const __m512i t2 = avx512_gf8_mul_vec512(x01, avx512_load_lo512(k01), avx512_load_hi512(k01), mask_0f);
                            acc0_lo = _mm512_ternarylogic_epi32(acc0_lo, t0, t1, 0x96);
                            acc0_hi = _mm512_ternarylogic_epi32(acc0_hi, t0, t2, 0x96);
                        }
                    }
                    if (cf1 != 0u) {
                        if (cf1 == 1u) {
                            acc1_lo = _mm512_xor_si512(acc1_lo, x0);
                            acc1_hi = _mm512_xor_si512(acc1_hi, x1);
                        } else {
                            const uint8_t k0  = static_cast<uint8_t>(cf1 & 0xFFu);
                            const uint8_t k1  = static_cast<uint8_t>((cf1 >> 8u) & 0xFFu);
                            const uint8_t k1b = kGf8Tables.x20[k1];
                            const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                            const __m512i t0 = avx512_gf8_mul_vec512(x0, avx512_load_lo512(k0), avx512_load_hi512(k0), mask_0f);
                            const __m512i t1 = avx512_gf8_mul_vec512(x1, avx512_load_lo512(k1b), avx512_load_hi512(k1b), mask_0f);
                            const __m512i t2 = avx512_gf8_mul_vec512(x01, avx512_load_lo512(k01), avx512_load_hi512(k01), mask_0f);
                            acc1_lo = _mm512_ternarylogic_epi32(acc1_lo, t0, t1, 0x96);
                            acc1_hi = _mm512_ternarylogic_epi32(acc1_hi, t0, t2, 0x96);
                        }
                    }
                }

                __m512i r0a = _mm512_unpacklo_epi8(acc0_lo, acc0_hi);
                __m512i r0b = _mm512_unpackhi_epi8(acc0_lo, acc0_hi);
                __m512i r1a = _mm512_unpacklo_epi8(acc1_lo, acc1_hi);
                __m512i r1b = _mm512_unpackhi_epi8(acc1_lo, acc1_hi);
                if (accumulate) {
                    r0a = _mm512_xor_si512(r0a, _mm512_loadu_si512(out0 + i));
                    r0b = _mm512_xor_si512(r0b, _mm512_loadu_si512(out0 + i + 64u));
                    r1a = _mm512_xor_si512(r1a, _mm512_loadu_si512(out1 + i));
                    r1b = _mm512_xor_si512(r1b, _mm512_loadu_si512(out1 + i + 64u));
                }
                _mm512_storeu_si512(out0 + i, r0a);
                _mm512_storeu_si512(out0 + i + 64u, r0b);
                _mm512_storeu_si512(out1 + i, r1a);
                _mm512_storeu_si512(out1 + i + 64u, r1b);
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
                    const uint8_t x0  = inputs[c][off + i];
                    const uint8_t x1  = inputs[c][off + i + 1u];
                    const uint8_t x01 = static_cast<uint8_t>(x0 ^ x1);
                    if (cf0 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf0 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
                        const uint8_t t0 = avx512_gf8_scalar_byte(k0, x0);
                        const uint8_t t1 = avx512_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                        const uint8_t t2 = avx512_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), x01);
                        a0_lo = static_cast<uint8_t>(a0_lo ^ t0 ^ t1);
                        a0_hi = static_cast<uint8_t>(a0_hi ^ t2 ^ t0);
                    }
                    if (cf1 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf1 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf1 >> 8u) & 0xFFu);
                        const uint8_t t0 = avx512_gf8_scalar_byte(k0, x0);
                        const uint8_t t1 = avx512_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                        const uint8_t t2 = avx512_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), x01);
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
            for (std::size_t i = 0u; i < vec_end; i += 128u) {
                __m512i acc_lo = _mm512_setzero_si512();
                __m512i acc_hi = _mm512_setzero_si512();
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf = row0[c];
                    if (cf == 0u) continue;
                    const uint8_t* const in_p = inputs[c] + off + i;
                    const __m512i s0 = _mm512_shuffle_epi8(_mm512_loadu_si512(in_p), deint);
                    const __m512i s1 = _mm512_shuffle_epi8(_mm512_loadu_si512(in_p + 64u), deint);
                    const __m512i x0 = _mm512_unpacklo_epi64(s0, s1);
                    const __m512i x1 = _mm512_unpackhi_epi64(s0, s1);
                    if (cf == 1u) {
                        acc_lo = _mm512_xor_si512(acc_lo, x0);
                        acc_hi = _mm512_xor_si512(acc_hi, x1);
                    } else {
                        const uint8_t k0  = static_cast<uint8_t>(cf & 0xFFu);
                        const uint8_t k1  = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                        const uint8_t k1b = kGf8Tables.x20[k1];
                        const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                        const __m512i x01 = _mm512_xor_si512(x0, x1);
                        const __m512i t0 = avx512_gf8_mul_vec512(x0, avx512_load_lo512(k0), avx512_load_hi512(k0), mask_0f);
                        const __m512i t1 = avx512_gf8_mul_vec512(x1, avx512_load_lo512(k1b), avx512_load_hi512(k1b), mask_0f);
                        const __m512i t2 = avx512_gf8_mul_vec512(x01, avx512_load_lo512(k01), avx512_load_hi512(k01), mask_0f);
                        acc_lo = _mm512_ternarylogic_epi32(acc_lo, t0, t1, 0x96);
                        acc_hi = _mm512_ternarylogic_epi32(acc_hi, t0, t2, 0x96);
                    }
                }
                __m512i r0a = _mm512_unpacklo_epi8(acc_lo, acc_hi);
                __m512i r0b = _mm512_unpackhi_epi8(acc_lo, acc_hi);
                if (accumulate) {
                    r0a = _mm512_xor_si512(r0a, _mm512_loadu_si512(out0 + i));
                    r0b = _mm512_xor_si512(r0b, _mm512_loadu_si512(out0 + i + 64u));
                }
                _mm512_storeu_si512(out0 + i, r0a);
                _mm512_storeu_si512(out0 + i + 64u, r0b);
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
                    const uint8_t t0 = avx512_gf8_scalar_byte(k0, x0);
                    const uint8_t t1 = avx512_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                    const uint8_t t2 = avx512_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), static_cast<uint8_t>(x0 ^ x1));
                    a0 = static_cast<uint8_t>(a0 ^ t0 ^ t1);
                    a1 = static_cast<uint8_t>(a1 ^ t2 ^ t0);
                }
                out0[i] = a0; out0[i + 1u] = a1;
            }
        }
    }
}

} // namespace lynx_internal
