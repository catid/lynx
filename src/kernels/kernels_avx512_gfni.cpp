/*
 * kernels_avx512_gfni.cpp — Isolated x86-64 AVX-512+GFNI SIMD Kernel Leaf.
 * Uses strictly AVX-512F/BW/VL/DQ + GFNI (vgf2p8mulb + vpternlogd);
 * 0 VBMI/VBMI2/CD/FMA/F16C/VAES, 0 ZMM spills.
 */

#include "core/lynx_internal.hpp"

#include <cstring>
#include <immintrin.h>

namespace lynx_internal {

namespace {

inline uint8_t avx512_gfni_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

inline __mmask64 avx512_gfni_tail_mask(std::size_t rem) noexcept {
    /* Caller guarantees 1 <= rem <= 63. */
    return static_cast<__mmask64>((UINT64_C(1) << rem) - UINT64_C(1));
}

inline __m512i avx512_gfni_bcast512(uint8_t c) noexcept {
    return _mm512_set1_epi8(static_cast<char>(c));
}

inline __m512i avx512_gfni_deint_mask512() noexcept {
    const __m128i m = _mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    return _mm512_broadcast_i32x4(m);
}

inline void avx512_gfni_gf16_tail(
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
        const uint8_t t0 = avx512_gfni_gf8_scalar_byte(k0, x0);
        const uint8_t t1 = avx512_gfni_gf8_scalar_byte(k1b, x1);
        const uint8_t t2 = avx512_gfni_gf8_scalar_byte(k01, static_cast<uint8_t>(x0 ^ x1));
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

constexpr std::size_t kAvx512GfniStripBytes = 4096u;

} // namespace

LYNX_NOINLINE void xor_avx512_gfni(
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
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        const __m512i vd = _mm512_maskz_loadu_epi8(m, dst + i);
        const __m512i vs = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(vd, vs));
    }
}

LYNX_NOINLINE void xor_diff_avx512_gfni(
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
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        const __m512i va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i vb = _mm512_maskz_loadu_epi8(m, b + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(va, vb));
    }
}

LYNX_NOINLINE void gf8_mul_avx512_gfni(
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
    const __m512i vc = avx512_gfni_bcast512(coeff);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i vx = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, _mm512_gf2p8mul_epi8(vx, vc));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        const __m512i vx = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_gf2p8mul_epi8(vx, vc));
    }
}

LYNX_NOINLINE void gf8_muladd_avx512_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_avx512_gfni(dst, src, bytes);
        return;
    }
    const __m512i vc = avx512_gfni_bcast512(coeff);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i vx = _mm512_loadu_si512(src + i);
        const __m512i vd = _mm512_loadu_si512(dst + i);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(vd, _mm512_gf2p8mul_epi8(vx, vc)));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        const __m512i vx = _mm512_maskz_loadu_epi8(m, src + i);
        const __m512i vd = _mm512_maskz_loadu_epi8(m, dst + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(vd, _mm512_gf2p8mul_epi8(vx, vc)));
    }
}

LYNX_NOINLINE void gf8_muladd_2way_avx512_gfni(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    const __m512i vc0 = avx512_gfni_bcast512(c0);
    const __m512i vc1 = avx512_gfni_bcast512(c1);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i p0 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(src0 + i), vc0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(src1 + i), vc1);
        const __m512i vd = _mm512_loadu_si512(dst + i);
        _mm512_storeu_si512(dst + i, _mm512_ternarylogic_epi32(vd, p0, p1, 0x96));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(_mm512_maskz_loadu_epi8(m, src0 + i), vc0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_maskz_loadu_epi8(m, src1 + i), vc1);
        const __m512i vd = _mm512_maskz_loadu_epi8(m, dst + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_ternarylogic_epi32(vd, p0, p1, 0x96));
    }
}

LYNX_NOINLINE void gf8_muladd_4way_avx512_gfni(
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
    const __m512i vc0 = avx512_gfni_bcast512(c0);
    const __m512i vc1 = avx512_gfni_bcast512(c1);
    const __m512i vc2 = avx512_gfni_bcast512(c2);
    const __m512i vc3 = avx512_gfni_bcast512(c3);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i p0 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(src0 + i), vc0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(src1 + i), vc1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(src2 + i), vc2);
        const __m512i p3 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(src3 + i), vc3);
        __m512i acc = _mm512_loadu_si512(dst + i);
        acc = _mm512_ternarylogic_epi32(acc, p0, p1, 0x96);
        acc = _mm512_ternarylogic_epi32(acc, p2, p3, 0x96);
        _mm512_storeu_si512(dst + i, acc);
    }
    if (i < bytes) {
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(_mm512_maskz_loadu_epi8(m, src0 + i), vc0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_maskz_loadu_epi8(m, src1 + i), vc1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_maskz_loadu_epi8(m, src2 + i), vc2);
        const __m512i p3 = _mm512_gf2p8mul_epi8(_mm512_maskz_loadu_epi8(m, src3 + i), vc3);
        __m512i acc = _mm512_maskz_loadu_epi8(m, dst + i);
        acc = _mm512_ternarylogic_epi32(acc, p0, p1, 0x96);
        acc = _mm512_ternarylogic_epi32(acc, p2, p3, 0x96);
        _mm512_mask_storeu_epi8(dst + i, m, acc);
    }
}

LYNX_NOINLINE void gf8_matvec_avx512_gfni(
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

    for (std::size_t off = 0u; off < bytes; off += kAvx512GfniStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kAvx512GfniStripBytes) ? rem : kAvx512GfniStripBytes;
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

                std::size_t c = 0u;
                for (; c + 2u <= cols; c += 2u) {
                    const uint8_t m0 = static_cast<uint8_t>(row0[c] | row1[c] | row2[c] | row3[c]);
                    const uint8_t m1 = static_cast<uint8_t>(row0[c + 1u] | row1[c + 1u] | row2[c + 1u] | row3[c + 1u]);
                    if ((m0 | m1) == 0u) {
                        continue;
                    }
                    if (m0 != 0u && m1 != 0u) {
                        const __m512i x0 = _mm512_loadu_si512(inputs[c] + off + i);
                        const __m512i x1 = _mm512_loadu_si512(inputs[c + 1u] + off + i);
                        acc0 = _mm512_ternarylogic_epi32(
                            acc0,
                            _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row0[c])),
                            _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(row0[c + 1u])),
                            0x96);
                        acc1 = _mm512_ternarylogic_epi32(
                            acc1,
                            _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row1[c])),
                            _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(row1[c + 1u])),
                            0x96);
                        acc2 = _mm512_ternarylogic_epi32(
                            acc2,
                            _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row2[c])),
                            _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(row2[c + 1u])),
                            0x96);
                        acc3 = _mm512_ternarylogic_epi32(
                            acc3,
                            _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row3[c])),
                            _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(row3[c + 1u])),
                            0x96);
                    } else if (m0 != 0u) {
                        const __m512i x0 = _mm512_loadu_si512(inputs[c] + off + i);
                        if (row0[c] != 0u) acc0 = _mm512_xor_si512(acc0, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row0[c])));
                        if (row1[c] != 0u) acc1 = _mm512_xor_si512(acc1, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row1[c])));
                        if (row2[c] != 0u) acc2 = _mm512_xor_si512(acc2, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row2[c])));
                        if (row3[c] != 0u) acc3 = _mm512_xor_si512(acc3, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row3[c])));
                    } else {
                        const __m512i x1 = _mm512_loadu_si512(inputs[c + 1u] + off + i);
                        if (row0[c + 1u] != 0u) acc0 = _mm512_xor_si512(acc0, _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(row0[c + 1u])));
                        if (row1[c + 1u] != 0u) acc1 = _mm512_xor_si512(acc1, _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(row1[c + 1u])));
                        if (row2[c + 1u] != 0u) acc2 = _mm512_xor_si512(acc2, _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(row2[c + 1u])));
                        if (row3[c + 1u] != 0u) acc3 = _mm512_xor_si512(acc3, _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(row3[c + 1u])));
                    }
                }
                for (; c < cols; ++c) {
                    if ((row0[c] | row1[c] | row2[c] | row3[c]) == 0u) continue;
                    const __m512i x0 = _mm512_loadu_si512(inputs[c] + off + i);
                    if (row0[c] != 0u) acc0 = _mm512_xor_si512(acc0, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row0[c])));
                    if (row1[c] != 0u) acc1 = _mm512_xor_si512(acc1, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row1[c])));
                    if (row2[c] != 0u) acc2 = _mm512_xor_si512(acc2, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row2[c])));
                    if (row3[c] != 0u) acc3 = _mm512_xor_si512(acc3, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row3[c])));
                }
                _mm512_storeu_si512(out0 + i, acc0);
                _mm512_storeu_si512(out1 + i, acc1);
                _mm512_storeu_si512(out2 + i, acc2);
                _mm512_storeu_si512(out3 + i, acc3);
            }

            if (vec_end < len) {
                const __mmask64 m = avx512_gfni_tail_mask(len - vec_end);
                __m512i acc0 = accumulate ? _mm512_maskz_loadu_epi8(m, out0 + vec_end) : _mm512_setzero_si512();
                __m512i acc1 = accumulate ? _mm512_maskz_loadu_epi8(m, out1 + vec_end) : _mm512_setzero_si512();
                __m512i acc2 = accumulate ? _mm512_maskz_loadu_epi8(m, out2 + vec_end) : _mm512_setzero_si512();
                __m512i acc3 = accumulate ? _mm512_maskz_loadu_epi8(m, out3 + vec_end) : _mm512_setzero_si512();
                for (std::size_t c = 0u; c < cols; ++c) {
                    if ((row0[c] | row1[c] | row2[c] | row3[c]) == 0u) continue;
                    const __m512i x0 = _mm512_maskz_loadu_epi8(m, inputs[c] + off + vec_end);
                    if (row0[c] != 0u) acc0 = _mm512_xor_si512(acc0, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row0[c])));
                    if (row1[c] != 0u) acc1 = _mm512_xor_si512(acc1, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row1[c])));
                    if (row2[c] != 0u) acc2 = _mm512_xor_si512(acc2, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row2[c])));
                    if (row3[c] != 0u) acc3 = _mm512_xor_si512(acc3, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(row3[c])));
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
                std::size_t c = 0u;
                for (; c + 2u <= cols; c += 2u) {
                    const uint8_t c0 = row0[c];
                    const uint8_t c1 = row0[c + 1u];
                    if ((c0 | c1) == 0u) continue;
                    if (c0 != 0u && c1 != 0u) {
                        const __m512i x0 = _mm512_loadu_si512(inputs[c] + off + i);
                        const __m512i x1 = _mm512_loadu_si512(inputs[c + 1u] + off + i);
                        acc0 = _mm512_ternarylogic_epi32(
                            acc0,
                            _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(c0)),
                            _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(c1)),
                            0x96);
                    } else if (c0 != 0u) {
                        const __m512i x0 = _mm512_loadu_si512(inputs[c] + off + i);
                        acc0 = _mm512_xor_si512(acc0, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(c0)));
                    } else {
                        const __m512i x1 = _mm512_loadu_si512(inputs[c + 1u] + off + i);
                        acc0 = _mm512_xor_si512(acc0, _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(c1)));
                    }
                }
                for (; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    if (c0 == 0u) continue;
                    const __m512i x0 = _mm512_loadu_si512(inputs[c] + off + i);
                    acc0 = _mm512_xor_si512(acc0, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(c0)));
                }
                _mm512_storeu_si512(out0 + i, acc0);
            }
            if (vec_end < len) {
                const __mmask64 m = avx512_gfni_tail_mask(len - vec_end);
                __m512i acc0 = accumulate ? _mm512_maskz_loadu_epi8(m, out0 + vec_end) : _mm512_setzero_si512();
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    if (c0 == 0u) continue;
                    const __m512i x0 = _mm512_maskz_loadu_epi8(m, inputs[c] + off + vec_end);
                    acc0 = _mm512_xor_si512(acc0, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(c0)));
                }
                _mm512_mask_storeu_epi8(out0 + vec_end, m, acc0);
            }
        }
    }
}

LYNX_NOINLINE void gf16_mul_avx512_gfni(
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

    const __m512i deint = avx512_gfni_deint_mask512();
    const __m512i vk0   = avx512_gfni_bcast512(k0);
    const __m512i vk1b  = avx512_gfni_bcast512(k1b);
    const __m512i vk01  = avx512_gfni_bcast512(k01);

    std::size_t i = 0u;
    for (; i + 128u <= n; i += 128u) {
        const __m512i s0  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), deint);
        const __m512i s1  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), deint);
        const __m512i x0  = _mm512_unpacklo_epi64(s0, s1);
        const __m512i x1  = _mm512_unpackhi_epi64(s0, s1);
        const __m512i x01 = _mm512_xor_si512(x0, x1);

        const __m512i t0 = _mm512_gf2p8mul_epi8(x0, vk0);
        const __m512i t1 = _mm512_gf2p8mul_epi8(x1, vk1b);
        const __m512i t2 = _mm512_gf2p8mul_epi8(x01, vk01);

        const __m512i y0 = _mm512_xor_si512(t0, t1);
        const __m512i y1 = _mm512_xor_si512(t2, t0);
        _mm512_storeu_si512(dst + i, _mm512_unpacklo_epi8(y0, y1));
        _mm512_storeu_si512(dst + i + 64u, _mm512_unpackhi_epi8(y0, y1));
    }
    avx512_gfni_gf16_tail(dst, src, k0, k1b, k01, i, n, false);
}

LYNX_NOINLINE void gf16_muladd_avx512_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_avx512_gfni(dst, src, n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);

    const __m512i deint = avx512_gfni_deint_mask512();
    const __m512i vk0   = avx512_gfni_bcast512(k0);
    const __m512i vk1b  = avx512_gfni_bcast512(k1b);
    const __m512i vk01  = avx512_gfni_bcast512(k01);

    std::size_t i = 0u;
    for (; i + 128u <= n; i += 128u) {
        const __m512i s0  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), deint);
        const __m512i s1  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), deint);
        const __m512i x0  = _mm512_unpacklo_epi64(s0, s1);
        const __m512i x1  = _mm512_unpackhi_epi64(s0, s1);
        const __m512i x01 = _mm512_xor_si512(x0, x1);

        const __m512i t0 = _mm512_gf2p8mul_epi8(x0, vk0);
        const __m512i t1 = _mm512_gf2p8mul_epi8(x1, vk1b);
        const __m512i t2 = _mm512_gf2p8mul_epi8(x01, vk01);

        const __m512i y0 = _mm512_xor_si512(t0, t1);
        const __m512i y1 = _mm512_xor_si512(t2, t0);
        const __m512i d0 = _mm512_loadu_si512(dst + i);
        const __m512i d1 = _mm512_loadu_si512(dst + i + 64u);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(d0, _mm512_unpacklo_epi8(y0, y1)));
        _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(d1, _mm512_unpackhi_epi8(y0, y1)));
    }
    avx512_gfni_gf16_tail(dst, src, k0, k1b, k01, i, n, true);
}

LYNX_NOINLINE void gf16_matvec_avx512_gfni(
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

    const __m512i deint = avx512_gfni_deint_mask512();

    for (std::size_t off = 0u; off < n; off += kAvx512GfniStripBytes) {
        const std::size_t rem = n - off;
        const std::size_t len = (rem < kAvx512GfniStripBytes) ? rem : kAvx512GfniStripBytes;
        const std::size_t vec_end = len & ~std::size_t(127u);

        std::size_t r = 0u;
        for (; r + 4u <= rows; r += 4u) {
            const uint16_t* const row0 = matrix + (r + 0u) * cols;
            const uint16_t* const row1 = matrix + (r + 1u) * cols;
            const uint16_t* const row2 = matrix + (r + 2u) * cols;
            const uint16_t* const row3 = matrix + (r + 3u) * cols;
            uint8_t* const out0 = outputs[r + 0u] + off;
            uint8_t* const out1 = outputs[r + 1u] + off;
            uint8_t* const out2 = outputs[r + 2u] + off;
            uint8_t* const out3 = outputs[r + 3u] + off;

            for (std::size_t i = 0u; i < vec_end; i += 128u) {
                __m512i acc0_lo = _mm512_setzero_si512();
                __m512i acc0_hi = _mm512_setzero_si512();
                __m512i acc1_lo = _mm512_setzero_si512();
                __m512i acc1_hi = _mm512_setzero_si512();
                __m512i acc2_lo = _mm512_setzero_si512();
                __m512i acc2_hi = _mm512_setzero_si512();
                __m512i acc3_lo = _mm512_setzero_si512();
                __m512i acc3_hi = _mm512_setzero_si512();

                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf0 = row0[c];
                    const uint16_t cf1 = row1[c];
                    const uint16_t cf2 = row2[c];
                    const uint16_t cf3 = row3[c];
                    if ((cf0 | cf1 | cf2 | cf3) == 0u) continue;

                    const uint8_t* const in_p = inputs[c] + off + i;
                    const __m512i s0  = _mm512_shuffle_epi8(_mm512_loadu_si512(in_p), deint);
                    const __m512i s1  = _mm512_shuffle_epi8(_mm512_loadu_si512(in_p + 64u), deint);
                    const __m512i x0  = _mm512_unpacklo_epi64(s0, s1);
                    const __m512i x1  = _mm512_unpackhi_epi64(s0, s1);
                    const __m512i x01 = _mm512_xor_si512(x0, x1);

                    if (cf0 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf0 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
                        const __m512i t0 = _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(k0));
                        const __m512i t1 = _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(kGf8Tables.x20[k1]));
                        const __m512i t2 = _mm512_gf2p8mul_epi8(x01, avx512_gfni_bcast512(static_cast<uint8_t>(k0 ^ k1)));
                        acc0_lo = _mm512_ternarylogic_epi32(acc0_lo, t0, t1, 0x96);
                        acc0_hi = _mm512_ternarylogic_epi32(acc0_hi, t0, t2, 0x96);
                    }
                    if (cf1 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf1 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf1 >> 8u) & 0xFFu);
                        const __m512i t0 = _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(k0));
                        const __m512i t1 = _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(kGf8Tables.x20[k1]));
                        const __m512i t2 = _mm512_gf2p8mul_epi8(x01, avx512_gfni_bcast512(static_cast<uint8_t>(k0 ^ k1)));
                        acc1_lo = _mm512_ternarylogic_epi32(acc1_lo, t0, t1, 0x96);
                        acc1_hi = _mm512_ternarylogic_epi32(acc1_hi, t0, t2, 0x96);
                    }
                    if (cf2 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf2 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf2 >> 8u) & 0xFFu);
                        const __m512i t0 = _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(k0));
                        const __m512i t1 = _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(kGf8Tables.x20[k1]));
                        const __m512i t2 = _mm512_gf2p8mul_epi8(x01, avx512_gfni_bcast512(static_cast<uint8_t>(k0 ^ k1)));
                        acc2_lo = _mm512_ternarylogic_epi32(acc2_lo, t0, t1, 0x96);
                        acc2_hi = _mm512_ternarylogic_epi32(acc2_hi, t0, t2, 0x96);
                    }
                    if (cf3 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf3 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf3 >> 8u) & 0xFFu);
                        const __m512i t0 = _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(k0));
                        const __m512i t1 = _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(kGf8Tables.x20[k1]));
                        const __m512i t2 = _mm512_gf2p8mul_epi8(x01, avx512_gfni_bcast512(static_cast<uint8_t>(k0 ^ k1)));
                        acc3_lo = _mm512_ternarylogic_epi32(acc3_lo, t0, t1, 0x96);
                        acc3_hi = _mm512_ternarylogic_epi32(acc3_hi, t0, t2, 0x96);
                    }
                }

                __m512i r0a = _mm512_unpacklo_epi8(acc0_lo, acc0_hi);
                __m512i r0b = _mm512_unpackhi_epi8(acc0_lo, acc0_hi);
                __m512i r1a = _mm512_unpacklo_epi8(acc1_lo, acc1_hi);
                __m512i r1b = _mm512_unpackhi_epi8(acc1_lo, acc1_hi);
                __m512i r2a = _mm512_unpacklo_epi8(acc2_lo, acc2_hi);
                __m512i r2b = _mm512_unpackhi_epi8(acc2_lo, acc2_hi);
                __m512i r3a = _mm512_unpacklo_epi8(acc3_lo, acc3_hi);
                __m512i r3b = _mm512_unpackhi_epi8(acc3_lo, acc3_hi);
                if (accumulate) {
                    r0a = _mm512_xor_si512(r0a, _mm512_loadu_si512(out0 + i));
                    r0b = _mm512_xor_si512(r0b, _mm512_loadu_si512(out0 + i + 64u));
                    r1a = _mm512_xor_si512(r1a, _mm512_loadu_si512(out1 + i));
                    r1b = _mm512_xor_si512(r1b, _mm512_loadu_si512(out1 + i + 64u));
                    r2a = _mm512_xor_si512(r2a, _mm512_loadu_si512(out2 + i));
                    r2b = _mm512_xor_si512(r2b, _mm512_loadu_si512(out2 + i + 64u));
                    r3a = _mm512_xor_si512(r3a, _mm512_loadu_si512(out3 + i));
                    r3b = _mm512_xor_si512(r3b, _mm512_loadu_si512(out3 + i + 64u));
                }
                _mm512_storeu_si512(out0 + i, r0a);
                _mm512_storeu_si512(out0 + i + 64u, r0b);
                _mm512_storeu_si512(out1 + i, r1a);
                _mm512_storeu_si512(out1 + i + 64u, r1b);
                _mm512_storeu_si512(out2 + i, r2a);
                _mm512_storeu_si512(out2 + i + 64u, r2b);
                _mm512_storeu_si512(out3 + i, r3a);
                _mm512_storeu_si512(out3 + i + 64u, r3b);
            }

            for (std::size_t i = vec_end; i < len; i += 2u) {
                uint8_t a0_lo = accumulate ? out0[i] : 0u;
                uint8_t a0_hi = accumulate ? out0[i + 1u] : 0u;
                uint8_t a1_lo = accumulate ? out1[i] : 0u;
                uint8_t a1_hi = accumulate ? out1[i + 1u] : 0u;
                uint8_t a2_lo = accumulate ? out2[i] : 0u;
                uint8_t a2_hi = accumulate ? out2[i + 1u] : 0u;
                uint8_t a3_lo = accumulate ? out3[i] : 0u;
                uint8_t a3_hi = accumulate ? out3[i + 1u] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf0 = row0[c];
                    const uint16_t cf1 = row1[c];
                    const uint16_t cf2 = row2[c];
                    const uint16_t cf3 = row3[c];
                    if ((cf0 | cf1 | cf2 | cf3) == 0u) continue;
                    const uint8_t x0  = inputs[c][off + i];
                    const uint8_t x1  = inputs[c][off + i + 1u];
                    const uint8_t x01 = static_cast<uint8_t>(x0 ^ x1);
                    if (cf0 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf0 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
                        const uint8_t t0 = avx512_gfni_gf8_scalar_byte(k0, x0);
                        const uint8_t t1 = avx512_gfni_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                        const uint8_t t2 = avx512_gfni_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), x01);
                        a0_lo = static_cast<uint8_t>(a0_lo ^ t0 ^ t1);
                        a0_hi = static_cast<uint8_t>(a0_hi ^ t2 ^ t0);
                    }
                    if (cf1 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf1 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf1 >> 8u) & 0xFFu);
                        const uint8_t t0 = avx512_gfni_gf8_scalar_byte(k0, x0);
                        const uint8_t t1 = avx512_gfni_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                        const uint8_t t2 = avx512_gfni_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), x01);
                        a1_lo = static_cast<uint8_t>(a1_lo ^ t0 ^ t1);
                        a1_hi = static_cast<uint8_t>(a1_hi ^ t2 ^ t0);
                    }
                    if (cf2 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf2 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf2 >> 8u) & 0xFFu);
                        const uint8_t t0 = avx512_gfni_gf8_scalar_byte(k0, x0);
                        const uint8_t t1 = avx512_gfni_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                        const uint8_t t2 = avx512_gfni_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), x01);
                        a2_lo = static_cast<uint8_t>(a2_lo ^ t0 ^ t1);
                        a2_hi = static_cast<uint8_t>(a2_hi ^ t2 ^ t0);
                    }
                    if (cf3 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf3 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf3 >> 8u) & 0xFFu);
                        const uint8_t t0 = avx512_gfni_gf8_scalar_byte(k0, x0);
                        const uint8_t t1 = avx512_gfni_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                        const uint8_t t2 = avx512_gfni_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), x01);
                        a3_lo = static_cast<uint8_t>(a3_lo ^ t0 ^ t1);
                        a3_hi = static_cast<uint8_t>(a3_hi ^ t2 ^ t0);
                    }
                }
                out0[i] = a0_lo; out0[i + 1u] = a0_hi;
                out1[i] = a1_lo; out1[i + 1u] = a1_hi;
                out2[i] = a2_lo; out2[i + 1u] = a2_hi;
                out3[i] = a3_lo; out3[i + 1u] = a3_hi;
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
                    const __m512i s0  = _mm512_shuffle_epi8(_mm512_loadu_si512(in_p), deint);
                    const __m512i s1  = _mm512_shuffle_epi8(_mm512_loadu_si512(in_p + 64u), deint);
                    const __m512i x0  = _mm512_unpacklo_epi64(s0, s1);
                    const __m512i x1  = _mm512_unpackhi_epi64(s0, s1);
                    const __m512i x01 = _mm512_xor_si512(x0, x1);
                    const uint8_t k0  = static_cast<uint8_t>(cf & 0xFFu);
                    const uint8_t k1  = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                    const __m512i t0  = _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(k0));
                    const __m512i t1  = _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(kGf8Tables.x20[k1]));
                    const __m512i t2  = _mm512_gf2p8mul_epi8(x01, avx512_gfni_bcast512(static_cast<uint8_t>(k0 ^ k1)));
                    acc_lo = _mm512_ternarylogic_epi32(acc_lo, t0, t1, 0x96);
                    acc_hi = _mm512_ternarylogic_epi32(acc_hi, t0, t2, 0x96);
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
                    const uint8_t t0 = avx512_gfni_gf8_scalar_byte(k0, x0);
                    const uint8_t t1 = avx512_gfni_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                    const uint8_t t2 = avx512_gfni_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), static_cast<uint8_t>(x0 ^ x1));
                    a0 = static_cast<uint8_t>(a0 ^ t0 ^ t1);
                    a1 = static_cast<uint8_t>(a1 ^ t2 ^ t0);
                }
                out0[i] = a0; out0[i + 1u] = a1;
            }
        }
    }
}

} // namespace lynx_internal
