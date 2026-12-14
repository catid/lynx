/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_avx512_gfni.cpp — Isolated x86-64 AVX-512+GFNI Clay Kernels.
 * Uses strictly AVX-512F/BW/VL/DQ + GFNI (vgf2p8mulb);
 * 0 VBMI/VBMI2/CD/FMA/F16C/VAES, 0 %zmm spills.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include <cstring>
#include <immintrin.h>

namespace lynx_clay {

namespace {

inline __mmask64 avx512_gfni_tail_mask(std::size_t rem) noexcept {
    /* Caller guarantees 1 <= rem <= 63. */
    return static_cast<__mmask64>((UINT64_C(1) << rem) - UINT64_C(1));
}

inline __m512i avx512_gfni_bcast512(uint8_t c) noexcept {
    return _mm512_set1_epi8(static_cast<char>(c));
}

inline void avx512_gfni_scale_one(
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
    const __m512i vc = avx512_gfni_bcast512(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i vx = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(out + i, _mm512_gf2p8mul_epi8(vx, vc));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_gfni_tail_mask(bytes - i);
        const __m512i   vx = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(out + i, m, _mm512_gf2p8mul_epi8(vx, vc));
    }
}

} // namespace

LYNX_NOINLINE void clay_couple_pair_avx512_gfni(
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
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i va = _mm512_loadu_si512(a + i);
            const __m512i vb = _mm512_loadu_si512(b + i);
            _mm512_storeu_si512(out_a + i, va);
            _mm512_storeu_si512(out_b + i, vb);
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_gfni_tail_mask(bytes - i);
            const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
            const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
            _mm512_mask_storeu_epi8(out_a + i, m, va);
            _mm512_mask_storeu_epi8(out_b + i, m, vb);
        }
        return;
    }
    if (c == 0x01u) {
        if (out_a == b && out_b == a) {
            return;
        }
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i va = _mm512_loadu_si512(a + i);
            const __m512i vb = _mm512_loadu_si512(b + i);
            _mm512_storeu_si512(out_a + i, vb);
            _mm512_storeu_si512(out_b + i, va);
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_gfni_tail_mask(bytes - i);
            const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
            const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
            _mm512_mask_storeu_epi8(out_a + i, m, vb);
            _mm512_mask_storeu_epi8(out_b + i, m, va);
        }
        return;
    }
    const __m512i vc = avx512_gfni_bcast512(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        const __m512i u  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        _mm512_storeu_si512(out_a + i, _mm512_xor_si512(va, u));
        _mm512_storeu_si512(out_b + i, _mm512_xor_si512(vb, u));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_gfni_tail_mask(bytes - i);
        const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
        const __m512i   u  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        _mm512_mask_storeu_epi8(out_a + i, m, _mm512_xor_si512(va, u));
        _mm512_mask_storeu_epi8(out_b + i, m, _mm512_xor_si512(vb, u));
    }
}

LYNX_NOINLINE void clay_couple_one_avx512_gfni(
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
    const __m512i vc = avx512_gfni_bcast512(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        const __m512i u  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        _mm512_storeu_si512(out + i, _mm512_xor_si512(va, u));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_gfni_tail_mask(bytes - i);
        const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
        const __m512i   u  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        _mm512_mask_storeu_epi8(out + i, m, _mm512_xor_si512(va, u));
    }
}

LYNX_NOINLINE void clay_lincomb2_avx512_gfni(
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
        avx512_gfni_scale_one(out, src1, c1, bytes);
        return;
    }
    if (c1 == 0u) {
        avx512_gfni_scale_one(out, src0, c0, bytes);
        return;
    }
    if (c0 == 1u && c1 == 1u) {
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i v0 = _mm512_loadu_si512(src0 + i);
            const __m512i v1 = _mm512_loadu_si512(src1 + i);
            _mm512_storeu_si512(out + i, _mm512_xor_si512(v0, v1));
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_gfni_tail_mask(bytes - i);
            const __m512i   v0 = _mm512_maskz_loadu_epi8(m, src0 + i);
            const __m512i   v1 = _mm512_maskz_loadu_epi8(m, src1 + i);
            _mm512_mask_storeu_epi8(out + i, m, _mm512_xor_si512(v0, v1));
        }
        return;
    }
    const __m512i vc0 = avx512_gfni_bcast512(c0);
    const __m512i vc1 = avx512_gfni_bcast512(c1);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i x0 = _mm512_loadu_si512(src0 + i);
        const __m512i x1 = _mm512_loadu_si512(src1 + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(x0, vc0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(x1, vc1);
        _mm512_storeu_si512(out + i, _mm512_xor_si512(p0, p1));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_gfni_tail_mask(bytes - i);
        const __m512i   x0 = _mm512_maskz_loadu_epi8(m, src0 + i);
        const __m512i   x1 = _mm512_maskz_loadu_epi8(m, src1 + i);
        const __m512i   p0 = _mm512_gf2p8mul_epi8(x0, vc0);
        const __m512i   p1 = _mm512_gf2p8mul_epi8(x1, vc1);
        _mm512_mask_storeu_epi8(out + i, m, _mm512_xor_si512(p0, p1));
    }
}

} // namespace lynx_clay
