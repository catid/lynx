/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_kernels_avx512_gfni.cpp — Isolated x86-64 AVX-512 + EVEX GFNI Lynx r = 6 Kernels.
 * Uses strictly AVX-512F/BW/VL + EVEX GFNI (vgf2p8affineqb over 0x11D) + vpternlogd;
 * 0 VBMI/VBMI2/CD/FMA/F16C/VAES, 0 %zmm spills, 0 .init_array, 0 COMDATs.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay_r6/clay_r6_kernels.hpp"

#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace lynx_clay_r6 {

namespace {

inline bool gfni_aligned64(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 63u) == 0u;
}

inline __mmask64 gfni_tmask(std::size_t rem) noexcept {
    return static_cast<__mmask64>((UINT64_C(1) << rem) - UINT64_C(1));
}

inline __m512i gfni_bcast(uint8_t c) noexcept {
    return _mm512_set1_epi64(static_cast<int64_t>(lynx_internal::kGf8Tables.mul_mat_11d[c]));
}

inline __m512i gfni_mulp(__m512i x, __m512i k) noexcept {
    return _mm512_gf2p8affine_epi64_epi8(x, k, 0);
}

inline __m512i gfni_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi32(a, b, c, 0x96);
}

template <bool kStream>
inline void gfni_store64(uint8_t* dst, __m512i v) noexcept {
    if constexpr (kStream) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), v);
    } else {
        _mm512_storeu_si512(dst, v);
    }
}

/* 0-spill 20-mul 10 -> 6 specializer (15 pre-broadcast ZMMs + 14 working ZMMs = 29 ZMMs, 0 spills!). */
template <bool kStream>
LYNX_NOINLINE void gfni_xorsym_20mul_no_fence(
    const uint8_t* const srcs[10],
    uint8_t* const       dsts[6],
    std::size_t          bytes) noexcept {
    const uint8_t* b0 = srcs[0]; const uint8_t* b1 = srcs[1];
    const uint8_t* b2 = srcs[2]; const uint8_t* b3 = srcs[3];
    const uint8_t* b4 = srcs[4]; const uint8_t* b5 = srcs[5];
    const uint8_t* b6 = srcs[6]; const uint8_t* b7 = srcs[7];
    const uint8_t* b8 = srcs[8]; const uint8_t* b9 = srcs[9];
    uint8_t* o0 = dsts[0]; uint8_t* o1 = dsts[1];
    uint8_t* o2 = dsts[2]; uint8_t* o3 = dsts[3];
    uint8_t* o4 = dsts[4]; uint8_t* o5 = dsts[5];

    std::size_t i = 0u;
    if (bytes >= 64u) {
        const __m512i ka00 = gfni_bcast(129u), ka01 = gfni_bcast(175u),
                      ka02 = gfni_bcast(210u), ka03 = gfni_bcast(254u),
                      ka04 = gfni_bcast(3u),   kl0  = gfni_bcast(22u);
        const __m512i ka10 = gfni_bcast(191u), ka11 = gfni_bcast(98u),
                      ka12 = gfni_bcast(6u),   ka13 = gfni_bcast(223u),
                      ka14 = gfni_bcast(5u),   kl1  = gfni_bcast(104u);
        const __m512i ka21 = gfni_bcast(76u),  ka22 = gfni_bcast(85u),
                      ka23 = gfni_bcast(160u), ka24 = gfni_bcast(7u),
                      kl2  = gfni_bcast(126u);

        for (; i + 64u <= bytes; i += 64u) {
            const __m512i y0 = _mm512_loadu_si512(b1 + i), s0 = _mm512_xor_si512(_mm512_loadu_si512(b0 + i), y0);
            const __m512i y1 = _mm512_loadu_si512(b3 + i), s1 = _mm512_xor_si512(_mm512_loadu_si512(b2 + i), y1);
            const __m512i y2 = _mm512_loadu_si512(b5 + i), s2 = _mm512_xor_si512(_mm512_loadu_si512(b4 + i), y2);
            const __m512i y3 = _mm512_loadu_si512(b7 + i), s3 = _mm512_xor_si512(_mm512_loadu_si512(b6 + i), y3);
            const __m512i y4 = _mm512_loadu_si512(b9 + i), s4 = _mm512_xor_si512(_mm512_loadu_si512(b8 + i), y4);
            const __m512i Y   = _mm512_xor_si512(gfni_xor3(y0, y1, y2), y3);
            const __m512i W   = _mm512_xor_si512(gfni_xor3(s0, s1, s2), s3);
            const __m512i y04 = _mm512_xor_si512(y0, y4);
            const __m512i s04 = _mm512_xor_si512(s0, s4);

            const __m512i u0 = gfni_xor3(
                gfni_xor3(gfni_mulp(s0, ka00), gfni_mulp(s1, ka01), gfni_mulp(s2, ka02)),
                gfni_xor3(gfni_mulp(s3, ka03), gfni_mulp(s4, ka04), gfni_mulp(Y,  kl0)),
                _mm512_xor_si512(y04, y1));
            const __m512i v0 = gfni_xor3(u0, gfni_mulp(W, kl0), _mm512_xor_si512(s04, s1));
            gfni_store64<kStream>(o0 + i, u0);
            gfni_store64<kStream>(o1 + i, v0);

            const __m512i p191 = gfni_mulp(s0, ka10);
            const __m512i u1 = gfni_xor3(
                gfni_xor3(p191,                gfni_mulp(s1, ka11), gfni_mulp(s2, ka12)),
                gfni_xor3(gfni_mulp(s3, ka13), gfni_mulp(s4, ka14), gfni_mulp(Y,  kl1)),
                _mm512_xor_si512(y04, y2));
            const __m512i v1 = gfni_xor3(u1, gfni_mulp(W, kl1), _mm512_xor_si512(s04, s2));
            gfni_store64<kStream>(o2 + i, u1);
            gfni_store64<kStream>(o3 + i, v1);

            const __m512i u2 = gfni_xor3(
                gfni_xor3(p191,                gfni_mulp(s1, ka21), gfni_mulp(s2, ka22)),
                gfni_xor3(gfni_mulp(s3, ka23), gfni_mulp(s4, ka24), gfni_mulp(Y,  kl2)),
                _mm512_xor_si512(y04, y3));
            const __m512i v2 = gfni_xor3(u2, gfni_mulp(W, kl2), _mm512_xor_si512(s04, s3));
            gfni_store64<kStream>(o4 + i, u2);
            gfni_store64<kStream>(o5 + i, v2);
        }
    }
    if (i < bytes) {
        const __mmask64 m = gfni_tmask(bytes - i);
        const __m512i y0 = _mm512_maskz_loadu_epi8(m, b1 + i), s0 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, b0 + i), y0);
        const __m512i y1 = _mm512_maskz_loadu_epi8(m, b3 + i), s1 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, b2 + i), y1);
        const __m512i y2 = _mm512_maskz_loadu_epi8(m, b5 + i), s2 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, b4 + i), y2);
        const __m512i y3 = _mm512_maskz_loadu_epi8(m, b7 + i), s3 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, b6 + i), y3);
        const __m512i y4 = _mm512_maskz_loadu_epi8(m, b9 + i), s4 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, b8 + i), y4);
        const __m512i Y   = _mm512_xor_si512(gfni_xor3(y0, y1, y2), y3);
        const __m512i W   = _mm512_xor_si512(gfni_xor3(s0, s1, s2), s3);
        const __m512i y04 = _mm512_xor_si512(y0, y4);
        const __m512i s04 = _mm512_xor_si512(s0, s4);

        const __m512i u0 = gfni_xor3(
            gfni_xor3(gfni_mulp(s0, gfni_bcast(129u)), gfni_mulp(s1, gfni_bcast(175u)), gfni_mulp(s2, gfni_bcast(210u))),
            gfni_xor3(gfni_mulp(s3, gfni_bcast(254u)), gfni_mulp(s4, gfni_bcast(3u)),   gfni_mulp(Y,  gfni_bcast(22u))),
            _mm512_xor_si512(y04, y1));
        const __m512i v0 = gfni_xor3(u0, gfni_mulp(W, gfni_bcast(22u)), _mm512_xor_si512(s04, s1));
        const __m512i p191 = gfni_mulp(s0, gfni_bcast(191u));
        const __m512i u1 = gfni_xor3(
            gfni_xor3(p191,                            gfni_mulp(s1, gfni_bcast(98u)), gfni_mulp(s2, gfni_bcast(6u))),
            gfni_xor3(gfni_mulp(s3, gfni_bcast(223u)), gfni_mulp(s4, gfni_bcast(5u)),  gfni_mulp(Y,  gfni_bcast(104u))),
            _mm512_xor_si512(y04, y2));
        const __m512i v1 = gfni_xor3(u1, gfni_mulp(W, gfni_bcast(104u)), _mm512_xor_si512(s04, s2));
        const __m512i u2 = gfni_xor3(
            gfni_xor3(p191,                            gfni_mulp(s1, gfni_bcast(76u)), gfni_mulp(s2, gfni_bcast(85u))),
            gfni_xor3(gfni_mulp(s3, gfni_bcast(160u)), gfni_mulp(s4, gfni_bcast(7u)),  gfni_mulp(Y,  gfni_bcast(126u))),
            _mm512_xor_si512(y04, y3));
        const __m512i v2 = gfni_xor3(u2, gfni_mulp(W, gfni_bcast(126u)), _mm512_xor_si512(s04, s3));

        _mm512_mask_storeu_epi8(o0 + i, m, u0);
        _mm512_mask_storeu_epi8(o1 + i, m, v0);
        _mm512_mask_storeu_epi8(o2 + i, m, u1);
        _mm512_mask_storeu_epi8(o3 + i, m, v1);
        _mm512_mask_storeu_epi8(o4 + i, m, u2);
        _mm512_mask_storeu_epi8(o5 + i, m, v2);
    }
}

template <bool kStream>
LYNX_NOINLINE void gfni_xorsym_pair_impl(
    const uint8_t* const       p_ord[10],
    uint8_t*                   out_u,
    uint8_t*                   out_v,
    std::size_t                bytes,
    const ClayR6XorSymPairOrd* desc,
    bool                       accumulate) noexcept {
    const __m512i k0 = gfni_bcast(desc->a_ord[0]), k1 = gfni_bcast(desc->a_ord[1]);
    const __m512i k2 = gfni_bcast(desc->a_ord[2]), k3 = gfni_bcast(desc->a_ord[3]);
    const __m512i k4 = gfni_bcast(desc->a_ord[4]), kl = gfni_bcast(desc->lam);
    const uint8_t* p0 = p_ord[0]; const uint8_t* p1 = p_ord[1];
    const uint8_t* p2 = p_ord[2]; const uint8_t* p3 = p_ord[3];
    const uint8_t* p4 = p_ord[4]; const uint8_t* p5 = p_ord[5];
    const uint8_t* p6 = p_ord[6]; const uint8_t* p7 = p_ord[7];
    const uint8_t* p8 = p_ord[8]; const uint8_t* p9 = p_ord[9];

    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i y0 = _mm512_loadu_si512(p1 + i), s0 = _mm512_xor_si512(_mm512_loadu_si512(p0 + i), y0);
        const __m512i y1 = _mm512_loadu_si512(p3 + i), s1 = _mm512_xor_si512(_mm512_loadu_si512(p2 + i), y1);
        const __m512i y2 = _mm512_loadu_si512(p5 + i), s2 = _mm512_xor_si512(_mm512_loadu_si512(p4 + i), y2);
        const __m512i y3 = _mm512_loadu_si512(p7 + i), s3 = _mm512_xor_si512(_mm512_loadu_si512(p6 + i), y3);
        const __m512i y4 = _mm512_loadu_si512(p9 + i), s4 = _mm512_xor_si512(_mm512_loadu_si512(p8 + i), y4);

        const __m512i Y  = _mm512_xor_si512(gfni_xor3(y1, y2, y3), y4);
        const __m512i W  = _mm512_xor_si512(gfni_xor3(s1, s2, s3), s4);
        const __m512i as = gfni_xor3(
            gfni_xor3(gfni_mulp(s0, k0), gfni_mulp(s1, k1), gfni_mulp(s2, k2)),
            gfni_mulp(s3, k3), gfni_mulp(s4, k4));
        __m512i u = gfni_xor3(as, gfni_mulp(Y, kl), gfni_xor3(y3, y4, y0));
        __m512i v = gfni_xor3(u,  gfni_mulp(W, kl), gfni_xor3(s3, s4, s0));
        if constexpr (!kStream) {
            if (accumulate) {
                u = _mm512_xor_si512(u, _mm512_loadu_si512(out_u + i));
                v = _mm512_xor_si512(v, _mm512_loadu_si512(out_v + i));
            }
        }
        gfni_store64<kStream>(out_u + i, u);
        gfni_store64<kStream>(out_v + i, v);
    }
    if (i < bytes) {
        const __mmask64 m = gfni_tmask(bytes - i);
        const __m512i y0 = _mm512_maskz_loadu_epi8(m, p1 + i), s0 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, p0 + i), y0);
        const __m512i y1 = _mm512_maskz_loadu_epi8(m, p3 + i), s1 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, p2 + i), y1);
        const __m512i y2 = _mm512_maskz_loadu_epi8(m, p5 + i), s2 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, p4 + i), y2);
        const __m512i y3 = _mm512_maskz_loadu_epi8(m, p7 + i), s3 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, p6 + i), y3);
        const __m512i y4 = _mm512_maskz_loadu_epi8(m, p9 + i), s4 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, p8 + i), y4);
        const __m512i Y  = _mm512_xor_si512(gfni_xor3(y1, y2, y3), y4);
        const __m512i W  = _mm512_xor_si512(gfni_xor3(s1, s2, s3), s4);
        const __m512i as = gfni_xor3(
            gfni_xor3(gfni_mulp(s0, k0), gfni_mulp(s1, k1), gfni_mulp(s2, k2)),
            gfni_mulp(s3, k3), gfni_mulp(s4, k4));
        __m512i u = gfni_xor3(as, gfni_mulp(Y, kl), gfni_xor3(y3, y4, y0));
        __m512i v = gfni_xor3(u,  gfni_mulp(W, kl), gfni_xor3(s3, s4, s0));
        if (accumulate) {
            u = _mm512_xor_si512(u, _mm512_maskz_loadu_epi8(m, out_u + i));
            v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(m, out_v + i));
        }
        _mm512_mask_storeu_epi8(out_u + i, m, u);
        _mm512_mask_storeu_epi8(out_v + i, m, v);
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void gfni_matvec_3rows_impl(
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
    bool                  accumulate) noexcept {
    std::size_t i = 0u;
    for (; i + 256u <= bytes; i += 256u) {
        __m512i r00 = accumulate ? _mm512_loadu_si512(dst0 + i)        : _mm512_setzero_si512();
        __m512i r01 = accumulate ? _mm512_loadu_si512(dst0 + i + 64u)  : _mm512_setzero_si512();
        __m512i r02 = accumulate ? _mm512_loadu_si512(dst0 + i + 128u) : _mm512_setzero_si512();
        __m512i r03 = accumulate ? _mm512_loadu_si512(dst0 + i + 192u) : _mm512_setzero_si512();

        __m512i r10 = (accumulate && rows_active >= 2u) ? _mm512_loadu_si512(dst1 + i)        : _mm512_setzero_si512();
        __m512i r11 = (accumulate && rows_active >= 2u) ? _mm512_loadu_si512(dst1 + i + 64u)  : _mm512_setzero_si512();
        __m512i r12 = (accumulate && rows_active >= 2u) ? _mm512_loadu_si512(dst1 + i + 128u) : _mm512_setzero_si512();
        __m512i r13 = (accumulate && rows_active >= 2u) ? _mm512_loadu_si512(dst1 + i + 192u) : _mm512_setzero_si512();

        __m512i r20 = (accumulate && rows_active >= 3u) ? _mm512_loadu_si512(dst2 + i)        : _mm512_setzero_si512();
        __m512i r21 = (accumulate && rows_active >= 3u) ? _mm512_loadu_si512(dst2 + i + 64u)  : _mm512_setzero_si512();
        __m512i r22 = (accumulate && rows_active >= 3u) ? _mm512_loadu_si512(dst2 + i + 128u) : _mm512_setzero_si512();
        __m512i r23 = (accumulate && rows_active >= 3u) ? _mm512_loadu_si512(dst2 + i + 192u) : _mm512_setzero_si512();

        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const uint8_t* sp = srcs[c] + i;
            const __m512i x0 = _mm512_loadu_si512(sp);
            const __m512i x1 = _mm512_loadu_si512(sp + 64u);
            const __m512i x2 = _mm512_loadu_si512(sp + 128u);
            const __m512i x3 = _mm512_loadu_si512(sp + 192u);
            if (k0 != 0u) {
                const __m512i m0 = gfni_bcast(k0);
                r00 = _mm512_xor_si512(r00, gfni_mulp(x0, m0));
                r01 = _mm512_xor_si512(r01, gfni_mulp(x1, m0));
                r02 = _mm512_xor_si512(r02, gfni_mulp(x2, m0));
                r03 = _mm512_xor_si512(r03, gfni_mulp(x3, m0));
            }
            if (rows_active >= 2u && k1 != 0u) {
                const __m512i m1 = gfni_bcast(k1);
                r10 = _mm512_xor_si512(r10, gfni_mulp(x0, m1));
                r11 = _mm512_xor_si512(r11, gfni_mulp(x1, m1));
                r12 = _mm512_xor_si512(r12, gfni_mulp(x2, m1));
                r13 = _mm512_xor_si512(r13, gfni_mulp(x3, m1));
            }
            if (rows_active >= 3u && k2 != 0u) {
                const __m512i m2 = gfni_bcast(k2);
                r20 = _mm512_xor_si512(r20, gfni_mulp(x0, m2));
                r21 = _mm512_xor_si512(r21, gfni_mulp(x1, m2));
                r22 = _mm512_xor_si512(r22, gfni_mulp(x2, m2));
                r23 = _mm512_xor_si512(r23, gfni_mulp(x3, m2));
            }
        }
        gfni_store64<kStream>(dst0 + i,        r00);
        gfni_store64<kStream>(dst0 + i + 64u,  r01);
        gfni_store64<kStream>(dst0 + i + 128u, r02);
        gfni_store64<kStream>(dst0 + i + 192u, r03);
        if (rows_active >= 2u) {
            gfni_store64<kStream>(dst1 + i,        r10);
            gfni_store64<kStream>(dst1 + i + 64u,  r11);
            gfni_store64<kStream>(dst1 + i + 128u, r12);
            gfni_store64<kStream>(dst1 + i + 192u, r13);
        }
        if (rows_active >= 3u) {
            gfni_store64<kStream>(dst2 + i,        r20);
            gfni_store64<kStream>(dst2 + i + 64u,  r21);
            gfni_store64<kStream>(dst2 + i + 128u, r22);
            gfni_store64<kStream>(dst2 + i + 192u, r23);
        }
    }
    for (; i + 64u <= bytes; i += 64u) {
        __m512i r0 = accumulate ? _mm512_loadu_si512(dst0 + i) : _mm512_setzero_si512();
        __m512i r1 = (accumulate && rows_active >= 2u) ? _mm512_loadu_si512(dst1 + i) : _mm512_setzero_si512();
        __m512i r2 = (accumulate && rows_active >= 3u) ? _mm512_loadu_si512(dst2 + i) : _mm512_setzero_si512();
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const __m512i x = _mm512_loadu_si512(srcs[c] + i);
            if (k0 != 0u) r0 = _mm512_xor_si512(r0, gfni_mulp(x, gfni_bcast(k0)));
            if (rows_active >= 2u && k1 != 0u) r1 = _mm512_xor_si512(r1, gfni_mulp(x, gfni_bcast(k1)));
            if (rows_active >= 3u && k2 != 0u) r2 = _mm512_xor_si512(r2, gfni_mulp(x, gfni_bcast(k2)));
        }
        gfni_store64<kStream>(dst0 + i, r0);
        if (rows_active >= 2u) gfni_store64<kStream>(dst1 + i, r1);
        if (rows_active >= 3u) gfni_store64<kStream>(dst2 + i, r2);
    }
    if (i < bytes) {
        const __mmask64 m = gfni_tmask(bytes - i);
        __m512i r0 = accumulate ? _mm512_maskz_loadu_epi8(m, dst0 + i) : _mm512_setzero_si512();
        __m512i r1 = (accumulate && rows_active >= 2u) ? _mm512_maskz_loadu_epi8(m, dst1 + i) : _mm512_setzero_si512();
        __m512i r2 = (accumulate && rows_active >= 3u) ? _mm512_maskz_loadu_epi8(m, dst2 + i) : _mm512_setzero_si512();
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const __m512i x = _mm512_maskz_loadu_epi8(m, srcs[c] + i);
            if (k0 != 0u) r0 = _mm512_xor_si512(r0, gfni_mulp(x, gfni_bcast(k0)));
            if (rows_active >= 2u && k1 != 0u) r1 = _mm512_xor_si512(r1, gfni_mulp(x, gfni_bcast(k1)));
            if (rows_active >= 3u && k2 != 0u) r2 = _mm512_xor_si512(r2, gfni_mulp(x, gfni_bcast(k2)));
        }
        _mm512_mask_storeu_epi8(dst0 + i, m, r0);
        if (rows_active >= 2u) _mm512_mask_storeu_epi8(dst1 + i, m, r1);
        if (rows_active >= 3u) _mm512_mask_storeu_epi8(dst2 + i, m, r2);
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void gfni_flat_e2_twist_impl(
    const uint8_t* d0,
    const uint8_t* d1,
    const uint8_t* d2,
    const uint8_t* bp,
    uint8_t*       dst,
    uint8_t        a0,
    std::size_t    bytes) noexcept {
    const __m512i ka0 = gfni_bcast(a0);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        __m512i wl = _mm512_loadu_si512(d0 + blk);
        __m512i wh = _mm512_loadu_si512(d0 + blk + 64u);
        if (d1 != nullptr) {
            wl = _mm512_xor_si512(wl, _mm512_loadu_si512(d1 + blk));
            wh = _mm512_xor_si512(wh, _mm512_loadu_si512(d1 + blk + 64u));
        }
        if (d2 != nullptr) {
            wl = _mm512_xor_si512(wl, _mm512_loadu_si512(d2 + blk));
            wh = _mm512_xor_si512(wh, _mm512_loadu_si512(d2 + blk + 64u));
        }
        const __m512i rl = _mm512_xor_si512(_mm512_loadu_si512(bp + blk), gfni_mulp(wh, ka0));
        const __m512i rh = gfni_xor3(_mm512_loadu_si512(bp + blk + 64u), wl, wh);
        gfni_store64<kStream>(dst + blk,       rl);
        gfni_store64<kStream>(dst + blk + 64u, rh);
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void gfni_flat_e4_twist_impl(
    const uint8_t* const* srcs,
    std::size_t           src_count,
    const uint8_t*        bp,
    uint8_t*              dst,
    uint8_t               c0,
    std::size_t           bytes) noexcept {
    const __m512i kc0 = gfni_bcast(c0);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        __m512i x0 = _mm512_setzero_si512(), x1 = _mm512_setzero_si512();
        __m512i x2 = _mm512_setzero_si512(), x3 = _mm512_setzero_si512();
        for (std::size_t s = 0u; s < src_count; ++s) {
            const uint8_t* sp = srcs[s] + blk;
            x0 = _mm512_xor_si512(x0, _mm512_loadu_si512(sp));
            x1 = _mm512_xor_si512(x1, _mm512_loadu_si512(sp + 64u));
            x2 = _mm512_xor_si512(x2, _mm512_loadu_si512(sp + 128u));
            x3 = _mm512_xor_si512(x3, _mm512_loadu_si512(sp + 192u));
        }
        const __m512i r0 = _mm512_xor_si512(_mm512_loadu_si512(bp + blk), gfni_mulp(x3, kc0));
        const __m512i r1 = _mm512_xor_si512(_mm512_loadu_si512(bp + blk + 64u), x0);
        const __m512i r2 = gfni_xor3(_mm512_loadu_si512(bp + blk + 128u), x1, x3);
        const __m512i r3 = gfni_xor3(_mm512_loadu_si512(bp + blk + 192u), x2, x3);
        gfni_store64<kStream>(dst + blk,        r0);
        gfni_store64<kStream>(dst + blk + 64u,  r1);
        gfni_store64<kStream>(dst + blk + 128u, r2);
        gfni_store64<kStream>(dst + blk + 192u, r3);
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void gfni_e2_lincomb_impl(
    const uint8_t* src,
    const uint8_t* base_xor,
    uint8_t*       dst,
    uint8_t        m00,
    uint8_t        m01,
    uint8_t        m10,
    uint8_t        m11,
    std::size_t    bytes) noexcept {
    const __m512i k00 = gfni_bcast(m00), k01 = gfni_bcast(m01);
    const __m512i k10 = gfni_bcast(m10), k11 = gfni_bcast(m11);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        const __m512i sl = _mm512_loadu_si512(src + blk);
        const __m512i sh = _mm512_loadu_si512(src + blk + 64u);
        const __m512i bl = (base_xor != nullptr) ? _mm512_loadu_si512(base_xor + blk)       : _mm512_setzero_si512();
        const __m512i bh = (base_xor != nullptr) ? _mm512_loadu_si512(base_xor + blk + 64u) : _mm512_setzero_si512();
        const __m512i rl = gfni_xor3(bl, gfni_mulp(sl, k00), gfni_mulp(sh, k01));
        const __m512i rh = gfni_xor3(bh, gfni_mulp(sl, k10), gfni_mulp(sh, k11));
        gfni_store64<kStream>(dst + blk,       rl);
        gfni_store64<kStream>(dst + blk + 64u, rh);
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void gfni_e2_inv_z_peel_impl(
    const uint8_t* rhs,
    const uint8_t* diag0,
    const uint8_t* diag1,
    uint8_t*       dst,
    uint8_t        g0,
    uint8_t        g1,
    uint8_t        inv_a0,
    std::size_t    bytes) noexcept {
    const __m512i kg0 = gfni_bcast(g0);
    const __m512i kg1 = gfni_bcast(g1);
    const __m512i kia = gfni_bcast(inv_a0);
    if (diag1 == nullptr) {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i rl = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk),
                                                gfni_mulp(_mm512_loadu_si512(diag0 + blk), kg0));
            const __m512i rh = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk + 64u),
                                                gfni_mulp(_mm512_loadu_si512(diag0 + blk + 64u), kg0));
            const __m512i t  = gfni_mulp(rl, kia);
            gfni_store64<kStream>(dst + blk,       _mm512_xor_si512(t, rh));
            gfni_store64<kStream>(dst + blk + 64u, t);
        }
    } else {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i rl = gfni_xor3(_mm512_loadu_si512(rhs + blk),
                                         gfni_mulp(_mm512_loadu_si512(diag0 + blk), kg0),
                                         gfni_mulp(_mm512_loadu_si512(diag1 + blk), kg1));
            const __m512i rh = gfni_xor3(_mm512_loadu_si512(rhs + blk + 64u),
                                         gfni_mulp(_mm512_loadu_si512(diag0 + blk + 64u), kg0),
                                         gfni_mulp(_mm512_loadu_si512(diag1 + blk + 64u), kg1));
            const __m512i t  = gfni_mulp(rl, kia);
            gfni_store64<kStream>(dst + blk,       _mm512_xor_si512(t, rh));
            gfni_store64<kStream>(dst + blk + 64u, t);
        }
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void gfni_e4_inv_u_peel_impl(
    const uint8_t* rhs,
    const uint8_t* diag_f,
    uint8_t*       dst,
    uint8_t        g_pf,
    uint8_t        inv_c0,
    std::size_t    bytes) noexcept {
    const __m512i kg  = gfni_bcast(g_pf);
    const __m512i kic = gfni_bcast(inv_c0);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        const __m512i y0 = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk),
                                            gfni_mulp(_mm512_loadu_si512(diag_f + blk), kg));
        const __m512i y1 = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk + 64u),
                                            gfni_mulp(_mm512_loadu_si512(diag_f + blk + 64u), kg));
        const __m512i y2 = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk + 128u),
                                            gfni_mulp(_mm512_loadu_si512(diag_f + blk + 128u), kg));
        const __m512i y3 = _mm512_xor_si512(_mm512_loadu_si512(rhs + blk + 192u),
                                            gfni_mulp(_mm512_loadu_si512(diag_f + blk + 192u), kg));
        const __m512i t0 = gfni_mulp(y0, kic);
        gfni_store64<kStream>(dst + blk,        y1);
        gfni_store64<kStream>(dst + blk + 64u,  _mm512_xor_si512(y2, t0));
        gfni_store64<kStream>(dst + blk + 128u, _mm512_xor_si512(y3, t0));
        gfni_store64<kStream>(dst + blk + 192u, t0);
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStreamOut>
LYNX_NOINLINE void gfni_couple_tz_no_fence(
    const uint8_t* sa,
    const uint8_t* sb,
    uint8_t*       da,
    uint8_t*       db,
    __m512i        ka0,
    std::size_t    bytes) noexcept {
    if (db != nullptr) {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i al = _mm512_loadu_si512(sa + blk);
            const __m512i ah = _mm512_loadu_si512(sa + blk + 64u);
            const __m512i bl = _mm512_loadu_si512(sb + blk);
            const __m512i bh = _mm512_loadu_si512(sb + blk + 64u);
            const __m512i dl = _mm512_xor_si512(al, bl);
            const __m512i dh = _mm512_xor_si512(ah, bh);
            const __m512i tl = gfni_mulp(dh, ka0);
            const __m512i th = _mm512_xor_si512(dl, dh);
            gfni_store64<kStreamOut>(da + blk,       _mm512_xor_si512(al, tl));
            gfni_store64<kStreamOut>(da + blk + 64u, _mm512_xor_si512(ah, th));
            gfni_store64<kStreamOut>(db + blk,       _mm512_xor_si512(bl, tl));
            gfni_store64<kStreamOut>(db + blk + 64u, _mm512_xor_si512(bh, th));
        }
    } else {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i al = _mm512_loadu_si512(sa + blk);
            const __m512i ah = _mm512_loadu_si512(sa + blk + 64u);
            const __m512i bl = _mm512_loadu_si512(sb + blk);
            const __m512i bh = _mm512_loadu_si512(sb + blk + 64u);
            const __m512i dl = _mm512_xor_si512(al, bl);
            const __m512i dh = _mm512_xor_si512(ah, bh);
            const __m512i tl = gfni_mulp(dh, ka0);
            const __m512i th = _mm512_xor_si512(dl, dh);
            gfni_store64<kStreamOut>(da + blk,       _mm512_xor_si512(al, tl));
            gfni_store64<kStreamOut>(da + blk + 64u, _mm512_xor_si512(ah, th));
        }
    }
}

template <bool kStreamPar>
LYNX_NOINLINE void gfni_peel_mixed_no_fence(
    const uint8_t* d_known,
    const uint8_t* b_par_known,
    uint8_t*       a_par_out,
    uint8_t*       b_dat_out,
    __m512i        kia,
    std::size_t    bytes) noexcept {
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        const __m512i dl  = (d_known != nullptr) ? _mm512_loadu_si512(d_known + blk)       : _mm512_setzero_si512();
        const __m512i dh  = (d_known != nullptr) ? _mm512_loadu_si512(d_known + blk + 64u) : _mm512_setzero_si512();
        const __m512i bl  = _mm512_loadu_si512(b_par_known + blk);
        const __m512i bh  = _mm512_loadu_si512(b_par_known + blk + 64u);
        const __m512i ul  = _mm512_xor_si512(bl, dl);
        const __m512i uh  = _mm512_xor_si512(bh, dh);
        const __m512i apl = _mm512_xor_si512(dl, uh);
        const __m512i aph = _mm512_xor_si512(dh, gfni_mulp(_mm512_xor_si512(ul, uh), kia));
        gfni_store64<kStreamPar>(a_par_out + blk,       apl);
        gfni_store64<kStreamPar>(a_par_out + blk + 64u, aph);
        if (b_dat_out != nullptr) {
            _mm512_storeu_si512(b_dat_out + blk,       _mm512_xor_si512(ul, apl));
            _mm512_storeu_si512(b_dat_out + blk + 64u, _mm512_xor_si512(uh, aph));
        }
    }
}

template <bool kStream>
LYNX_NOINLINE void gfni_peel_offdiag_impl(
    const uint8_t* c_known,
    const uint8_t* u_peer,
    uint8_t*       dst,
    uint8_t        inv_a0,
    std::size_t    bytes) noexcept {
    const __m512i kia = gfni_bcast(inv_a0);
    if (u_peer != nullptr) {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i pl = _mm512_loadu_si512(u_peer + blk);
            const __m512i ph = _mm512_loadu_si512(u_peer + blk + 64u);
            const __m512i dl = _mm512_xor_si512(_mm512_loadu_si512(c_known + blk),       pl);
            const __m512i dh = _mm512_xor_si512(_mm512_loadu_si512(c_known + blk + 64u), ph);
            const __m512i t  = gfni_mulp(dl, kia);
            gfni_store64<kStream>(dst + blk,       gfni_xor3(pl, t, dh));
            gfni_store64<kStream>(dst + blk + 64u, _mm512_xor_si512(ph, t));
        }
    } else {
        for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
            const __m512i cl = _mm512_loadu_si512(c_known + blk);
            const __m512i ch = _mm512_loadu_si512(c_known + blk + 64u);
            const __m512i t  = gfni_mulp(cl, kia);
            gfni_store64<kStream>(dst + blk,       _mm512_xor_si512(t, ch));
            gfni_store64<kStream>(dst + blk + 64u, t);
        }
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

template <bool kStream>
LYNX_NOINLINE void gfni_copy_stream_impl(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        gfni_store64<kStream>(dst + i, _mm512_loadu_si512(src + i));
    }
    if (i < bytes) {
        const __mmask64 m = gfni_tmask(bytes - i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_maskz_loadu_epi8(m, src + i));
    }
    if constexpr (kStream) {
        _mm_sfence();
    }
}

} // namespace

LYNX_NOINLINE void clay_r6_xorsym_20mul_10to6_avx512_gfni(
    const uint8_t* const srcs[10],
    uint8_t* const       dsts[6],
    std::size_t          bytes,
    bool                 stream_out) noexcept {
    bool can_stream = stream_out && (bytes >= 64u);
    if (can_stream) {
        for (uint32_t r = 0u; r < 6u; ++r) {
            if (!gfni_aligned64(dsts[r])) {
                can_stream = false;
                break;
            }
        }
    }
    if (can_stream) {
        gfni_xorsym_20mul_no_fence<true>(srcs, dsts, bytes);
        _mm_sfence();
    } else {
        gfni_xorsym_20mul_no_fence<false>(srcs, dsts, bytes);
    }
}

LYNX_NOINLINE void clay_r6_xorsym_pair_10in_avx512_gfni(
    const uint8_t* const       p_ord[10],
    uint8_t*                   out_u,
    uint8_t*                   out_v,
    std::size_t                bytes,
    const ClayR6XorSymPairOrd* desc,
    bool                       accumulate,
    bool                       stream_out) noexcept {
    if (stream_out && !accumulate && (bytes >= 64u) && gfni_aligned64(out_u) && gfni_aligned64(out_v)) {
        gfni_xorsym_pair_impl<true>(p_ord, out_u, out_v, bytes, desc, false);
    } else {
        gfni_xorsym_pair_impl<false>(p_ord, out_u, out_v, bytes, desc, accumulate);
    }
}

LYNX_NOINLINE void clay_r6_matvec_3rows_avx512_gfni(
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
    bool                  stream_out) noexcept {
    if (rows_active == 0u || bytes == 0u) return;
    const bool can_stream = stream_out && !accumulate && (bytes >= 64u) &&
                            gfni_aligned64(dst0) &&
                            (rows_active < 2u || gfni_aligned64(dst1)) &&
                            (rows_active < 3u || gfni_aligned64(dst2));
    if (can_stream) {
        gfni_matvec_3rows_impl<true>(srcs, cols, dst0, dst1, dst2, rows_active, c0, c1, c2, bytes, false);
    } else {
        gfni_matvec_3rows_impl<false>(srcs, cols, dst0, dst1, dst2, rows_active, c0, c1, c2, bytes, accumulate);
    }
}

LYNX_NOINLINE void clay_r6_flat_e2_twist_add_avx512_gfni(
    const uint8_t* d0,
    const uint8_t* d1,
    const uint8_t* d2,
    const uint8_t* base_src,
    uint8_t*       dst,
    uint8_t        a0,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    if (stream_out && (bytes >= 128u) && gfni_aligned64(dst)) {
        gfni_flat_e2_twist_impl<true>(d0, d1, d2, bp, dst, a0, bytes);
    } else {
        gfni_flat_e2_twist_impl<false>(d0, d1, d2, bp, dst, a0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_flat_e4_twist_add_avx512_gfni(
    const uint8_t* const* srcs,
    std::size_t           src_count,
    const uint8_t*        base_src,
    uint8_t*              dst,
    uint8_t               c0,
    std::size_t           bytes,
    bool                  stream_out) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    if (stream_out && (bytes >= 256u) && gfni_aligned64(dst)) {
        gfni_flat_e4_twist_impl<true>(srcs, src_count, bp, dst, c0, bytes);
    } else {
        gfni_flat_e4_twist_impl<false>(srcs, src_count, bp, dst, c0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_e2_lincomb_128_avx512_gfni(
    const uint8_t* src,
    const uint8_t* base_xor,
    uint8_t*       dst,
    uint8_t        m00,
    uint8_t        m01,
    uint8_t        m10,
    uint8_t        m11,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    if (stream_out && (bytes >= 128u) && gfni_aligned64(dst)) {
        gfni_e2_lincomb_impl<true>(src, base_xor, dst, m00, m01, m10, m11, bytes);
    } else {
        gfni_e2_lincomb_impl<false>(src, base_xor, dst, m00, m01, m10, m11, bytes);
    }
}

LYNX_NOINLINE void clay_r6_e2_inv_z_peel_avx512_gfni(
    const uint8_t* rhs,
    const uint8_t* diag0,
    const uint8_t* diag1,
    uint8_t*       dst,
    uint8_t        g0,
    uint8_t        g1,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    if (stream_out && (bytes >= 128u) && gfni_aligned64(dst)) {
        gfni_e2_inv_z_peel_impl<true>(rhs, diag0, diag1, dst, g0, g1, inv_a0, bytes);
    } else {
        gfni_e2_inv_z_peel_impl<false>(rhs, diag0, diag1, dst, g0, g1, inv_a0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_e4_inv_u_peel_avx512_gfni(
    const uint8_t* rhs,
    const uint8_t* diag_f,
    uint8_t*       dst,
    uint8_t        g_pf,
    uint8_t        inv_c0,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    if (stream_out && (bytes >= 256u) && gfni_aligned64(dst)) {
        gfni_e4_inv_u_peel_impl<true>(rhs, diag_f, dst, g_pf, inv_c0, bytes);
    } else {
        gfni_e4_inv_u_peel_impl<false>(rhs, diag_f, dst, g_pf, inv_c0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_shared16_couple_tz_avx512_gfni(
    const uint8_t* sa,
    const uint8_t* sb,
    uint8_t*       da,
    uint8_t*       db,
    uint8_t        a0,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    const bool can_stream = stream_out && (bytes >= 128u) &&
                            gfni_aligned64(da) && (db == nullptr || gfni_aligned64(db));
    if (can_stream) {
        gfni_couple_tz_no_fence<true>(sa, sb, da, db, gfni_bcast(a0), bytes);
        _mm_sfence();
    } else {
        gfni_couple_tz_no_fence<false>(sa, sb, da, db, gfni_bcast(a0), bytes);
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_mixed_tz_avx512_gfni(
    const uint8_t* d_known,
    const uint8_t* b_par_known,
    uint8_t*       a_par_out,
    uint8_t*       b_dat_out,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           stream_par) noexcept {
    if (stream_par && (bytes >= 128u) && gfni_aligned64(a_par_out)) {
        gfni_peel_mixed_no_fence<true>(d_known, b_par_known, a_par_out, b_dat_out, gfni_bcast(inv_a0), bytes);
        _mm_sfence();
    } else {
        gfni_peel_mixed_no_fence<false>(d_known, b_par_known, a_par_out, b_dat_out, gfni_bcast(inv_a0), bytes);
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_offdiag_tz_avx512_gfni(
    const uint8_t* c_known,
    const uint8_t* u_peer,
    uint8_t*       dst,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    if (stream_out && (bytes >= 128u) && gfni_aligned64(dst)) {
        gfni_peel_offdiag_impl<true>(c_known, u_peer, dst, inv_a0, bytes);
    } else {
        gfni_peel_offdiag_impl<false>(c_known, u_peer, dst, inv_a0, bytes);
    }
}

LYNX_NOINLINE void clay_r6_copy_stream_avx512_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes,
    bool           stream_out) noexcept {
    if (bytes == 0u || dst == src) return;
    if (stream_out && (bytes >= 64u) && gfni_aligned64(dst)) {
        gfni_copy_stream_impl<true>(dst, src, bytes);
    } else {
        gfni_copy_stream_impl<false>(dst, src, bytes);
    }
}

} // namespace lynx_clay_r6
