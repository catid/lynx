#if defined(__x86_64__) || defined(_M_X64)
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

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sse4.1,sse4.2,avx,avx2,avx512f,avx512bw,avx512vl,avx512dq,gfni,pclmul,vpclmulqdq"))), apply_to=function)
#endif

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

template <bool kStream, bool kFence = true>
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
    if constexpr (kStream && kFence) {
        _mm_sfence();
    }
}

template <bool kStream, bool kFence = true>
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
    if constexpr (kStream && kFence) {
        _mm_sfence();
    }
}

/*
 * 192 B 3-Vec AVX-512+GFNI Augmented Self-Reciprocal RS (ASR-RS, r = 6)
 * 3-constant LFSR with Horner C_5(beta) epilogue and branchless kZero192 null handling.
 * Tail (< 192 B) is split NOINLINE so the main 192 B loop and tail both have 0 %zmm spills.
 * Self-reciprocal polynomial constant-sharing & multi-Vec schedule:
 * Correspondence with Jeff Reid
 */
// Expand the five Horner steps in the 0x11D basis so all products are independent.
inline __m512i gfni_asr_p5(__m512i a, __m512i p4, __m512i p3,
                           __m512i p2, __m512i p1, __m512i p0) noexcept {
    return _mm512_xor_si512(
        gfni_xor3(gfni_mulp(a, gfni_bcast(38u)), gfni_mulp(p4, gfni_bcast(205u)), p0),
        gfni_xor3(gfni_mulp(p3, gfni_bcast(58u)), gfni_mulp(p2, gfni_bcast(64u)),
                  gfni_mulp(p1, gfni_bcast(8u))));
}

template <bool kStream, bool kFull6>
LYNX_NOINLINE void gfni_asr_rs_tail_impl(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t* const*       dsts,
    std::size_t           i,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const __m512i kc1   = gfni_bcast(206u);
    const __m512i kc2   = gfni_bcast(230u);
    const __m512i kbeta = gfni_bcast(8u);
    alignas(64) static constexpr uint8_t kZero64[64]{};

    for (; i + 64u <= bytes; i += 64u) {
        __m512i p0 = _mm512_setzero_si512(), p1 = _mm512_setzero_si512();
        __m512i p2 = _mm512_setzero_si512(), p3 = _mm512_setzero_si512();
        __m512i p4 = _mm512_setzero_si512(), aa = _mm512_setzero_si512();
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t* sp = srcs[c];
            const uint8_t* rp = (sp != nullptr) ? (sp + i) : kZero64;
            const __m512i d  = _mm512_loadu_si512(rp);
            if constexpr (kFull6) aa = _mm512_xor_si512(gfni_mulp(aa, kbeta), d);
            const __m512i f  = _mm512_xor_si512(d, p4);
            const __m512i t1 = gfni_mulp(f, kc1);
            const __m512i t2 = gfni_mulp(f, kc2);
            p4 = _mm512_xor_si512(p3, t1); p3 = _mm512_xor_si512(p2, t2);
            p2 = _mm512_xor_si512(p1, t2); p1 = _mm512_xor_si512(p0, t1);
            p0 = f;
        }
        __m512i p5 = _mm512_setzero_si512();
        if constexpr (kFull6) {
            p5 = gfni_asr_p5(aa, p4, p3, p2, p1, p0);
        }
        if (accumulate) {
            p0 = _mm512_xor_si512(p0, _mm512_loadu_si512(dsts[0] + i));
            p1 = _mm512_xor_si512(p1, _mm512_loadu_si512(dsts[1] + i));
            p2 = _mm512_xor_si512(p2, _mm512_loadu_si512(dsts[2] + i));
            p3 = _mm512_xor_si512(p3, _mm512_loadu_si512(dsts[3] + i));
            if constexpr (kFull6) {
                p4 = _mm512_xor_si512(p4, _mm512_loadu_si512(dsts[4] + i));
                p5 = _mm512_xor_si512(p5, _mm512_loadu_si512(dsts[5] + i));
            }
        }
        gfni_store64<kStream>(dsts[0] + i, p0); gfni_store64<kStream>(dsts[1] + i, p1);
        gfni_store64<kStream>(dsts[2] + i, p2); gfni_store64<kStream>(dsts[3] + i, p3);
        if constexpr (kFull6) {
            gfni_store64<kStream>(dsts[4] + i, p4); gfni_store64<kStream>(dsts[5] + i, p5);
        }
    }
    if (i < bytes) {
        const __mmask64 m = static_cast<__mmask64>((UINT64_C(1) << (bytes - i)) - UINT64_C(1));
        __m512i p0 = _mm512_setzero_si512(), p1 = _mm512_setzero_si512();
        __m512i p2 = _mm512_setzero_si512(), p3 = _mm512_setzero_si512();
        __m512i p4 = _mm512_setzero_si512(), aa = _mm512_setzero_si512();
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t* sp = srcs[c];
            const __m512i d  = (sp != nullptr) ? _mm512_maskz_loadu_epi8(m, sp + i) : _mm512_setzero_si512();
            if constexpr (kFull6) aa = _mm512_xor_si512(gfni_mulp(aa, kbeta), d);
            const __m512i f  = _mm512_xor_si512(d, p4);
            const __m512i t1 = gfni_mulp(f, kc1);
            const __m512i t2 = gfni_mulp(f, kc2);
            p4 = _mm512_xor_si512(p3, t1); p3 = _mm512_xor_si512(p2, t2);
            p2 = _mm512_xor_si512(p1, t2); p1 = _mm512_xor_si512(p0, t1);
            p0 = f;
        }
        __m512i p5 = _mm512_setzero_si512();
        if constexpr (kFull6) {
            p5 = gfni_asr_p5(aa, p4, p3, p2, p1, p0);
        }
        if (accumulate) {
            p0 = _mm512_xor_si512(p0, _mm512_maskz_loadu_epi8(m, dsts[0] + i));
            p1 = _mm512_xor_si512(p1, _mm512_maskz_loadu_epi8(m, dsts[1] + i));
            p2 = _mm512_xor_si512(p2, _mm512_maskz_loadu_epi8(m, dsts[2] + i));
            p3 = _mm512_xor_si512(p3, _mm512_maskz_loadu_epi8(m, dsts[3] + i));
            if constexpr (kFull6) {
                p4 = _mm512_xor_si512(p4, _mm512_maskz_loadu_epi8(m, dsts[4] + i));
                p5 = _mm512_xor_si512(p5, _mm512_maskz_loadu_epi8(m, dsts[5] + i));
            }
        }
        _mm512_mask_storeu_epi8(dsts[0] + i, m, p0); _mm512_mask_storeu_epi8(dsts[1] + i, m, p1);
        _mm512_mask_storeu_epi8(dsts[2] + i, m, p2); _mm512_mask_storeu_epi8(dsts[3] + i, m, p3);
        if constexpr (kFull6) {
            _mm512_mask_storeu_epi8(dsts[4] + i, m, p4); _mm512_mask_storeu_epi8(dsts[5] + i, m, p5);
        }
    }
}

template <bool kStream, bool kFull6, bool Dense = false>
LYNX_NOINLINE void gfni_asr_rs_encode_impl(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t* const*       dsts,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const __m512i kc1   = gfni_bcast(206u);
    const __m512i kc2   = gfni_bcast(230u);
    const __m512i kbeta = gfni_bcast(8u);
    alignas(64) static constexpr uint8_t kZero128[128]{};

    std::size_t i = 0u;
    for (; i + 128u <= bytes; i += 128u) {
        __m512i p0a = _mm512_setzero_si512(), p0b = _mm512_setzero_si512();
        __m512i p1a = _mm512_setzero_si512(), p1b = _mm512_setzero_si512();
        __m512i p2a = _mm512_setzero_si512(), p2b = _mm512_setzero_si512();
        __m512i p3a = _mm512_setzero_si512(), p3b = _mm512_setzero_si512();
        __m512i p4a = _mm512_setzero_si512(), p4b = _mm512_setzero_si512();
        __m512i aa  = _mm512_setzero_si512(), ab  = _mm512_setzero_si512();

        if (!Dense && bytes - i > 128u) {
            const bool pf_second = (bytes - i > 192u);
            for (std::size_t c = 0u; c < cols; ++c) {
                const uint8_t* sp = srcs[c];
                if (sp != nullptr) {
                    _mm_prefetch(reinterpret_cast<const char*>(sp + i + 128u), _MM_HINT_T0);
                    if (pf_second) {
                        _mm_prefetch(reinterpret_cast<const char*>(sp + i + 192u), _MM_HINT_T0);
                    }
                }
            }
        }
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t* sp = srcs[c];
            const uint8_t* rp = (Dense || sp != nullptr) ? (sp + i) : kZero128;
            if (Dense && bytes - i > 256u) {
                _mm_prefetch(reinterpret_cast<const char*>(rp + 256u), _MM_HINT_T0);
                if (bytes - i > 320u) _mm_prefetch(reinterpret_cast<const char*>(rp + 320u), _MM_HINT_T0);
            }
            const __m512i da  = _mm512_loadu_si512(rp);
            const __m512i db  = _mm512_loadu_si512(rp + 64u);
            if constexpr (kFull6) {
                aa = _mm512_xor_si512(gfni_mulp(aa, kbeta), da);
                ab = _mm512_xor_si512(gfni_mulp(ab, kbeta), db);
            }
            const __m512i fa  = _mm512_xor_si512(da, p4a);
            const __m512i fb  = _mm512_xor_si512(db, p4b);
            const __m512i t1a = gfni_mulp(fa, kc1);
            const __m512i t1b = gfni_mulp(fb, kc1);
            const __m512i t2a = gfni_mulp(fa, kc2);
            const __m512i t2b = gfni_mulp(fb, kc2);
            p4a = _mm512_xor_si512(p3a, t1a); p4b = _mm512_xor_si512(p3b, t1b);
            p3a = _mm512_xor_si512(p2a, t2a); p3b = _mm512_xor_si512(p2b, t2b);
            p2a = _mm512_xor_si512(p1a, t2a); p2b = _mm512_xor_si512(p1b, t2b);
            p1a = _mm512_xor_si512(p0a, t1a); p1b = _mm512_xor_si512(p0b, t1b);
            p0a = fa;                         p0b = fb;
        }
        __m512i p5a = _mm512_setzero_si512(), p5b = _mm512_setzero_si512();
        if constexpr (kFull6) {
            p5a = gfni_asr_p5(aa, p4a, p3a, p2a, p1a, p0a);
            p5b = gfni_asr_p5(ab, p4b, p3b, p2b, p1b, p0b);
        }
        if (accumulate) {
            p0a = _mm512_xor_si512(p0a, _mm512_loadu_si512(dsts[0] + i));
            p0b = _mm512_xor_si512(p0b, _mm512_loadu_si512(dsts[0] + i + 64u));
            p1a = _mm512_xor_si512(p1a, _mm512_loadu_si512(dsts[1] + i));
            p1b = _mm512_xor_si512(p1b, _mm512_loadu_si512(dsts[1] + i + 64u));
            p2a = _mm512_xor_si512(p2a, _mm512_loadu_si512(dsts[2] + i));
            p2b = _mm512_xor_si512(p2b, _mm512_loadu_si512(dsts[2] + i + 64u));
            p3a = _mm512_xor_si512(p3a, _mm512_loadu_si512(dsts[3] + i));
            p3b = _mm512_xor_si512(p3b, _mm512_loadu_si512(dsts[3] + i + 64u));
            if constexpr (kFull6) {
                p4a = _mm512_xor_si512(p4a, _mm512_loadu_si512(dsts[4] + i));
                p4b = _mm512_xor_si512(p4b, _mm512_loadu_si512(dsts[4] + i + 64u));
                p5a = _mm512_xor_si512(p5a, _mm512_loadu_si512(dsts[5] + i));
                p5b = _mm512_xor_si512(p5b, _mm512_loadu_si512(dsts[5] + i + 64u));
            }
        }
        gfni_store64<kStream>(dsts[0] + i, p0a); gfni_store64<kStream>(dsts[0] + i + 64u, p0b);
        gfni_store64<kStream>(dsts[1] + i, p1a); gfni_store64<kStream>(dsts[1] + i + 64u, p1b);
        gfni_store64<kStream>(dsts[2] + i, p2a); gfni_store64<kStream>(dsts[2] + i + 64u, p2b);
        gfni_store64<kStream>(dsts[3] + i, p3a); gfni_store64<kStream>(dsts[3] + i + 64u, p3b);
        if constexpr (kFull6) {
            gfni_store64<kStream>(dsts[4] + i, p4a); gfni_store64<kStream>(dsts[4] + i + 64u, p4b);
            gfni_store64<kStream>(dsts[5] + i, p5a); gfni_store64<kStream>(dsts[5] + i + 64u, p5b);
        }
    }
    if (i < bytes) {
        gfni_asr_rs_tail_impl<kStream, kFull6>(srcs, cols, dsts, i, bytes, accumulate);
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

template <bool kStream, bool kFence = true>
LYNX_NOINLINE void gfni_e2_lincomb_impl(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t*              dst0,
    uint8_t*              dst1,
    uint8_t*              dst2,
    uint8_t*              dst3,
    std::size_t           rows_active,
    const ClayR6E2Coeff*  row0,
    const ClayR6E2Coeff*  row1,
    const ClayR6E2Coeff*  row2,
    const ClayR6E2Coeff*  row3,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    auto step_row = [](const ClayR6E2Coeff cf, __m512i xl, __m512i xh, __m512i xy, __m512i& al, __m512i& ah) noexcept {
        const __m512i p = gfni_mulp(xl, gfni_bcast(cf.c0));
        al = gfni_xor3(al, p, gfni_mulp(xh, gfni_bcast(cf.c1)));
        ah = gfni_xor3(ah, p, gfni_mulp(xy, gfni_bcast(cf.c2)));
    };
    std::size_t blk = 0u;
    if (rows_active == 4u) {
        for (; blk + 256u <= bytes; blk += 256u) {
            __m512i a0l0 = accumulate ? _mm512_loadu_si512(dst0 + blk)        : _mm512_setzero_si512();
            __m512i a0h0 = accumulate ? _mm512_loadu_si512(dst0 + blk + 64u)  : _mm512_setzero_si512();
            __m512i a0l1 = accumulate ? _mm512_loadu_si512(dst0 + blk + 128u) : _mm512_setzero_si512();
            __m512i a0h1 = accumulate ? _mm512_loadu_si512(dst0 + blk + 192u) : _mm512_setzero_si512();

            __m512i a1l0 = accumulate ? _mm512_loadu_si512(dst1 + blk)        : _mm512_setzero_si512();
            __m512i a1h0 = accumulate ? _mm512_loadu_si512(dst1 + blk + 64u)  : _mm512_setzero_si512();
            __m512i a1l1 = accumulate ? _mm512_loadu_si512(dst1 + blk + 128u) : _mm512_setzero_si512();
            __m512i a1h1 = accumulate ? _mm512_loadu_si512(dst1 + blk + 192u) : _mm512_setzero_si512();

            __m512i a2l0 = accumulate ? _mm512_loadu_si512(dst2 + blk)        : _mm512_setzero_si512();
            __m512i a2h0 = accumulate ? _mm512_loadu_si512(dst2 + blk + 64u)  : _mm512_setzero_si512();
            __m512i a2l1 = accumulate ? _mm512_loadu_si512(dst2 + blk + 128u) : _mm512_setzero_si512();
            __m512i a2h1 = accumulate ? _mm512_loadu_si512(dst2 + blk + 192u) : _mm512_setzero_si512();

            __m512i a3l0 = accumulate ? _mm512_loadu_si512(dst3 + blk)        : _mm512_setzero_si512();
            __m512i a3h0 = accumulate ? _mm512_loadu_si512(dst3 + blk + 64u)  : _mm512_setzero_si512();
            __m512i a3l1 = accumulate ? _mm512_loadu_si512(dst3 + blk + 128u) : _mm512_setzero_si512();
            __m512i a3h1 = accumulate ? _mm512_loadu_si512(dst3 + blk + 192u) : _mm512_setzero_si512();

            for (std::size_t c = 0u; c < cols; ++c) {
                const uint8_t* sp = srcs[c] + blk;
                const __m512i xl0 = _mm512_loadu_si512(sp);
                const __m512i xh0 = _mm512_loadu_si512(sp + 64u);
                const __m512i xl1 = _mm512_loadu_si512(sp + 128u);
                const __m512i xh1 = _mm512_loadu_si512(sp + 192u);

                if ((row0[c].c1 | row1[c].c1 | row2[c].c1 | row3[c].c1) == 0u) {
                    {
                        const __m512i k0 = gfni_bcast(row0[c].c0);
                        a0l0 = _mm512_xor_si512(a0l0, gfni_mulp(xl0, k0));
                        a0h0 = _mm512_xor_si512(a0h0, gfni_mulp(xh0, k0));
                        a0l1 = _mm512_xor_si512(a0l1, gfni_mulp(xl1, k0));
                        a0h1 = _mm512_xor_si512(a0h1, gfni_mulp(xh1, k0));
                    }
                    {
                        const __m512i k0 = gfni_bcast(row1[c].c0);
                        a1l0 = _mm512_xor_si512(a1l0, gfni_mulp(xl0, k0));
                        a1h0 = _mm512_xor_si512(a1h0, gfni_mulp(xh0, k0));
                        a1l1 = _mm512_xor_si512(a1l1, gfni_mulp(xl1, k0));
                        a1h1 = _mm512_xor_si512(a1h1, gfni_mulp(xh1, k0));
                    }
                    {
                        const __m512i k0 = gfni_bcast(row2[c].c0);
                        a2l0 = _mm512_xor_si512(a2l0, gfni_mulp(xl0, k0));
                        a2h0 = _mm512_xor_si512(a2h0, gfni_mulp(xh0, k0));
                        a2l1 = _mm512_xor_si512(a2l1, gfni_mulp(xl1, k0));
                        a2h1 = _mm512_xor_si512(a2h1, gfni_mulp(xh1, k0));
                    }
                    {
                        const __m512i k0 = gfni_bcast(row3[c].c0);
                        a3l0 = _mm512_xor_si512(a3l0, gfni_mulp(xl0, k0));
                        a3h0 = _mm512_xor_si512(a3h0, gfni_mulp(xh0, k0));
                        a3l1 = _mm512_xor_si512(a3l1, gfni_mulp(xl1, k0));
                        a3h1 = _mm512_xor_si512(a3h1, gfni_mulp(xh1, k0));
                    }
                    continue;
                }

                const __m512i xy0 = _mm512_xor_si512(xl0, xh0);
                const __m512i xy1 = _mm512_xor_si512(xl1, xh1);

                {
                    const ClayR6E2Coeff cf = row0[c];
                    const __m512i k0 = gfni_bcast(cf.c0), k1 = gfni_bcast(cf.c1), k2 = gfni_bcast(cf.c2);
                    const __m512i p0 = gfni_mulp(xl0, k0), p1 = gfni_mulp(xl1, k0);
                    a0l0 = gfni_xor3(a0l0, p0, gfni_mulp(xh0, k1));
                    a0h0 = gfni_xor3(a0h0, p0, gfni_mulp(xy0, k2));
                    a0l1 = gfni_xor3(a0l1, p1, gfni_mulp(xh1, k1));
                    a0h1 = gfni_xor3(a0h1, p1, gfni_mulp(xy1, k2));
                }
                {
                    const ClayR6E2Coeff cf = row1[c];
                    const __m512i k0 = gfni_bcast(cf.c0), k1 = gfni_bcast(cf.c1), k2 = gfni_bcast(cf.c2);
                    const __m512i p0 = gfni_mulp(xl0, k0), p1 = gfni_mulp(xl1, k0);
                    a1l0 = gfni_xor3(a1l0, p0, gfni_mulp(xh0, k1));
                    a1h0 = gfni_xor3(a1h0, p0, gfni_mulp(xy0, k2));
                    a1l1 = gfni_xor3(a1l1, p1, gfni_mulp(xh1, k1));
                    a1h1 = gfni_xor3(a1h1, p1, gfni_mulp(xy1, k2));
                }
                {
                    const ClayR6E2Coeff cf = row2[c];
                    const __m512i k0 = gfni_bcast(cf.c0), k1 = gfni_bcast(cf.c1), k2 = gfni_bcast(cf.c2);
                    const __m512i p0 = gfni_mulp(xl0, k0), p1 = gfni_mulp(xl1, k0);
                    a2l0 = gfni_xor3(a2l0, p0, gfni_mulp(xh0, k1));
                    a2h0 = gfni_xor3(a2h0, p0, gfni_mulp(xy0, k2));
                    a2l1 = gfni_xor3(a2l1, p1, gfni_mulp(xh1, k1));
                    a2h1 = gfni_xor3(a2h1, p1, gfni_mulp(xy1, k2));
                }
                {
                    const ClayR6E2Coeff cf = row3[c];
                    const __m512i k0 = gfni_bcast(cf.c0), k1 = gfni_bcast(cf.c1), k2 = gfni_bcast(cf.c2);
                    const __m512i p0 = gfni_mulp(xl0, k0), p1 = gfni_mulp(xl1, k0);
                    a3l0 = gfni_xor3(a3l0, p0, gfni_mulp(xh0, k1));
                    a3h0 = gfni_xor3(a3h0, p0, gfni_mulp(xy0, k2));
                    a3l1 = gfni_xor3(a3l1, p1, gfni_mulp(xh1, k1));
                    a3h1 = gfni_xor3(a3h1, p1, gfni_mulp(xy1, k2));
                }
            }

            gfni_store64<kStream>(dst0 + blk,        a0l0);
            gfni_store64<kStream>(dst0 + blk + 64u,  a0h0);
            gfni_store64<kStream>(dst0 + blk + 128u, a0l1);
            gfni_store64<kStream>(dst0 + blk + 192u, a0h1);

            gfni_store64<kStream>(dst1 + blk,        a1l0);
            gfni_store64<kStream>(dst1 + blk + 64u,  a1h0);
            gfni_store64<kStream>(dst1 + blk + 128u, a1l1);
            gfni_store64<kStream>(dst1 + blk + 192u, a1h1);

            gfni_store64<kStream>(dst2 + blk,        a2l0);
            gfni_store64<kStream>(dst2 + blk + 64u,  a2h0);
            gfni_store64<kStream>(dst2 + blk + 128u, a2l1);
            gfni_store64<kStream>(dst2 + blk + 192u, a2h1);

            gfni_store64<kStream>(dst3 + blk,        a3l0);
            gfni_store64<kStream>(dst3 + blk + 64u,  a3h0);
            gfni_store64<kStream>(dst3 + blk + 128u, a3l1);
            gfni_store64<kStream>(dst3 + blk + 192u, a3h1);
        }
    }
    for (; blk + 128u <= bytes; blk += 128u) {
        __m512i a0l = accumulate ? _mm512_loadu_si512(dst0 + blk)       : _mm512_setzero_si512();
        __m512i a0h = accumulate ? _mm512_loadu_si512(dst0 + blk + 64u) : _mm512_setzero_si512();
        __m512i a1l = (rows_active >= 2u && accumulate) ? _mm512_loadu_si512(dst1 + blk)       : _mm512_setzero_si512();
        __m512i a1h = (rows_active >= 2u && accumulate) ? _mm512_loadu_si512(dst1 + blk + 64u) : _mm512_setzero_si512();
        __m512i a2l = (rows_active >= 3u && accumulate) ? _mm512_loadu_si512(dst2 + blk)       : _mm512_setzero_si512();
        __m512i a2h = (rows_active >= 3u && accumulate) ? _mm512_loadu_si512(dst2 + blk + 64u) : _mm512_setzero_si512();
        __m512i a3l = (rows_active >= 4u && accumulate) ? _mm512_loadu_si512(dst3 + blk)       : _mm512_setzero_si512();
        __m512i a3h = (rows_active >= 4u && accumulate) ? _mm512_loadu_si512(dst3 + blk + 64u) : _mm512_setzero_si512();

        for (std::size_t c = 0u; c < cols; ++c) {
            const ClayR6E2Coeff k0 = row0[c];
            const ClayR6E2Coeff k1 = (rows_active >= 2u) ? row1[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
            const ClayR6E2Coeff k2 = (rows_active >= 3u) ? row2[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
            const ClayR6E2Coeff k3 = (rows_active >= 4u) ? row3[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
            if ((k0.kind | k1.kind | k2.kind | k3.kind) == 0u) continue;
            const __m512i xl = _mm512_loadu_si512(srcs[c] + blk);
            const __m512i xh = _mm512_loadu_si512(srcs[c] + blk + 64u);
            const __m512i xy = _mm512_xor_si512(xl, xh);
            step_row(k0, xl, xh, xy, a0l, a0h);
            if (rows_active >= 2u) step_row(k1, xl, xh, xy, a1l, a1h);
            if (rows_active >= 3u) step_row(k2, xl, xh, xy, a2l, a2h);
            if (rows_active >= 4u) step_row(k3, xl, xh, xy, a3l, a3h);
        }

        gfni_store64<kStream>(dst0 + blk,       a0l);
        gfni_store64<kStream>(dst0 + blk + 64u, a0h);
        if (rows_active >= 2u) {
            gfni_store64<kStream>(dst1 + blk,       a1l);
            gfni_store64<kStream>(dst1 + blk + 64u, a1h);
        }
        if (rows_active >= 3u) {
            gfni_store64<kStream>(dst2 + blk,       a2l);
            gfni_store64<kStream>(dst2 + blk + 64u, a2h);
        }
        if (rows_active >= 4u) {
            gfni_store64<kStream>(dst3 + blk,       a3l);
            gfni_store64<kStream>(dst3 + blk + 64u, a3h);
        }
    }
    if constexpr (kStream && kFence) {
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

template <bool kStream, bool kFence = true>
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
    if constexpr (kStream && kFence) {
        _mm_sfence();
    }
}

template <bool kStream, bool kFence = true>
LYNX_NOINLINE void gfni_copy_stream_impl(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    block_bytes,
    std::size_t    block_count,
    std::size_t    dst_stride) noexcept {
    for (std::size_t b = 0u; b < block_count; ++b) {
        uint8_t* dp = dst + b * dst_stride;
        const uint8_t* sp = src + b * block_bytes;
        std::size_t i = 0u;
        for (; i + 64u <= block_bytes; i += 64u) {
            gfni_store64<kStream>(dp + i, _mm512_loadu_si512(sp + i));
        }
        if (i < block_bytes) {
            const __mmask64 m = gfni_tmask(block_bytes - i);
            _mm512_mask_storeu_epi8(dp + i, m, _mm512_maskz_loadu_epi8(m, sp + i));
        }
    }
    if constexpr (kStream && kFence) {
        _mm_sfence();
    }
}

/* ========================================================================== */
/* Fused 272-GFNI L1D-Carry 10+6 Class-A 2-Loss Kernel (0 ZMM Spills)         */
/* ========================================================================== */

struct GfniPair128 {
    __m512i lo;
    __m512i hi;
};

struct GfniRows4 {
    __m512i a;
    __m512i b;
    __m512i c;
    __m512i d;
};

template <int kIdx>
inline __m512i gfni_mul_bcst(__m512i x, const uint64_t* kmat) noexcept {
#if defined(__clang__) && (__clang_major__ < 19)
    __m512i r;
    __asm__(
        "%{disp32%} vgf2p8affineqb $0, %c3(%1)%{1to8%}, %2, %0"
        : "=v"(r)
        : "r"(kmat),
          "v"(x),
          "i"(kIdx * 8),
          "m"(*reinterpret_cast<const uint64_t (*)[14]>(kmat)));
    return r;
#elif defined(__GNUC__) || defined(__clang__)
    __m512i r;
    __asm__(
        "vgf2p8affineqb $0, %c3(%1)%{1to8%}, %2, %0"
        : "=v"(r)
        : "r"(kmat),
          "v"(x),
          "i"(kIdx * 8),
          "m"(*reinterpret_cast<const uint64_t (*)[14]>(kmat)));
    return r;
#else
    return _mm512_gf2p8affine_epi64_epi8(
        x, _mm512_set1_epi64(static_cast<long long>(kmat[kIdx])), 0);
#endif
}

inline GfniPair128 gfni_load128(const uint8_t* p) noexcept {
    return {_mm512_loadu_si512(p), _mm512_loadu_si512(p + 64u)};
}

template <bool kStream>
inline void gfni_store128(uint8_t* p, GfniPair128 v) noexcept {
    gfni_store64<kStream>(p, v.lo);
    gfni_store64<kStream>(p + 64u, v.hi);
}

template <int kIdx>
inline GfniPair128 gfni_couple_bcst(
    GfniPair128     a,
    GfniPair128     b,
    const uint64_t* kmat,
    GfniPair128&    other) noexcept {
    const __m512i t = gfni_mul_bcst<kIdx>(_mm512_xor_si512(a.hi, b.hi), kmat);
    other = {_mm512_xor_si512(b.lo, t), gfni_xor3(b.lo, a.lo, a.hi)};
    return {_mm512_xor_si512(a.lo, t), gfni_xor3(a.lo, b.lo, b.hi)};
}

template <int kIdx>
inline GfniPair128 gfni_peel_bcst(
    GfniPair128     c,
    GfniPair128     b,
    const uint64_t* kmat) noexcept {
    const __m512i h = _mm512_xor_si512(b.hi, gfni_mul_bcst<kIdx>(_mm512_xor_si512(c.lo, b.lo), kmat));
    return {gfni_xor3(b.lo, c.hi, h), h};
}

inline GfniRows4 gfni_eval_rows4(
    __m512i         x0,
    __m512i         y0,
    __m512i         x1,
    __m512i         y1,
    __m512i         x2,
    __m512i         y2,
    __m512i         x3,
    __m512i         y3,
    __m512i         x4,
    __m512i         y4,
    const uint64_t* kmat) noexcept {
    const __m512i s0 = _mm512_xor_si512(x0, y0);
    const __m512i s1 = _mm512_xor_si512(x1, y1);
    const __m512i s2 = _mm512_xor_si512(x2, y2);
    const __m512i s3 = _mm512_xor_si512(x3, y3);
    const __m512i s4 = _mm512_xor_si512(x4, y4);

    const __m512i Y = _mm512_xor_si512(gfni_xor3(y1, y2, y3), y4);
    const __m512i W = _mm512_xor_si512(gfni_xor3(s1, s2, s3), s4);

    const __m512i a = gfni_xor3(
        gfni_xor3(gfni_mul_bcst<0>(s0, kmat), gfni_mul_bcst<1>(s1, kmat), gfni_mul_bcst<2>(s2, kmat)),
        gfni_mul_bcst<3>(s3, kmat), gfni_mul_bcst<4>(s4, kmat));
    const __m512i u = gfni_xor3(a, gfni_mul_bcst<5>(Y, kmat), gfni_xor3(y0, y2, y4));
    const __m512i v = gfni_xor3(u, gfni_mul_bcst<5>(W, kmat), gfni_xor3(s0, s2, s4));

    const __m512i b = gfni_xor3(
        gfni_xor3(gfni_mul_bcst<6>(s0, kmat), gfni_mul_bcst<7>(s1, kmat), gfni_mul_bcst<8>(s2, kmat)),
        gfni_mul_bcst<9>(s3, kmat), gfni_mul_bcst<10>(s4, kmat));
    const __m512i r = gfni_xor3(b, gfni_mul_bcst<11>(Y, kmat), gfni_xor3(y0, y2, y3));
    const __m512i s = gfni_xor3(r, gfni_mul_bcst<11>(W, kmat), gfni_xor3(s0, s2, s3));

    return {u, v, r, s};
}

template <int kQ, int kTDigit, int kCol>
constexpr int gfni_pair10_coord_kind() noexcept {
    if constexpr (kCol == 0) {
        return (kTDigit == 0) ? 0 : 2;
    } else if constexpr (kCol == 1) {
        return (kTDigit == 0) ? 1 : 0;
    } else {
        constexpr int idx = (kCol < 6) ? (kCol - 2) : (kCol - 6);
        if constexpr (idx < kQ) {
            return 2;
        } else if constexpr (idx == kQ) {
            return 0;
        } else {
            return 1;
        }
    }
}

template <int kQ, int kTDigit, int kCol>
inline GfniPair128 gfni_pair10_get_coord(
    const ClayR6Pair10Step* step,
    std::size_t             wire_off,
    std::size_t             tile_off,
    const uint64_t*         kmat) noexcept {
    constexpr int ck = gfni_pair10_coord_kind<kQ, kTDigit, kCol>();
    if constexpr (ck == 0) {
        return gfni_load128(step->src[kCol] + wire_off + tile_off);
    } else if constexpr (ck == 2) {
        return gfni_load128(step->src[kCol] + tile_off);
    } else {
        GfniPair128 delayed;
        const GfniPair128 cur = gfni_couple_bcst<12>(
            gfni_load128(step->src[kCol] + wire_off + tile_off),
            gfni_load128(step->mate[kCol] + wire_off + tile_off),
            kmat, delayed);
        gfni_store128<false>(step->carry[kCol] + tile_off, delayed);
        return cur;
    }
}

template <int kQ, int kTDigit, bool kStream>
LYNX_NOINLINE void gfni_pair10_step_no_fence(
    const ClayR6Pair10Step* step,
    const uint64_t*         kmat,
    std::size_t             wire_off,
    std::size_t             bytes) noexcept {
    for (std::size_t i = 0u; i + 128u <= bytes; i += 128u) {
        const GfniPair128 x0 = gfni_pair10_get_coord<kQ, kTDigit, 0>(step, wire_off, i, kmat);
        const GfniPair128 x1 = gfni_pair10_get_coord<kQ, kTDigit, 1>(step, wire_off, i, kmat);
        const GfniPair128 x2 = gfni_pair10_get_coord<kQ, kTDigit, 2>(step, wire_off, i, kmat);
        const GfniPair128 x3 = gfni_pair10_get_coord<kQ, kTDigit, 3>(step, wire_off, i, kmat);
        const GfniPair128 x4 = gfni_pair10_get_coord<kQ, kTDigit, 4>(step, wire_off, i, kmat);
        const GfniPair128 x5 = gfni_pair10_get_coord<kQ, kTDigit, 5>(step, wire_off, i, kmat);
        const GfniPair128 x6 = gfni_pair10_get_coord<kQ, kTDigit, 6>(step, wire_off, i, kmat);
        const GfniPair128 x7 = gfni_pair10_get_coord<kQ, kTDigit, 7>(step, wire_off, i, kmat);
        const GfniPair128 x8 = gfni_pair10_get_coord<kQ, kTDigit, 8>(step, wire_off, i, kmat);
        const GfniPair128 x9 = gfni_pair10_get_coord<kQ, kTDigit, 9>(step, wire_off, i, kmat);

        const GfniRows4 rl = gfni_eval_rows4(
            x0.lo, x1.lo, x2.lo, x3.lo, x4.lo, x5.lo, x6.lo, x7.lo, x8.lo, x9.lo, kmat);
        const GfniRows4 rh = gfni_eval_rows4(
            x0.hi, x1.hi, x2.hi, x3.hi, x4.hi, x5.hi, x6.hi, x7.hi, x8.hi, x9.hi, kmat);

        const GfniPair128 a{rl.a, rh.a};
        const GfniPair128 b{rl.b, rh.b};
        const GfniPair128 c{rl.c, rh.c};
        const GfniPair128 d{rl.d, rh.d};

        gfni_store128<kStream>(step->dst[0] + wire_off + i, (kTDigit != 0) ? b : a);
        gfni_store128<kStream>(
            step->dst[1] + wire_off + i,
            gfni_peel_bcst<13>(c, gfni_load128(step->sib[0] + wire_off + i), kmat));
        gfni_store128<kStream>(
            step->dst[2] + wire_off + i,
            gfni_peel_bcst<13>(d, gfni_load128(step->sib[1] + wire_off + i), kmat));

        if constexpr (kTDigit == 0) {
            gfni_store128<false>(step->cross + i, b);
        } else {
            GfniPair128 v_out;
            const GfniPair128 u_out = gfni_couple_bcst<12>(a, gfni_load128(step->cross + i), kmat, v_out);
            gfni_store128<kStream>(step->dst[3] + wire_off + i, u_out);
            gfni_store128<kStream>(step->dst[4] + wire_off + i, v_out);
        }
    }
}

template <bool kStream>
LYNX_NOINLINE void gfni_pair10_run_no_fence(
    const ClayR6Pair10Job* job,
    std::size_t            begin,
    std::size_t            end) noexcept {
    const std::size_t tile = job->tile_bytes;
    const uint64_t* kmat = job->kmat;
    for (std::size_t off = begin; off < end; off += tile) {
        const std::size_t len = (end - off < tile) ? (end - off) : tile;
        gfni_pair10_step_no_fence<0, 0, kStream>(&job->steps[0], kmat, off, len);
        gfni_pair10_step_no_fence<1, 0, kStream>(&job->steps[1], kmat, off, len);
        gfni_pair10_step_no_fence<2, 0, kStream>(&job->steps[2], kmat, off, len);
        gfni_pair10_step_no_fence<3, 0, kStream>(&job->steps[3], kmat, off, len);
        gfni_pair10_step_no_fence<0, 1, kStream>(&job->steps[4], kmat, off, len);
        gfni_pair10_step_no_fence<1, 1, kStream>(&job->steps[5], kmat, off, len);
        gfni_pair10_step_no_fence<2, 1, kStream>(&job->steps[6], kmat, off, len);
        gfni_pair10_step_no_fence<3, 1, kStream>(&job->steps[7], kmat, off, len);
    }
}

/* ========================================================================== */
/* Single-Fence In-TU Universal Factored DAG Range Executor (All 2,080 Pairs) */
/* ========================================================================== */

template <bool kStream>
inline void gfni_run_matvec_no_fence(
    uint32_t              nrows,
    uint32_t              ncols,
    const uint8_t*        mat,
    const uint8_t* const* srcs,
    uint8_t* const*       dsts,
    std::size_t           bytes) noexcept {
    uint32_t r = 0u;
    while (r < nrows) {
        const uint32_t batch = (nrows - r >= 3u) ? 3u : (nrows - r);
        const uint8_t* c0 = mat + static_cast<std::size_t>(r) * ncols;
        const uint8_t* c1 = (batch >= 2u) ? (mat + static_cast<std::size_t>(r + 1u) * ncols) : nullptr;
        const uint8_t* c2 = (batch >= 3u) ? (mat + static_cast<std::size_t>(r + 2u) * ncols) : nullptr;
        uint8_t* d0 = dsts[r];
        uint8_t* d1 = (batch >= 2u) ? dsts[r + 1u] : nullptr;
        uint8_t* d2 = (batch >= 3u) ? dsts[r + 2u] : nullptr;
        gfni_matvec_3rows_impl<kStream, false>(srcs, ncols, d0, d1, d2, batch, c0, c1, c2, bytes, false);
        r += batch;
    }
}

template <bool kStream>
LYNX_NOINLINE void gfni_rep2_dag_run_no_fence(
    const ClayR6Rep2DagJob* job,
    std::size_t             begin,
    std::size_t             end) noexcept {
    const std::size_t strip_b = job->strip_bytes;
    const std::size_t L16 = job->L16;
    const uint8_t a0_u8  = job->a0;
    const uint8_t ia0_u8 = job->inv_a0;
    const uint32_t k0 = job->k0;

    for (std::size_t off = begin; off < end; off += strip_b) {
        const std::size_t blk = (end - off < strip_b) ? (end - off) : strip_b;

        auto get_ro = [&](uint16_t slot) noexcept -> const uint8_t* {
            if (slot < kClayR6Rep2SlotTempBase) {
                return job->rd_base[slot] + off;
            }
            if (slot < kClayR6Rep2SlotOut1Base) {
                return job->strip_pool + static_cast<std::size_t>(slot - kClayR6Rep2SlotTempBase) * strip_b;
            }
            if (slot < kClayR6Rep2SlotOut2Base) {
                return (job->dst1 != nullptr)
                           ? (job->dst1 + static_cast<std::size_t>(slot - kClayR6Rep2SlotOut1Base) * L16 + off)
                           : job->discard_strip;
            }
            if (slot < kClayR6Rep2SlotOut2Base + 16u) {
                return (job->dst2 != nullptr)
                           ? (job->dst2 + static_cast<std::size_t>(slot - kClayR6Rep2SlotOut2Base) * L16 + off)
                           : job->discard_strip;
            }
            return job->zero_strip;
        };

        auto is_live_ext = [&](uint16_t slot) noexcept -> bool {
            if (slot >= kClayR6Rep2SlotOut1Base && slot < kClayR6Rep2SlotOut2Base) {
                return job->dst1 != nullptr;
            }
            if (slot >= kClayR6Rep2SlotOut2Base && slot < kClayR6Rep2SlotOut2Base + 16u) {
                return job->dst2 != nullptr;
            }
            return false;
        };

        auto get_rw = [&](uint16_t slot) noexcept -> uint8_t* {
            if (slot == kClayR6Rep2SlotNone) {
                return nullptr;
            }
            if (slot < kClayR6Rep2SlotOut1Base) {
                return job->strip_pool + static_cast<std::size_t>(slot - kClayR6Rep2SlotTempBase) * strip_b;
            }
            if (slot < kClayR6Rep2SlotOut2Base) {
                return (job->dst1 != nullptr)
                           ? (job->dst1 + static_cast<std::size_t>(slot - kClayR6Rep2SlotOut1Base) * L16 + off)
                           : job->discard_strip;
            }
            return (job->dst2 != nullptr)
                       ? (job->dst2 + static_cast<std::size_t>(slot - kClayR6Rep2SlotOut2Base) * L16 + off)
                       : job->discard_strip;
        };

        for (uint32_t si = 0u; si < job->num_steps; ++si) {
            const ClayR6Rep2DagStep& stp = job->steps[si];
            if (stp.op == CLAY_R6_PSTEP_COUPLE_U2C || stp.op == CLAY_R6_PSTEP_COUPLE_C2U) {
                uint8_t* da = (stp.out_a == kClayR6Rep2SlotNone) ? job->discard_strip : get_rw(stp.out_a);
                uint8_t* db = get_rw(stp.out_b);
                const bool st_nt = kStream && is_live_ext(stp.out_a) && (db == nullptr || is_live_ext(stp.out_b));
                if (st_nt) {
                    gfni_couple_tz_no_fence<true>(get_ro(stp.in_a), get_ro(stp.in_b), da, db, gfni_bcast(a0_u8), blk);
                } else {
                    gfni_couple_tz_no_fence<false>(get_ro(stp.in_a), get_ro(stp.in_b), da, db, gfni_bcast(a0_u8), blk);
                }
            } else if (stp.op == CLAY_R6_PSTEP_EXT_COPY) {
                uint8_t* dp = get_rw(stp.out_a);
                if (kStream && is_live_ext(stp.out_a)) {
                    gfni_copy_stream_impl<true, false>(dp, get_ro(stp.in_a), blk, 1u, 0u);
                } else {
                    gfni_copy_stream_impl<false, false>(dp, get_ro(stp.in_a), blk, 1u, 0u);
                }
            } else if (stp.op == CLAY_R6_PSTEP_PEEL_OFFDIAG) {
                uint8_t* da = get_rw(stp.out_a);
                const uint8_t* up = (stp.in_b == kClayR6Rep2SlotZero) ? nullptr : get_ro(stp.in_b);
                if (kStream && is_live_ext(stp.out_a)) {
                    gfni_peel_offdiag_impl<true, false>(get_ro(stp.in_a), up, da, ia0_u8, blk);
                } else {
                    gfni_peel_offdiag_impl<false, false>(get_ro(stp.in_a), up, da, ia0_u8, blk);
                }
            } else if (stp.op == CLAY_R6_PSTEP_PEEL_CROSS) {
                uint8_t* da = get_rw(stp.out_a);
                uint8_t* db = get_rw(stp.out_b);
                const uint8_t* dk = (stp.in_a == kClayR6Rep2SlotZero) ? nullptr : get_ro(stp.in_a);
                if (kStream && is_live_ext(stp.out_a)) {
                    gfni_peel_mixed_no_fence<true>(dk, get_ro(stp.in_b), da, db, gfni_bcast(ia0_u8), blk);
                } else {
                    gfni_peel_mixed_no_fence<false>(dk, get_ro(stp.in_b), da, db, gfni_bcast(ia0_u8), blk);
                }
            } else if (stp.op == CLAY_R6_PSTEP_E2_2X4) {
                const uint8_t** ins = job->ins_scratch;
                ins[0] = get_ro(stp.mds_in[0]);
                ins[1] = get_ro(stp.mds_in[1]);
                ins[2] = get_ro(stp.mds_in[2]);
                ins[3] = get_ro(stp.mds_in[3]);
                uint8_t* da = get_rw(stp.out_a);
                uint8_t* db = get_rw(stp.out_b);
                if (kStream && is_live_ext(stp.out_a) && is_live_ext(stp.out_b)) {
                    gfni_e2_lincomb_impl<true, false>(
                        ins, 4u, da, db, nullptr, nullptr, 2u,
                        stp.e2_2x4[0], stp.e2_2x4[1], nullptr, nullptr, blk, false);
                } else {
                    gfni_e2_lincomb_impl<false, false>(
                        ins, 4u, da, db, nullptr, nullptr, 2u,
                        stp.e2_2x4[0], stp.e2_2x4[1], nullptr, nullptr, blk, false);
                }
            } else if (stp.op == CLAY_R6_PSTEP_PLANE_MDS) {
                const uint32_t nc = (stp.ncols > 0u) ? static_cast<uint32_t>(stp.ncols) : k0;
                const uint8_t** ins = job->ins_scratch;
                for (uint32_t c = 0u; c < nc; ++c) {
                    ins[c] = get_ro(stp.mds_in[c]);
                }
                if (stp.use_xorsym != 0u) {
                    const ClayR6Rep2XorSym6x10& xs = job->xs_pool[stp.xs_idx];
                    for (uint32_t rp = 0u; rp < 3u; ++rp) {
                        if (((stp.xs_mask >> rp) & 1u) == 0u) continue;
                        const uint8_t** p_ord = job->p_ord_scratch;
                        for (uint32_t c = 0u; c < 10u; ++c) {
                            p_ord[c] = ins[xs.rp_in[rp][c]];
                        }
                        const uint16_t s0 = stp.xs_pair_out[2u * rp];
                        const uint16_t s1 = stp.xs_pair_out[2u * rp + 1u];
                        uint8_t* o0 = get_rw(s0);
                        uint8_t* o1 = get_rw(s1);
                        if (kStream && is_live_ext(s0) && is_live_ext(s1) && s0 != s1) {
                            gfni_xorsym_pair_impl<true, false>(p_ord, o0, o1, blk, &xs.pairs[rp], false);
                        } else {
                            gfni_xorsym_pair_impl<false, false>(p_ord, o0, o1, blk, &xs.pairs[rp], false);
                        }
                    }
                } else {
                    uint8_t** outs = job->outs_scratch;
                    bool all_ext = true;
                    for (uint32_t r = 0u; r < stp.nrows; ++r) {
                        if (!is_live_ext(stp.mds_out[r])) all_ext = false;
                        outs[r] = get_rw(stp.mds_out[r]);
                    }
                    if (kStream && all_ext) {
                        gfni_run_matvec_no_fence<true>(
                            stp.nrows, nc, job->mds_coeff_pool + stp.mat_off, ins, outs, blk);
                    } else {
                        gfni_run_matvec_no_fence<false>(
                            stp.nrows, nc, job->mds_coeff_pool + stp.mat_off, ins, outs, blk);
                    }
                }
            }
        }
    }
}


/* ========================================================================== */
/* Fused 0-Spill 10+6 FLAT64_R6 XOR-Symmetric 2-Loss Repair Kernel (m=0..4)   */
/* ========================================================================== */

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_GFNI_FORCEINLINE __attribute__((always_inline)) inline
#else
#define LYNX_GFNI_FORCEINLINE inline
#endif

template <int kIdx>
LYNX_GFNI_FORCEINLINE __m512i gfni_mul_bcst27(__m512i x, const uint64_t* kmat) noexcept {
#if defined(__clang__) && (__clang_major__ < 19)
    __m512i r;
    __asm__(
        "%{disp32%} vgf2p8affineqb $0, %c3(%1)%{1to8%}, %2, %0"
        : "=v"(r)
        : "r"(kmat),
          "v"(x),
          "i"(kIdx * 8),
          "m"(*reinterpret_cast<const uint64_t (*)[27]>(kmat)));
    return r;
#elif defined(__GNUC__) || defined(__clang__)
    __m512i r;
    __asm__(
        "vgf2p8affineqb $0, %c3(%1)%{1to8%}, %2, %0"
        : "=v"(r)
        : "r"(kmat),
          "v"(x),
          "i"(kIdx * 8),
          "m"(*reinterpret_cast<const uint64_t (*)[27]>(kmat)));
    return r;
#else
    return _mm512_gf2p8affine_epi64_epi8(
        x, _mm512_set1_epi64(static_cast<long long>(kmat[kIdx])), 0);
#endif
}

template <int kC0, int kC1, int kC2>
LYNX_GFNI_FORCEINLINE GfniPair128 gfni_e2_kar_bcst(GfniPair128 x, const uint64_t* kmat) noexcept {
    const __m512i p = gfni_mul_bcst27<kC0>(x.lo, kmat);
    const __m512i t = gfni_mul_bcst27<kC1>(x.hi, kmat);
    const __m512i q = gfni_mul_bcst27<kC2>(_mm512_xor_si512(x.lo, x.hi), kmat);
    return {_mm512_xor_si512(p, t), _mm512_xor_si512(p, q)};
}

LYNX_GFNI_FORCEINLINE GfniPair128 gfni_pair_xor(GfniPair128 a, GfniPair128 b) noexcept {
    return {_mm512_xor_si512(a.lo, b.lo), _mm512_xor_si512(a.hi, b.hi)};
}

template <int kA0Idx>
LYNX_GFNI_FORCEINLINE GfniPair128 gfni_e2_twist_bcst(GfniPair128 x, const uint64_t* kmat) noexcept {
    return {gfni_mul_bcst27<kA0Idx>(x.hi, kmat), _mm512_xor_si512(x.lo, x.hi)};
}

LYNX_GFNI_FORCEINLINE void gfni_e2_J_solve(
    GfniPair128     s,
    GfniPair128     t,
    const uint64_t* kmat,
    GfniPair128&    out_u,
    GfniPair128&    out_v) noexcept {
    const GfniPair128 d  = gfni_pair_xor(s, t);
    const GfniPair128 pt = gfni_e2_kar_bcst<17, 18, 19>(t, kmat);
    const GfniPair128 qd = gfni_e2_kar_bcst<20, 21, 22>(d, kmat);
    const GfniPair128 v  = gfni_pair_xor(pt, qd);
    const GfniPair128 pd = gfni_e2_kar_bcst<17, 18, 19>(d, kmat);
    out_v = v;
    out_u = gfni_pair_xor(pd, v);
}

template <int kA, int kM>
constexpr int flat_diag_b() noexcept {
    return ((2 * kM) % kA) / 2;
}

template <int kA, int kM, int kSlot>
constexpr int flat_orig_row_pair() noexcept {
    constexpr int db = flat_diag_b<kA, kM>();
    if constexpr (kSlot == 0) {
        return db;
    } else if constexpr (kA == 4) {
        return 1 - db;
    } else {
        if constexpr (kSlot == 1) {
            return (db == 0) ? 1 : 0;
        } else {
            return (db == 2) ? 1 : 2;
        }
    }
}

template <int kM, int kOrigB>
constexpr uint32_t flat_one_mask() noexcept {
    constexpr uint32_t orig_mask =
        (kOrigB == 0) ? ((1u << 0) | (1u << 1) | (1u << 4))
                      : ((kOrigB == 1) ? ((1u << 0) | (1u << 2) | (1u << 4))
                                       : ((1u << 0) | (1u << 3) | (1u << 4)));
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const int orig = (i < kM) ? i : (i + 1);
        if (((orig_mask >> orig) & 1u) != 0u) {
            out |= (1u << i);
        }
    }
    return out;
}

template <uint32_t kMask>
LYNX_GFNI_FORCEINLINE __m512i gfni_xor_mask4(__m512i v0, __m512i v1, __m512i v2, __m512i v3) noexcept {
    if constexpr (kMask == 0x3u) {
        return _mm512_xor_si512(v0, v1);
    } else if constexpr (kMask == 0x5u) {
        return _mm512_xor_si512(v0, v2);
    } else if constexpr (kMask == 0x9u) {
        return _mm512_xor_si512(v0, v3);
    } else if constexpr (kMask == 0xAu) {
        return _mm512_xor_si512(v1, v3);
    } else if constexpr (kMask == 0xCu) {
        return _mm512_xor_si512(v2, v3);
    } else if constexpr (kMask == 0xBu) {
        return gfni_xor3(v0, v1, v3);
    } else if constexpr (kMask == 0xDu) {
        return gfni_xor3(v0, v2, v3);
    } else {
        return _mm512_setzero_si512();
    }
}

template <int kA, int kM>
constexpr int flat_sib_count() noexcept {
    if constexpr (kA == 6) {
        return (kM == 2) ? 0 : 1;
    } else {
        return (kM == 1 || kM == 3) ? 1 : 2;
    }
}

template <int kA, int kM>
constexpr int flat_sib_idx0() noexcept {
    if constexpr (kA == 6) {
        return (kM == 0) ? 2 : ((kM == 1) ? 3 : ((kM == 2) ? -1 : ((kM == 3) ? 0 : 1)));
    } else {
        return (kM == 0) ? 1 : ((kM == 1) ? 2 : ((kM == 2) ? 0 : ((kM == 3) ? 1 : 0)));
    }
}

template <int kA, int kM>
constexpr int flat_sib_idx1() noexcept {
    if constexpr (kA == 6) {
        return -1;
    } else {
        return (kM == 0) ? 3 : ((kM == 2) ? 3 : ((kM == 4) ? 2 : -1));
    }
}

template <int kIdx>
LYNX_GFNI_FORCEINLINE __m512i gfni_pick4(__m512i v0, __m512i v1, __m512i v2, __m512i v3) noexcept {
    if constexpr (kIdx == 0) return v0;
    else if constexpr (kIdx == 1) return v1;
    else if constexpr (kIdx == 2) return v2;
    else return v3;
}

template <int kA, int kM>
LYNX_GFNI_FORCEINLINE void gfni_flat_xorsym_half_to_scratch(
    const uint8_t* const  data_q[8],
    const uint8_t* const  par_q[6],
    std::size_t           off,
    const uint64_t*       kmat,
    uint8_t* LYNX_RESTRICT scratch_off,
    uint8_t* LYNX_RESTRICT scratch_diag) noexcept {
    const __m512i y0 = _mm512_loadu_si512(data_q[1] + off);
    const __m512i s0 = _mm512_xor_si512(_mm512_loadu_si512(data_q[0] + off), y0);
    const __m512i y1 = _mm512_loadu_si512(data_q[3] + off);
    const __m512i s1 = _mm512_xor_si512(_mm512_loadu_si512(data_q[2] + off), y1);
    const __m512i y2 = _mm512_loadu_si512(data_q[5] + off);
    const __m512i s2 = _mm512_xor_si512(_mm512_loadu_si512(data_q[4] + off), y2);
    const __m512i y3 = _mm512_loadu_si512(data_q[7] + off);
    const __m512i s3 = _mm512_xor_si512(_mm512_loadu_si512(data_q[6] + off), y3);

    __m512i Y = gfni_xor3(y0, y1, y2);
    __m512i W = gfni_xor3(s0, s1, s2);
    if constexpr (kM == 4) {
        Y = _mm512_xor_si512(Y, y3);
        W = _mm512_xor_si512(W, s3);
    }

    constexpr uint32_t kMask0 = flat_one_mask<kM, flat_orig_row_pair<kA, kM, 0>()>();
    constexpr uint32_t kMask1 = flat_one_mask<kM, flat_orig_row_pair<kA, kM, 1>()>();

    {
        const __m512i u0 = gfni_xor3(
            gfni_xor3(gfni_mul_bcst27<0>(s0, kmat), gfni_mul_bcst27<1>(s1, kmat), gfni_mul_bcst27<2>(s2, kmat)),
            _mm512_xor_si512(gfni_mul_bcst27<3>(s3, kmat), gfni_mul_bcst27<4>(Y, kmat)),
            gfni_xor_mask4<kMask0>(y0, y1, y2, y3));
        const __m512i v0 = gfni_xor3(u0, gfni_mul_bcst27<4>(W, kmat), gfni_xor_mask4<kMask0>(s0, s1, s2, s3));
        _mm512_storeu_si512(scratch_diag + 0u,   _mm512_xor_si512(u0, _mm512_loadu_si512(par_q[0] + off)));
        _mm512_storeu_si512(scratch_diag + 128u, _mm512_xor_si512(v0, _mm512_loadu_si512(par_q[1] + off)));
    }

    {
        const __m512i u1 = gfni_xor3(
            gfni_xor3(gfni_mul_bcst27<5>(s0, kmat), gfni_mul_bcst27<6>(s1, kmat), gfni_mul_bcst27<7>(s2, kmat)),
            _mm512_xor_si512(gfni_mul_bcst27<8>(s3, kmat), gfni_mul_bcst27<9>(Y, kmat)),
            gfni_xor_mask4<kMask1>(y0, y1, y2, y3));
        const __m512i v1 = gfni_xor3(u1, gfni_mul_bcst27<9>(W, kmat), gfni_xor_mask4<kMask1>(s0, s1, s2, s3));
        _mm512_storeu_si512(scratch_off + 0u,   _mm512_xor_si512(u1, _mm512_loadu_si512(par_q[2] + off)));
        _mm512_storeu_si512(scratch_off + 128u, _mm512_xor_si512(v1, _mm512_loadu_si512(par_q[3] + off)));
    }

    if constexpr (kA == 6) {
        constexpr uint32_t kMask2 = flat_one_mask<kM, flat_orig_row_pair<kA, kM, 2>()>();
        const __m512i u2 = gfni_xor3(
            gfni_xor3(gfni_mul_bcst27<10>(s0, kmat), gfni_mul_bcst27<11>(s1, kmat), gfni_mul_bcst27<12>(s2, kmat)),
            _mm512_xor_si512(gfni_mul_bcst27<13>(s3, kmat), gfni_mul_bcst27<14>(Y, kmat)),
            gfni_xor_mask4<kMask2>(y0, y1, y2, y3));
        const __m512i v2 = gfni_xor3(u2, gfni_mul_bcst27<14>(W, kmat), gfni_xor_mask4<kMask2>(s0, s1, s2, s3));
        _mm512_storeu_si512(scratch_off + 256u, _mm512_xor_si512(u2, _mm512_loadu_si512(par_q[4] + off)));
        _mm512_storeu_si512(scratch_off + 384u, _mm512_xor_si512(v2, _mm512_loadu_si512(par_q[5] + off)));
    }

    constexpr int kSc = flat_sib_count<kA, kM>();
    if constexpr (kSc == 1) {
        constexpr int i0 = flat_sib_idx0<kA, kM>();
        const __m512i ya = gfni_pick4<i0>(y0, y1, y2, y3);
        const __m512i sa = gfni_pick4<i0>(s0, s1, s2, s3);
        _mm512_storeu_si512(scratch_diag + 256u, _mm512_xor_si512(sa, ya));
        _mm512_storeu_si512(scratch_diag + 384u, ya);
    } else if constexpr (kSc == 2) {
        constexpr int i0 = flat_sib_idx0<kA, kM>();
        constexpr int i1 = flat_sib_idx1<kA, kM>();
        const __m512i ya = gfni_pick4<i0>(y0, y1, y2, y3);
        const __m512i sa = gfni_pick4<i0>(s0, s1, s2, s3);
        const __m512i yb = gfni_pick4<i1>(y0, y1, y2, y3);
        const __m512i sb = gfni_pick4<i1>(s0, s1, s2, s3);
        const __m512i sib2 = _mm512_xor_si512(ya, yb);
        _mm512_storeu_si512(scratch_diag + 256u, gfni_xor3(sa, sb, sib2));
        _mm512_storeu_si512(scratch_diag + 384u, sib2);
    }
}

template <bool kStream, int kSc>
LYNX_GFNI_FORCEINLINE void gfni_flat_peel_store(
    const uint8_t*       r_base_ptr,
    GfniPair128          Gp,
    const uint8_t* const sib_off[2],
    std::size_t          i,
    const uint64_t*      kmat,
    uint8_t*             dst) noexcept {
    const __m512i rl = _mm512_xor_si512(_mm512_loadu_si512(r_base_ptr),       Gp.lo);
    const __m512i rh = _mm512_xor_si512(_mm512_loadu_si512(r_base_ptr + 64u), Gp.hi);
    const __m512i h  = gfni_mul_bcst27<16>(rl, kmat);
    __m512i lo = _mm512_xor_si512(rh, h);
    __m512i hi = h;
    if constexpr (kSc == 1) {
        lo = _mm512_xor_si512(lo, _mm512_loadu_si512(sib_off[0] + i));
        hi = _mm512_xor_si512(hi, _mm512_loadu_si512(sib_off[0] + i + 64u));
    } else if constexpr (kSc == 2) {
        lo = gfni_xor3(lo, _mm512_loadu_si512(sib_off[0] + i), _mm512_loadu_si512(sib_off[1] + i));
        hi = gfni_xor3(hi, _mm512_loadu_si512(sib_off[0] + i + 64u), _mm512_loadu_si512(sib_off[1] + i + 64u));
    }
    gfni_store64<kStream>(dst + i,       lo);
    gfni_store64<kStream>(dst + i + 64u, hi);
}

template <bool kStream, int kA, int kM>
LYNX_NOINLINE void gfni_flat_rep2_pair10_run(
    const ClayR6FlatRep2Pair10Job* LYNX_RESTRICT job,
    std::size_t                                  begin,
    std::size_t                                  end) noexcept {
    constexpr int kSc = flat_sib_count<kA, kM>();
    const uint64_t* LYNX_RESTRICT kmat = job->kmat;
    uint8_t* LYNX_RESTRICT scratch_off  = job->scratch[0];
    uint8_t* LYNX_RESTRICT scratch_diag = job->scratch[1];

    for (std::size_t i = begin; i + 128u <= end; i += 128u) {
        if (end - i >= 256u) {
            const std::size_t pf = i + 128u;
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[0] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[0] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[1] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[1] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[2] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[2] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[3] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[3] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[4] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[4] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[5] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[5] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[6] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[6] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[7] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q0[7] + pf + 64u), _MM_HINT_T0);

            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[0] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[0] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[1] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[1] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[2] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[2] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[3] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[3] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[4] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[4] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[5] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[5] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[6] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[6] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[7] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->data_q1[7] + pf + 64u), _MM_HINT_T0);

            _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[0] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[0] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[1] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[1] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[2] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[2] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[3] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[3] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[0] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[0] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[1] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[1] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[2] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[2] + pf + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[3] + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[3] + pf + 64u), _MM_HINT_T0);
            if constexpr (kA == 6) {
                _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[4] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[4] + pf + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[5] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->par_q0[5] + pf + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[4] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[4] + pf + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[5] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->par_q1[5] + pf + 64u), _MM_HINT_T0);
            }
            if constexpr (kSc >= 1) {
                _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[0][0] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[0][0] + pf + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[1][0] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[1][0] + pf + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[0][0] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[0][0] + pf + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[1][0] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[1][0] + pf + 64u), _MM_HINT_T0);
                if constexpr (kA == 6) {
                    _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[2][0] + pf), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[2][0] + pf + 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[3][0] + pf), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[3][0] + pf + 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[2][0] + pf), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[2][0] + pf + 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[3][0] + pf), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[3][0] + pf + 64u), _MM_HINT_T0);
                }
            }
            if constexpr (kSc >= 2) {
                _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[0][1] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[0][1] + pf + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[1][1] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib1_off[1][1] + pf + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[0][1] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[0][1] + pf + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[1][1] + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(job->sib2_off[1][1] + pf + 64u), _MM_HINT_T0);
            }
        }

        /* Four 14-ZMM-peak pruned XorSym halves into L1D-hot 2x1 KiB scratch rows (0 ZMM spills on GCC & Clang): */
        gfni_flat_xorsym_half_to_scratch<kA, kM>(job->data_q0, job->par_q0, i,       kmat, scratch_off + 0u,   scratch_diag + 0u);
        LYNX_COMPILER_BARRIER();
        gfni_flat_xorsym_half_to_scratch<kA, kM>(job->data_q0, job->par_q0, i + 64u, kmat, scratch_off + 64u,  scratch_diag + 64u);
        LYNX_COMPILER_BARRIER();
        gfni_flat_xorsym_half_to_scratch<kA, kM>(job->data_q1, job->par_q1, i,       kmat, scratch_off + 512u, scratch_diag + 512u);
        LYNX_COMPILER_BARRIER();
        gfni_flat_xorsym_half_to_scratch<kA, kM>(job->data_q1, job->par_q1, i + 64u, kmat, scratch_off + 576u, scratch_diag + 576u);
        LYNX_COMPILER_BARRIER();

        /* Assemble 4 diagonal RHS pairs from L1D scratch_diag (folding diagonal sibling twists): */
        GfniPair128 r0 = gfni_load128(scratch_diag + 0u);
        GfniPair128 r1 = gfni_load128(scratch_diag + 128u);
        GfniPair128 r2 = gfni_load128(scratch_diag + 512u);
        GfniPair128 r3 = gfni_load128(scratch_diag + 640u);
        if constexpr (kSc > 0) {
            r0 = gfni_pair_xor(r0, gfni_e2_twist_bcst<15>(gfni_load128(scratch_diag + 256u), kmat));
            r2 = gfni_pair_xor(r2, gfni_e2_twist_bcst<15>(gfni_load128(scratch_diag + 384u), kmat));
            r1 = gfni_pair_xor(r1, gfni_e2_twist_bcst<15>(gfni_load128(scratch_diag + 768u), kmat));
            r3 = gfni_pair_xor(r3, gfni_e2_twist_bcst<15>(gfni_load128(scratch_diag + 896u), kmat));
        }

        /* 19-GFNI symmetric 4x4 E_2 diagonal solve: */
        GfniPair128 xx, yy, u, v;
        gfni_e2_J_solve(gfni_pair_xor(r0, r3), gfni_pair_xor(r1, r2), kmat, xx, yy);
        gfni_e2_J_solve(r0, gfni_pair_xor(r1, gfni_e2_twist_bcst<15>(yy, kmat)), kmat, u, v);
        const GfniPair128 w = gfni_pair_xor(v, yy);
        const GfniPair128 t = gfni_pair_xor(u, xx);

        gfni_store128<kStream>(job->dst1[0] + i, u);
        gfni_store128<kStream>(job->dst2[0] + i, v);
        gfni_store128<kStream>(job->dst1[1] + i, w);
        gfni_store128<kStream>(job->dst2[1] + i, t);

        /* Off-diagonal peel for dst1 (q = 0, solved pair (u, v)): */
        {
            const GfniPair128 de = gfni_pair_xor(u, v);
            const GfniPair128 c1 = {gfni_mul_bcst27<23>(de.lo, kmat), gfni_mul_bcst27<23>(de.hi, kmat)};
            const GfniPair128 g2 = {_mm512_xor_si512(c1.lo, gfni_mul_bcst27<24>(v.lo, kmat)),
                                    _mm512_xor_si512(c1.hi, gfni_mul_bcst27<24>(v.hi, kmat))};
            const GfniPair128 g3 = {_mm512_xor_si512(c1.lo, gfni_mul_bcst27<24>(u.lo, kmat)),
                                    _mm512_xor_si512(c1.hi, gfni_mul_bcst27<24>(u.hi, kmat))};
            gfni_flat_peel_store<kStream, kSc>(scratch_off + 0u,   g2, job->sib1_off[0], i, kmat, job->dst1[2]);
            gfni_flat_peel_store<kStream, kSc>(scratch_off + 128u, g3, job->sib1_off[1], i, kmat, job->dst1[3]);
            if constexpr (kA == 6) {
                const GfniPair128 c2 = (kM == 0)
                    ? c1
                    : GfniPair128{gfni_mul_bcst27<25>(de.lo, kmat), gfni_mul_bcst27<25>(de.hi, kmat)};
                const GfniPair128 g4 = {_mm512_xor_si512(c2.lo, gfni_mul_bcst27<26>(v.lo, kmat)),
                                        _mm512_xor_si512(c2.hi, gfni_mul_bcst27<26>(v.hi, kmat))};
                const GfniPair128 g5 = {_mm512_xor_si512(c2.lo, gfni_mul_bcst27<26>(u.lo, kmat)),
                                        _mm512_xor_si512(c2.hi, gfni_mul_bcst27<26>(u.hi, kmat))};
                gfni_flat_peel_store<kStream, kSc>(scratch_off + 256u, g4, job->sib1_off[2], i, kmat, job->dst1[4]);
                gfni_flat_peel_store<kStream, kSc>(scratch_off + 384u, g5, job->sib1_off[3], i, kmat, job->dst1[5]);
            }
        }

        /* Off-diagonal peel for dst2 (q = 1, solved pair (w, t)): */
        {
            const GfniPair128 de = gfni_pair_xor(w, t);
            const GfniPair128 c1 = {gfni_mul_bcst27<23>(de.lo, kmat), gfni_mul_bcst27<23>(de.hi, kmat)};
            const GfniPair128 g2 = {_mm512_xor_si512(c1.lo, gfni_mul_bcst27<24>(t.lo, kmat)),
                                    _mm512_xor_si512(c1.hi, gfni_mul_bcst27<24>(t.hi, kmat))};
            const GfniPair128 g3 = {_mm512_xor_si512(c1.lo, gfni_mul_bcst27<24>(w.lo, kmat)),
                                    _mm512_xor_si512(c1.hi, gfni_mul_bcst27<24>(w.hi, kmat))};
            gfni_flat_peel_store<kStream, kSc>(scratch_off + 512u, g2, job->sib2_off[0], i, kmat, job->dst2[2]);
            gfni_flat_peel_store<kStream, kSc>(scratch_off + 640u, g3, job->sib2_off[1], i, kmat, job->dst2[3]);
            if constexpr (kA == 6) {
                const GfniPair128 c2 = (kM == 0)
                    ? c1
                    : GfniPair128{gfni_mul_bcst27<25>(de.lo, kmat), gfni_mul_bcst27<25>(de.hi, kmat)};
                const GfniPair128 g4 = {_mm512_xor_si512(c2.lo, gfni_mul_bcst27<26>(t.lo, kmat)),
                                        _mm512_xor_si512(c2.hi, gfni_mul_bcst27<26>(t.hi, kmat))};
                const GfniPair128 g5 = {_mm512_xor_si512(c2.lo, gfni_mul_bcst27<26>(w.lo, kmat)),
                                        _mm512_xor_si512(c2.hi, gfni_mul_bcst27<26>(w.hi, kmat))};
                gfni_flat_peel_store<kStream, kSc>(scratch_off + 768u, g4, job->sib2_off[2], i, kmat, job->dst2[4]);
                gfni_flat_peel_store<kStream, kSc>(scratch_off + 896u, g5, job->sib2_off[3], i, kmat, job->dst2[5]);
            }
        }
    }
}

template <bool kStream>
inline void gfni_flat_rep2_pair10_dispatch(
    const ClayR6FlatRep2Pair10Job* job,
    std::size_t                    begin,
    std::size_t                    end) noexcept {
    if (job->alpha == 6u) {
        switch (job->pair_m) {
        case 0u: gfni_flat_rep2_pair10_run<kStream, 6, 0>(job, begin, end); break;
        case 1u: gfni_flat_rep2_pair10_run<kStream, 6, 1>(job, begin, end); break;
        case 2u: gfni_flat_rep2_pair10_run<kStream, 6, 2>(job, begin, end); break;
        case 3u: gfni_flat_rep2_pair10_run<kStream, 6, 3>(job, begin, end); break;
        case 4u: gfni_flat_rep2_pair10_run<kStream, 6, 4>(job, begin, end); break;
        default: break;
        }
    } else {
        switch (job->pair_m) {
        case 0u: gfni_flat_rep2_pair10_run<kStream, 4, 0>(job, begin, end); break;
        case 1u: gfni_flat_rep2_pair10_run<kStream, 4, 1>(job, begin, end); break;
        case 2u: gfni_flat_rep2_pair10_run<kStream, 4, 2>(job, begin, end); break;
        case 3u: gfni_flat_rep2_pair10_run<kStream, 4, 3>(job, begin, end); break;
        case 4u: gfni_flat_rep2_pair10_run<kStream, 4, 4>(job, begin, end); break;
        default: break;
        }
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

// Split Flat64 ranges have many concurrent streams at k=24. Issue the
// shorter prefetch pass separately to avoid evicting another worker's data.
void clay_r6_asr_rs_flat24_mt_avx512_gfni(
    const uint8_t* const* srcs, uint8_t* const* dsts, std::size_t bytes) noexcept {
    gfni_asr_rs_encode_impl<false, true>(srcs, 24u, dsts, bytes, false);
}

LYNX_NOINLINE void clay_r6_asr_rs_encode_avx512_gfni(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t* const*       dsts,
    std::size_t           rows_out,
    std::size_t           bytes,
    bool                  accumulate,
    bool                  stream_out) noexcept {
    if (rows_out == 0u || bytes == 0u) return;
    if (rows_out != 6u && rows_out != 4u) {
        clay_r6_asr_rs_encode_scalar(srcs, cols, dsts, rows_out, bytes, accumulate, stream_out);
        return;
    }
    bool can_stream = stream_out && !accumulate && (bytes >= 64u);
    for (std::size_t r = 0u; can_stream && r < rows_out; ++r) {
        if (!gfni_aligned64(dsts[r])) can_stream = false;
    }
    if (!can_stream && !accumulate) {
        std::size_t c = 0u;
        while (c < cols && srcs[c] != nullptr) ++c;
        if (c == cols) {
            if (rows_out == 6u) gfni_asr_rs_encode_impl<false, true, true>(srcs, cols, dsts, bytes, false);
            else gfni_asr_rs_encode_impl<false, false, true>(srcs, cols, dsts, bytes, false);
            return;
        }
    }
    if (rows_out == 6u) {
        if (can_stream) gfni_asr_rs_encode_impl<true, true>(srcs, cols, dsts, bytes, false);
        else            gfni_asr_rs_encode_impl<false, true>(srcs, cols, dsts, bytes, accumulate);
    } else {
        if (can_stream) gfni_asr_rs_encode_impl<true, false>(srcs, cols, dsts, bytes, false);
        else            gfni_asr_rs_encode_impl<false, false>(srcs, cols, dsts, bytes, accumulate);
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
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t*              dst0,
    uint8_t*              dst1,
    uint8_t*              dst2,
    uint8_t*              dst3,
    std::size_t           rows_active,
    const ClayR6E2Coeff*  row0,
    const ClayR6E2Coeff*  row1,
    const ClayR6E2Coeff*  row2,
    const ClayR6E2Coeff*  row3,
    std::size_t           bytes,
    bool                  accumulate,
    bool                  stream_out) noexcept {
    if (rows_active == 0u || bytes == 0u) return;
    const std::size_t nr = (rows_active > 4u) ? 4u : rows_active;
    const bool aligned =
        gfni_aligned64(dst0) &&
        (nr < 2u || gfni_aligned64(dst1)) &&
        (nr < 3u || gfni_aligned64(dst2)) &&
        (nr < 4u || gfni_aligned64(dst3));
    if (stream_out && !accumulate && (bytes >= 128u) && aligned) {
        gfni_e2_lincomb_impl<true>(srcs, cols, dst0, dst1, dst2, dst3, nr, row0, row1, row2, row3, bytes, false);
    } else {
        gfni_e2_lincomb_impl<false>(srcs, cols, dst0, dst1, dst2, dst3, nr, row0, row1, row2, row3, bytes, accumulate);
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
    std::size_t    block_bytes,
    std::size_t    block_count,
    std::size_t    dst_stride,
    bool           stream_out) noexcept {
    if (block_bytes == 0u || block_count == 0u) return;
    if (block_count == 1u && dst == src) return;
    const bool aligned = gfni_aligned64(dst) && ((block_count <= 1u) || ((dst_stride & 63u) == 0u));
    if (stream_out && (block_bytes >= 64u) && aligned) {
        gfni_copy_stream_impl<true>(dst, src, block_bytes, block_count, dst_stride);
    } else {
        gfni_copy_stream_impl<false>(dst, src, block_bytes, block_count, dst_stride);
    }
}

LYNX_NOINLINE void clay_r6_shared16_pair10_avx512_gfni(
    const ClayR6Pair10Job* job,
    std::size_t            begin,
    std::size_t            end,
    bool                   stream_out) noexcept {
    if (end <= begin) return;
    bool can_stream = stream_out && ((begin & 63u) == 0u) && (((end - begin) & 127u) == 0u);
    if (can_stream) {
        for (uint32_t si = 0u; si < 8u && can_stream; ++si) {
            const uint32_t nd = (si < 4u) ? 3u : 5u;
            for (uint32_t d = 0u; d < nd; ++d) {
                if (!gfni_aligned64(job->steps[si].dst[d])) {
                    can_stream = false;
                    break;
                }
            }
        }
    }
    if (can_stream) {
        gfni_pair10_run_no_fence<true>(job, begin, end);
        _mm_sfence();
    } else {
        gfni_pair10_run_no_fence<false>(job, begin, end);
    }
}

LYNX_NOINLINE void clay_r6_shared16_rep2_dag_avx512_gfni(
    const ClayR6Rep2DagJob* job,
    std::size_t             begin,
    std::size_t             end,
    bool                    stream_out) noexcept {
    if (end <= begin) return;
    const bool can_stream =
        stream_out &&
        ((job->L16 & 63u) == 0u) &&
        ((begin & 63u) == 0u) &&
        (((end - begin) & 127u) == 0u) &&
        (job->dst1 == nullptr || gfni_aligned64(job->dst1)) &&
        (job->dst2 == nullptr || gfni_aligned64(job->dst2));
    if (can_stream) {
        gfni_rep2_dag_run_no_fence<true>(job, begin, end);
        _mm_sfence();
    } else {
        gfni_rep2_dag_run_no_fence<false>(job, begin, end);
    }
}


LYNX_NOINLINE void clay_r6_flat64_rep2_pair10_avx512_gfni(
    const ClayR6FlatRep2Pair10Job* job,
    std::size_t                    begin,
    std::size_t                    end,
    bool                           stream_out) noexcept {
    if (end <= begin) return;
    bool can_stream = stream_out && ((begin & 63u) == 0u) && (((end - begin) & 127u) == 0u);
    if (can_stream) {
        const uint32_t a = job->alpha;
        for (uint32_t r = 0u; r < a; ++r) {
            if (!gfni_aligned64(job->dst1[r]) || !gfni_aligned64(job->dst2[r])) {
                can_stream = false;
                break;
            }
        }
    }
    if (can_stream) {
        gfni_flat_rep2_pair10_dispatch<true>(job, begin, end);
        _mm_sfence();
    } else {
        gfni_flat_rep2_pair10_dispatch<false>(job, begin, end);
    }
}


namespace {

inline __m512i gfni_mulp_bcst(__m512i x, const uint64_t* km_base, std::size_t idx) noexcept {
    return _mm512_gf2p8affine_epi64_epi8(
        x, _mm512_set1_epi64(static_cast<int64_t>(km_base[idx])), 0);
}

template <bool kAccum>
inline void gfni_store_or_xor64(uint8_t* dst, __m512i v) noexcept {
    if constexpr (kAccum) {
        _mm512_storeu_si512(dst, _mm512_xor_si512(v, _mm512_loadu_si512(dst)));
    } else {
        _mm512_storeu_si512(dst, v);
    }
}

template <bool kAccum>
inline void gfni_emit_offdiag_twist128(
    uint8_t*    pt,
    std::size_t i,
    __m512i     wl,
    __m512i     wh,
    __m512i     ka0) noexcept {
    const __m512i tl = gfni_mulp(wh, ka0);
    if constexpr (kAccum) {
        _mm512_storeu_si512(pt + i,       _mm512_xor_si512(_mm512_loadu_si512(pt + i), tl));
        _mm512_storeu_si512(pt + i + 64u, gfni_xor3(_mm512_loadu_si512(pt + i + 64u), wl, wh));
    } else {
        _mm512_storeu_si512(pt + i,       tl);
        _mm512_storeu_si512(pt + i + 64u, _mm512_xor_si512(wl, wh));
    }
}

/*
 * Single-pass 0-spill 128 B fused MDS + E_2 Twist Flat64-R6 10+6 plane kernel:
 *   - Reads each data shard byte strictly ONCE per stripe (1.0x vs 2.0x in two-stage),
 *   - Fuses diagonal parity P_{kS, kS} in registers (diag_lo, diag_th) with 0 L1D reload,
 *   - Keeps peak live ZMM pressure <= 25 / 32 registers (0 %zmm stack spills on GCC & Clang).
 */
template <uint32_t kAlpha, uint32_t kS>
LYNX_NOINLINE void gfni_flat64_enc10_plane_ct(
    const uint8_t* const srcs[10],
    uint8_t* const       p_mds[6],
    uint8_t* const       p_tw[6],
    const uint64_t       km_tbl[13],
    uint8_t              a0,
    std::size_t          bytes) noexcept {
    const uint8_t* b0 = srcs[0]; const uint8_t* b1 = srcs[1];
    const uint8_t* b2 = srcs[2]; const uint8_t* b3 = srcs[3];
    const uint8_t* b4 = srcs[4]; const uint8_t* b5 = srcs[5];
    const uint8_t* b6 = srcs[6]; const uint8_t* b7 = srcs[7];
    const uint8_t* b8 = srcs[8]; const uint8_t* b9 = srcs[9];

    uint8_t* o0 = p_mds[0]; uint8_t* o1 = p_mds[1];
    uint8_t* o2 = p_mds[2]; uint8_t* o3 = p_mds[3];
    uint8_t* o4 = p_mds[4]; uint8_t* o5 = p_mds[5];

    const __m512i ka0  = gfni_bcast(a0);
    const __m512i ka10 = gfni_bcast(191u);
    const __m512i kl0  = gfni_bcast(22u);
    const __m512i kl1  = gfni_bcast(104u);
    const __m512i kl2  = gfni_bcast(126u);

    for (std::size_t i = 0u; i + 128u <= bytes; i += 128u) {
        const uint64_t* km = km_tbl;
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+r"(km));
#endif
        __m512i wl0, wl1, wl2, wl3, wl4, wl5;
        __m512i diag_lo;
        {
            const __m512i x0 = _mm512_loadu_si512(b0 + i), y0 = _mm512_loadu_si512(b1 + i);
            const __m512i x1 = _mm512_loadu_si512(b2 + i), y1 = _mm512_loadu_si512(b3 + i);
            const __m512i x2 = _mm512_loadu_si512(b4 + i), y2 = _mm512_loadu_si512(b5 + i);
            const __m512i x3 = _mm512_loadu_si512(b6 + i), y3 = _mm512_loadu_si512(b7 + i);
            const __m512i x4 = _mm512_loadu_si512(b8 + i), y4 = _mm512_loadu_si512(b9 + i);

            if constexpr (kAlpha == 6u) {
                wl0 = _mm512_xor_si512(x0, x3);
                wl1 = _mm512_xor_si512(y0, y3);
                wl2 = _mm512_xor_si512(x1, x4);
                wl3 = _mm512_xor_si512(y1, y4);
                wl4 = x2;
                wl5 = y2;
            } else {
                wl0 = gfni_xor3(x0, x2, x4);
                wl1 = gfni_xor3(y0, y2, y4);
                wl2 = _mm512_xor_si512(x1, x3);
                wl3 = _mm512_xor_si512(y1, y3);
                wl4 = _mm512_setzero_si512();
                wl5 = _mm512_setzero_si512();
            }

            const __m512i s0 = _mm512_xor_si512(x0, y0);
            const __m512i s1 = _mm512_xor_si512(x1, y1);
            const __m512i s2 = _mm512_xor_si512(x2, y2);
            const __m512i s3 = _mm512_xor_si512(x3, y3);
            const __m512i s4 = _mm512_xor_si512(x4, y4);

            const __m512i Y   = _mm512_xor_si512(gfni_xor3(y0, y1, y2), y3);
            const __m512i W   = _mm512_xor_si512(gfni_xor3(s0, s1, s2), s3);
            const __m512i y04 = _mm512_xor_si512(y0, y4);
            const __m512i s04 = _mm512_xor_si512(s0, s4);

            const __m512i u0 = gfni_xor3(
                gfni_xor3(gfni_mulp_bcst(s0, km, 0), gfni_mulp_bcst(s1, km, 1), gfni_mulp_bcst(s2, km, 2)),
                gfni_xor3(gfni_mulp_bcst(s3, km, 3), gfni_mulp_bcst(s4, km, 4), gfni_mulp(Y, kl0)),
                _mm512_xor_si512(y04, y1));
            const __m512i v0 = gfni_xor3(u0, gfni_mulp(W, kl0), _mm512_xor_si512(s04, s1));
            if constexpr (kS == 0u) diag_lo = u0; else gfni_store_or_xor64<(0u < kS)>(o0 + i, u0);
            if constexpr (kS == 1u) diag_lo = v0; else gfni_store_or_xor64<(1u < kS)>(o1 + i, v0);

            const __m512i p191 = gfni_mulp(s0, ka10);
            const __m512i u1 = gfni_xor3(
                gfni_xor3(p191,                      gfni_mulp_bcst(s1, km, 5), gfni_mulp_bcst(s2, km, 6)),
                gfni_xor3(gfni_mulp_bcst(s3, km, 7), gfni_mulp_bcst(s4, km, 8), gfni_mulp(Y, kl1)),
                _mm512_xor_si512(y04, y2));
            const __m512i v1 = gfni_xor3(u1, gfni_mulp(W, kl1), _mm512_xor_si512(s04, s2));
            if constexpr (kS == 2u) diag_lo = u1; else gfni_store_or_xor64<(2u < kS)>(o2 + i, u1);
            if constexpr (kS == 3u) diag_lo = v1; else gfni_store_or_xor64<(3u < kS)>(o3 + i, v1);

            const __m512i u2 = gfni_xor3(
                gfni_xor3(p191,                       gfni_mulp_bcst(s1, km, 9),  gfni_mulp_bcst(s2, km, 10)),
                gfni_xor3(gfni_mulp_bcst(s3, km, 11), gfni_mulp_bcst(s4, km, 12), gfni_mulp(Y, kl2)),
                _mm512_xor_si512(y04, y3));
            const __m512i v2 = gfni_xor3(u2, gfni_mulp(W, kl2), _mm512_xor_si512(s04, s3));
            if constexpr (kS == 4u) diag_lo = u2; else gfni_store_or_xor64<(4u < kS)>(o4 + i, u2);
            if constexpr (kS == 5u) diag_lo = v2; else _mm512_storeu_si512(o5 + i, v2);
        }

        {
            const std::size_t ih = i + 64u;
            const __m512i x0 = _mm512_loadu_si512(b0 + ih), y0 = _mm512_loadu_si512(b1 + ih);
            const __m512i x1 = _mm512_loadu_si512(b2 + ih), y1 = _mm512_loadu_si512(b3 + ih);
            const __m512i x2 = _mm512_loadu_si512(b4 + ih), y2 = _mm512_loadu_si512(b5 + ih);
            const __m512i x3 = _mm512_loadu_si512(b6 + ih), y3 = _mm512_loadu_si512(b7 + ih);
            const __m512i x4 = _mm512_loadu_si512(b8 + ih), y4 = _mm512_loadu_si512(b9 + ih);

            __m512i diag_th;
            if constexpr (kAlpha == 6u) {
                const __m512i wh0 = _mm512_xor_si512(x0, x3);
                if constexpr (kS == 0u) { _mm512_storeu_si512(o0 + i, _mm512_xor_si512(diag_lo, gfni_mulp(wh0, ka0))); diag_th = _mm512_xor_si512(wl0, wh0); }
                else gfni_emit_offdiag_twist128<true>(p_tw[0], i, wl0, wh0, ka0);

                const __m512i wh1 = _mm512_xor_si512(y0, y3);
                if constexpr (kS == 1u) { _mm512_storeu_si512(o1 + i, _mm512_xor_si512(diag_lo, gfni_mulp(wh1, ka0))); diag_th = _mm512_xor_si512(wl1, wh1); }
                else gfni_emit_offdiag_twist128<(1u < kS)>(p_tw[1], i, wl1, wh1, ka0);

                const __m512i wh2 = _mm512_xor_si512(x1, x4);
                if constexpr (kS == 2u) { _mm512_storeu_si512(o2 + i, _mm512_xor_si512(diag_lo, gfni_mulp(wh2, ka0))); diag_th = _mm512_xor_si512(wl2, wh2); }
                else gfni_emit_offdiag_twist128<(2u < kS)>(p_tw[2], i, wl2, wh2, ka0);

                const __m512i wh3 = _mm512_xor_si512(y1, y4);
                if constexpr (kS == 3u) { _mm512_storeu_si512(o3 + i, _mm512_xor_si512(diag_lo, gfni_mulp(wh3, ka0))); diag_th = _mm512_xor_si512(wl3, wh3); }
                else gfni_emit_offdiag_twist128<(3u < kS)>(p_tw[3], i, wl3, wh3, ka0);

                if constexpr (kS == 4u) { _mm512_storeu_si512(o4 + i, _mm512_xor_si512(diag_lo, gfni_mulp(x2, ka0))); diag_th = _mm512_xor_si512(wl4, x2); }
                else gfni_emit_offdiag_twist128<(4u < kS)>(p_tw[4], i, wl4, x2, ka0);

                if constexpr (kS == 5u) { _mm512_storeu_si512(o5 + i, _mm512_xor_si512(diag_lo, gfni_mulp(y2, ka0))); diag_th = _mm512_xor_si512(wl5, y2); }
                else gfni_emit_offdiag_twist128<false>(p_tw[5], i, wl5, y2, ka0);
            } else {
                const __m512i wh0 = gfni_xor3(x0, x2, x4);
                if constexpr (kS == 0u) { _mm512_storeu_si512(o0 + i, _mm512_xor_si512(diag_lo, gfni_mulp(wh0, ka0))); diag_th = _mm512_xor_si512(wl0, wh0); }
                else gfni_emit_offdiag_twist128<true>(p_tw[0], i, wl0, wh0, ka0);

                const __m512i wh1 = gfni_xor3(y0, y2, y4);
                if constexpr (kS == 1u) { _mm512_storeu_si512(o1 + i, _mm512_xor_si512(diag_lo, gfni_mulp(wh1, ka0))); diag_th = _mm512_xor_si512(wl1, wh1); }
                else gfni_emit_offdiag_twist128<(1u < kS)>(p_tw[1], i, wl1, wh1, ka0);

                const __m512i wh2 = _mm512_xor_si512(x1, x3);
                if constexpr (kS == 2u) { _mm512_storeu_si512(o2 + i, _mm512_xor_si512(diag_lo, gfni_mulp(wh2, ka0))); diag_th = _mm512_xor_si512(wl2, wh2); }
                else gfni_emit_offdiag_twist128<(2u < kS)>(p_tw[2], i, wl2, wh2, ka0);

                const __m512i wh3 = _mm512_xor_si512(y1, y3);
                if constexpr (kS == 3u) { _mm512_storeu_si512(o3 + i, _mm512_xor_si512(diag_lo, gfni_mulp(wh3, ka0))); diag_th = _mm512_xor_si512(wl3, wh3); }
                else gfni_emit_offdiag_twist128<false>(p_tw[3], i, wl3, wh3, ka0);
            }

            const __m512i s0 = _mm512_xor_si512(x0, y0);
            const __m512i s1 = _mm512_xor_si512(x1, y1);
            const __m512i s2 = _mm512_xor_si512(x2, y2);
            const __m512i s3 = _mm512_xor_si512(x3, y3);
            const __m512i s4 = _mm512_xor_si512(x4, y4);

            const __m512i Y   = _mm512_xor_si512(gfni_xor3(y0, y1, y2), y3);
            const __m512i W   = _mm512_xor_si512(gfni_xor3(s0, s1, s2), s3);
            const __m512i y04 = _mm512_xor_si512(y0, y4);
            const __m512i s04 = _mm512_xor_si512(s0, s4);

            const __m512i u0 = gfni_xor3(
                gfni_xor3(gfni_mulp_bcst(s0, km, 0), gfni_mulp_bcst(s1, km, 1), gfni_mulp_bcst(s2, km, 2)),
                gfni_xor3(gfni_mulp_bcst(s3, km, 3), gfni_mulp_bcst(s4, km, 4), gfni_mulp(Y, kl0)),
                _mm512_xor_si512(y04, y1));
            const __m512i v0 = gfni_xor3(u0, gfni_mulp(W, kl0), _mm512_xor_si512(s04, s1));
            if constexpr (kS == 0u) _mm512_storeu_si512(o0 + ih, _mm512_xor_si512(u0, diag_th)); else gfni_store_or_xor64<(0u < kS)>(o0 + ih, u0);
            if constexpr (kS == 1u) _mm512_storeu_si512(o1 + ih, _mm512_xor_si512(v0, diag_th)); else gfni_store_or_xor64<(1u < kS)>(o1 + ih, v0);

            const __m512i p191 = gfni_mulp(s0, ka10);
            const __m512i u1 = gfni_xor3(
                gfni_xor3(p191,                      gfni_mulp_bcst(s1, km, 5), gfni_mulp_bcst(s2, km, 6)),
                gfni_xor3(gfni_mulp_bcst(s3, km, 7), gfni_mulp_bcst(s4, km, 8), gfni_mulp(Y, kl1)),
                _mm512_xor_si512(y04, y2));
            const __m512i v1 = gfni_xor3(u1, gfni_mulp(W, kl1), _mm512_xor_si512(s04, s2));
            if constexpr (kS == 2u) _mm512_storeu_si512(o2 + ih, _mm512_xor_si512(u1, diag_th)); else gfni_store_or_xor64<(2u < kS)>(o2 + ih, u1);
            if constexpr (kS == 3u) _mm512_storeu_si512(o3 + ih, _mm512_xor_si512(v1, diag_th)); else gfni_store_or_xor64<(3u < kS)>(o3 + ih, v1);

            const __m512i u2 = gfni_xor3(
                gfni_xor3(p191,                       gfni_mulp_bcst(s1, km, 9),  gfni_mulp_bcst(s2, km, 10)),
                gfni_xor3(gfni_mulp_bcst(s3, km, 11), gfni_mulp_bcst(s4, km, 12), gfni_mulp(Y, kl2)),
                _mm512_xor_si512(y04, y3));
            const __m512i v2 = gfni_xor3(u2, gfni_mulp(W, kl2), _mm512_xor_si512(s04, s3));
            if constexpr (kS == 4u) _mm512_storeu_si512(o4 + ih, _mm512_xor_si512(u2, diag_th)); else gfni_store_or_xor64<(4u < kS)>(o4 + ih, u2);
            if constexpr (kS == 5u) _mm512_storeu_si512(o5 + ih, _mm512_xor_si512(v2, diag_th)); else _mm512_storeu_si512(o5 + ih, v2);
        }
    }
}

} // namespace

/*
 * Single-read L2-strip (16 KiB) + 128 B fused MDS+Twist Flat64-R6 10+6 encoder:
 *   - Reads each data shard byte strictly ONCE per stripe (1.0x vs 2.0x),
 *   - Keeps active 4 KiB pages at 21 << 64 Zen 5 L1-DTLB entries (0 L1-DTLB misses),
 *   - Keeps all 36 parity strips (576 KiB <= 1 MiB) inside Zen 5 private L2,
 *   - Eliminates ws->l1_p copies and 52 indirect function calls per tile (+0 B workspace RAM).
 */
LYNX_NOINLINE void clay_r6_flat64_enc10_strip_avx512_gfni(
    const uint8_t* const* data_shards,
    uint8_t* const*       parity_shards,
    uint32_t              alpha_comp,
    std::size_t           base_off,
    std::size_t           L_a,
    std::size_t           b0,
    std::size_t           b1,
    uint8_t               a0) noexcept {
    constexpr std::size_t kL2StripBytes = 16384u;

    alignas(64) const uint64_t km_tbl[13] = {
        lynx_internal::kGf8Tables.mul_mat_11d[129u],
        lynx_internal::kGf8Tables.mul_mat_11d[175u],
        lynx_internal::kGf8Tables.mul_mat_11d[210u],
        lynx_internal::kGf8Tables.mul_mat_11d[254u],
        lynx_internal::kGf8Tables.mul_mat_11d[3u],
        lynx_internal::kGf8Tables.mul_mat_11d[98u],
        lynx_internal::kGf8Tables.mul_mat_11d[6u],
        lynx_internal::kGf8Tables.mul_mat_11d[223u],
        lynx_internal::kGf8Tables.mul_mat_11d[5u],
        lynx_internal::kGf8Tables.mul_mat_11d[76u],
        lynx_internal::kGf8Tables.mul_mat_11d[85u],
        lynx_internal::kGf8Tables.mul_mat_11d[160u],
        lynx_internal::kGf8Tables.mul_mat_11d[7u],
    };

    for (std::size_t strip_off = b0; strip_off < b1; strip_off += kL2StripBytes) {
        const std::size_t strip_blk =
            (b1 - strip_off < kL2StripBytes) ? (b1 - strip_off) : kL2StripBytes;
        for (uint32_t s = 0u; s < alpha_comp; ++s) {
            const std::size_t d_off = base_off + static_cast<std::size_t>(s) * L_a + strip_off;
            uint8_t* const p_s_base = parity_shards[s] + base_off + strip_off;

            const uint8_t* d_in[10] = {
                data_shards[0] + d_off, data_shards[1] + d_off,
                data_shards[2] + d_off, data_shards[3] + d_off,
                data_shards[4] + d_off, data_shards[5] + d_off,
                data_shards[6] + d_off, data_shards[7] + d_off,
                data_shards[8] + d_off, data_shards[9] + d_off
            };
            uint8_t* p_mds[6] = {
                parity_shards[0] + d_off, parity_shards[1] + d_off,
                parity_shards[2] + d_off, parity_shards[3] + d_off,
                parity_shards[4] + d_off, parity_shards[5] + d_off
            };
            uint8_t* p_tw[6];
            for (uint32_t t = 0u; t < alpha_comp; ++t) {
                p_tw[t] = p_s_base + static_cast<std::size_t>(t) * L_a;
            }

            if (alpha_comp == 6u) {
                switch (s) {
                    case 0u: gfni_flat64_enc10_plane_ct<6u, 0u>(d_in, p_mds, p_tw, km_tbl, a0, strip_blk); break;
                    case 1u: gfni_flat64_enc10_plane_ct<6u, 1u>(d_in, p_mds, p_tw, km_tbl, a0, strip_blk); break;
                    case 2u: gfni_flat64_enc10_plane_ct<6u, 2u>(d_in, p_mds, p_tw, km_tbl, a0, strip_blk); break;
                    case 3u: gfni_flat64_enc10_plane_ct<6u, 3u>(d_in, p_mds, p_tw, km_tbl, a0, strip_blk); break;
                    case 4u: gfni_flat64_enc10_plane_ct<6u, 4u>(d_in, p_mds, p_tw, km_tbl, a0, strip_blk); break;
                    default: gfni_flat64_enc10_plane_ct<6u, 5u>(d_in, p_mds, p_tw, km_tbl, a0, strip_blk); break;
                }
            } else {
                switch (s) {
                    case 0u: gfni_flat64_enc10_plane_ct<4u, 0u>(d_in, p_mds, p_tw, km_tbl, a0, strip_blk); break;
                    case 1u: gfni_flat64_enc10_plane_ct<4u, 1u>(d_in, p_mds, p_tw, km_tbl, a0, strip_blk); break;
                    case 2u: gfni_flat64_enc10_plane_ct<4u, 2u>(d_in, p_mds, p_tw, km_tbl, a0, strip_blk); break;
                    default: gfni_flat64_enc10_plane_ct<4u, 3u>(d_in, p_mds, p_tw, km_tbl, a0, strip_blk); break;
                }
            }
        }
    }
}

} // namespace lynx_clay_r6

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
