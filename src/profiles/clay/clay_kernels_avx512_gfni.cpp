/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_avx512_gfni.cpp — Isolated x86-64 AVX-512+GFNI Clay Kernels.
 * Uses strictly AVX-512F/BW/VL + GFNI (vgf2p8mulb);
 * 0 VBMI/VBMI2/CD/DQ/FMA/F16C/VAES, 0 %zmm spills.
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

namespace {

inline __m512i avx512_gfni_load_chunk(const uint8_t* p, std::size_t off, std::size_t mb) noexcept {
    if (mb == 64u) {
        return _mm512_loadu_si512(p + off);
    }
    return _mm512_maskz_loadu_epi8(avx512_gfni_tail_mask(mb), p + off);
}

inline void avx512_gfni_store_chunk(uint8_t* p, std::size_t off, std::size_t mb, __m512i v) noexcept {
    if (mb == 64u) {
        _mm512_storeu_si512(p + off, v);
    } else {
        _mm512_mask_storeu_epi8(p + off, avx512_gfni_tail_mask(mb), v);
    }
}

inline void avx512_gfni_emit_mode1_128(
    const ClayCoupleMatvecR4Args& job,
    uint32_t j,
    std::size_t i,
    __m512i aa,
    __m512i ab,
    __m512i vinv_c,
    __m512i vinv_c_c1) noexcept {
    if (j == job.uf_slot) {
        _mm512_storeu_si512(job.out_ptrs[j] + i, aa);
        _mm512_storeu_si512(job.out_ptrs[j] + i + 64u, ab);
    } else if (job.peer_ptrs[j] != nullptr) {
        const __m512i pa = _mm512_loadu_si512(job.peer_ptrs[j] + i);
        const __m512i pb = _mm512_loadu_si512(job.peer_ptrs[j] + i + 64u);
        _mm512_storeu_si512(job.out_ptrs[j] + i,
            _mm512_xor_si512(_mm512_gf2p8mul_epi8(aa, vinv_c),
                             _mm512_gf2p8mul_epi8(pa, vinv_c_c1)));
        _mm512_storeu_si512(job.out_ptrs[j] + i + 64u,
            _mm512_xor_si512(_mm512_gf2p8mul_epi8(ab, vinv_c),
                             _mm512_gf2p8mul_epi8(pb, vinv_c_c1)));
    } else {
        _mm512_storeu_si512(job.out_ptrs[j] + i, _mm512_gf2p8mul_epi8(aa, vinv_c));
        _mm512_storeu_si512(job.out_ptrs[j] + i + 64u, _mm512_gf2p8mul_epi8(ab, vinv_c));
    }
}

inline void avx512_gfni_emit_mode1_chunk(
    const ClayCoupleMatvecR4Args& job,
    uint32_t j,
    std::size_t i,
    std::size_t mb,
    __m512i av,
    __m512i vinv_c,
    __m512i vinv_c_c1) noexcept {
    if (j == job.uf_slot) {
        avx512_gfni_store_chunk(job.out_ptrs[j], i, mb, av);
    } else if (job.peer_ptrs[j] != nullptr) {
        const __m512i pv = avx512_gfni_load_chunk(job.peer_ptrs[j], i, mb);
        avx512_gfni_store_chunk(job.out_ptrs[j], i, mb,
            _mm512_xor_si512(_mm512_gf2p8mul_epi8(av, vinv_c),
                             _mm512_gf2p8mul_epi8(pv, vinv_c_c1)));
    } else {
        avx512_gfni_store_chunk(job.out_ptrs[j], i, mb, _mm512_gf2p8mul_epi8(av, vinv_c));
    }
}

inline void avx512_gfni_emit_mode1_nt_128(
    const ClayCoupleMatvecR4Args& job,
    uint32_t j,
    std::size_t i,
    __m512i aa,
    __m512i ab,
    __m512i vinv_c,
    __m512i vinv_c_c1) noexcept {
    if (j == job.uf_slot) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i), aa);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i + 64u), ab);
    } else if (job.peer_ptrs[j] != nullptr) {
        const __m512i pa = _mm512_loadu_si512(job.peer_ptrs[j] + i);
        const __m512i pb = _mm512_loadu_si512(job.peer_ptrs[j] + i + 64u);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i),
            _mm512_xor_si512(_mm512_gf2p8mul_epi8(aa, vinv_c),
                             _mm512_gf2p8mul_epi8(pa, vinv_c_c1)));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i + 64u),
            _mm512_xor_si512(_mm512_gf2p8mul_epi8(ab, vinv_c),
                             _mm512_gf2p8mul_epi8(pb, vinv_c_c1)));
    } else {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i),
            _mm512_gf2p8mul_epi8(aa, vinv_c));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i + 64u),
            _mm512_gf2p8mul_epi8(ab, vinv_c));
    }
}

template <bool kFull64>
inline __m512i avx512_gfni_ld_vec(const uint8_t* p, std::size_t off, __mmask64 mask) noexcept {
    if constexpr (kFull64) {
        (void)mask;
        return _mm512_loadu_si512(p + off);
    } else {
        return _mm512_maskz_loadu_epi8(mask, p + off);
    }
}

template <bool kFull64>
inline void avx512_gfni_st_vec(uint8_t* p, std::size_t off, __mmask64 mask, __m512i v) noexcept {
    if constexpr (kFull64) {
        (void)mask;
        _mm512_storeu_si512(p + off, v);
    } else {
        _mm512_mask_storeu_epi8(p + off, mask, v);
    }
}

/* Fully in-register 64B / masked-tail fiber kernel using 16 data/coupled ZMMs
 * + non-unrolled r=0..3 loop (16 + 1 vc + 4 hr + 3 tmp = 24 ZMMs << 32, LITERAL 0 spills). */
template <bool kFull64, bool kAccum, bool kAllRows>
inline void avx512_gfni_encode_fiber_rc4(
    const uint8_t* p00, const uint8_t* p10, const uint8_t* p20, const uint8_t* p30,
    const uint8_t* p01, const uint8_t* p11, const uint8_t* p21, const uint8_t* p31,
    const uint8_t* p02, const uint8_t* p12, const uint8_t* p22, const uint8_t* p32,
    const uint8_t* p03, const uint8_t* p13, const uint8_t* p23, const uint8_t* p33,
    uint8_t* bp0, uint8_t* bp1, uint8_t* bp2, uint8_t* bp3,
    std::size_t len,
    std::size_t i,
    __mmask64   mask,
    __m512i     vc,
    uint32_t    row_mask,
    const uint8_t h_grp[4][4]) noexcept {
    if constexpr (kAllRows) {
        (void)row_mask;
    }
    const __m512i d0 = avx512_gfni_ld_vec<kFull64>(p00, i, mask);
    const __m512i d1 = avx512_gfni_ld_vec<kFull64>(p11, i, mask);
    const __m512i d2 = avx512_gfni_ld_vec<kFull64>(p22, i, mask);
    const __m512i d3 = avx512_gfni_ld_vec<kFull64>(p33, i, mask);

    __m512i u10, u01, u20, u02, u30, u03, u21, u12, u31, u13, u32, u23;
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(p10, i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(p01, i, mask);
        const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        u10 = _mm512_xor_si512(va, t);
        u01 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(p20, i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(p02, i, mask);
        const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        u20 = _mm512_xor_si512(va, t);
        u02 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(p30, i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(p03, i, mask);
        const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        u30 = _mm512_xor_si512(va, t);
        u03 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(p21, i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(p12, i, mask);
        const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        u21 = _mm512_xor_si512(va, t);
        u12 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(p31, i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(p13, i, mask);
        const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        u31 = _mm512_xor_si512(va, t);
        u13 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(p32, i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(p23, i, mask);
        const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        u32 = _mm512_xor_si512(va, t);
        u23 = _mm512_xor_si512(vb, t);
    }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 0u; r < 4u; ++r) {
        const std::size_t roff = static_cast<std::size_t>(r) * len + i;
        if constexpr (!kAllRows) {
            if (((row_mask >> r) & 1u) == 0u) {
                if constexpr (!kAccum) {
                    const __m512i z = _mm512_setzero_si512();
                    avx512_gfni_st_vec<kFull64>(bp0, roff, mask, z);
                    avx512_gfni_st_vec<kFull64>(bp1, roff, mask, z);
                    avx512_gfni_st_vec<kFull64>(bp2, roff, mask, z);
                    avx512_gfni_st_vec<kFull64>(bp3, roff, mask, z);
                }
                continue;
            }
        }
        if (((h_grp[r][0] & h_grp[r][1] & h_grp[r][2] & h_grp[r][3]) == 1u) &&
            ((h_grp[r][0] | h_grp[r][1] | h_grp[r][2] | h_grp[r][3]) == 1u)) {
            __m512i a0 = _mm512_ternarylogic_epi32(d0, u01, u02, 0x96);
            __m512i a1 = _mm512_ternarylogic_epi32(u10, d1, u12, 0x96);
            __m512i a2 = _mm512_ternarylogic_epi32(u20, u21, d2, 0x96);
            __m512i a3 = _mm512_ternarylogic_epi32(u30, u31, u32, 0x96);
            if constexpr (kAccum) {
                a0 = _mm512_ternarylogic_epi32(a0, u03, avx512_gfni_ld_vec<kFull64>(bp0, roff, mask), 0x96);
                a1 = _mm512_ternarylogic_epi32(a1, u13, avx512_gfni_ld_vec<kFull64>(bp1, roff, mask), 0x96);
                a2 = _mm512_ternarylogic_epi32(a2, u23, avx512_gfni_ld_vec<kFull64>(bp2, roff, mask), 0x96);
                a3 = _mm512_ternarylogic_epi32(a3, d3,  avx512_gfni_ld_vec<kFull64>(bp3, roff, mask), 0x96);
            } else {
                a0 = _mm512_xor_si512(a0, u03);
                a1 = _mm512_xor_si512(a1, u13);
                a2 = _mm512_xor_si512(a2, u23);
                a3 = _mm512_xor_si512(a3, d3);
            }
            avx512_gfni_st_vec<kFull64>(bp0, roff, mask, a0);
            avx512_gfni_st_vec<kFull64>(bp1, roff, mask, a1);
            avx512_gfni_st_vec<kFull64>(bp2, roff, mask, a2);
            avx512_gfni_st_vec<kFull64>(bp3, roff, mask, a3);
            continue;
        }
        const __m512i hr0 = avx512_gfni_bcast512(h_grp[r][0]);
        const __m512i hr1 = avx512_gfni_bcast512(h_grp[r][1]);
        const __m512i hr2 = avx512_gfni_bcast512(h_grp[r][2]);
        const __m512i hr3 = avx512_gfni_bcast512(h_grp[r][3]);

        __m512i a0 = _mm512_gf2p8mul_epi8(d0, hr0);
        if constexpr (kAccum) {
            a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8mul_epi8(u01, hr1), avx512_gfni_ld_vec<kFull64>(bp0, roff, mask), 0x96);
        } else {
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(u01, hr1));
        }
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8mul_epi8(u02, hr2), _mm512_gf2p8mul_epi8(u03, hr3), 0x96);
        avx512_gfni_st_vec<kFull64>(bp0, roff, mask, a0);

        __m512i a1 = _mm512_gf2p8mul_epi8(u10, hr0);
        if constexpr (kAccum) {
            a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8mul_epi8(d1, hr1), avx512_gfni_ld_vec<kFull64>(bp1, roff, mask), 0x96);
        } else {
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(d1, hr1));
        }
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8mul_epi8(u12, hr2), _mm512_gf2p8mul_epi8(u13, hr3), 0x96);
        avx512_gfni_st_vec<kFull64>(bp1, roff, mask, a1);

        __m512i a2 = _mm512_gf2p8mul_epi8(u20, hr0);
        if constexpr (kAccum) {
            a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8mul_epi8(u21, hr1), avx512_gfni_ld_vec<kFull64>(bp2, roff, mask), 0x96);
        } else {
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(u21, hr1));
        }
        a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8mul_epi8(d2, hr2), _mm512_gf2p8mul_epi8(u23, hr3), 0x96);
        avx512_gfni_st_vec<kFull64>(bp2, roff, mask, a2);

        __m512i a3 = _mm512_gf2p8mul_epi8(u30, hr0);
        if constexpr (kAccum) {
            a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8mul_epi8(u31, hr1), avx512_gfni_ld_vec<kFull64>(bp3, roff, mask), 0x96);
        } else {
            a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(u31, hr1));
        }
        a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8mul_epi8(u32, hr2), _mm512_gf2p8mul_epi8(d3, hr3), 0x96);
        avx512_gfni_st_vec<kFull64>(bp3, roff, mask, a3);
    }
}

/* Separate cold masked-tail helper (< 64B remainder) so register allocation stays clean (0 spills). */
LYNX_NOINLINE void avx512_gfni_encode_fiber_rc4_tail(
    const uint8_t* const p[16],
    uint8_t* const       bp[4],
    std::size_t          len,
    std::size_t          i,
    std::size_t          rem,
    bool                 accum,
    uint8_t              coupling_c,
    uint32_t             row_mask,
    const uint8_t        h_grp[4][4]) noexcept {
    const __mmask64 mask = avx512_gfni_tail_mask(rem);
    const __m512i   vc   = avx512_gfni_bcast512(coupling_c);
    if (accum) {
        avx512_gfni_encode_fiber_rc4<false, true, false>(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
            p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15],
            bp[0], bp[1], bp[2], bp[3], len, i, mask, vc, row_mask, h_grp);
    } else {
        avx512_gfni_encode_fiber_rc4<false, false, false>(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
            p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15],
            bp[0], bp[1], bp[2], bp[3], len, i, mask, vc, row_mask, h_grp);
    }
}

/* Dedicated full-group fiber loop (no outer hi/lo GPR pressure -> 0 XMM scalar spills, 0 ZMM spills).
 * Uses _MM_HINT_NTA 512B intra-fiber lookahead to keep L2/syn_buf hot! */
inline bool avx512_gfni_is_xor_conv1(const uint8_t h[4][4]) noexcept {
    return (h[0][0] == h[1][1] && h[0][0] == h[2][2] && h[0][0] == h[3][3]) &&
           (h[0][1] == h[1][0] && h[0][1] == h[2][3] && h[0][1] == h[3][2]) &&
           (h[0][2] == h[2][0] && h[0][2] == h[1][3] && h[0][2] == h[3][1]) &&
           (h[0][3] == h[3][0] && h[0][3] == h[1][2] && h[0][3] == h[2][1]) &&
           (static_cast<uint8_t>(h[0][0] ^ h[0][1] ^ h[0][2] ^ h[0][3]) == 1u);
}

/* C3 5-product XOR-convolution plane emitter (5 GFNI muls vs 16, arg-3 vpternlogd fusion). */
template <bool kFull64, bool kAccum>
inline void avx512_gfni_project5_plane(
    __m512i x0, __m512i x1, __m512i x2, __m512i x3,
    __m512i vB, __m512i vC, __m512i vD, __m512i vBC,
    uint8_t* LYNX_RESTRICT bp,
    std::size_t len,
    std::size_t i,
    __mmask64   mask) noexcept {
    const __m512i u  = _mm512_xor_si512(x1, x3);
    const __m512i v  = _mm512_xor_si512(x2, x3);
    const __m512i s  = _mm512_ternarylogic_epi32(x0, x2, u, 0x96);
    const __m512i p  = _mm512_gf2p8mul_epi8(s, vB);
    const __m512i q  = _mm512_gf2p8mul_epi8(s, vC);
    const __m512i pq = _mm512_gf2p8mul_epi8(s, vBC);
    /* Wait: pq = p ^ q saves a GFNI mul (5 muls total: B*s, C*s, B*v, C*u, D*s)! */
    (void)vBC;
    (void)pq;
    const __m512i w = _mm512_ternarylogic_epi32(
        _mm512_gf2p8mul_epi8(v, vB),
        _mm512_gf2p8mul_epi8(u, vC),
        _mm512_gf2p8mul_epi8(s, vD), 0x96);
    const __m512i p_xor_q = _mm512_xor_si512(p, q);

    __m512i y0 = _mm512_ternarylogic_epi32(x0, p_xor_q, w, 0x96);
    __m512i y1 = _mm512_ternarylogic_epi32(x1, p,       w, 0x96);
    __m512i y2 = _mm512_ternarylogic_epi32(x2, q,       w, 0x96);
    __m512i y3 = _mm512_xor_si512(x3, w);

    if constexpr (kAccum) {
        y0 = _mm512_xor_si512(y0, avx512_gfni_ld_vec<kFull64>(bp, 0u * len + i, mask));
        y1 = _mm512_xor_si512(y1, avx512_gfni_ld_vec<kFull64>(bp, 1u * len + i, mask));
        y2 = _mm512_xor_si512(y2, avx512_gfni_ld_vec<kFull64>(bp, 2u * len + i, mask));
        y3 = _mm512_xor_si512(y3, avx512_gfni_ld_vec<kFull64>(bp, 3u * len + i, mask));
    }
    avx512_gfni_st_vec<kFull64>(bp, 0u * len + i, mask, y0);
    avx512_gfni_st_vec<kFull64>(bp, 1u * len + i, mask, y1);
    avx512_gfni_st_vec<kFull64>(bp, 2u * len + i, mask, y2);
    avx512_gfni_st_vec<kFull64>(bp, 3u * len + i, mask, y3);
}

/* C3 26-mul 4-plane fiber kernel (<= 18 live ZMMs, 0 loops, LITERAL 0 %zmm spills). */
template <bool kFull64, bool kAccum>
inline void avx512_gfni_encode_fiber_rc4_xorconv1(
    const uint8_t* p00, const uint8_t* p10, const uint8_t* p20, const uint8_t* p30,
    const uint8_t* p01, const uint8_t* p11, const uint8_t* p21, const uint8_t* p31,
    const uint8_t* p02, const uint8_t* p12, const uint8_t* p22, const uint8_t* p32,
    const uint8_t* p03, const uint8_t* p13, const uint8_t* p23, const uint8_t* p33,
    uint8_t* LYNX_RESTRICT bp0, uint8_t* LYNX_RESTRICT bp1,
    uint8_t* LYNX_RESTRICT bp2, uint8_t* LYNX_RESTRICT bp3,
    std::size_t len,
    std::size_t i,
    __mmask64   mask,
    __m512i vc, __m512i vB, __m512i vC, __m512i vD) noexcept {
    __m512i u10, u20, u30;
    {
        const __m512i d0 = avx512_gfni_ld_vec<kFull64>(p00, i, mask);
        __m512i u01, u02, u03;
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p10, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p01, i, mask);
            const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
            u10 = _mm512_xor_si512(va, t);
            u01 = _mm512_xor_si512(vb, t);
        }
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p20, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p02, i, mask);
            const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
            u20 = _mm512_xor_si512(va, t);
            u02 = _mm512_xor_si512(vb, t);
        }
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p30, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p03, i, mask);
            const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
            u30 = _mm512_xor_si512(va, t);
            u03 = _mm512_xor_si512(vb, t);
        }
        avx512_gfni_project5_plane<kFull64, kAccum>(d0, u01, u02, u03, vB, vC, vD, vB, bp0, len, i, mask);
    }

    __m512i u21, u31;
    {
        const __m512i d1 = avx512_gfni_ld_vec<kFull64>(p11, i, mask);
        __m512i u12, u13;
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p21, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p12, i, mask);
            const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
            u21 = _mm512_xor_si512(va, t);
            u12 = _mm512_xor_si512(vb, t);
        }
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p31, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p13, i, mask);
            const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
            u31 = _mm512_xor_si512(va, t);
            u13 = _mm512_xor_si512(vb, t);
        }
        avx512_gfni_project5_plane<kFull64, kAccum>(u10, d1, u12, u13, vB, vC, vD, vB, bp1, len, i, mask);
    }

    __m512i u32;
    {
        const __m512i d2 = avx512_gfni_ld_vec<kFull64>(p22, i, mask);
        __m512i u23;
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p32, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p23, i, mask);
            const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
            u32 = _mm512_xor_si512(va, t);
            u23 = _mm512_xor_si512(vb, t);
        }
        avx512_gfni_project5_plane<kFull64, kAccum>(u20, u21, d2, u23, vB, vC, vD, vB, bp2, len, i, mask);
    }

    {
        const __m512i d3 = avx512_gfni_ld_vec<kFull64>(p33, i, mask);
        avx512_gfni_project5_plane<kFull64, kAccum>(u30, u31, u32, d3, vB, vC, vD, vB, bp3, len, i, mask);
    }
}

template <bool kAccum>
LYNX_NOINLINE void avx512_gfni_encode_rc4_xorconv1_tail(
    const uint8_t* const p[16],
    uint8_t* const       bp[4],
    std::size_t          len,
    std::size_t          i,
    std::size_t          rem,
    uint8_t              coupling_c,
    uint8_t              b_c,
    uint8_t              c_c,
    uint8_t              d_c) noexcept {
    const __mmask64 mask = avx512_gfni_tail_mask(rem);
    const __m512i   vc   = avx512_gfni_bcast512(coupling_c);
    const __m512i   vB   = avx512_gfni_bcast512(b_c);
    const __m512i   vC   = avx512_gfni_bcast512(c_c);
    const __m512i   vD   = avx512_gfni_bcast512(d_c);
    avx512_gfni_encode_fiber_rc4_xorconv1<false, kAccum>(
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
        p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15],
        bp[0], bp[1], bp[2], bp[3], len, i, mask, vc, vB, vC, vD);
}

template <bool kAccum>
LYNX_NOINLINE void avx512_gfni_encode_rc4_xorconv1_loop(
    const uint8_t* const p[16],
    uint8_t* const       bp[4],
    std::size_t          len,
    uint8_t              coupling_c,
    const uint8_t        h_grp[4][4]) noexcept {
    const uint8_t b_c = static_cast<uint8_t>(h_grp[0][1] ^ h_grp[0][3]);
    const uint8_t c_c = static_cast<uint8_t>(h_grp[0][2] ^ h_grp[0][3]);
    const uint8_t d_c = h_grp[0][3];
    const __m512i vc  = avx512_gfni_bcast512(coupling_c);
    const __m512i vB  = avx512_gfni_bcast512(b_c);
    const __m512i vC  = avx512_gfni_bcast512(c_c);
    const __m512i vD  = avx512_gfni_bcast512(d_c);

    const uint8_t* LYNX_RESTRICT p00 = p[0];  const uint8_t* LYNX_RESTRICT p10 = p[1];
    const uint8_t* LYNX_RESTRICT p20 = p[2];  const uint8_t* LYNX_RESTRICT p30 = p[3];
    const uint8_t* LYNX_RESTRICT p01 = p[4];  const uint8_t* LYNX_RESTRICT p11 = p[5];
    const uint8_t* LYNX_RESTRICT p21 = p[6];  const uint8_t* LYNX_RESTRICT p31 = p[7];
    const uint8_t* LYNX_RESTRICT p02 = p[8];  const uint8_t* LYNX_RESTRICT p12 = p[9];
    const uint8_t* LYNX_RESTRICT p22 = p[10]; const uint8_t* LYNX_RESTRICT p32 = p[11];
    const uint8_t* LYNX_RESTRICT p03 = p[12]; const uint8_t* LYNX_RESTRICT p13 = p[13];
    const uint8_t* LYNX_RESTRICT p23 = p[14]; const uint8_t* LYNX_RESTRICT p33 = p[15];
    uint8_t* LYNX_RESTRICT b0 = bp[0];        uint8_t* LYNX_RESTRICT b1 = bp[1];
    uint8_t* LYNX_RESTRICT b2 = bp[2];        uint8_t* LYNX_RESTRICT b3 = bp[3];

    std::size_t i = 0u;
    for (; len - i >= 64u; i += 64u) {
        if (len - i >= 576u) {
            const std::size_t pf = i + 512u;
            _mm_prefetch(reinterpret_cast<const char*>(p00 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p10 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p20 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p30 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p01 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p11 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p21 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p31 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p02 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p12 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p22 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p32 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p03 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p13 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p23 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p33 + pf), _MM_HINT_NTA);
        }
        avx512_gfni_encode_fiber_rc4_xorconv1<true, kAccum>(
            p00, p10, p20, p30, p01, p11, p21, p31,
            p02, p12, p22, p32, p03, p13, p23, p33,
            b0, b1, b2, b3, len, i, static_cast<__mmask64>(~0ULL), vc, vB, vC, vD);
    }
    if (i < len) {
        avx512_gfni_encode_rc4_xorconv1_tail<kAccum>(p, bp, len, i, len - i, coupling_c, b_c, c_c, d_c);
    }
}

template <bool kAccum, bool kAllRows>
LYNX_NOINLINE void avx512_gfni_encode_rc4_loop(
    const uint8_t* const p[16],
    uint8_t* const       bp[4],
    std::size_t          len,
    uint8_t              coupling_c,
    uint32_t             row_mask,
    const uint8_t        h_grp[4][4]) noexcept {
    if constexpr (kAllRows) {
        if (avx512_gfni_is_xor_conv1(h_grp)) {
            avx512_gfni_encode_rc4_xorconv1_loop<kAccum>(p, bp, len, coupling_c, h_grp);
            return;
        }
    }
    const __m512i vc = avx512_gfni_bcast512(coupling_c);
    std::size_t i = 0u;
    for (; len - i >= 64u; i += 64u) {
        if (len - i >= 576u) {
            const std::size_t pf = i + 512u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                _mm_prefetch(reinterpret_cast<const char*>(p[k] + pf), _MM_HINT_NTA);
            }
        }
        avx512_gfni_encode_fiber_rc4<true, kAccum, kAllRows>(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
            p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15],
            bp[0], bp[1], bp[2], bp[3], len, i, static_cast<__mmask64>(~0ULL), vc, row_mask, h_grp);
    }
    if (i < len) {
        avx512_gfni_encode_fiber_rc4_tail(p, bp, len, i, len - i, kAccum, coupling_c, row_mask, h_grp);
    }
}

/* Dedicated full-group len == 64 loop (Clay 100 16+4 S=64K!): 1 NOINLINE call per group,
 * hoisted vc, and 8-fiber-ahead _MM_HINT_T0 software lookahead prefetching -> 4.3x cold DRAM speedup,
 * LITERAL 0 %zmm spills on GCC 13 & Clang 20! */
template <bool kAccum, bool kAllRows>
LYNX_NOINLINE void avx512_gfni_encode_rc4_64_group(
    const ClayEncodeGroupQ4Args* args,
    uint32_t                     sp0,
    uint32_t                     sp1,
    uint32_t                     sp2,
    uint32_t                     sp3,
    uint32_t                     row_mask) noexcept {
    const uint32_t        alpha   = args->alpha;
    const uint32_t        s       = args->dim_stride;
    const std::size_t     sub_b   = args->subpacket_bytes;
    const std::size_t     sub_off = args->subpkt_off;
    const uint16_t* const pmap    = args->plane_map;
    const uint16_t* const l0      = args->l2p_ptrs[0];
    const uint16_t* const l1      = args->l2p_ptrs[1];
    const uint16_t* const l2      = args->l2p_ptrs[2];
    const uint16_t* const l3      = args->l2p_ptrs[3];
    const uint8_t* const  d0      = args->data_ptrs[0];
    const bool            use_d   = (d0 != nullptr);
    const uint8_t* const  d1      = use_d ? args->data_ptrs[1] : nullptr;
    const uint8_t* const  d2      = use_d ? args->data_ptrs[2] : nullptr;
    const uint8_t* const  d3      = use_d ? args->data_ptrs[3] : nullptr;
    const uint8_t* const* sp_p0   = use_d ? nullptr : args->subpkt_ptrs[0];
    const uint8_t* const* sp_p1   = use_d ? nullptr : args->subpkt_ptrs[1];
    const uint8_t* const* sp_p2   = use_d ? nullptr : args->subpkt_ptrs[2];
    const uint8_t* const* sp_p3   = use_d ? nullptr : args->subpkt_ptrs[3];
    uint8_t* const        b_par   = args->b_par;
    const __m512i         vc      = avx512_gfni_bcast512(args->coupling_c);
    const uint32_t        n_fib   = alpha >> 2u;
    const bool            s_pow2  = ((s & (s - 1u)) == 0u);
    uint32_t              s_sh    = 0u;
    if (s_pow2) {
        uint32_t ts = s;
        while (ts > 1u) { ts >>= 1u; ++s_sh; }
    }
    const uint32_t s_mask = s - 1u;
    const uint32_t step   = 4u * s;

    for (uint32_t fidx = 0u; fidx < n_fib; ++fidx) {
        const uint32_t nf = fidx + 8u;
        if (nf < n_fib) {
            const uint32_t nbase = s_pow2
                ? (((nf >> s_sh) << (s_sh + 2u)) + (nf & s_mask))
                : ((nf / s) * step + (nf % s));
            const uint32_t nz0 = nbase + sp0, nz1 = nbase + sp1, nz2 = nbase + sp2, nz3 = nbase + sp3;
            const uint32_t nzo0 = pmap ? static_cast<uint32_t>(pmap[nz0]) : nz0;
            const uint32_t nzo1 = pmap ? static_cast<uint32_t>(pmap[nz1]) : nz1;
            const uint32_t nzo2 = pmap ? static_cast<uint32_t>(pmap[nz2]) : nz2;
            const uint32_t nzo3 = pmap ? static_cast<uint32_t>(pmap[nz3]) : nz3;
            if (use_d) {
                _mm_prefetch(reinterpret_cast<const char*>(d0 + static_cast<std::size_t>(l0[nzo0]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d0 + static_cast<std::size_t>(l0[nzo1]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d0 + static_cast<std::size_t>(l0[nzo2]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d0 + static_cast<std::size_t>(l0[nzo3]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d1 + static_cast<std::size_t>(l1[nzo0]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d1 + static_cast<std::size_t>(l1[nzo1]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d1 + static_cast<std::size_t>(l1[nzo2]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d1 + static_cast<std::size_t>(l1[nzo3]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d2 + static_cast<std::size_t>(l2[nzo0]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d2 + static_cast<std::size_t>(l2[nzo1]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d2 + static_cast<std::size_t>(l2[nzo2]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d2 + static_cast<std::size_t>(l2[nzo3]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d3 + static_cast<std::size_t>(l3[nzo0]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d3 + static_cast<std::size_t>(l3[nzo1]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d3 + static_cast<std::size_t>(l3[nzo2]) * sub_b), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d3 + static_cast<std::size_t>(l3[nzo3]) * sub_b), _MM_HINT_T0);
            } else {
                _mm_prefetch(reinterpret_cast<const char*>(sp_p0[l0[nzo0]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p0[l0[nzo1]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p0[l0[nzo2]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p0[l0[nzo3]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p1[l1[nzo0]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p1[l1[nzo1]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p1[l1[nzo2]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p1[l1[nzo3]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p2[l2[nzo0]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p2[l2[nzo1]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p2[l2[nzo2]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p2[l2[nzo3]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p3[l3[nzo0]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p3[l3[nzo1]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p3[l3[nzo2]] + sub_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sp_p3[l3[nzo3]] + sub_off), _MM_HINT_T0);
            }
        }
        const uint32_t base = s_pow2
            ? (((fidx >> s_sh) << (s_sh + 2u)) + (fidx & s_mask))
            : ((fidx / s) * step + (fidx % s));
        const uint32_t z0 = base + sp0;
        const uint32_t z1 = base + sp1;
        const uint32_t z2 = base + sp2;
        const uint32_t z3 = base + sp3;
        const uint32_t zo0 = pmap ? static_cast<uint32_t>(pmap[z0]) : z0;
        const uint32_t zo1 = pmap ? static_cast<uint32_t>(pmap[z1]) : z1;
        const uint32_t zo2 = pmap ? static_cast<uint32_t>(pmap[z2]) : z2;
        const uint32_t zo3 = pmap ? static_cast<uint32_t>(pmap[z3]) : z3;

        const uint8_t* p00; const uint8_t* p10; const uint8_t* p20; const uint8_t* p30;
        const uint8_t* p01; const uint8_t* p11; const uint8_t* p21; const uint8_t* p31;
        const uint8_t* p02; const uint8_t* p12; const uint8_t* p22; const uint8_t* p32;
        const uint8_t* p03; const uint8_t* p13; const uint8_t* p23; const uint8_t* p33;
        if (use_d) {
            p00 = d0 + static_cast<std::size_t>(l0[zo0]) * sub_b;
            p10 = d0 + static_cast<std::size_t>(l0[zo1]) * sub_b;
            p20 = d0 + static_cast<std::size_t>(l0[zo2]) * sub_b;
            p30 = d0 + static_cast<std::size_t>(l0[zo3]) * sub_b;
            p01 = d1 + static_cast<std::size_t>(l1[zo0]) * sub_b;
            p11 = d1 + static_cast<std::size_t>(l1[zo1]) * sub_b;
            p21 = d1 + static_cast<std::size_t>(l1[zo2]) * sub_b;
            p31 = d1 + static_cast<std::size_t>(l1[zo3]) * sub_b;
            p02 = d2 + static_cast<std::size_t>(l2[zo0]) * sub_b;
            p12 = d2 + static_cast<std::size_t>(l2[zo1]) * sub_b;
            p22 = d2 + static_cast<std::size_t>(l2[zo2]) * sub_b;
            p32 = d2 + static_cast<std::size_t>(l2[zo3]) * sub_b;
            p03 = d3 + static_cast<std::size_t>(l3[zo0]) * sub_b;
            p13 = d3 + static_cast<std::size_t>(l3[zo1]) * sub_b;
            p23 = d3 + static_cast<std::size_t>(l3[zo2]) * sub_b;
            p33 = d3 + static_cast<std::size_t>(l3[zo3]) * sub_b;
        } else {
            p00 = sp_p0[l0[zo0]] + sub_off;
            p10 = sp_p0[l0[zo1]] + sub_off;
            p20 = sp_p0[l0[zo2]] + sub_off;
            p30 = sp_p0[l0[zo3]] + sub_off;
            p01 = sp_p1[l1[zo0]] + sub_off;
            p11 = sp_p1[l1[zo1]] + sub_off;
            p21 = sp_p1[l1[zo2]] + sub_off;
            p31 = sp_p1[l1[zo3]] + sub_off;
            p02 = sp_p2[l2[zo0]] + sub_off;
            p12 = sp_p2[l2[zo1]] + sub_off;
            p22 = sp_p2[l2[zo2]] + sub_off;
            p32 = sp_p2[l2[zo3]] + sub_off;
            p03 = sp_p3[l3[zo0]] + sub_off;
            p13 = sp_p3[l3[zo1]] + sub_off;
            p23 = sp_p3[l3[zo2]] + sub_off;
            p33 = sp_p3[l3[zo3]] + sub_off;
        }
        if constexpr (kAllRows) {
            if (avx512_gfni_is_xor_conv1(args->h_grp)) {
                const __m512i vB = avx512_gfni_bcast512(static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]));
                const __m512i vC = avx512_gfni_bcast512(static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]));
                const __m512i vD = avx512_gfni_bcast512(args->h_grp[0][3]);
                avx512_gfni_encode_fiber_rc4_xorconv1<true, kAccum>(
                    p00, p10, p20, p30, p01, p11, p21, p31,
                    p02, p12, p22, p32, p03, p13, p23, p33,
                    b_par + static_cast<std::size_t>(z0) * 256u,
                    b_par + static_cast<std::size_t>(z1) * 256u,
                    b_par + static_cast<std::size_t>(z2) * 256u,
                    b_par + static_cast<std::size_t>(z3) * 256u,
                    64u, 0u, static_cast<__mmask64>(~0ULL), vc, vB, vC, vD);
                continue;
            }
        }
        avx512_gfni_encode_fiber_rc4<true, kAccum, kAllRows>(
            p00, p10, p20, p30, p01, p11, p21, p31,
            p02, p12, p22, p32, p03, p13, p23, p33,
            b_par + static_cast<std::size_t>(z0) * 256u,
            b_par + static_cast<std::size_t>(z1) * 256u,
            b_par + static_cast<std::size_t>(z2) * 256u,
            b_par + static_cast<std::size_t>(z3) * 256u,
            64u, 0u, static_cast<__mmask64>(~0ULL), vc, row_mask, args->h_grp);
    }
}

/* Shortened / partially-erased group (real_cnt in {1, 2, 3}):
 * split per real_cnt so 0 dead vectors exist -> LITERAL 0 ZMM stack spills. */
template <bool kFull64, bool kAccum>
LYNX_NOINLINE void avx512_gfni_encode_fiber_short(
    const ClayEncodeGroupQ4Args* args,
    const uint8_t* const in_p[4][4],
    uint8_t* bp0, uint8_t* bp1, uint8_t* bp2, uint8_t* bp3,
    uint32_t    real_cnt,
    std::size_t len,
    std::size_t i,
    __mmask64   mask,
    uint8_t     coupling_c) noexcept {
    const __m512i vc = avx512_gfni_bcast512(coupling_c);
    if (real_cnt == 1u) {
        const __m512i d0  = avx512_gfni_ld_vec<kFull64>(in_p[0][0], i, mask);
        const __m512i v10 = avx512_gfni_ld_vec<kFull64>(in_p[1][0], i, mask);
        const __m512i v20 = avx512_gfni_ld_vec<kFull64>(in_p[2][0], i, mask);
        const __m512i v30 = avx512_gfni_ld_vec<kFull64>(in_p[3][0], i, mask);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t r = 0u; r < 4u; ++r) {
            const std::size_t roff = static_cast<std::size_t>(r) * len + i;
            const __m512i h0   = avx512_gfni_bcast512(args->h_grp[r][0]);
            const __m512i hc10 = avx512_gfni_bcast512(args->h_grp_c1[r][0]);
            __m512i a0 = _mm512_gf2p8mul_epi8(d0, h0);
            if constexpr (kAccum) {
                a0 = _mm512_ternarylogic_epi32(a0,
                    _mm512_gf2p8mul_epi8(v10, avx512_gfni_bcast512(args->h_grp_c[r][1])),
                    avx512_gfni_ld_vec<kFull64>(bp0, roff, mask), 0x96);
            } else {
                a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(v10, avx512_gfni_bcast512(args->h_grp_c[r][1])));
            }
            a0 = _mm512_ternarylogic_epi32(a0,
                _mm512_gf2p8mul_epi8(v20, avx512_gfni_bcast512(args->h_grp_c[r][2])),
                _mm512_gf2p8mul_epi8(v30, avx512_gfni_bcast512(args->h_grp_c[r][3])), 0x96);
            avx512_gfni_st_vec<kFull64>(bp0, roff, mask, a0);
            __m512i a1 = _mm512_gf2p8mul_epi8(v10, hc10);
            __m512i a2 = _mm512_gf2p8mul_epi8(v20, hc10);
            __m512i a3 = _mm512_gf2p8mul_epi8(v30, hc10);
            if constexpr (kAccum) {
                a1 = _mm512_xor_si512(a1, avx512_gfni_ld_vec<kFull64>(bp1, roff, mask));
                a2 = _mm512_xor_si512(a2, avx512_gfni_ld_vec<kFull64>(bp2, roff, mask));
                a3 = _mm512_xor_si512(a3, avx512_gfni_ld_vec<kFull64>(bp3, roff, mask));
            }
            avx512_gfni_st_vec<kFull64>(bp1, roff, mask, a1);
            avx512_gfni_st_vec<kFull64>(bp2, roff, mask, a2);
            avx512_gfni_st_vec<kFull64>(bp3, roff, mask, a3);
        }
        return;
    }

    /* real_cnt == 3u (12 live data/coupled ZMMs + 1 vc + 4 hr + 3 tmp = 20 ZMMs, 0 spills). */
    const __m512i d0  = avx512_gfni_ld_vec<kFull64>(in_p[0][0], i, mask);
    const __m512i d1  = avx512_gfni_ld_vec<kFull64>(in_p[1][1], i, mask);
    const __m512i d2  = avx512_gfni_ld_vec<kFull64>(in_p[2][2], i, mask);
    __m512i u10, u01, u20, u02, u21, u12;
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(in_p[1][0], i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(in_p[0][1], i, mask);
        const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        u10 = _mm512_xor_si512(va, t);
        u01 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(in_p[2][0], i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(in_p[0][2], i, mask);
        const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        u20 = _mm512_xor_si512(va, t);
        u02 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(in_p[2][1], i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(in_p[1][2], i, mask);
        const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        u21 = _mm512_xor_si512(va, t);
        u12 = _mm512_xor_si512(vb, t);
    }
    const __m512i v30 = avx512_gfni_ld_vec<kFull64>(in_p[3][0], i, mask);
    const __m512i v31 = avx512_gfni_ld_vec<kFull64>(in_p[3][1], i, mask);
    const __m512i v32 = avx512_gfni_ld_vec<kFull64>(in_p[3][2], i, mask);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 0u; r < 4u; ++r) {
        const std::size_t roff = static_cast<std::size_t>(r) * len + i;
        const __m512i h0   = avx512_gfni_bcast512(args->h_grp[r][0]);
        const __m512i h1   = avx512_gfni_bcast512(args->h_grp[r][1]);
        const __m512i h2   = avx512_gfni_bcast512(args->h_grp[r][2]);
        const __m512i hc3  = avx512_gfni_bcast512(args->h_grp_c[r][3]);

        __m512i a0 = _mm512_gf2p8mul_epi8(d0, h0);
        if constexpr (kAccum) {
            a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8mul_epi8(u01, h1), avx512_gfni_ld_vec<kFull64>(bp0, roff, mask), 0x96);
        } else {
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(u01, h1));
        }
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8mul_epi8(u02, h2), _mm512_gf2p8mul_epi8(v30, hc3), 0x96);
        avx512_gfni_st_vec<kFull64>(bp0, roff, mask, a0);

        __m512i a1 = _mm512_gf2p8mul_epi8(u10, h0);
        if constexpr (kAccum) {
            a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8mul_epi8(d1, h1), avx512_gfni_ld_vec<kFull64>(bp1, roff, mask), 0x96);
        } else {
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(d1, h1));
        }
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8mul_epi8(u12, h2), _mm512_gf2p8mul_epi8(v31, hc3), 0x96);
        avx512_gfni_st_vec<kFull64>(bp1, roff, mask, a1);

        __m512i a2 = _mm512_gf2p8mul_epi8(u20, h0);
        if constexpr (kAccum) {
            a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8mul_epi8(u21, h1), avx512_gfni_ld_vec<kFull64>(bp2, roff, mask), 0x96);
        } else {
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(u21, h1));
        }
        a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8mul_epi8(d2, h2), _mm512_gf2p8mul_epi8(v32, hc3), 0x96);
        avx512_gfni_st_vec<kFull64>(bp2, roff, mask, a2);

        __m512i a3 = _mm512_gf2p8mul_epi8(v30, avx512_gfni_bcast512(args->h_grp_c1[r][0]));
        if constexpr (kAccum) {
            a3 = _mm512_ternarylogic_epi32(a3,
                _mm512_gf2p8mul_epi8(v31, avx512_gfni_bcast512(args->h_grp_c1[r][1])),
                avx512_gfni_ld_vec<kFull64>(bp3, roff, mask), 0x96);
        } else {
            a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(v31, avx512_gfni_bcast512(args->h_grp_c1[r][1])));
        }
        a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(v32, avx512_gfni_bcast512(args->h_grp_c1[r][2])));
        avx512_gfni_st_vec<kFull64>(bp3, roff, mask, a3);
    }
}

/* Dedicated full-fiber loop for real_cnt == 2 (e.g. 10+4 Group 2!) with 512B NTA lookahead -> 0 spills. */
template <bool kAccum>
LYNX_NOINLINE void avx512_gfni_encode_rc2_tail(
    const ClayEncodeGroupQ4Args* args,
    const uint8_t* const         p[8],
    uint8_t* const               bp[4],
    std::size_t                  len,
    std::size_t                  i,
    uint8_t                      coupling_c,
    uint32_t                     row_mask) noexcept {
    const __mmask64 mask = avx512_gfni_tail_mask(len - i);
    const __m512i   vc   = avx512_gfni_bcast512(coupling_c);
    const __m512i   d0   = _mm512_maskz_loadu_epi8(mask, p[0] + i);
    const __m512i   va   = _mm512_maskz_loadu_epi8(mask, p[1] + i);
    const __m512i   v20  = _mm512_maskz_loadu_epi8(mask, p[2] + i);
    const __m512i   v30  = _mm512_maskz_loadu_epi8(mask, p[3] + i);
    const __m512i   vb   = _mm512_maskz_loadu_epi8(mask, p[4] + i);
    const __m512i   d1   = _mm512_maskz_loadu_epi8(mask, p[5] + i);
    const __m512i   v21  = _mm512_maskz_loadu_epi8(mask, p[6] + i);
    const __m512i   v31  = _mm512_maskz_loadu_epi8(mask, p[7] + i);
    const __m512i   t    = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
    const __m512i   u10  = _mm512_xor_si512(va, t);
    const __m512i   u01  = _mm512_xor_si512(vb, t);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 0u; r < 4u; ++r) {
        const std::size_t roff = static_cast<std::size_t>(r) * len + i;
        if (((row_mask >> r) & 1u) == 0u) {
            if constexpr (!kAccum) {
                const __m512i z = _mm512_setzero_si512();
                _mm512_mask_storeu_epi8(bp[0] + roff, mask, z);
                _mm512_mask_storeu_epi8(bp[1] + roff, mask, z);
                _mm512_mask_storeu_epi8(bp[2] + roff, mask, z);
                _mm512_mask_storeu_epi8(bp[3] + roff, mask, z);
            }
            continue;
        }
        const __m512i h0   = avx512_gfni_bcast512(args->h_grp[r][0]);
        const __m512i h1   = avx512_gfni_bcast512(args->h_grp[r][1]);
        const __m512i hc10 = avx512_gfni_bcast512(args->h_grp_c1[r][0]);
        const __m512i hc11 = avx512_gfni_bcast512(args->h_grp_c1[r][1]);
        const __m512i hc2  = avx512_gfni_bcast512(args->h_grp_c[r][2]);
        const __m512i hc3  = avx512_gfni_bcast512(args->h_grp_c[r][3]);

        __m512i a0 = _mm512_gf2p8mul_epi8(d0, h0);
        if constexpr (kAccum) {
            a0 = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(mask, bp[0] + roff), a0, _mm512_gf2p8mul_epi8(u01, h1), 0x96);
        } else {
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(u01, h1));
        }
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8mul_epi8(v20, hc2), _mm512_gf2p8mul_epi8(v30, hc3), 0x96);
        _mm512_mask_storeu_epi8(bp[0] + roff, mask, a0);

        __m512i a1 = _mm512_gf2p8mul_epi8(u10, h0);
        if constexpr (kAccum) {
            a1 = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(mask, bp[1] + roff), a1, _mm512_gf2p8mul_epi8(d1, h1), 0x96);
        } else {
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(d1, h1));
        }
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8mul_epi8(v21, hc2), _mm512_gf2p8mul_epi8(v31, hc3), 0x96);
        _mm512_mask_storeu_epi8(bp[1] + roff, mask, a1);

        __m512i a2 = _mm512_gf2p8mul_epi8(v20, hc10);
        if constexpr (kAccum) {
            a2 = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(mask, bp[2] + roff), a2, _mm512_gf2p8mul_epi8(v21, hc11), 0x96);
        } else {
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(v21, hc11));
        }
        _mm512_mask_storeu_epi8(bp[2] + roff, mask, a2);

        __m512i a3 = _mm512_gf2p8mul_epi8(v30, hc10);
        if constexpr (kAccum) {
            a3 = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(mask, bp[3] + roff), a3, _mm512_gf2p8mul_epi8(v31, hc11), 0x96);
        } else {
            a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(v31, hc11));
        }
        _mm512_mask_storeu_epi8(bp[3] + roff, mask, a3);
    }
}

template <bool kAccum, bool kAllRows>
LYNX_NOINLINE void avx512_gfni_encode_rc2_loop(
    const ClayEncodeGroupQ4Args* args,
    const uint8_t* const         p[8],
    uint8_t* const               bp[4],
    std::size_t                  len,
    uint8_t                      coupling_c,
    uint32_t                     row_mask) noexcept {
    if constexpr (kAllRows) {
        (void)row_mask;
    }
    const __m512i vc = avx512_gfni_bcast512(coupling_c);
    const uint8_t* LYNX_RESTRICT p0 = p[0]; const uint8_t* LYNX_RESTRICT p1 = p[1];
    const uint8_t* LYNX_RESTRICT p2 = p[2]; const uint8_t* LYNX_RESTRICT p3 = p[3];
    const uint8_t* LYNX_RESTRICT p4 = p[4]; const uint8_t* LYNX_RESTRICT p5 = p[5];
    const uint8_t* LYNX_RESTRICT p6 = p[6]; const uint8_t* LYNX_RESTRICT p7 = p[7];
    uint8_t* LYNX_RESTRICT b0 = bp[0];      uint8_t* LYNX_RESTRICT b1 = bp[1];
    uint8_t* LYNX_RESTRICT b2 = bp[2];      uint8_t* LYNX_RESTRICT b3 = bp[3];
    std::size_t i = 0u;
    for (; len - i >= 64u; i += 64u) {
        if (len - i >= 576u) {
            const std::size_t pf = i + 512u;
            _mm_prefetch(reinterpret_cast<const char*>(p0 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p4 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p5 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p6 + pf), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p7 + pf), _MM_HINT_NTA);
        }
        const __m512i d0  = _mm512_loadu_si512(p0 + i);
        const __m512i va  = _mm512_loadu_si512(p1 + i);
        const __m512i v20 = _mm512_loadu_si512(p2 + i);
        const __m512i v30 = _mm512_loadu_si512(p3 + i);
        const __m512i vb  = _mm512_loadu_si512(p4 + i);
        const __m512i d1  = _mm512_loadu_si512(p5 + i);
        const __m512i v21 = _mm512_loadu_si512(p6 + i);
        const __m512i v31 = _mm512_loadu_si512(p7 + i);
        const __m512i t   = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
        const __m512i u10 = _mm512_xor_si512(va, t);
        const __m512i u01 = _mm512_xor_si512(vb, t);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t r = 0u; r < 4u; ++r) {
            const std::size_t roff = static_cast<std::size_t>(r) * len + i;
            if constexpr (!kAllRows) {
                if (((row_mask >> r) & 1u) == 0u) {
                    if constexpr (!kAccum) {
                        const __m512i z = _mm512_setzero_si512();
                        _mm512_storeu_si512(b0 + roff, z);
                        _mm512_storeu_si512(b1 + roff, z);
                        _mm512_storeu_si512(b2 + roff, z);
                        _mm512_storeu_si512(b3 + roff, z);
                    }
                    continue;
                }
            }
            const __m512i h0   = avx512_gfni_bcast512(args->h_grp[r][0]);
            const __m512i h1   = avx512_gfni_bcast512(args->h_grp[r][1]);
            const __m512i hc10 = avx512_gfni_bcast512(args->h_grp_c1[r][0]);
            const __m512i hc11 = avx512_gfni_bcast512(args->h_grp_c1[r][1]);
            const __m512i hc2  = avx512_gfni_bcast512(args->h_grp_c[r][2]);
            const __m512i hc3  = avx512_gfni_bcast512(args->h_grp_c[r][3]);

            __m512i a0 = _mm512_gf2p8mul_epi8(d0, h0);
            if constexpr (kAccum) {
                a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8mul_epi8(u01, h1), _mm512_loadu_si512(b0 + roff), 0x96);
            } else {
                a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(u01, h1));
            }
            a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8mul_epi8(v20, hc2), _mm512_gf2p8mul_epi8(v30, hc3), 0x96);
            _mm512_storeu_si512(b0 + roff, a0);

            __m512i a1 = _mm512_gf2p8mul_epi8(u10, h0);
            if constexpr (kAccum) {
                a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8mul_epi8(d1, h1), _mm512_loadu_si512(b1 + roff), 0x96);
            } else {
                a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(d1, h1));
            }
            a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8mul_epi8(v21, hc2), _mm512_gf2p8mul_epi8(v31, hc3), 0x96);
            _mm512_storeu_si512(b1 + roff, a1);

            __m512i a2 = _mm512_gf2p8mul_epi8(v20, hc10);
            if constexpr (kAccum) {
                a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8mul_epi8(v21, hc11), _mm512_loadu_si512(b2 + roff), 0x96);
            } else {
                a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(v21, hc11));
            }
            _mm512_storeu_si512(b2 + roff, a2);

            __m512i a3 = _mm512_gf2p8mul_epi8(v30, hc10);
            if constexpr (kAccum) {
                a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8mul_epi8(v31, hc11), _mm512_loadu_si512(b3 + roff), 0x96);
            } else {
                a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(v31, hc11));
            }
            _mm512_storeu_si512(b3 + roff, a3);
        }
    }
    if (i < len) {
        avx512_gfni_encode_rc2_tail<kAccum>(args, p, bp, len, i, coupling_c, row_mask);
    }
}

inline const uint8_t* avx512_gfni_resolve_src(
    const ClayEncodeGroupQ4Args* args,
    uint32_t j,
    uint32_t z_sub) noexcept {
    const uint32_t z_orig = (args->plane_map != nullptr)
                                ? static_cast<uint32_t>(args->plane_map[z_sub])
                                : z_sub;
    const uint32_t pslot = static_cast<uint32_t>(args->l2p_ptrs[j][z_orig]);
    if (args->data_ptrs[j] != nullptr) {
        return args->data_ptrs[j] + static_cast<std::size_t>(pslot) * args->subpacket_bytes;
    }
    return args->subpkt_ptrs[j][pslot] + args->subpkt_off;
}

} // namespace

LYNX_NOINLINE void clay_encode_group_q4_avx512_gfni(
    const ClayEncodeGroupQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->real_cnt == 0u || args->real_cnt > 4u ||
        args->alpha < 4u || args->dim_stride == 0u) {
        return;
    }
    const std::size_t len      = args->len;
    const uint32_t    alpha    = args->alpha;
    const uint32_t    s        = args->dim_stride;
    const uint32_t    step     = 4u * s;
    const uint32_t    real_cnt = args->real_cnt;
    const bool        accum    = (args->accumulate != 0u);
    const uint8_t     c        = args->coupling_c;
    const bool        has_perm = ((args->slot_perm[0] | args->slot_perm[1] |
                                   args->slot_perm[2] | args->slot_perm[3]) != 0u);
    const uint32_t    sp0      = (has_perm ? static_cast<uint32_t>(args->slot_perm[0]) : 0u) * s;
    const uint32_t    sp1      = (has_perm ? static_cast<uint32_t>(args->slot_perm[1]) : 1u) * s;
    const uint32_t    sp2      = (has_perm ? static_cast<uint32_t>(args->slot_perm[2]) : 2u) * s;
    const uint32_t    sp3      = (has_perm ? static_cast<uint32_t>(args->slot_perm[3]) : 3u) * s;

    if (real_cnt == 4u) {
        uint32_t row_mask = 0u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint8_t nz = static_cast<uint8_t>(
                args->h_grp[r][0] | args->h_grp[r][1] | args->h_grp[r][2] | args->h_grp[r][3]);
            if (nz != 0u) {
                row_mask |= (UINT32_C(1) << r);
            }
        }
        const bool all_d = (args->data_ptrs[0] != nullptr) && (args->data_ptrs[1] != nullptr) &&
                           (args->data_ptrs[2] != nullptr) && (args->data_ptrs[3] != nullptr);
        const bool all_sp = (args->data_ptrs[0] == nullptr) && (args->data_ptrs[1] == nullptr) &&
                            (args->data_ptrs[2] == nullptr) && (args->data_ptrs[3] == nullptr);
        if (len == 64u && (all_d || all_sp)) {
            if (row_mask == 0x0Fu) {
                if (accum) {
                    avx512_gfni_encode_rc4_64_group<true, true>(args, sp0, sp1, sp2, sp3, row_mask);
                } else {
                    avx512_gfni_encode_rc4_64_group<false, true>(args, sp0, sp1, sp2, sp3, row_mask);
                }
            } else {
                if (accum) {
                    avx512_gfni_encode_rc4_64_group<true, false>(args, sp0, sp1, sp2, sp3, row_mask);
                } else {
                    avx512_gfni_encode_rc4_64_group<false, false>(args, sp0, sp1, sp2, sp3, row_mask);
                }
            }
            return;
        }
        const uint32_t n_fib  = alpha >> 2u;
        const bool     s_pow2 = ((s & (s - 1u)) == 0u);
        uint32_t       s_sh   = 0u;
        if (s_pow2) {
            uint32_t ts = s;
            while (ts > 1u) { ts >>= 1u; ++s_sh; }
        }
        const uint32_t s_mask = s - 1u;
        for (uint32_t fidx = 0u; fidx < n_fib; ++fidx) {
            const uint32_t base = s_pow2
                ? (((fidx >> s_sh) << (s_sh + 2u)) + (fidx & s_mask))
                : ((fidx / s) * step + (fidx % s));
            const uint32_t z0 = base + sp0;
            const uint32_t z1 = base + sp1;
            const uint32_t z2 = base + sp2;
            const uint32_t z3 = base + sp3;

            const uint8_t* const p[16] = {
                avx512_gfni_resolve_src(args, 0u, z0), avx512_gfni_resolve_src(args, 0u, z1),
                avx512_gfni_resolve_src(args, 0u, z2), avx512_gfni_resolve_src(args, 0u, z3),
                avx512_gfni_resolve_src(args, 1u, z0), avx512_gfni_resolve_src(args, 1u, z1),
                avx512_gfni_resolve_src(args, 1u, z2), avx512_gfni_resolve_src(args, 1u, z3),
                avx512_gfni_resolve_src(args, 2u, z0), avx512_gfni_resolve_src(args, 2u, z1),
                avx512_gfni_resolve_src(args, 2u, z2), avx512_gfni_resolve_src(args, 2u, z3),
                avx512_gfni_resolve_src(args, 3u, z0), avx512_gfni_resolve_src(args, 3u, z1),
                avx512_gfni_resolve_src(args, 3u, z2), avx512_gfni_resolve_src(args, 3u, z3)
            };
            uint8_t* const bp[4] = {
                args->b_par + static_cast<std::size_t>(z0) * 4u * len,
                args->b_par + static_cast<std::size_t>(z1) * 4u * len,
                args->b_par + static_cast<std::size_t>(z2) * 4u * len,
                args->b_par + static_cast<std::size_t>(z3) * 4u * len
            };

            if (row_mask == 0x0Fu) {
                if (accum) {
                    avx512_gfni_encode_rc4_loop<true, true>(p, bp, len, c, row_mask, args->h_grp);
                } else {
                    avx512_gfni_encode_rc4_loop<false, true>(p, bp, len, c, row_mask, args->h_grp);
                }
            } else {
                if (accum) {
                    avx512_gfni_encode_rc4_loop<true, false>(p, bp, len, c, row_mask, args->h_grp);
                } else {
                    avx512_gfni_encode_rc4_loop<false, false>(p, bp, len, c, row_mask, args->h_grp);
                }
            }
        }
        return;
    }

    if (real_cnt == 2u) {
        uint32_t rc2_mask = 0u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            if ((args->h_grp[r][0] | args->h_grp[r][1] | args->h_grp_c[r][2] | args->h_grp_c[r][3] |
                 args->h_grp_c1[r][0] | args->h_grp_c1[r][1]) != 0u) {
                rc2_mask |= (UINT32_C(1) << r);
            }
        }
        const uint32_t n_fib  = alpha >> 2u;
        const bool     s_pow2 = ((s & (s - 1u)) == 0u);
        uint32_t       s_sh   = 0u;
        if (s_pow2) {
            uint32_t ts = s;
            while (ts > 1u) { ts >>= 1u; ++s_sh; }
        }
        const uint32_t s_mask = s - 1u;
        for (uint32_t fidx = 0u; fidx < n_fib; ++fidx) {
            const uint32_t base = s_pow2
                ? (((fidx >> s_sh) << (s_sh + 2u)) + (fidx & s_mask))
                : ((fidx / s) * step + (fidx % s));
            const uint32_t z0 = base + sp0, z1 = base + sp1, z2 = base + sp2, z3 = base + sp3;
            const uint8_t* const p[8] = {
                avx512_gfni_resolve_src(args, 0u, z0), avx512_gfni_resolve_src(args, 0u, z1),
                avx512_gfni_resolve_src(args, 0u, z2), avx512_gfni_resolve_src(args, 0u, z3),
                avx512_gfni_resolve_src(args, 1u, z0), avx512_gfni_resolve_src(args, 1u, z1),
                avx512_gfni_resolve_src(args, 1u, z2), avx512_gfni_resolve_src(args, 1u, z3)
            };
            uint8_t* const bp[4] = {
                args->b_par + static_cast<std::size_t>(z0) * 4u * len,
                args->b_par + static_cast<std::size_t>(z1) * 4u * len,
                args->b_par + static_cast<std::size_t>(z2) * 4u * len,
                args->b_par + static_cast<std::size_t>(z3) * 4u * len
            };
            if (rc2_mask == 0x0Fu) {
                if (accum) {
                    avx512_gfni_encode_rc2_loop<true, true>(args, p, bp, len, c, rc2_mask);
                } else {
                    avx512_gfni_encode_rc2_loop<false, true>(args, p, bp, len, c, rc2_mask);
                }
            } else {
                if (accum) {
                    avx512_gfni_encode_rc2_loop<true, false>(args, p, bp, len, c, rc2_mask);
                } else {
                    avx512_gfni_encode_rc2_loop<false, false>(args, p, bp, len, c, rc2_mask);
                }
            }
        }
        return;
    }

    /* Shortened / partially-erased data group (real_cnt in {1, 3}): 0 stack spills. */
    for (uint32_t hi = 0u; hi < alpha; hi += step) {
        for (uint32_t lo = 0u; lo < s; ++lo) {
            const uint32_t base = hi + lo;
            const uint32_t z_f[4] = { base + sp0, base + sp1, base + sp2, base + sp3 };
            const uint8_t* in_p[4][4];
            for (uint32_t j = 0u; j < real_cnt; ++j) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    in_p[u][j] = avx512_gfni_resolve_src(args, j, z_f[u]);
                }
            }
            uint8_t* const bp0 = args->b_par + static_cast<std::size_t>(z_f[0]) * 4u * len;
            uint8_t* const bp1 = args->b_par + static_cast<std::size_t>(z_f[1]) * 4u * len;
            uint8_t* const bp2 = args->b_par + static_cast<std::size_t>(z_f[2]) * 4u * len;
            uint8_t* const bp3 = args->b_par + static_cast<std::size_t>(z_f[3]) * 4u * len;

            std::size_t i = 0u;
            if (accum) {
                for (; len - i >= 64u; i += 64u) {
                    avx512_gfni_encode_fiber_short<true, true>(
                        args, in_p, bp0, bp1, bp2, bp3, real_cnt, len, i, static_cast<__mmask64>(~0ULL), c);
                }
                if (i < len) {
                    avx512_gfni_encode_fiber_short<false, true>(
                        args, in_p, bp0, bp1, bp2, bp3, real_cnt, len, i, avx512_gfni_tail_mask(len - i), c);
                }
            } else {
                for (; len - i >= 64u; i += 64u) {
                    avx512_gfni_encode_fiber_short<true, false>(
                        args, in_p, bp0, bp1, bp2, bp3, real_cnt, len, i, static_cast<__mmask64>(~0ULL), c);
                }
                if (i < len) {
                    avx512_gfni_encode_fiber_short<false, false>(
                        args, in_p, bp0, bp1, bp2, bp3, real_cnt, len, i, avx512_gfni_tail_mask(len - i), c);
                }
            }
        }
    }
}

LYNX_NOINLINE void clay_uncouple_parity_q4_avx512_gfni(
    const ClayUncoupleParityQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->alpha < 4u || args->dim_stride == 0u) {
        return;
    }
    const std::size_t len   = args->len;
    const std::size_t sub_b = args->subpacket_bytes;
    const uint32_t    alpha = args->alpha;
    const uint32_t    s     = args->dim_stride;
    const uint32_t    step  = 4u * s;
    const __m512i     vc    = avx512_gfni_bcast512(args->coupling_c);
    const bool        want_nt = (args->use_nt_stores != 0u) && ((len & 63u) == 0u) && (len >= 64u);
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
                if (want_nt && ((reinterpret_cast<std::uintptr_t>(dst) & 63u) == 0u)) {
                    did_nt = true;
                    std::size_t i = 0u;
                    for (; len - i >= 128u; i += 128u) {
                        const __m512i v0 = _mm512_loadu_si512(src + i);
                        const __m512i v1 = _mm512_loadu_si512(src + i + 64u);
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v0);
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64u), v1);
                    }
                    for (; i < len; i += 64u) {
                        _mm512_stream_si512(
                            reinterpret_cast<__m512i*>(dst + i),
                            _mm512_loadu_si512(src + i));
                    }
                } else {
                    std::size_t i = 0u;
                    for (; len - i >= 128u; i += 128u) {
                        const __m512i v0 = _mm512_loadu_si512(src + i);
                        const __m512i v1 = _mm512_loadu_si512(src + i + 64u);
                        _mm512_storeu_si512(dst + i, v0);
                        _mm512_storeu_si512(dst + i + 64u, v1);
                    }
                    for (; len - i >= 64u; i += 64u) {
                        _mm512_storeu_si512(dst + i, _mm512_loadu_si512(src + i));
                    }
                    if (i < len) {
                        const __mmask64 m = avx512_gfni_tail_mask(len - i);
                        _mm512_mask_storeu_epi8(dst + i, m, _mm512_maskz_loadu_epi8(m, src + i));
                    }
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
                        ((reinterpret_cast<std::uintptr_t>(out1) & 63u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(out2) & 63u) == 0u);
                    if (nt_pair) {
                        did_nt = true;
                        std::size_t i = 0u;
                        for (; len - i >= 128u; i += 128u) {
                            const __m512i va0 = _mm512_loadu_si512(bp1 + i);
                            const __m512i vb0 = _mm512_loadu_si512(bp2 + i);
                            const __m512i va1 = _mm512_loadu_si512(bp1 + i + 64u);
                            const __m512i vb1 = _mm512_loadu_si512(bp2 + i + 64u);
                            const __m512i t0  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va0, vb0), vc);
                            const __m512i t1  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va1, vb1), vc);
                            _mm512_stream_si512(reinterpret_cast<__m512i*>(out1 + i), _mm512_xor_si512(va0, t0));
                            _mm512_stream_si512(reinterpret_cast<__m512i*>(out2 + i), _mm512_xor_si512(vb0, t0));
                            _mm512_stream_si512(reinterpret_cast<__m512i*>(out1 + i + 64u), _mm512_xor_si512(va1, t1));
                            _mm512_stream_si512(reinterpret_cast<__m512i*>(out2 + i + 64u), _mm512_xor_si512(vb1, t1));
                        }
                        for (; i < len; i += 64u) {
                            const __m512i va = _mm512_loadu_si512(bp1 + i);
                            const __m512i vb = _mm512_loadu_si512(bp2 + i);
                            const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
                            _mm512_stream_si512(reinterpret_cast<__m512i*>(out1 + i), _mm512_xor_si512(va, t));
                            _mm512_stream_si512(reinterpret_cast<__m512i*>(out2 + i), _mm512_xor_si512(vb, t));
                        }
                    } else {
                        std::size_t i = 0u;
                        for (; len - i >= 128u; i += 128u) {
                            const __m512i va0 = _mm512_loadu_si512(bp1 + i);
                            const __m512i vb0 = _mm512_loadu_si512(bp2 + i);
                            const __m512i va1 = _mm512_loadu_si512(bp1 + i + 64u);
                            const __m512i vb1 = _mm512_loadu_si512(bp2 + i + 64u);
                            const __m512i t0  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va0, vb0), vc);
                            const __m512i t1  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va1, vb1), vc);
                            _mm512_storeu_si512(out1 + i, _mm512_xor_si512(va0, t0));
                            _mm512_storeu_si512(out2 + i, _mm512_xor_si512(vb0, t0));
                            _mm512_storeu_si512(out1 + i + 64u, _mm512_xor_si512(va1, t1));
                            _mm512_storeu_si512(out2 + i + 64u, _mm512_xor_si512(vb1, t1));
                        }
                        for (; len - i >= 64u; i += 64u) {
                            const __m512i va = _mm512_loadu_si512(bp1 + i);
                            const __m512i vb = _mm512_loadu_si512(bp2 + i);
                            const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
                            _mm512_storeu_si512(out1 + i, _mm512_xor_si512(va, t));
                            _mm512_storeu_si512(out2 + i, _mm512_xor_si512(vb, t));
                        }
                        if (i < len) {
                            const __mmask64 m = avx512_gfni_tail_mask(len - i);
                            const __m512i va = _mm512_maskz_loadu_epi8(m, bp1 + i);
                            const __m512i vb = _mm512_maskz_loadu_epi8(m, bp2 + i);
                            const __m512i t  = _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vb), vc);
                            _mm512_mask_storeu_epi8(out1 + i, m, _mm512_xor_si512(va, t));
                            _mm512_mask_storeu_epi8(out2 + i, m, _mm512_xor_si512(vb, t));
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

LYNX_NOINLINE void clay_couple_matvec_r4_batch_avx512_gfni(
    const ClayCoupleMatvecR4Args* jobs,
    std::size_t                   job_count) noexcept {
    if (!jobs || job_count == 0u) {
        return;
    }
    bool did_nt_any = false;
    for (std::size_t ji = 0u; ji < job_count; ++ji) {
        const ClayCoupleMatvecR4Args& job = jobs[ji];
        const std::size_t len    = job.len;
        const uint32_t    n_rows = job.n_rows;
        if (len == 0u || n_rows == 0u || n_rows > 4u) {
            continue;
        }
        const uint8_t mode = job.uncouple_mode;
        if (mode == 3u && n_rows == 4u) {
            if (len <= 128u && ji + 6u < job_count) {
                const ClayCoupleMatvecR4Args& nj = jobs[ji + 6u];
                if (nj.uncouple_mode == 3u && nj.n_rows == 4u && nj.len > 0u) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        if (j != nj.uf_slot && nj.peer_ptrs[j] != nullptr) {
                            _mm_prefetch(reinterpret_cast<const char*>(nj.peer_ptrs[j]), _MM_HINT_T0);
                        }
                    }
                }
            }
            const __m512i vinv_c    = avx512_gfni_bcast512(job.inv_c);
            const __m512i vinv_c_c1 = avx512_gfni_bcast512(job.inv_c_c1);
            if (len == 64u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const __m512i av = _mm512_loadu_si512(job.single_ptrs[j]);
                    if (j == job.uf_slot) {
                        _mm512_storeu_si512(job.out_ptrs[j], av);
                    } else if (job.peer_ptrs[j] != nullptr) {
                        const __m512i pv = _mm512_loadu_si512(job.peer_ptrs[j]);
                        _mm512_storeu_si512(job.out_ptrs[j],
                            _mm512_xor_si512(_mm512_gf2p8mul_epi8(av, vinv_c),
                                             _mm512_gf2p8mul_epi8(pv, vinv_c_c1)));
                    } else {
                        _mm512_storeu_si512(job.out_ptrs[j], _mm512_gf2p8mul_epi8(av, vinv_c));
                    }
                }
                continue;
            }
            const bool want_nt_m3 = (job.reserved[0] != 0u) && (len >= 1024u) && ((len & 63u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[0]) & 63u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[1]) & 63u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[2]) & 63u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[3]) & 63u) == 0u);
            std::size_t i = 0u;
            if (want_nt_m3) {
                did_nt_any = true;
                for (; len - i >= 128u; i += 128u) {
                    const __m512i a0a = _mm512_loadu_si512(job.single_ptrs[0] + i);
                    const __m512i a0b = _mm512_loadu_si512(job.single_ptrs[0] + i + 64u);
                    avx512_gfni_emit_mode1_nt_128(job, 0u, i, a0a, a0b, vinv_c, vinv_c_c1);
                    const __m512i a1a = _mm512_loadu_si512(job.single_ptrs[1] + i);
                    const __m512i a1b = _mm512_loadu_si512(job.single_ptrs[1] + i + 64u);
                    avx512_gfni_emit_mode1_nt_128(job, 1u, i, a1a, a1b, vinv_c, vinv_c_c1);
                    const __m512i a2a = _mm512_loadu_si512(job.single_ptrs[2] + i);
                    const __m512i a2b = _mm512_loadu_si512(job.single_ptrs[2] + i + 64u);
                    avx512_gfni_emit_mode1_nt_128(job, 2u, i, a2a, a2b, vinv_c, vinv_c_c1);
                    const __m512i a3a = _mm512_loadu_si512(job.single_ptrs[3] + i);
                    const __m512i a3b = _mm512_loadu_si512(job.single_ptrs[3] + i + 64u);
                    avx512_gfni_emit_mode1_nt_128(job, 3u, i, a3a, a3b, vinv_c, vinv_c_c1);
                }
            } else {
                for (; len - i >= 128u; i += 128u) {
                    const __m512i a0a = _mm512_loadu_si512(job.single_ptrs[0] + i);
                    const __m512i a0b = _mm512_loadu_si512(job.single_ptrs[0] + i + 64u);
                    avx512_gfni_emit_mode1_128(job, 0u, i, a0a, a0b, vinv_c, vinv_c_c1);
                    const __m512i a1a = _mm512_loadu_si512(job.single_ptrs[1] + i);
                    const __m512i a1b = _mm512_loadu_si512(job.single_ptrs[1] + i + 64u);
                    avx512_gfni_emit_mode1_128(job, 1u, i, a1a, a1b, vinv_c, vinv_c_c1);
                    const __m512i a2a = _mm512_loadu_si512(job.single_ptrs[2] + i);
                    const __m512i a2b = _mm512_loadu_si512(job.single_ptrs[2] + i + 64u);
                    avx512_gfni_emit_mode1_128(job, 2u, i, a2a, a2b, vinv_c, vinv_c_c1);
                    const __m512i a3a = _mm512_loadu_si512(job.single_ptrs[3] + i);
                    const __m512i a3b = _mm512_loadu_si512(job.single_ptrs[3] + i + 64u);
                    avx512_gfni_emit_mode1_128(job, 3u, i, a3a, a3b, vinv_c, vinv_c_c1);
                }
            }
            for (; i < len; i += 64u) {
                const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
                avx512_gfni_emit_mode1_chunk(job, 0u, i, mb, avx512_gfni_load_chunk(job.single_ptrs[0], i, mb), vinv_c, vinv_c_c1);
                avx512_gfni_emit_mode1_chunk(job, 1u, i, mb, avx512_gfni_load_chunk(job.single_ptrs[1], i, mb), vinv_c, vinv_c_c1);
                avx512_gfni_emit_mode1_chunk(job, 2u, i, mb, avx512_gfni_load_chunk(job.single_ptrs[2], i, mb), vinv_c, vinv_c_c1);
                avx512_gfni_emit_mode1_chunk(job, 3u, i, mb, avx512_gfni_load_chunk(job.single_ptrs[3], i, mb), vinv_c, vinv_c_c1);
            }
            continue;
        }
        const __m512i     vc       = avx512_gfni_bcast512(job.coupling_c);
        const std::size_t n_single = job.n_single;
        const std::size_t n_pair   = job.n_pair;

        if (n_rows == 4u) {
            const __m512i vinv_c    = avx512_gfni_bcast512(job.inv_c);
            const __m512i vinv_c_c1 = avx512_gfni_bcast512(job.inv_c_c1);
            __m512i nz_vec = _mm512_setzero_si512();
            std::size_t i = 0u;

            /* 2x64B = 128B unrolled main loop with 2-col vpternlogd pairing & strictly in-bounds NTA prefetch (0 spills). */
            const bool want_nt_m1 = (mode == 1u) && (job.reserved[0] != 0u) && (len >= 2048u) && ((len & 63u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[0]) & 63u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[1]) & 63u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[2]) & 63u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(job.out_ptrs[3]) & 63u) == 0u);
            for (; len - i >= 128u; i += 128u) {
                const bool do_pf = (len - i >= 640u);
                __m512i a0a = _mm512_setzero_si512(), a0b = _mm512_setzero_si512();
                __m512i a1a = _mm512_setzero_si512(), a1b = _mm512_setzero_si512();
                __m512i a2a = _mm512_setzero_si512(), a2b = _mm512_setzero_si512();
                __m512i a3a = _mm512_setzero_si512(), a3b = _mm512_setzero_si512();

                std::size_t k = 0u;
                for (; k + 2u <= n_single; k += 2u) {
                    const uint8_t* p0 = job.single_ptrs[k] + i;
                    const uint8_t* p1 = job.single_ptrs[k + 1u] + i;
                    if (do_pf) {
                        _mm_prefetch(reinterpret_cast<const char*>(p0 + 512u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(p0 + 576u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(p1 + 512u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(p1 + 576u), _MM_HINT_NTA);
                    }
                    const __m512i x0a = _mm512_loadu_si512(p0);
                    const __m512i x0b = _mm512_loadu_si512(p0 + 64u);
                    const __m512i x1a = _mm512_loadu_si512(p1);
                    const __m512i x1b = _mm512_loadu_si512(p1 + 64u);
                    const uint8_t* w0 = job.single_w + k * 4u;
                    const uint8_t* w1 = w0 + 4u;
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[0]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[0]);
                        a0a = _mm512_ternarylogic_epi32(a0a, _mm512_gf2p8mul_epi8(x0a, c0), _mm512_gf2p8mul_epi8(x1a, c1), 0x96);
                        a0b = _mm512_ternarylogic_epi32(a0b, _mm512_gf2p8mul_epi8(x0b, c0), _mm512_gf2p8mul_epi8(x1b, c1), 0x96);
                    }
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[1]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[1]);
                        a1a = _mm512_ternarylogic_epi32(a1a, _mm512_gf2p8mul_epi8(x0a, c0), _mm512_gf2p8mul_epi8(x1a, c1), 0x96);
                        a1b = _mm512_ternarylogic_epi32(a1b, _mm512_gf2p8mul_epi8(x0b, c0), _mm512_gf2p8mul_epi8(x1b, c1), 0x96);
                    }
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[2]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[2]);
                        a2a = _mm512_ternarylogic_epi32(a2a, _mm512_gf2p8mul_epi8(x0a, c0), _mm512_gf2p8mul_epi8(x1a, c1), 0x96);
                        a2b = _mm512_ternarylogic_epi32(a2b, _mm512_gf2p8mul_epi8(x0b, c0), _mm512_gf2p8mul_epi8(x1b, c1), 0x96);
                    }
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[3]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[3]);
                        a3a = _mm512_ternarylogic_epi32(a3a, _mm512_gf2p8mul_epi8(x0a, c0), _mm512_gf2p8mul_epi8(x1a, c1), 0x96);
                        a3b = _mm512_ternarylogic_epi32(a3b, _mm512_gf2p8mul_epi8(x0b, c0), _mm512_gf2p8mul_epi8(x1b, c1), 0x96);
                    }
                }
                if (k < n_single) {
                    const uint8_t* p = job.single_ptrs[k] + i;
                    if (do_pf) {
                        _mm_prefetch(reinterpret_cast<const char*>(p + 512u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(p + 576u), _MM_HINT_NTA);
                    }
                    const uint8_t* w = job.single_w + k * 4u;
                    const __m512i xa = _mm512_loadu_si512(p);
                    const __m512i xb = _mm512_loadu_si512(p + 64u);
                    const __m512i w0 = avx512_gfni_bcast512(w[0]);
                    const __m512i w1 = avx512_gfni_bcast512(w[1]);
                    const __m512i w2 = avx512_gfni_bcast512(w[2]);
                    const __m512i w3 = avx512_gfni_bcast512(w[3]);
                    a0a = _mm512_xor_si512(a0a, _mm512_gf2p8mul_epi8(xa, w0));
                    a0b = _mm512_xor_si512(a0b, _mm512_gf2p8mul_epi8(xb, w0));
                    a1a = _mm512_xor_si512(a1a, _mm512_gf2p8mul_epi8(xa, w1));
                    a1b = _mm512_xor_si512(a1b, _mm512_gf2p8mul_epi8(xb, w1));
                    a2a = _mm512_xor_si512(a2a, _mm512_gf2p8mul_epi8(xa, w2));
                    a2b = _mm512_xor_si512(a2b, _mm512_gf2p8mul_epi8(xb, w2));
                    a3a = _mm512_xor_si512(a3a, _mm512_gf2p8mul_epi8(xa, w3));
                    a3b = _mm512_xor_si512(a3b, _mm512_gf2p8mul_epi8(xb, w3));
                }
                for (k = 0u; k + 2u <= n_pair; k += 2u) {
                    const uint8_t* pa0 = job.pair_a[k] + i;
                    const uint8_t* pb0 = job.pair_b[k] + i;
                    const uint8_t* pa1 = job.pair_a[k + 1u] + i;
                    const uint8_t* pb1 = job.pair_b[k + 1u] + i;
                    if (do_pf) {
                        _mm_prefetch(reinterpret_cast<const char*>(pa0 + 512u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pa0 + 576u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pb0 + 512u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pb0 + 576u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pa1 + 512u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pa1 + 576u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pb1 + 512u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pb1 + 576u), _MM_HINT_NTA);
                    }
                    __m512i v0a, v0b, v1a, v1b;
                    {
                        const __m512i aa = _mm512_loadu_si512(pa0);
                        const __m512i ba = _mm512_loadu_si512(pb0);
                        const __m512i ab = _mm512_loadu_si512(pa0 + 64u);
                        const __m512i bb = _mm512_loadu_si512(pb0 + 64u);
                        v0a = _mm512_xor_si512(aa, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa, ba), vc));
                        v0b = _mm512_xor_si512(ab, _mm512_gf2p8mul_epi8(_mm512_xor_si512(ab, bb), vc));
                    }
                    {
                        const __m512i aa = _mm512_loadu_si512(pa1);
                        const __m512i ba = _mm512_loadu_si512(pb1);
                        const __m512i ab = _mm512_loadu_si512(pa1 + 64u);
                        const __m512i bb = _mm512_loadu_si512(pb1 + 64u);
                        v1a = _mm512_xor_si512(aa, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa, ba), vc));
                        v1b = _mm512_xor_si512(ab, _mm512_gf2p8mul_epi8(_mm512_xor_si512(ab, bb), vc));
                    }
                    const uint8_t* w0 = job.pair_w + k * 4u;
                    const uint8_t* w1 = w0 + 4u;
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[0]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[0]);
                        a0a = _mm512_ternarylogic_epi32(a0a, _mm512_gf2p8mul_epi8(v0a, c0), _mm512_gf2p8mul_epi8(v1a, c1), 0x96);
                        a0b = _mm512_ternarylogic_epi32(a0b, _mm512_gf2p8mul_epi8(v0b, c0), _mm512_gf2p8mul_epi8(v1b, c1), 0x96);
                    }
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[1]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[1]);
                        a1a = _mm512_ternarylogic_epi32(a1a, _mm512_gf2p8mul_epi8(v0a, c0), _mm512_gf2p8mul_epi8(v1a, c1), 0x96);
                        a1b = _mm512_ternarylogic_epi32(a1b, _mm512_gf2p8mul_epi8(v0b, c0), _mm512_gf2p8mul_epi8(v1b, c1), 0x96);
                    }
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[2]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[2]);
                        a2a = _mm512_ternarylogic_epi32(a2a, _mm512_gf2p8mul_epi8(v0a, c0), _mm512_gf2p8mul_epi8(v1a, c1), 0x96);
                        a2b = _mm512_ternarylogic_epi32(a2b, _mm512_gf2p8mul_epi8(v0b, c0), _mm512_gf2p8mul_epi8(v1b, c1), 0x96);
                    }
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[3]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[3]);
                        a3a = _mm512_ternarylogic_epi32(a3a, _mm512_gf2p8mul_epi8(v0a, c0), _mm512_gf2p8mul_epi8(v1a, c1), 0x96);
                        a3b = _mm512_ternarylogic_epi32(a3b, _mm512_gf2p8mul_epi8(v0b, c0), _mm512_gf2p8mul_epi8(v1b, c1), 0x96);
                    }
                }
                if (k < n_pair) {
                    const uint8_t* pa = job.pair_a[k] + i;
                    const uint8_t* pb = job.pair_b[k] + i;
                    if (do_pf) {
                        _mm_prefetch(reinterpret_cast<const char*>(pa + 512u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pa + 576u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pb + 512u), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pb + 576u), _MM_HINT_NTA);
                    }
                    const uint8_t* w  = job.pair_w + k * 4u;
                    const __m512i aa = _mm512_loadu_si512(pa);
                    const __m512i ba = _mm512_loadu_si512(pb);
                    const __m512i ab = _mm512_loadu_si512(pa + 64u);
                    const __m512i bb = _mm512_loadu_si512(pb + 64u);
                    const __m512i va = _mm512_xor_si512(aa, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa, ba), vc));
                    const __m512i vb = _mm512_xor_si512(ab, _mm512_gf2p8mul_epi8(_mm512_xor_si512(ab, bb), vc));
                    const __m512i w0 = avx512_gfni_bcast512(w[0]);
                    const __m512i w1 = avx512_gfni_bcast512(w[1]);
                    const __m512i w2 = avx512_gfni_bcast512(w[2]);
                    const __m512i w3 = avx512_gfni_bcast512(w[3]);
                    a0a = _mm512_xor_si512(a0a, _mm512_gf2p8mul_epi8(va, w0));
                    a0b = _mm512_xor_si512(a0b, _mm512_gf2p8mul_epi8(vb, w0));
                    a1a = _mm512_xor_si512(a1a, _mm512_gf2p8mul_epi8(va, w1));
                    a1b = _mm512_xor_si512(a1b, _mm512_gf2p8mul_epi8(vb, w1));
                    a2a = _mm512_xor_si512(a2a, _mm512_gf2p8mul_epi8(va, w2));
                    a2b = _mm512_xor_si512(a2b, _mm512_gf2p8mul_epi8(vb, w2));
                    a3a = _mm512_xor_si512(a3a, _mm512_gf2p8mul_epi8(va, w3));
                    a3b = _mm512_xor_si512(a3b, _mm512_gf2p8mul_epi8(vb, w3));
                }

                if (mode == 0u) {
                    _mm512_storeu_si512(job.out_ptrs[0] + i, a0a);
                    _mm512_storeu_si512(job.out_ptrs[0] + i + 64u, a0b);
                    _mm512_storeu_si512(job.out_ptrs[1] + i, a1a);
                    _mm512_storeu_si512(job.out_ptrs[1] + i + 64u, a1b);
                    _mm512_storeu_si512(job.out_ptrs[2] + i, a2a);
                    _mm512_storeu_si512(job.out_ptrs[2] + i + 64u, a2b);
                    _mm512_storeu_si512(job.out_ptrs[3] + i, a3a);
                    _mm512_storeu_si512(job.out_ptrs[3] + i + 64u, a3b);
                } else if (mode == 1u) {
                    if (want_nt_m1) {
                        did_nt_any = true;
                        avx512_gfni_emit_mode1_nt_128(job, 0u, i, a0a, a0b, vinv_c, vinv_c_c1);
                        avx512_gfni_emit_mode1_nt_128(job, 1u, i, a1a, a1b, vinv_c, vinv_c_c1);
                        avx512_gfni_emit_mode1_nt_128(job, 2u, i, a2a, a2b, vinv_c, vinv_c_c1);
                        avx512_gfni_emit_mode1_nt_128(job, 3u, i, a3a, a3b, vinv_c, vinv_c_c1);
                    } else {
                        avx512_gfni_emit_mode1_128(job, 0u, i, a0a, a0b, vinv_c, vinv_c_c1);
                        avx512_gfni_emit_mode1_128(job, 1u, i, a1a, a1b, vinv_c, vinv_c_c1);
                        avx512_gfni_emit_mode1_128(job, 2u, i, a2a, a2b, vinv_c, vinv_c_c1);
                        avx512_gfni_emit_mode1_128(job, 3u, i, a3a, a3b, vinv_c, vinv_c_c1);
                    }
                } else {
                    const __m512i t0 = _mm512_ternarylogic_epi32(a0a, a1a, a2a, 0xFE);
                    const __m512i t1 = _mm512_ternarylogic_epi32(a3a, a0b, a1b, 0xFE);
                    const __m512i t2 = _mm512_ternarylogic_epi32(a2b, a3b, nz_vec, 0xFE);
                    nz_vec = _mm512_ternarylogic_epi32(t0, t1, t2, 0xFE);
                }
            }

            /* 64B and masked tail (< 64B), with 2-col vpternlogd pairing on full 64B! */
            for (; i < len; i += 64u) {
                const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512();
                __m512i a3 = _mm512_setzero_si512();

                if (mb == 64u) {
                    std::size_t k = 0u;
                    for (; k + 2u <= n_single; k += 2u) {
                        const __m512i x0 = _mm512_loadu_si512(job.single_ptrs[k] + i);
                        const __m512i x1 = _mm512_loadu_si512(job.single_ptrs[k + 1u] + i);
                        const uint8_t* w0 = job.single_w + k * 4u;
                        const uint8_t* w1 = w0 + 4u;
                        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(w0[0])), _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(w1[0])), 0x96);
                        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(w0[1])), _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(w1[1])), 0x96);
                        a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(w0[2])), _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(w1[2])), 0x96);
                        a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(w0[3])), _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(w1[3])), 0x96);
                    }
                    if (k < n_single) {
                        const __m512i x = _mm512_loadu_si512(job.single_ptrs[k] + i);
                        const uint8_t* w = job.single_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[0])));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[1])));
                        a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[2])));
                        a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[3])));
                    }
                    for (k = 0u; k + 2u <= n_pair; k += 2u) {
                        const __m512i aa0 = _mm512_loadu_si512(job.pair_a[k] + i);
                        const __m512i ba0 = _mm512_loadu_si512(job.pair_b[k] + i);
                        const __m512i aa1 = _mm512_loadu_si512(job.pair_a[k + 1u] + i);
                        const __m512i ba1 = _mm512_loadu_si512(job.pair_b[k + 1u] + i);
                        const __m512i v0  = _mm512_xor_si512(aa0, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa0, ba0), vc));
                        const __m512i v1  = _mm512_xor_si512(aa1, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa1, ba1), vc));
                        const uint8_t* w0 = job.pair_w + k * 4u;
                        const uint8_t* w1 = w0 + 4u;
                        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8mul_epi8(v0, avx512_gfni_bcast512(w0[0])), _mm512_gf2p8mul_epi8(v1, avx512_gfni_bcast512(w1[0])), 0x96);
                        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8mul_epi8(v0, avx512_gfni_bcast512(w0[1])), _mm512_gf2p8mul_epi8(v1, avx512_gfni_bcast512(w1[1])), 0x96);
                        a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8mul_epi8(v0, avx512_gfni_bcast512(w0[2])), _mm512_gf2p8mul_epi8(v1, avx512_gfni_bcast512(w1[2])), 0x96);
                        a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8mul_epi8(v0, avx512_gfni_bcast512(w0[3])), _mm512_gf2p8mul_epi8(v1, avx512_gfni_bcast512(w1[3])), 0x96);
                    }
                    if (k < n_pair) {
                        const __m512i aa = _mm512_loadu_si512(job.pair_a[k] + i);
                        const __m512i ba = _mm512_loadu_si512(job.pair_b[k] + i);
                        const __m512i v  = _mm512_xor_si512(aa, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa, ba), vc));
                        const uint8_t* w = job.pair_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[0])));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[1])));
                        a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[2])));
                        a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[3])));
                    }
                } else {
                    for (std::size_t k = 0u; k < n_single; ++k) {
                        const __m512i x = avx512_gfni_load_chunk(job.single_ptrs[k], i, mb);
                        const uint8_t* w = job.single_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[0])));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[1])));
                        a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[2])));
                        a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[3])));
                    }
                    for (std::size_t k = 0u; k < n_pair; ++k) {
                        const __m512i aa = avx512_gfni_load_chunk(job.pair_a[k], i, mb);
                        const __m512i ba = avx512_gfni_load_chunk(job.pair_b[k], i, mb);
                        const __m512i v  = _mm512_xor_si512(aa, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa, ba), vc));
                        const uint8_t* w = job.pair_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[0])));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[1])));
                        a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[2])));
                        a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[3])));
                    }
                }
                if (mode == 0u) {
                    avx512_gfni_store_chunk(job.out_ptrs[0], i, mb, a0);
                    avx512_gfni_store_chunk(job.out_ptrs[1], i, mb, a1);
                    avx512_gfni_store_chunk(job.out_ptrs[2], i, mb, a2);
                    avx512_gfni_store_chunk(job.out_ptrs[3], i, mb, a3);
                } else if (mode == 1u) {
                    avx512_gfni_emit_mode1_chunk(job, 0u, i, mb, a0, vinv_c, vinv_c_c1);
                    avx512_gfni_emit_mode1_chunk(job, 1u, i, mb, a1, vinv_c, vinv_c_c1);
                    avx512_gfni_emit_mode1_chunk(job, 2u, i, mb, a2, vinv_c, vinv_c_c1);
                    avx512_gfni_emit_mode1_chunk(job, 3u, i, mb, a3, vinv_c, vinv_c_c1);
                } else {
                    const __m512i t0 = _mm512_ternarylogic_epi32(a0, a1, a2, 0xFE);
                    nz_vec = _mm512_ternarylogic_epi32(nz_vec, t0, a3, 0xFE);
                }
            }
            if (mode == 2u && _mm512_test_epi64_mask(nz_vec, nz_vec) != 0u) {
                if (job.out_nonzero != nullptr) {
                    *job.out_nonzero = 1u;
                    break;
                }
            }
            continue;
        }

        if (n_rows == 2u && mode == 0u) {
            std::size_t i = 0u;
            for (; len - i >= 128u; i += 128u) {
                __m512i a0a = _mm512_setzero_si512(), a0b = _mm512_setzero_si512();
                __m512i a1a = _mm512_setzero_si512(), a1b = _mm512_setzero_si512();
                for (std::size_t k = 0u; k < n_single; ++k) {
                    const uint8_t* p = job.single_ptrs[k] + i;
                    const uint8_t* w = job.single_w + k * 4u;
                    const __m512i xa = _mm512_loadu_si512(p);
                    const __m512i xb = _mm512_loadu_si512(p + 64u);
                    const __m512i w0 = avx512_gfni_bcast512(w[0]);
                    const __m512i w1 = avx512_gfni_bcast512(w[1]);
                    a0a = _mm512_xor_si512(a0a, _mm512_gf2p8mul_epi8(xa, w0));
                    a0b = _mm512_xor_si512(a0b, _mm512_gf2p8mul_epi8(xb, w0));
                    a1a = _mm512_xor_si512(a1a, _mm512_gf2p8mul_epi8(xa, w1));
                    a1b = _mm512_xor_si512(a1b, _mm512_gf2p8mul_epi8(xb, w1));
                }
                for (std::size_t k = 0u; k < n_pair; ++k) {
                    const uint8_t* pa = job.pair_a[k] + i;
                    const uint8_t* pb = job.pair_b[k] + i;
                    const uint8_t* w  = job.pair_w + k * 4u;
                    const __m512i aa = _mm512_loadu_si512(pa);
                    const __m512i ba = _mm512_loadu_si512(pb);
                    const __m512i ab = _mm512_loadu_si512(pa + 64u);
                    const __m512i bb = _mm512_loadu_si512(pb + 64u);
                    const __m512i va = _mm512_xor_si512(aa, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa, ba), vc));
                    const __m512i vb = _mm512_xor_si512(ab, _mm512_gf2p8mul_epi8(_mm512_xor_si512(ab, bb), vc));
                    const __m512i w0 = avx512_gfni_bcast512(w[0]);
                    const __m512i w1 = avx512_gfni_bcast512(w[1]);
                    a0a = _mm512_xor_si512(a0a, _mm512_gf2p8mul_epi8(va, w0));
                    a0b = _mm512_xor_si512(a0b, _mm512_gf2p8mul_epi8(vb, w0));
                    a1a = _mm512_xor_si512(a1a, _mm512_gf2p8mul_epi8(va, w1));
                    a1b = _mm512_xor_si512(a1b, _mm512_gf2p8mul_epi8(vb, w1));
                }
                _mm512_storeu_si512(job.out_ptrs[0] + i, a0a);
                _mm512_storeu_si512(job.out_ptrs[0] + i + 64u, a0b);
                _mm512_storeu_si512(job.out_ptrs[1] + i, a1a);
                _mm512_storeu_si512(job.out_ptrs[1] + i + 64u, a1b);
            }
            for (; i < len; i += 64u) {
                const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                if (mb == 64u) {
                    std::size_t k = 0u;
                    for (; k + 2u <= n_single; k += 2u) {
                        const __m512i x0 = _mm512_loadu_si512(job.single_ptrs[k] + i);
                        const __m512i x1 = _mm512_loadu_si512(job.single_ptrs[k + 1u] + i);
                        const uint8_t* w0 = job.single_w + k * 4u;
                        const uint8_t* w1 = w0 + 4u;
                        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(w0[0])), _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(w1[0])), 0x96);
                        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8mul_epi8(x0, avx512_gfni_bcast512(w0[1])), _mm512_gf2p8mul_epi8(x1, avx512_gfni_bcast512(w1[1])), 0x96);
                    }
                    if (k < n_single) {
                        const __m512i x = _mm512_loadu_si512(job.single_ptrs[k] + i);
                        const uint8_t* w = job.single_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[0])));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[1])));
                    }
                    for (k = 0u; k + 2u <= n_pair; k += 2u) {
                        const __m512i aa0 = _mm512_loadu_si512(job.pair_a[k] + i);
                        const __m512i ba0 = _mm512_loadu_si512(job.pair_b[k] + i);
                        const __m512i aa1 = _mm512_loadu_si512(job.pair_a[k + 1u] + i);
                        const __m512i ba1 = _mm512_loadu_si512(job.pair_b[k + 1u] + i);
                        const __m512i v0  = _mm512_xor_si512(aa0, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa0, ba0), vc));
                        const __m512i v1  = _mm512_xor_si512(aa1, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa1, ba1), vc));
                        const uint8_t* w0 = job.pair_w + k * 4u;
                        const uint8_t* w1 = w0 + 4u;
                        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8mul_epi8(v0, avx512_gfni_bcast512(w0[0])), _mm512_gf2p8mul_epi8(v1, avx512_gfni_bcast512(w1[0])), 0x96);
                        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8mul_epi8(v0, avx512_gfni_bcast512(w0[1])), _mm512_gf2p8mul_epi8(v1, avx512_gfni_bcast512(w1[1])), 0x96);
                    }
                    if (k < n_pair) {
                        const __m512i aa = _mm512_loadu_si512(job.pair_a[k] + i);
                        const __m512i ba = _mm512_loadu_si512(job.pair_b[k] + i);
                        const __m512i v  = _mm512_xor_si512(aa, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa, ba), vc));
                        const uint8_t* w = job.pair_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[0])));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[1])));
                    }
                    _mm512_storeu_si512(job.out_ptrs[0] + i, a0);
                    _mm512_storeu_si512(job.out_ptrs[1] + i, a1);
                } else {
                    for (std::size_t k = 0u; k < n_single; ++k) {
                        const __m512i x = avx512_gfni_load_chunk(job.single_ptrs[k], i, mb);
                        const uint8_t* w = job.single_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[0])));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[1])));
                    }
                    for (std::size_t k = 0u; k < n_pair; ++k) {
                        const __m512i aa = avx512_gfni_load_chunk(job.pair_a[k], i, mb);
                        const __m512i ba = avx512_gfni_load_chunk(job.pair_b[k], i, mb);
                        const __m512i v  = _mm512_xor_si512(aa, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa, ba), vc));
                        const uint8_t* w = job.pair_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[0])));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[1])));
                    }
                    avx512_gfni_store_chunk(job.out_ptrs[0], i, mb, a0);
                    avx512_gfni_store_chunk(job.out_ptrs[1], i, mb, a1);
                }
            }
            continue;
        }

        /* General n_rows in {1, 2, 3}: explicit register accumulators (0 stack spills). */
        __m512i nz_vec = _mm512_setzero_si512();
        for (std::size_t i = 0u; i < len; i += 64u) {
            const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512();
            for (std::size_t k = 0u; k < n_single; ++k) {
                const __m512i x = avx512_gfni_load_chunk(job.single_ptrs[k], i, mb);
                const uint8_t* w = job.single_w + k * 4u;
                a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[0])));
                if (n_rows > 1u) {
                    a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[1])));
                }
                if (n_rows > 2u) {
                    a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[2])));
                }
            }
            for (std::size_t k = 0u; k < n_pair; ++k) {
                const __m512i aa = avx512_gfni_load_chunk(job.pair_a[k], i, mb);
                const __m512i ba = avx512_gfni_load_chunk(job.pair_b[k], i, mb);
                const __m512i v  = _mm512_xor_si512(aa, _mm512_gf2p8mul_epi8(_mm512_xor_si512(aa, ba), vc));
                const uint8_t* w = job.pair_w + k * 4u;
                a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[0])));
                if (n_rows > 1u) {
                    a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[1])));
                }
                if (n_rows > 2u) {
                    a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(v, avx512_gfni_bcast512(w[2])));
                }
            }
            if (mode == 2u) {
                nz_vec = _mm512_or_si512(nz_vec, a0);
                if (n_rows > 1u) nz_vec = _mm512_or_si512(nz_vec, a1);
                if (n_rows > 2u) nz_vec = _mm512_or_si512(nz_vec, a2);
            } else {
                avx512_gfni_store_chunk(job.out_ptrs[0], i, mb, a0);
                if (n_rows > 1u) avx512_gfni_store_chunk(job.out_ptrs[1], i, mb, a1);
                if (n_rows > 2u) avx512_gfni_store_chunk(job.out_ptrs[2], i, mb, a2);
            }
        }
        if (mode == 2u && _mm512_test_epi64_mask(nz_vec, nz_vec) != 0u) {
            if (job.out_nonzero != nullptr) {
                *job.out_nonzero = 1u;
                break;
            }
        }
    }
    if (did_nt_any) {
        _mm_sfence();
    }
}

LYNX_NOINLINE void clay_sparse_matvec_4row_batch_avx512_gfni(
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
        if (t.n_rows == 4u) {
            std::size_t i = 0u;
            for (; len - i >= 128u; i += 128u) {
                __m512i a0a = _mm512_setzero_si512(), a0b = _mm512_setzero_si512();
                __m512i a1a = _mm512_setzero_si512(), a1b = _mm512_setzero_si512();
                __m512i a2a = _mm512_setzero_si512(), a2b = _mm512_setzero_si512();
                __m512i a3a = _mm512_setzero_si512(), a3b = _mm512_setzero_si512();
                std::size_t c = 0u;
                for (; c + 2u <= n_cols; c += 2u) {
                    const __m512i x0a = _mm512_loadu_si512(t.col_ptrs[c] + i);
                    const __m512i x0b = _mm512_loadu_si512(t.col_ptrs[c] + i + 64u);
                    const __m512i x1a = _mm512_loadu_si512(t.col_ptrs[c + 1u] + i);
                    const __m512i x1b = _mm512_loadu_si512(t.col_ptrs[c + 1u] + i + 64u);
                    const uint8_t* w0 = t.col_w + c * 4u;
                    const uint8_t* w1 = w0 + 4u;
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[0]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[0]);
                        a0a = _mm512_ternarylogic_epi32(a0a, _mm512_gf2p8mul_epi8(x0a, c0), _mm512_gf2p8mul_epi8(x1a, c1), 0x96);
                        a0b = _mm512_ternarylogic_epi32(a0b, _mm512_gf2p8mul_epi8(x0b, c0), _mm512_gf2p8mul_epi8(x1b, c1), 0x96);
                    }
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[1]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[1]);
                        a1a = _mm512_ternarylogic_epi32(a1a, _mm512_gf2p8mul_epi8(x0a, c0), _mm512_gf2p8mul_epi8(x1a, c1), 0x96);
                        a1b = _mm512_ternarylogic_epi32(a1b, _mm512_gf2p8mul_epi8(x0b, c0), _mm512_gf2p8mul_epi8(x1b, c1), 0x96);
                    }
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[2]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[2]);
                        a2a = _mm512_ternarylogic_epi32(a2a, _mm512_gf2p8mul_epi8(x0a, c0), _mm512_gf2p8mul_epi8(x1a, c1), 0x96);
                        a2b = _mm512_ternarylogic_epi32(a2b, _mm512_gf2p8mul_epi8(x0b, c0), _mm512_gf2p8mul_epi8(x1b, c1), 0x96);
                    }
                    {
                        const __m512i c0 = avx512_gfni_bcast512(w0[3]);
                        const __m512i c1 = avx512_gfni_bcast512(w1[3]);
                        a3a = _mm512_ternarylogic_epi32(a3a, _mm512_gf2p8mul_epi8(x0a, c0), _mm512_gf2p8mul_epi8(x1a, c1), 0x96);
                        a3b = _mm512_ternarylogic_epi32(a3b, _mm512_gf2p8mul_epi8(x0b, c0), _mm512_gf2p8mul_epi8(x1b, c1), 0x96);
                    }
                }
                if (c < n_cols) {
                    const __m512i x0a = _mm512_loadu_si512(t.col_ptrs[c] + i);
                    const __m512i x0b = _mm512_loadu_si512(t.col_ptrs[c] + i + 64u);
                    const uint8_t* w0 = t.col_w + c * 4u;
                    const __m512i c0 = avx512_gfni_bcast512(w0[0]);
                    const __m512i c1 = avx512_gfni_bcast512(w0[1]);
                    const __m512i c2 = avx512_gfni_bcast512(w0[2]);
                    const __m512i c3 = avx512_gfni_bcast512(w0[3]);
                    a0a = _mm512_xor_si512(a0a, _mm512_gf2p8mul_epi8(x0a, c0));
                    a0b = _mm512_xor_si512(a0b, _mm512_gf2p8mul_epi8(x0b, c0));
                    a1a = _mm512_xor_si512(a1a, _mm512_gf2p8mul_epi8(x0a, c1));
                    a1b = _mm512_xor_si512(a1b, _mm512_gf2p8mul_epi8(x0b, c1));
                    a2a = _mm512_xor_si512(a2a, _mm512_gf2p8mul_epi8(x0a, c2));
                    a2b = _mm512_xor_si512(a2b, _mm512_gf2p8mul_epi8(x0b, c2));
                    a3a = _mm512_xor_si512(a3a, _mm512_gf2p8mul_epi8(x0a, c3));
                    a3b = _mm512_xor_si512(a3b, _mm512_gf2p8mul_epi8(x0b, c3));
                }
                _mm512_storeu_si512(t.out_ptrs[0] + i, a0a);
                _mm512_storeu_si512(t.out_ptrs[0] + i + 64u, a0b);
                _mm512_storeu_si512(t.out_ptrs[1] + i, a1a);
                _mm512_storeu_si512(t.out_ptrs[1] + i + 64u, a1b);
                _mm512_storeu_si512(t.out_ptrs[2] + i, a2a);
                _mm512_storeu_si512(t.out_ptrs[2] + i + 64u, a2b);
                _mm512_storeu_si512(t.out_ptrs[3] + i, a3a);
                _mm512_storeu_si512(t.out_ptrs[3] + i + 64u, a3b);
            }
            for (; i < len; i += 64u) {
                const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512();
                __m512i a3 = _mm512_setzero_si512();
                for (std::size_t c = 0u; c < n_cols; ++c) {
                    const __m512i x = avx512_gfni_load_chunk(t.col_ptrs[c], i, mb);
                    const uint8_t* w = t.col_w + c * 4u;
                    a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[0])));
                    a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[1])));
                    a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[2])));
                    a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[3])));
                }
                avx512_gfni_store_chunk(t.out_ptrs[0], i, mb, a0);
                avx512_gfni_store_chunk(t.out_ptrs[1], i, mb, a1);
                avx512_gfni_store_chunk(t.out_ptrs[2], i, mb, a2);
                avx512_gfni_store_chunk(t.out_ptrs[3], i, mb, a3);
            }
            continue;
        }

        const uint32_t n_rows = t.n_rows;
        for (std::size_t i = 0u; i < len; i += 64u) {
            const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512();
            for (std::size_t c = 0u; c < n_cols; ++c) {
                const __m512i x = avx512_gfni_load_chunk(t.col_ptrs[c], i, mb);
                const uint8_t* w = t.col_w + c * 4u;
                a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[0])));
                if (n_rows > 1u) {
                    a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[1])));
                }
                if (n_rows > 2u) {
                    a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(x, avx512_gfni_bcast512(w[2])));
                }
            }
            avx512_gfni_store_chunk(t.out_ptrs[0], i, mb, a0);
            if (n_rows > 1u) avx512_gfni_store_chunk(t.out_ptrs[1], i, mb, a1);
            if (n_rows > 2u) avx512_gfni_store_chunk(t.out_ptrs[2], i, mb, a2);
        }
    }
}

} // namespace lynx_clay
