#if defined(__x86_64__) || defined(_M_X64)
/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_avx512_gfni.cpp — Isolated x86-64 AVX-512+GFNI Clay Kernels.
 * Uses strictly AVX-512F/BW/VL + GFNI (vgf2p8affineqb over GF(2^8) 0x11D);
 * 0 VBMI/VBMI2/CD/DQ/FMA/F16C/VAES, 0 %zmm spills.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sse4.1,sse4.2,avx,avx2,avx512f,avx512bw,avx512vl,avx512dq,gfni,pclmul,vpclmulqdq"))), apply_to=function)
#endif

namespace lynx_clay {

namespace {

inline __mmask64 avx512_gfni_tail_mask(std::size_t rem) noexcept {
    /* Caller guarantees 1 <= rem <= 63. */
    return static_cast<__mmask64>((UINT64_C(1) << rem) - UINT64_C(1));
}

inline __m512i clay_avx512g_bcast_i64(int64_t v) noexcept {
#if defined(__clang__) && (__clang_major__ < 19)
    __asm__("" : "+r"(v));
#endif
    return _mm512_set1_epi64(v);
}

inline __m512i avx512_gfni_bcast512(uint8_t c) noexcept {
    return clay_avx512g_bcast_i64(static_cast<int64_t>(lynx_internal::kGf8Tables.mul_mat_11d[c]));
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
        _mm512_storeu_si512(out + i, _mm512_gf2p8affine_epi64_epi8(vx, vc, 0));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_gfni_tail_mask(bytes - i);
        const __m512i   vx = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(out + i, m, _mm512_gf2p8affine_epi64_epi8(vx, vc, 0));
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
        const __m512i u  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
        _mm512_storeu_si512(out_a + i, _mm512_xor_si512(va, u));
        _mm512_storeu_si512(out_b + i, _mm512_xor_si512(vb, u));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_gfni_tail_mask(bytes - i);
        const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
        const __m512i   u  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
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
        const __m512i u  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
        _mm512_storeu_si512(out + i, _mm512_xor_si512(va, u));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_gfni_tail_mask(bytes - i);
        const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
        const __m512i   u  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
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
        const __m512i p0 = _mm512_gf2p8affine_epi64_epi8(x0, vc0, 0);
        const __m512i p1 = _mm512_gf2p8affine_epi64_epi8(x1, vc1, 0);
        _mm512_storeu_si512(out + i, _mm512_xor_si512(p0, p1));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_gfni_tail_mask(bytes - i);
        const __m512i   x0 = _mm512_maskz_loadu_epi8(m, src0 + i);
        const __m512i   x1 = _mm512_maskz_loadu_epi8(m, src1 + i);
        const __m512i   p0 = _mm512_gf2p8affine_epi64_epi8(x0, vc0, 0);
        const __m512i   p1 = _mm512_gf2p8affine_epi64_epi8(x1, vc1, 0);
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
        if (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u) {
            _mm512_storeu_si512(job.out_ptrs[j] + i,
                _mm512_xor_si512(pa, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa, pa), vinv_c, 0)));
            _mm512_storeu_si512(job.out_ptrs[j] + i + 64u,
                _mm512_xor_si512(pb, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(ab, pb), vinv_c, 0)));
        } else {
            _mm512_storeu_si512(job.out_ptrs[j] + i,
                _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(aa, vinv_c, 0),
                                 _mm512_gf2p8affine_epi64_epi8(pa, vinv_c_c1, 0)));
            _mm512_storeu_si512(job.out_ptrs[j] + i + 64u,
                _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(ab, vinv_c, 0),
                                 _mm512_gf2p8affine_epi64_epi8(pb, vinv_c_c1, 0)));
        }
    } else {
        _mm512_storeu_si512(job.out_ptrs[j] + i, _mm512_gf2p8affine_epi64_epi8(aa, vinv_c, 0));
        _mm512_storeu_si512(job.out_ptrs[j] + i + 64u, _mm512_gf2p8affine_epi64_epi8(ab, vinv_c, 0));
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
        const __m512i ov = (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u)
            ? _mm512_xor_si512(pv, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(av, pv), vinv_c, 0))
            : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(av, vinv_c, 0),
                               _mm512_gf2p8affine_epi64_epi8(pv, vinv_c_c1, 0));
        avx512_gfni_store_chunk(job.out_ptrs[j], i, mb, ov);
    } else {
        avx512_gfni_store_chunk(job.out_ptrs[j], i, mb, _mm512_gf2p8affine_epi64_epi8(av, vinv_c, 0));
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
        if (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i),
                _mm512_xor_si512(pa, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa, pa), vinv_c, 0)));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i + 64u),
                _mm512_xor_si512(pb, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(ab, pb), vinv_c, 0)));
        } else {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i),
                _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(aa, vinv_c, 0),
                                 _mm512_gf2p8affine_epi64_epi8(pa, vinv_c_c1, 0)));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i + 64u),
                _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(ab, vinv_c, 0),
                                 _mm512_gf2p8affine_epi64_epi8(pb, vinv_c_c1, 0)));
        }
    } else {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i),
            _mm512_gf2p8affine_epi64_epi8(aa, vinv_c, 0));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(job.out_ptrs[j] + i + 64u),
            _mm512_gf2p8affine_epi64_epi8(ab, vinv_c, 0));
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
        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
        u10 = _mm512_xor_si512(va, t);
        u01 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(p20, i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(p02, i, mask);
        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
        u20 = _mm512_xor_si512(va, t);
        u02 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(p30, i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(p03, i, mask);
        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
        u30 = _mm512_xor_si512(va, t);
        u03 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(p21, i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(p12, i, mask);
        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
        u21 = _mm512_xor_si512(va, t);
        u12 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(p31, i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(p13, i, mask);
        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
        u31 = _mm512_xor_si512(va, t);
        u13 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(p32, i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(p23, i, mask);
        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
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

        __m512i a0 = _mm512_gf2p8affine_epi64_epi8(d0, hr0, 0);
        if constexpr (kAccum) {
            a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(u01, hr1, 0), avx512_gfni_ld_vec<kFull64>(bp0, roff, mask), 0x96);
        } else {
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(u01, hr1, 0));
        }
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(u02, hr2, 0), _mm512_gf2p8affine_epi64_epi8(u03, hr3, 0), 0x96);
        avx512_gfni_st_vec<kFull64>(bp0, roff, mask, a0);

        __m512i a1 = _mm512_gf2p8affine_epi64_epi8(u10, hr0, 0);
        if constexpr (kAccum) {
            a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(d1, hr1, 0), avx512_gfni_ld_vec<kFull64>(bp1, roff, mask), 0x96);
        } else {
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(d1, hr1, 0));
        }
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(u12, hr2, 0), _mm512_gf2p8affine_epi64_epi8(u13, hr3, 0), 0x96);
        avx512_gfni_st_vec<kFull64>(bp1, roff, mask, a1);

        __m512i a2 = _mm512_gf2p8affine_epi64_epi8(u20, hr0, 0);
        if constexpr (kAccum) {
            a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8affine_epi64_epi8(u21, hr1, 0), avx512_gfni_ld_vec<kFull64>(bp2, roff, mask), 0x96);
        } else {
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(u21, hr1, 0));
        }
        a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8affine_epi64_epi8(d2, hr2, 0), _mm512_gf2p8affine_epi64_epi8(u23, hr3, 0), 0x96);
        avx512_gfni_st_vec<kFull64>(bp2, roff, mask, a2);

        __m512i a3 = _mm512_gf2p8affine_epi64_epi8(u30, hr0, 0);
        if constexpr (kAccum) {
            a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8affine_epi64_epi8(u31, hr1, 0), avx512_gfni_ld_vec<kFull64>(bp3, roff, mask), 0x96);
        } else {
            a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(u31, hr1, 0));
        }
        a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8affine_epi64_epi8(u32, hr2, 0), _mm512_gf2p8affine_epi64_epi8(d3, hr3, 0), 0x96);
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
struct Avx512Gfni11DTables {
    uint8_t exp[512];
    uint8_t log[256];
    uint8_t inv[256];
    uint8_t sqrt_t[256];
};

consteval Avx512Gfni11DTables make_avx512_gfni_11d_tables() noexcept {
    Avx512Gfni11DTables t{};
    auto mul_b = [](uint8_t a, uint8_t b) constexpr noexcept -> uint8_t {
        uint8_t p = 0u;
        for (uint32_t bit = 0u; bit < 8u; ++bit) {
            if ((b & 1u) != 0u) p ^= a;
            const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
            a = static_cast<uint8_t>(a << 1u);
            if (hi != 0u) a ^= 0x1Du;
            b >>= 1u;
        }
        return p;
    };
    uint8_t x = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.exp[i]        = x;
        t.exp[i + 255u] = x;
        t.log[x]        = static_cast<uint8_t>(i);
        x               = mul_b(x, 0x02u); /* 0x02 is primitive in GF(2^8)/(x^8+x^4+x^3+x^2+1) */
    }
    t.exp[510] = 1u;
    t.exp[511] = 0u;
    t.inv[0]    = 0u;
    t.inv[1]    = 1u;
    t.sqrt_t[0] = 0u;
    t.sqrt_t[1] = 1u;
    for (uint32_t v = 2u; v < 256u; ++v) {
        const uint32_t lv = t.log[v];
        t.inv[v]    = t.exp[255u - lv];
        t.sqrt_t[v] = t.exp[(lv * 128u) % 255u];
    }
    return t;
}

alignas(64) constexpr Avx512Gfni11DTables kGfni11D = make_avx512_gfni_11d_tables();

inline uint8_t avx512_gfni_gf8_byte(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return kGfni11D.exp[static_cast<uint32_t>(kGfni11D.log[a]) + static_cast<uint32_t>(kGfni11D.log[b])];
}

inline uint8_t avx512_gfni_gf_inv(uint8_t x) noexcept {
    return kGfni11D.inv[x];
}

inline uint8_t avx512_gfni_gf_sqrt(uint8_t x) noexcept {
    return kGfni11D.sqrt_t[x];
}

inline bool avx512_gfni_is_xor_conv1(const uint8_t h[4][4]) noexcept {
    return (h[0][0] == h[1][1] && h[0][0] == h[2][2] && h[0][0] == h[3][3]) &&
           (h[0][1] == h[1][0] && h[0][1] == h[2][3] && h[0][1] == h[3][2]) &&
           (h[0][2] == h[2][0] && h[0][2] == h[1][3] && h[0][2] == h[3][1]) &&
           (h[0][3] == h[3][0] && h[0][3] == h[1][2] && h[0][3] == h[2][1]) &&
           (static_cast<uint8_t>(h[0][0] ^ h[0][1] ^ h[0][2] ^ h[0][3]) == 1u);
}

/* C4 square-root cross-ratio factorization: h[r][j] = rho[r] * v[r ^ j] * d[j]
 * with rho[0] = 1 and v[0] ^ v[1] ^ v[2] ^ v[3] == 1. */
[[maybe_unused]] inline bool avx512_gfni_factor_xorconv1_4x4(
    const uint8_t h[4][4],
    uint8_t       out_rho[4],
    uint8_t       out_v[4],
    uint8_t       out_d[4]) noexcept {
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (h[r][j] == 0u) return false;
        }
    }
    uint8_t vr_v0[4] = { 1u, 0u, 0u, 0u };
    for (uint32_t r = 1u; r < 4u; ++r) {
        const uint8_t num = avx512_gfni_gf8_byte(h[0][r], h[r][0]);
        const uint8_t den = avx512_gfni_gf8_byte(h[0][0], h[r][r]);
        vr_v0[r] = avx512_gfni_gf_sqrt(avx512_gfni_gf8_byte(num, avx512_gfni_gf_inv(den)));
    }
    const uint8_t sum_vr = static_cast<uint8_t>(1u ^ vr_v0[1] ^ vr_v0[2] ^ vr_v0[3]);
    if (sum_vr == 0u) return false;
    out_v[0] = avx512_gfni_gf_inv(sum_vr);
    for (uint32_t r = 1u; r < 4u; ++r) {
        out_v[r] = avx512_gfni_gf8_byte(out_v[0], vr_v0[r]);
    }
    out_rho[0] = 1u;
    for (uint32_t j = 0u; j < 4u; ++j) {
        out_d[j] = avx512_gfni_gf8_byte(h[0][j], avx512_gfni_gf_inv(out_v[j]));
    }
    for (uint32_t r = 1u; r < 4u; ++r) {
        out_rho[r] = avx512_gfni_gf8_byte(
            h[r][0], avx512_gfni_gf_inv(avx512_gfni_gf8_byte(out_v[r], out_d[0])));
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (avx512_gfni_gf8_byte(out_rho[r], avx512_gfni_gf8_byte(out_v[r ^ j], out_d[j])) != h[r][j]) {
                return false;
            }
        }
    }
    return true;
}

/* C3/C4 5-product XOR-convolution plane emitter (5 GFNI muls vs 16, arg-3 vpternlogd fusion). */
#if defined(__GNUC__) && !defined(__clang__)
#  define LYNX_CLAY_GCC_ZMM_FENCE3(a, b, c)       __asm__ volatile("" : "+v"(a), "+v"(b), "+v"(c) :: "memory")
#  define LYNX_CLAY_GCC_ZMM_FENCE4(a, b, c, d)    __asm__ volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d) :: "memory")
inline __m512i avx512_gfni_bcast512_nolicm(uint8_t c) noexcept {
    const uint64_t* mp = &lynx_internal::kGf8Tables.mul_mat_11d[c];
    __asm__("" : "+r"(mp));
    return _mm512_set1_epi64(static_cast<long long>(*mp));
}
#else
#  define LYNX_CLAY_GCC_ZMM_FENCE3(a, b, c)       ((void)0)
#  define LYNX_CLAY_GCC_ZMM_FENCE4(a, b, c, d)    ((void)0)
inline __m512i avx512_gfni_bcast512_nolicm(uint8_t c) noexcept {
    return avx512_gfni_bcast512(c);
}
#endif

template <bool kFull64, bool kAccum, bool kHasRho = false>
inline void avx512_gfni_project5_plane(
    __m512i x0, __m512i x1, __m512i x2, __m512i x3,
    __m512i vB, __m512i vC, __m512i vD, __m512i vBC,
    uint8_t* LYNX_RESTRICT bp,
    std::size_t len,
    std::size_t i,
    __mmask64   mask,
    uint8_t rho1 = 1u,
    uint8_t rho2 = 1u,
    uint8_t rho3 = 1u) noexcept {
    (void)vBC;
    const __m512i u = _mm512_xor_si512(x1, x3);
    const __m512i v = _mm512_xor_si512(x2, x3);
    const __m512i s = _mm512_ternarylogic_epi32(x0, x2, u, 0x96);
    const __m512i p = _mm512_gf2p8affine_epi64_epi8(s, vB, 0);
    const __m512i q = _mm512_gf2p8affine_epi64_epi8(s, vC, 0);
    const __m512i w = _mm512_ternarylogic_epi32(
        _mm512_gf2p8affine_epi64_epi8(v, vB, 0),
        _mm512_gf2p8affine_epi64_epi8(u, vC, 0),
        _mm512_gf2p8affine_epi64_epi8(s, vD, 0), 0x96);
    const __m512i p_xor_q = _mm512_xor_si512(p, q);

    __m512i y0 = _mm512_ternarylogic_epi32(x0, p_xor_q, w, 0x96);
    __m512i y1 = _mm512_ternarylogic_epi32(x1, p,       w, 0x96);
    __m512i y2 = _mm512_ternarylogic_epi32(x2, q,       w, 0x96);
    __m512i y3 = _mm512_xor_si512(x3, w);

    if constexpr (kHasRho) {
        y1 = _mm512_gf2p8affine_epi64_epi8(y1, avx512_gfni_bcast512_nolicm(rho1), 0);
        y2 = _mm512_gf2p8affine_epi64_epi8(y2, avx512_gfni_bcast512_nolicm(rho2), 0);
        y3 = _mm512_gf2p8affine_epi64_epi8(y3, avx512_gfni_bcast512_nolicm(rho3), 0);
    } else {
        (void)rho1;
        (void)rho2;
        (void)rho3;
    }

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
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u10 = _mm512_xor_si512(va, t);
            u01 = _mm512_xor_si512(vb, t);
        }
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p20, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p02, i, mask);
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u20 = _mm512_xor_si512(va, t);
            u02 = _mm512_xor_si512(vb, t);
        }
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p30, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p03, i, mask);
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u30 = _mm512_xor_si512(va, t);
            u03 = _mm512_xor_si512(vb, t);
        }
        avx512_gfni_project5_plane<kFull64, kAccum>(d0, u01, u02, u03, vB, vC, vD, vB, bp0, len, i, mask);
    }
    LYNX_CLAY_GCC_ZMM_FENCE3(u10, u20, u30);

    __m512i u21, u31;
    {
        const __m512i d1 = avx512_gfni_ld_vec<kFull64>(p11, i, mask);
        __m512i u12, u13;
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p21, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p12, i, mask);
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u21 = _mm512_xor_si512(va, t);
            u12 = _mm512_xor_si512(vb, t);
        }
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p31, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p13, i, mask);
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u31 = _mm512_xor_si512(va, t);
            u13 = _mm512_xor_si512(vb, t);
        }
        avx512_gfni_project5_plane<kFull64, kAccum>(u10, d1, u12, u13, vB, vC, vD, vB, bp1, len, i, mask);
    }
    LYNX_CLAY_GCC_ZMM_FENCE4(u20, u30, u21, u31);

    __m512i u32;
    {
        const __m512i d2 = avx512_gfni_ld_vec<kFull64>(p22, i, mask);
        __m512i u23;
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p32, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p23, i, mask);
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u32 = _mm512_xor_si512(va, t);
            u23 = _mm512_xor_si512(vb, t);
        }
        avx512_gfni_project5_plane<kFull64, kAccum>(u20, u21, d2, u23, vB, vC, vD, vB, bp2, len, i, mask);
    }
    LYNX_CLAY_GCC_ZMM_FENCE3(u30, u31, u32);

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

    uint8_t* LYNX_RESTRICT b0 = bp[0];        uint8_t* LYNX_RESTRICT b1 = bp[1];
    uint8_t* LYNX_RESTRICT b2 = bp[2];        uint8_t* LYNX_RESTRICT b3 = bp[3];
    const uint8_t* const* LYNX_RESTRICT pp = p;

    std::size_t i = 0u;
    for (; len - i >= 64u; i += 64u) {
#if defined(__GNUC__) && !defined(__clang__)
        __asm__ volatile("" : "+r"(pp));
#endif
        if (len - i >= 576u) {
            const std::size_t pf = i + 512u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                _mm_prefetch(reinterpret_cast<const char*>(pp[k] + pf), _MM_HINT_NTA);
            }
        }
        avx512_gfni_encode_fiber_rc4_xorconv1<true, kAccum>(
            pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], pp[6], pp[7],
            pp[8], pp[9], pp[10], pp[11], pp[12], pp[13], pp[14], pp[15],
            b0, b1, b2, b3, len, i, static_cast<__mmask64>(~0ULL), vc, vB, vC, vD);
    }
    if (i < len) {
        avx512_gfni_encode_rc4_xorconv1_tail<kAccum>(p, bp, len, i, len - i, coupling_c, b_c, c_c, d_c);
    }
}

/* C4 42-mul (kHasRho=false) / 54-mul (kHasRho=true) factored Clay100 Cauchy fiber kernel (<= 21 ZMMs, 0 %zmm spills). */
template <bool kFull64, bool kAccum, bool kHasRho>
inline void avx512_gfni_encode_fiber_rc4_factored(
    const uint8_t* p00, const uint8_t* p10, const uint8_t* p20, const uint8_t* p30,
    const uint8_t* p01, const uint8_t* p11, const uint8_t* p21, const uint8_t* p31,
    const uint8_t* p02, const uint8_t* p12, const uint8_t* p22, const uint8_t* p32,
    const uint8_t* p03, const uint8_t* p13, const uint8_t* p23, const uint8_t* p33,
    uint8_t* LYNX_RESTRICT bp0, uint8_t* LYNX_RESTRICT bp1,
    uint8_t* LYNX_RESTRICT bp2, uint8_t* LYNX_RESTRICT bp3,
    std::size_t len,
    std::size_t i,
    __mmask64   mask,
    __m512i vc, __m512i vB, __m512i vC, __m512i vD,
    uint8_t fd0, uint8_t fd1, uint8_t fd2, uint8_t fd3,
    uint8_t rho1, uint8_t rho2, uint8_t rho3) noexcept {
    __m512i u10, u20, u30;
    {
        const __m512i vd0 = avx512_gfni_bcast512_nolicm(fd0);
        __m512i d0 = avx512_gfni_ld_vec<kFull64>(p00, i, mask);
        __m512i u01, u02, u03;
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p10, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p01, i, mask);
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u10 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, t), vd0, 0);
            u01 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(vb, t), avx512_gfni_bcast512_nolicm(fd1), 0);
        }
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p20, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p02, i, mask);
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u20 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, t), vd0, 0);
            u02 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(vb, t), avx512_gfni_bcast512_nolicm(fd2), 0);
        }
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p30, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p03, i, mask);
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u30 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, t), vd0, 0);
            u03 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(vb, t), avx512_gfni_bcast512_nolicm(fd3), 0);
        }
        d0 = _mm512_gf2p8affine_epi64_epi8(d0, vd0, 0);
        avx512_gfni_project5_plane<kFull64, kAccum, kHasRho>(
            d0, u01, u02, u03, vB, vC, vD, vB, bp0, len, i, mask, rho1, rho2, rho3);
    }
    LYNX_CLAY_GCC_ZMM_FENCE3(u10, u20, u30);

    __m512i u21, u31;
    {
        const __m512i vd1 = avx512_gfni_bcast512_nolicm(fd1);
        __m512i d1 = avx512_gfni_ld_vec<kFull64>(p11, i, mask);
        __m512i u12, u13;
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p21, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p12, i, mask);
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u21 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, t), vd1, 0);
            u12 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(vb, t), avx512_gfni_bcast512_nolicm(fd2), 0);
        }
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p31, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p13, i, mask);
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u31 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, t), vd1, 0);
            u13 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(vb, t), avx512_gfni_bcast512_nolicm(fd3), 0);
        }
        d1 = _mm512_gf2p8affine_epi64_epi8(d1, vd1, 0);
        avx512_gfni_project5_plane<kFull64, kAccum, kHasRho>(
            u10, d1, u12, u13, vB, vC, vD, vB, bp1, len, i, mask, rho1, rho2, rho3);
    }
    LYNX_CLAY_GCC_ZMM_FENCE4(u20, u30, u21, u31);

    __m512i u32;
    {
        const __m512i vd2 = avx512_gfni_bcast512_nolicm(fd2);
        __m512i d2 = avx512_gfni_ld_vec<kFull64>(p22, i, mask);
        __m512i u23;
        {
            const __m512i va = avx512_gfni_ld_vec<kFull64>(p32, i, mask);
            const __m512i vb = avx512_gfni_ld_vec<kFull64>(p23, i, mask);
            const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
            u32 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, t), vd2, 0);
            u23 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(vb, t), avx512_gfni_bcast512_nolicm(fd3), 0);
        }
        d2 = _mm512_gf2p8affine_epi64_epi8(d2, vd2, 0);
        avx512_gfni_project5_plane<kFull64, kAccum, kHasRho>(
            u20, u21, d2, u23, vB, vC, vD, vB, bp2, len, i, mask, rho1, rho2, rho3);
    }
    LYNX_CLAY_GCC_ZMM_FENCE3(u30, u31, u32);

    {
        const __m512i d3 = _mm512_gf2p8affine_epi64_epi8(
            avx512_gfni_ld_vec<kFull64>(p33, i, mask), avx512_gfni_bcast512_nolicm(fd3), 0);
        avx512_gfni_project5_plane<kFull64, kAccum, kHasRho>(
            u30, u31, u32, d3, vB, vC, vD, vB, bp3, len, i, mask, rho1, rho2, rho3);
    }
}

template <bool kAccum, bool kHasRho>
LYNX_NOINLINE void avx512_gfni_encode_rc4_factored_tail(
    const uint8_t* const p[16],
    uint8_t* const       bp[4],
    std::size_t          len,
    std::size_t          i,
    std::size_t          rem,
    uint8_t              coupling_c,
    const uint8_t        f_rho[4],
    const uint8_t        f_v[4],
    const uint8_t        f_d[4]) noexcept {
    const __mmask64 mask = avx512_gfni_tail_mask(rem);
    const __m512i   vc   = avx512_gfni_bcast512(coupling_c);
    const __m512i   vB   = avx512_gfni_bcast512(static_cast<uint8_t>(f_v[1] ^ f_v[3]));
    const __m512i   vC   = avx512_gfni_bcast512(static_cast<uint8_t>(f_v[2] ^ f_v[3]));
    const __m512i   vD   = avx512_gfni_bcast512(f_v[3]);
    avx512_gfni_encode_fiber_rc4_factored<false, kAccum, kHasRho>(
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
        p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15],
        bp[0], bp[1], bp[2], bp[3], len, i, mask, vc, vB, vC, vD,
        f_d[0], f_d[1], f_d[2], f_d[3], f_rho[1], f_rho[2], f_rho[3]);
}

template <bool kAccum, bool kHasRho>
LYNX_NOINLINE void avx512_gfni_encode_rc4_factored_loop(
    const uint8_t* const p[16],
    uint8_t* const       bp[4],
    std::size_t          len,
    uint8_t              coupling_c,
    const uint8_t        f_rho[4],
    const uint8_t        f_v[4],
    const uint8_t        f_d[4]) noexcept {
    const __m512i vc   = avx512_gfni_bcast512(coupling_c);
    const __m512i vB   = avx512_gfni_bcast512(static_cast<uint8_t>(f_v[1] ^ f_v[3]));
    const __m512i vC   = avx512_gfni_bcast512(static_cast<uint8_t>(f_v[2] ^ f_v[3]));
    const __m512i vD   = avx512_gfni_bcast512(f_v[3]);
    const uint8_t fd0  = f_d[0];
    const uint8_t fd1  = f_d[1];
    const uint8_t fd2  = f_d[2];
    const uint8_t fd3  = f_d[3];
    const uint8_t rho1 = f_rho[1];
    const uint8_t rho2 = f_rho[2];
    const uint8_t rho3 = f_rho[3];

    uint8_t* LYNX_RESTRICT b0 = bp[0];        uint8_t* LYNX_RESTRICT b1 = bp[1];
    uint8_t* LYNX_RESTRICT b2 = bp[2];        uint8_t* LYNX_RESTRICT b3 = bp[3];
    const uint8_t* const* LYNX_RESTRICT pp = p;

    std::size_t i = 0u;
    for (; len - i >= 64u; i += 64u) {
#if defined(__GNUC__) && !defined(__clang__)
        __asm__ volatile("" : "+r"(pp));
#endif
        if (len - i >= 576u) {
            const std::size_t pf = i + 512u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                _mm_prefetch(reinterpret_cast<const char*>(pp[k] + pf), _MM_HINT_NTA);
            }
        }
        avx512_gfni_encode_fiber_rc4_factored<true, kAccum, kHasRho>(
            pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], pp[6], pp[7],
            pp[8], pp[9], pp[10], pp[11], pp[12], pp[13], pp[14], pp[15],
            b0, b1, b2, b3, len, i, static_cast<__mmask64>(~0ULL), vc, vB, vC, vD,
            fd0, fd1, fd2, fd3, rho1, rho2, rho3);
    }
    if (i < len) {
        avx512_gfni_encode_rc4_factored_tail<kAccum, kHasRho>(
            p, bp, len, i, len - i, coupling_c, f_rho, f_v, f_d);
    }
}

template <bool kAccum, bool kAllRows>
LYNX_NOINLINE void avx512_gfni_encode_rc4_dense_loop(
    const uint8_t* const p[16],
    uint8_t* const       bp[4],
    std::size_t          len,
    uint8_t              coupling_c,
    uint32_t             row_mask,
    const uint8_t        h_grp[4][4]) noexcept {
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

/* Full-group hoisted-ZMM loop for ALL len (< 64u masked 1-vec & >= 64u multi-vec + tail):
 * 1 NOINLINE call per group, compile-time specialized kMode (0=dense, 1=xc1, 2=fac_norho, 3=fac_rho) -> 0 %zmm spills! */
template <bool kFull64, bool kAccum, bool kAllRows, int kMode>
LYNX_NOINLINE void avx512_gfni_encode_rc4_64_group_mode(
    const ClayEncodeGroupQ4Args* args,
    uint32_t                     sp0,
    uint32_t                     sp1,
    uint32_t                     sp2,
    uint32_t                     sp3,
    uint32_t                     row_mask,
    uint32_t                     fib_beg,
    uint32_t                     n_fib,
    bool                         compact_bp,
    const uint8_t                f_rho[4],
    const uint8_t                f_v[4],
    const uint8_t                f_d[4]) noexcept {
    const std::size_t     len     = kFull64 ? std::size_t{64u} : args->len;
    const std::size_t     bp_step = 4u * len;
    const __mmask64       tail_m  = kFull64 ? static_cast<__mmask64>(~0ULL) : avx512_gfni_tail_mask(len);
    const uint32_t        s       = args->dim_stride;
    const bool            has_p   = ((args->slot_perm[0] | args->slot_perm[1] | args->slot_perm[2] | args->slot_perm[3]) != 0u);
    const uint32_t        sl0     = has_p ? static_cast<uint32_t>(args->slot_perm[0]) : 0u;
    const uint32_t        sl1     = has_p ? static_cast<uint32_t>(args->slot_perm[1]) : 1u;
    const uint32_t        sl2     = has_p ? static_cast<uint32_t>(args->slot_perm[2]) : 2u;
    const uint32_t        sl3     = has_p ? static_cast<uint32_t>(args->slot_perm[3]) : 3u;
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
    const bool            s_pow2  = ((s & (s - 1u)) == 0u);
    uint32_t              s_sh    = 0u;
    if (s_pow2) {
        uint32_t ts = s;
        while (ts > 1u) { ts >>= 1u; ++s_sh; }
    }
    const uint32_t s_mask = s - 1u;
    const uint32_t step   = 4u * s;

    for (uint32_t fidx = fib_beg; fidx < n_fib; ++fidx) {
        const uint32_t nf = fidx + 8u;
        if (nf < n_fib) {
            const uint32_t nbase = s_pow2
                ? (((nf >> s_sh) << (s_sh + 2u)) + (nf & s_mask))
                : ((((s & (s - 1u)) == 0u) ? (((nf & ~(s - 1u)) << 2u) | (nf & (s - 1u))) : ((nf / s) * step + (nf % s))));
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
            : ((((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s))));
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
        const uint32_t bz0 = compact_bp ? ((fidx - fib_beg) * 4u + sl0) : z0;
        const uint32_t bz1 = compact_bp ? ((fidx - fib_beg) * 4u + sl1) : z1;
        const uint32_t bz2 = compact_bp ? ((fidx - fib_beg) * 4u + sl2) : z2;
        const uint32_t bz3 = compact_bp ? ((fidx - fib_beg) * 4u + sl3) : z3;
        uint8_t* const bp0 = b_par + static_cast<std::size_t>(bz0) * bp_step;
        uint8_t* const bp1 = b_par + static_cast<std::size_t>(bz1) * bp_step;
        uint8_t* const bp2 = b_par + static_cast<std::size_t>(bz2) * bp_step;
        uint8_t* const bp3 = b_par + static_cast<std::size_t>(bz3) * bp_step;
        if constexpr (!kFull64) {
            if constexpr (kMode == 1) {
                (void)row_mask; (void)f_rho; (void)f_v; (void)f_d;
                const __m512i vB = avx512_gfni_bcast512(static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]));
                const __m512i vC = avx512_gfni_bcast512(static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]));
                const __m512i vD = avx512_gfni_bcast512(args->h_grp[0][3]);
                avx512_gfni_encode_fiber_rc4_xorconv1<false, kAccum>(
                    p00, p10, p20, p30, p01, p11, p21, p31,
                    p02, p12, p22, p32, p03, p13, p23, p33,
                    bp0, bp1, bp2, bp3, len, 0u, tail_m, vc, vB, vC, vD);
            } else if constexpr (kMode == 2 || kMode == 3) {
                (void)row_mask;
                const __m512i vB = avx512_gfni_bcast512(static_cast<uint8_t>(f_v[1] ^ f_v[3]));
                const __m512i vC = avx512_gfni_bcast512(static_cast<uint8_t>(f_v[2] ^ f_v[3]));
                const __m512i vD = avx512_gfni_bcast512(f_v[3]);
                avx512_gfni_encode_fiber_rc4_factored<false, kAccum, (kMode == 3)>(
                    p00, p10, p20, p30, p01, p11, p21, p31,
                    p02, p12, p22, p32, p03, p13, p23, p33,
                    bp0, bp1, bp2, bp3, len, 0u, tail_m,
                    vc, vB, vC, vD, f_d[0], f_d[1], f_d[2], f_d[3], f_rho[1], f_rho[2], f_rho[3]);
            } else {
                (void)f_rho; (void)f_v; (void)f_d;
                avx512_gfni_encode_fiber_rc4<false, kAccum, kAllRows>(
                    p00, p10, p20, p30, p01, p11, p21, p31,
                    p02, p12, p22, p32, p03, p13, p23, p33,
                    bp0, bp1, bp2, bp3, len, 0u, tail_m, vc, row_mask, args->h_grp);
            }
        } else {
            if constexpr (kMode == 1) {
                (void)row_mask; (void)f_rho; (void)f_v; (void)f_d;
                const __m512i vB = avx512_gfni_bcast512(static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]));
                const __m512i vC = avx512_gfni_bcast512(static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]));
                const __m512i vD = avx512_gfni_bcast512(args->h_grp[0][3]);
                avx512_gfni_encode_fiber_rc4_xorconv1<true, kAccum>(
                    p00, p10, p20, p30, p01, p11, p21, p31,
                    p02, p12, p22, p32, p03, p13, p23, p33,
                    bp0, bp1, bp2, bp3, 64u, 0u, static_cast<__mmask64>(~0ULL), vc, vB, vC, vD);
            } else if constexpr (kMode == 2 || kMode == 3) {
                (void)row_mask;
                const __m512i vB = avx512_gfni_bcast512(static_cast<uint8_t>(f_v[1] ^ f_v[3]));
                const __m512i vC = avx512_gfni_bcast512(static_cast<uint8_t>(f_v[2] ^ f_v[3]));
                const __m512i vD = avx512_gfni_bcast512(f_v[3]);
                avx512_gfni_encode_fiber_rc4_factored<true, kAccum, (kMode == 3)>(
                    p00, p10, p20, p30, p01, p11, p21, p31,
                    p02, p12, p22, p32, p03, p13, p23, p33,
                    bp0, bp1, bp2, bp3, 64u, 0u, static_cast<__mmask64>(~0ULL),
                    vc, vB, vC, vD, f_d[0], f_d[1], f_d[2], f_d[3], f_rho[1], f_rho[2], f_rho[3]);
            } else {
                (void)f_rho; (void)f_v; (void)f_d;
                avx512_gfni_encode_fiber_rc4<true, kAccum, kAllRows>(
                    p00, p10, p20, p30, p01, p11, p21, p31,
                    p02, p12, p22, p32, p03, p13, p23, p33,
                    bp0, bp1, bp2, bp3, 64u, 0u, static_cast<__mmask64>(~0ULL), vc, row_mask, args->h_grp);
            }
        }
    }
}

template <bool kFull64, bool kAccum, bool kAllRows>
inline void avx512_gfni_encode_rc4_64_group(
    const ClayEncodeGroupQ4Args* args,
    uint32_t                     sp0,
    uint32_t                     sp1,
    uint32_t                     sp2,
    uint32_t                     sp3,
    uint32_t                     row_mask,
    uint32_t                     fib_beg,
    uint32_t                     n_fib,
    bool                         compact_bp) noexcept {
    uint8_t f_rho[4] = {1u, 1u, 1u, 1u};
    uint8_t f_v[4]   = {0u, 0u, 0u, 0u};
    uint8_t f_d[4]   = {1u, 1u, 1u, 1u};
    if constexpr (kAllRows) {
        if (avx512_gfni_is_xor_conv1(args->h_grp)) {
            avx512_gfni_encode_rc4_64_group_mode<kFull64, kAccum, true, 1>(
                args, sp0, sp1, sp2, sp3, row_mask, fib_beg, n_fib, compact_bp, f_rho, f_v, f_d);
            return;
        }
        (void)f_rho; (void)f_v; (void)f_d;
    }
    avx512_gfni_encode_rc4_64_group_mode<kFull64, kAccum, kAllRows, 0>(
        args, sp0, sp1, sp2, sp3, row_mask, fib_beg, n_fib, compact_bp, f_rho, f_v, f_d);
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
            __m512i a0 = _mm512_gf2p8affine_epi64_epi8(d0, h0, 0);
            if constexpr (kAccum) {
                a0 = _mm512_ternarylogic_epi32(a0,
                    _mm512_gf2p8affine_epi64_epi8(v10, avx512_gfni_bcast512(args->h_grp_c[r][1]), 0),
                    avx512_gfni_ld_vec<kFull64>(bp0, roff, mask), 0x96);
            } else {
                a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(v10, avx512_gfni_bcast512(args->h_grp_c[r][1]), 0));
            }
            a0 = _mm512_ternarylogic_epi32(a0,
                _mm512_gf2p8affine_epi64_epi8(v20, avx512_gfni_bcast512(args->h_grp_c[r][2]), 0),
                _mm512_gf2p8affine_epi64_epi8(v30, avx512_gfni_bcast512(args->h_grp_c[r][3]), 0), 0x96);
            avx512_gfni_st_vec<kFull64>(bp0, roff, mask, a0);
            __m512i a1 = _mm512_gf2p8affine_epi64_epi8(v10, hc10, 0);
            __m512i a2 = _mm512_gf2p8affine_epi64_epi8(v20, hc10, 0);
            __m512i a3 = _mm512_gf2p8affine_epi64_epi8(v30, hc10, 0);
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
        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
        u10 = _mm512_xor_si512(va, t);
        u01 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(in_p[2][0], i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(in_p[0][2], i, mask);
        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
        u20 = _mm512_xor_si512(va, t);
        u02 = _mm512_xor_si512(vb, t);
    }
    {
        const __m512i va = avx512_gfni_ld_vec<kFull64>(in_p[2][1], i, mask);
        const __m512i vb = avx512_gfni_ld_vec<kFull64>(in_p[1][2], i, mask);
        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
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

        __m512i a0 = _mm512_gf2p8affine_epi64_epi8(d0, h0, 0);
        if constexpr (kAccum) {
            a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(u01, h1, 0), avx512_gfni_ld_vec<kFull64>(bp0, roff, mask), 0x96);
        } else {
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(u01, h1, 0));
        }
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(u02, h2, 0), _mm512_gf2p8affine_epi64_epi8(v30, hc3, 0), 0x96);
        avx512_gfni_st_vec<kFull64>(bp0, roff, mask, a0);

        __m512i a1 = _mm512_gf2p8affine_epi64_epi8(u10, h0, 0);
        if constexpr (kAccum) {
            a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(d1, h1, 0), avx512_gfni_ld_vec<kFull64>(bp1, roff, mask), 0x96);
        } else {
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(d1, h1, 0));
        }
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(u12, h2, 0), _mm512_gf2p8affine_epi64_epi8(v31, hc3, 0), 0x96);
        avx512_gfni_st_vec<kFull64>(bp1, roff, mask, a1);

        __m512i a2 = _mm512_gf2p8affine_epi64_epi8(u20, h0, 0);
        if constexpr (kAccum) {
            a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8affine_epi64_epi8(u21, h1, 0), avx512_gfni_ld_vec<kFull64>(bp2, roff, mask), 0x96);
        } else {
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(u21, h1, 0));
        }
        a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8affine_epi64_epi8(d2, h2, 0), _mm512_gf2p8affine_epi64_epi8(v32, hc3, 0), 0x96);
        avx512_gfni_st_vec<kFull64>(bp2, roff, mask, a2);

        __m512i a3 = _mm512_gf2p8affine_epi64_epi8(v30, avx512_gfni_bcast512(args->h_grp_c1[r][0]), 0);
        if constexpr (kAccum) {
            a3 = _mm512_ternarylogic_epi32(a3,
                _mm512_gf2p8affine_epi64_epi8(v31, avx512_gfni_bcast512(args->h_grp_c1[r][1]), 0),
                avx512_gfni_ld_vec<kFull64>(bp3, roff, mask), 0x96);
        } else {
            a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(v31, avx512_gfni_bcast512(args->h_grp_c1[r][1]), 0));
        }
        a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(v32, avx512_gfni_bcast512(args->h_grp_c1[r][2]), 0));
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
    const __m512i   t    = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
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

        __m512i a0 = _mm512_gf2p8affine_epi64_epi8(d0, h0, 0);
        if constexpr (kAccum) {
            a0 = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(mask, bp[0] + roff), a0, _mm512_gf2p8affine_epi64_epi8(u01, h1, 0), 0x96);
        } else {
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(u01, h1, 0));
        }
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(v20, hc2, 0), _mm512_gf2p8affine_epi64_epi8(v30, hc3, 0), 0x96);
        _mm512_mask_storeu_epi8(bp[0] + roff, mask, a0);

        __m512i a1 = _mm512_gf2p8affine_epi64_epi8(u10, h0, 0);
        if constexpr (kAccum) {
            a1 = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(mask, bp[1] + roff), a1, _mm512_gf2p8affine_epi64_epi8(d1, h1, 0), 0x96);
        } else {
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(d1, h1, 0));
        }
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(v21, hc2, 0), _mm512_gf2p8affine_epi64_epi8(v31, hc3, 0), 0x96);
        _mm512_mask_storeu_epi8(bp[1] + roff, mask, a1);

        __m512i a2 = _mm512_gf2p8affine_epi64_epi8(v20, hc10, 0);
        if constexpr (kAccum) {
            a2 = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(mask, bp[2] + roff), a2, _mm512_gf2p8affine_epi64_epi8(v21, hc11, 0), 0x96);
        } else {
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(v21, hc11, 0));
        }
        _mm512_mask_storeu_epi8(bp[2] + roff, mask, a2);

        __m512i a3 = _mm512_gf2p8affine_epi64_epi8(v30, hc10, 0);
        if constexpr (kAccum) {
            a3 = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(mask, bp[3] + roff), a3, _mm512_gf2p8affine_epi64_epi8(v31, hc11, 0), 0x96);
        } else {
            a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(v31, hc11, 0));
        }
        _mm512_mask_storeu_epi8(bp[3] + roff, mask, a3);
    }
}

template <bool kFull64, bool kAccum>
inline void avx512_gfni_project4_2col_plane(
    __m512i x0, __m512i x1,
    __m512i vB, __m512i vC, __m512i vD,
    uint8_t* LYNX_RESTRICT bp,
    std::size_t len,
    std::size_t i,
    __mmask64   mask) noexcept {
    const __m512i s  = _mm512_xor_si512(x0, x1);
    const __m512i p  = _mm512_gf2p8affine_epi64_epi8(s, vB, 0);
    const __m512i q  = _mm512_gf2p8affine_epi64_epi8(s, vC, 0);
    const __m512i w  = _mm512_xor_si512(
        _mm512_gf2p8affine_epi64_epi8(x1, vC, 0),
        _mm512_gf2p8affine_epi64_epi8(s,  vD, 0));
    const __m512i pq = _mm512_xor_si512(p, q);
    __m512i y0 = _mm512_ternarylogic_epi32(x0, pq, w, 0x96);
    __m512i y1 = _mm512_ternarylogic_epi32(x1, p,  w, 0x96);
    __m512i y2 = _mm512_xor_si512(q, w);
    __m512i y3 = w;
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

template <bool kAccum>
LYNX_NOINLINE void avx512_gfni_encode_rc2_xorconv1_loop(
    const ClayEncodeGroupQ4Args* args,
    const uint8_t* const         p[8],
    uint8_t* const               bp[4],
    std::size_t                  len,
    uint8_t                      coupling_c) noexcept {
    const __m512i vc = avx512_gfni_bcast512(coupling_c);
    const __m512i vB = avx512_gfni_bcast512(static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]));
    const __m512i vC = avx512_gfni_bcast512(static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]));
    const __m512i vD = avx512_gfni_bcast512(args->h_grp[0][3]);
    std::size_t i = 0u;
    for (; len - i >= 64u; i += 64u) {
        const __m512i va    = _mm512_loadu_si512(p[1] + i);
        const __m512i vb    = _mm512_loadu_si512(p[4] + i);
        const __m512i t     = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
        const __m512i u10   = _mm512_xor_si512(va, t);
        const __m512i u01   = _mm512_xor_si512(vb, t);
        const __m512i v20   = _mm512_loadu_si512(p[2] + i);
        const __m512i v30   = _mm512_loadu_si512(p[3] + i);
        const __m512i c_v20 = _mm512_gf2p8affine_epi64_epi8(v20, vc, 0);
        const __m512i c_v30 = _mm512_gf2p8affine_epi64_epi8(v30, vc, 0);
        avx512_gfni_project5_plane<true, kAccum>(
            _mm512_loadu_si512(p[0] + i), u01, c_v20, c_v30, vB, vC, vD, vB, bp[0], len, i, static_cast<__mmask64>(~0ULL));
        const __m512i x20   = _mm512_xor_si512(v20, c_v20);
        const __m512i x30   = _mm512_xor_si512(v30, c_v30);
        const __m512i v21   = _mm512_loadu_si512(p[6] + i);
        const __m512i v31   = _mm512_loadu_si512(p[7] + i);
        const __m512i c_v21 = _mm512_gf2p8affine_epi64_epi8(v21, vc, 0);
        const __m512i c_v31 = _mm512_gf2p8affine_epi64_epi8(v31, vc, 0);
        avx512_gfni_project5_plane<true, kAccum>(
            u10, _mm512_loadu_si512(p[5] + i), c_v21, c_v31, vB, vC, vD, vB, bp[1], len, i, static_cast<__mmask64>(~0ULL));
        avx512_gfni_project4_2col_plane<true, kAccum>(
            x20, _mm512_xor_si512(v21, c_v21), vB, vC, vD, bp[2], len, i, static_cast<__mmask64>(~0ULL));
        avx512_gfni_project4_2col_plane<true, kAccum>(
            x30, _mm512_xor_si512(v31, c_v31), vB, vC, vD, bp[3], len, i, static_cast<__mmask64>(~0ULL));
    }
    if (i < len) {
        avx512_gfni_encode_rc2_tail<kAccum>(args, p, bp, len, i, coupling_c, 0x0Fu);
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
    const uint8_t* const* pp = p;
    uint8_t* LYNX_RESTRICT b0 = bp[0];      uint8_t* LYNX_RESTRICT b1 = bp[1];
    uint8_t* LYNX_RESTRICT b2 = bp[2];      uint8_t* LYNX_RESTRICT b3 = bp[3];
    std::size_t i = 0u;
    for (; len - i >= 64u; i += 64u) {
        if (len - i >= 576u) {
            const std::size_t pf = i + 512u;
            for (uint32_t k = 0u; k < 8u; ++k) {
                _mm_prefetch(reinterpret_cast<const char*>(pp[k] + pf), _MM_HINT_NTA);
            }
        }
        const __m512i d0  = _mm512_loadu_si512(pp[0] + i);
        const __m512i va  = _mm512_loadu_si512(pp[1] + i);
        const __m512i v20 = _mm512_loadu_si512(pp[2] + i);
        const __m512i v30 = _mm512_loadu_si512(pp[3] + i);
        const __m512i vb  = _mm512_loadu_si512(pp[4] + i);
        const __m512i d1  = _mm512_loadu_si512(pp[5] + i);
        const __m512i v21 = _mm512_loadu_si512(pp[6] + i);
        const __m512i v31 = _mm512_loadu_si512(pp[7] + i);
        const __m512i vc  = avx512_gfni_bcast512_nolicm(coupling_c);
        const __m512i t   = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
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

            __m512i a0 = _mm512_gf2p8affine_epi64_epi8(d0, h0, 0);
            if constexpr (kAccum) {
                a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(u01, h1, 0), _mm512_loadu_si512(b0 + roff), 0x96);
            } else {
                a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(u01, h1, 0));
            }
            a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(v20, hc2, 0), _mm512_gf2p8affine_epi64_epi8(v30, hc3, 0), 0x96);
            _mm512_storeu_si512(b0 + roff, a0);

            __m512i a1 = _mm512_gf2p8affine_epi64_epi8(u10, h0, 0);
            if constexpr (kAccum) {
                a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(d1, h1, 0), _mm512_loadu_si512(b1 + roff), 0x96);
            } else {
                a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(d1, h1, 0));
            }
            a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(v21, hc2, 0), _mm512_gf2p8affine_epi64_epi8(v31, hc3, 0), 0x96);
            _mm512_storeu_si512(b1 + roff, a1);

            __m512i a2 = _mm512_gf2p8affine_epi64_epi8(v20, hc10, 0);
            if constexpr (kAccum) {
                a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8affine_epi64_epi8(v21, hc11, 0), _mm512_loadu_si512(b2 + roff), 0x96);
            } else {
                a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(v21, hc11, 0));
            }
            _mm512_storeu_si512(b2 + roff, a2);

            __m512i a3 = _mm512_gf2p8affine_epi64_epi8(v30, hc10, 0);
            if constexpr (kAccum) {
                a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8affine_epi64_epi8(v31, hc11, 0), _mm512_loadu_si512(b3 + roff), 0x96);
            } else {
                a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(v31, hc11, 0));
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
    const std::size_t len        = args->len;
    const uint32_t    alpha      = args->alpha;
    const uint32_t    s          = args->dim_stride;
    const uint32_t    step       = 4u * s;
    const uint32_t    real_cnt   = args->real_cnt;
    const bool        accum      = (args->accumulate != 0u);
    const uint8_t     c          = args->coupling_c;
    const uint32_t    n_fib_tot  = alpha >> 2u;
    const uint32_t    fib_beg    = args->fiber_begin;
    const uint32_t    n_fib      = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    if (fib_beg >= n_fib) {
        return;
    }
    const bool        compact_bp = ((args->reserved0 & 1u) != 0u);
    const bool        has_p_sl   = ((args->slot_perm[0] | args->slot_perm[1] | args->slot_perm[2] | args->slot_perm[3]) != 0u);
    const uint32_t    sl0        = has_p_sl ? static_cast<uint32_t>(args->slot_perm[0]) : 0u;
    const uint32_t    sl1        = has_p_sl ? static_cast<uint32_t>(args->slot_perm[1]) : 1u;
    const uint32_t    sl2        = has_p_sl ? static_cast<uint32_t>(args->slot_perm[2]) : 2u;
    const uint32_t    sl3        = has_p_sl ? static_cast<uint32_t>(args->slot_perm[3]) : 3u;
    const bool        has_perm   = ((args->slot_perm[0] | args->slot_perm[1] |
                                     args->slot_perm[2] | args->slot_perm[3]) != 0u);
    const uint32_t    sp0        = (has_perm ? static_cast<uint32_t>(args->slot_perm[0]) : 0u) * s;
    const uint32_t    sp1        = (has_perm ? static_cast<uint32_t>(args->slot_perm[1]) : 1u) * s;
    const uint32_t    sp2        = (has_perm ? static_cast<uint32_t>(args->slot_perm[2]) : 2u) * s;
    const uint32_t    sp3        = (has_perm ? static_cast<uint32_t>(args->slot_perm[3]) : 3u) * s;
    const bool        s_pow2     = ((s & (s - 1u)) == 0u);
    uint32_t          s_sh       = 0u;
    if (s_pow2) {
        uint32_t ts = s;
        while (ts > 1u) { ts >>= 1u; ++s_sh; }
    }
    const uint32_t s_mask = s - 1u;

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
        if (len <= 64u && (all_d || all_sp)) {
            if (len < 64u) {
                if (row_mask == 0x0Fu) {
                    if (accum) avx512_gfni_encode_rc4_64_group<false, true, true>(args, sp0, sp1, sp2, sp3, row_mask, fib_beg, n_fib, compact_bp);
                    else       avx512_gfni_encode_rc4_64_group<false, false, true>(args, sp0, sp1, sp2, sp3, row_mask, fib_beg, n_fib, compact_bp);
                } else {
                    if (accum) avx512_gfni_encode_rc4_64_group<false, true, false>(args, sp0, sp1, sp2, sp3, row_mask, fib_beg, n_fib, compact_bp);
                    else       avx512_gfni_encode_rc4_64_group<false, false, false>(args, sp0, sp1, sp2, sp3, row_mask, fib_beg, n_fib, compact_bp);
                }
            } else {
                if (row_mask == 0x0Fu) {
                    if (accum) avx512_gfni_encode_rc4_64_group<true, true, true>(args, sp0, sp1, sp2, sp3, row_mask, fib_beg, n_fib, compact_bp);
                    else       avx512_gfni_encode_rc4_64_group<true, false, true>(args, sp0, sp1, sp2, sp3, row_mask, fib_beg, n_fib, compact_bp);
                } else {
                    if (accum) avx512_gfni_encode_rc4_64_group<true, true, false>(args, sp0, sp1, sp2, sp3, row_mask, fib_beg, n_fib, compact_bp);
                    else       avx512_gfni_encode_rc4_64_group<true, false, false>(args, sp0, sp1, sp2, sp3, row_mask, fib_beg, n_fib, compact_bp);
                }
            }
            return;
        }
        int     rc4_mode = 0; /* 0 = dense, 1 = xc1, 2 = fac_norho, 3 = fac_rho */
        uint8_t f_rho[4]{}, f_v[4]{}, f_d[4]{};
        if (row_mask == 0x0Fu) {
            if (avx512_gfni_is_xor_conv1(args->h_grp)) {
                rc4_mode = 1;
            }
        }
        for (uint32_t fidx = fib_beg; fidx < n_fib; ++fidx) {
            const uint32_t base = s_pow2
                ? (((fidx >> s_sh) << (s_sh + 2u)) + (fidx & s_mask))
                : ((((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s))));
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
            const uint32_t bz0 = compact_bp ? ((fidx - fib_beg) * 4u + sl0) : z0;
            const uint32_t bz1 = compact_bp ? ((fidx - fib_beg) * 4u + sl1) : z1;
            const uint32_t bz2 = compact_bp ? ((fidx - fib_beg) * 4u + sl2) : z2;
            const uint32_t bz3 = compact_bp ? ((fidx - fib_beg) * 4u + sl3) : z3;
            uint8_t* const bp[4] = {
                args->b_par + static_cast<std::size_t>(bz0) * 4u * len,
                args->b_par + static_cast<std::size_t>(bz1) * 4u * len,
                args->b_par + static_cast<std::size_t>(bz2) * 4u * len,
                args->b_par + static_cast<std::size_t>(bz3) * 4u * len
            };

            if (row_mask == 0x0Fu) {
                if (rc4_mode == 1) {
                    if (accum) avx512_gfni_encode_rc4_xorconv1_loop<true>(p, bp, len, c, args->h_grp);
                    else       avx512_gfni_encode_rc4_xorconv1_loop<false>(p, bp, len, c, args->h_grp);
                } else if (rc4_mode == 2) {
                    if (accum) avx512_gfni_encode_rc4_factored_loop<true, false>(p, bp, len, c, f_rho, f_v, f_d);
                    else       avx512_gfni_encode_rc4_factored_loop<false, false>(p, bp, len, c, f_rho, f_v, f_d);
                } else if (rc4_mode == 3) {
                    if (accum) avx512_gfni_encode_rc4_factored_loop<true, true>(p, bp, len, c, f_rho, f_v, f_d);
                    else       avx512_gfni_encode_rc4_factored_loop<false, true>(p, bp, len, c, f_rho, f_v, f_d);
                } else {
                    if (accum) avx512_gfni_encode_rc4_dense_loop<true, true>(p, bp, len, c, row_mask, args->h_grp);
                    else       avx512_gfni_encode_rc4_dense_loop<false, true>(p, bp, len, c, row_mask, args->h_grp);
                }
            } else {
                if (accum) avx512_gfni_encode_rc4_dense_loop<true, false>(p, bp, len, c, row_mask, args->h_grp);
                else       avx512_gfni_encode_rc4_dense_loop<false, false>(p, bp, len, c, row_mask, args->h_grp);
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
        bool rc2_xc1 = (rc2_mask == 0x0Fu) && avx512_gfni_is_xor_conv1(args->h_grp);
        if (rc2_xc1) {
            const uint8_t c1 = static_cast<uint8_t>(c ^ 1u);
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (args->h_grp_c[r][2]  != avx512_gfni_gf8_byte(c,  args->h_grp[r][2]) ||
                    args->h_grp_c[r][3]  != avx512_gfni_gf8_byte(c,  args->h_grp[r][3]) ||
                    args->h_grp_c1[r][0] != avx512_gfni_gf8_byte(c1, args->h_grp[r][0]) ||
                    args->h_grp_c1[r][1] != avx512_gfni_gf8_byte(c1, args->h_grp[r][1])) {
                    rc2_xc1 = false;
                    break;
                }
            }
        }
        for (uint32_t fidx = fib_beg; fidx < n_fib; ++fidx) {
            const uint32_t base = s_pow2
                ? (((fidx >> s_sh) << (s_sh + 2u)) + (fidx & s_mask))
                : ((((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s))));
            const uint32_t z0 = base + sp0, z1 = base + sp1, z2 = base + sp2, z3 = base + sp3;
            const uint8_t* const p[8] = {
                avx512_gfni_resolve_src(args, 0u, z0), avx512_gfni_resolve_src(args, 0u, z1),
                avx512_gfni_resolve_src(args, 0u, z2), avx512_gfni_resolve_src(args, 0u, z3),
                avx512_gfni_resolve_src(args, 1u, z0), avx512_gfni_resolve_src(args, 1u, z1),
                avx512_gfni_resolve_src(args, 1u, z2), avx512_gfni_resolve_src(args, 1u, z3)
            };
            const uint32_t bz0 = compact_bp ? ((fidx - fib_beg) * 4u + sl0) : z0;
            const uint32_t bz1 = compact_bp ? ((fidx - fib_beg) * 4u + sl1) : z1;
            const uint32_t bz2 = compact_bp ? ((fidx - fib_beg) * 4u + sl2) : z2;
            const uint32_t bz3 = compact_bp ? ((fidx - fib_beg) * 4u + sl3) : z3;
            uint8_t* const bp[4] = {
                args->b_par + static_cast<std::size_t>(bz0) * 4u * len,
                args->b_par + static_cast<std::size_t>(bz1) * 4u * len,
                args->b_par + static_cast<std::size_t>(bz2) * 4u * len,
                args->b_par + static_cast<std::size_t>(bz3) * 4u * len
            };
            if (rc2_xc1) {
                if (accum) {
                    avx512_gfni_encode_rc2_xorconv1_loop<true>(args, p, bp, len, c);
                } else {
                    avx512_gfni_encode_rc2_xorconv1_loop<false>(args, p, bp, len, c);
                }
            } else if (rc2_mask == 0x0Fu) {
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
    for (uint32_t fidx = fib_beg; fidx < n_fib; ++fidx) {
        const uint32_t base = s_pow2
            ? (((fidx >> s_sh) << (s_sh + 2u)) + (fidx & s_mask))
            : ((((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s))));
        const uint32_t z_f[4] = { base + sp0, base + sp1, base + sp2, base + sp3 };
        const uint8_t* in_p[4][4];
        for (uint32_t j = 0u; j < real_cnt; ++j) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                in_p[u][j] = avx512_gfni_resolve_src(args, j, z_f[u]);
            }
        }
        const uint32_t bz0 = compact_bp ? ((fidx - fib_beg) * 4u + sl0) : z_f[0];
        const uint32_t bz1 = compact_bp ? ((fidx - fib_beg) * 4u + sl1) : z_f[1];
        const uint32_t bz2 = compact_bp ? ((fidx - fib_beg) * 4u + sl2) : z_f[2];
        const uint32_t bz3 = compact_bp ? ((fidx - fib_beg) * 4u + sl3) : z_f[3];
        uint8_t* const bp0 = args->b_par + static_cast<std::size_t>(bz0) * 4u * len;
        uint8_t* const bp1 = args->b_par + static_cast<std::size_t>(bz1) * 4u * len;
        uint8_t* const bp2 = args->b_par + static_cast<std::size_t>(bz2) * 4u * len;
        uint8_t* const bp3 = args->b_par + static_cast<std::size_t>(bz3) * 4u * len;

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

LYNX_NOINLINE void clay_uncouple_parity_q4_avx512_gfni(
    const ClayUncoupleParityQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->alpha < 4u || args->dim_stride == 0u) {
        return;
    }
    const std::size_t len        = args->len;
    const std::size_t sub_b      = args->subpacket_bytes;
    const uint32_t    alpha      = args->alpha;
    const uint32_t    s          = args->dim_stride;
    const uint32_t    step       = 4u * s;
    const uint32_t    n_fib_tot  = alpha >> 2u;
    const uint32_t    fib_beg    = args->fiber_begin;
    const uint32_t    fib_end    = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    if (fib_beg >= fib_end) {
        return;
    }
    const bool        compact_bp = ((args->reserved[0] & 1u) != 0u);
    const bool        has_rs     = ((args->row_scale[0] | args->row_scale[1] |
                                     args->row_scale[2] | args->row_scale[3]) != 0u) &&
                                   !(args->row_scale[0] == 1u && args->row_scale[1] == 1u &&
                                     args->row_scale[2] == 1u && args->row_scale[3] == 1u);
    const uint8_t     rs[4]      = {
        has_rs ? args->row_scale[0] : static_cast<uint8_t>(1u),
        has_rs ? args->row_scale[1] : static_cast<uint8_t>(1u),
        has_rs ? args->row_scale[2] : static_cast<uint8_t>(1u),
        has_rs ? args->row_scale[3] : static_cast<uint8_t>(1u)
    };

    const __m512i     vc         = avx512_gfni_bcast512(args->coupling_c);
    const bool        want_nt    = (args->use_nt_stores != 0u) && ((len & 63u) == 0u) && (len >= 64u);
    bool              did_nt     = false;

    if (len == 64u && !want_nt) {
        uint8_t* const p0 = args->parity_ptrs[0];
        uint8_t* const p1 = args->parity_ptrs[1];
        uint8_t* const p2 = args->parity_ptrs[2];
        uint8_t* const p3 = args->parity_ptrs[3];
        const uint16_t* const l0 = args->l2p_ptrs[0];
        const uint16_t* const l1 = args->l2p_ptrs[1];
        const uint16_t* const l2 = args->l2p_ptrs[2];
        const uint16_t* const l3 = args->l2p_ptrs[3];
        const uint8_t* const  bp = args->b_par;
        for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
            const uint32_t base = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
            const uint32_t z0 = base, z1 = base + s, z2 = base + 2u * s, z3 = base + 3u * s;
            const uint32_t b0 = compact_bp ? ((fidx - fib_beg) * 4u + 0u) : z0;
            const uint32_t b1 = compact_bp ? ((fidx - fib_beg) * 4u + 1u) : z1;
            const uint32_t b2 = compact_bp ? ((fidx - fib_beg) * 4u + 2u) : z2;
            const uint32_t b3 = compact_bp ? ((fidx - fib_beg) * 4u + 3u) : z3;
            auto ld_r = [&](uint32_t bz, uint32_t r) noexcept -> __m512i {
                __m512i v = _mm512_loadu_si512(bp + (static_cast<std::size_t>(bz) * 4u + r) * 64u);
                return (has_rs && rs[r] != 1u) ? _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(rs[r]), 0) : v;
            };
            _mm512_storeu_si512(p0 + static_cast<std::size_t>(l0[z0]) * sub_b, ld_r(b0, 0u));
            _mm512_storeu_si512(p1 + static_cast<std::size_t>(l1[z1]) * sub_b, ld_r(b1, 1u));
            _mm512_storeu_si512(p2 + static_cast<std::size_t>(l2[z2]) * sub_b, ld_r(b2, 2u));
            _mm512_storeu_si512(p3 + static_cast<std::size_t>(l3[z3]) * sub_b, ld_r(b3, 3u));
            auto cp64 = [&](uint8_t* o1, uint8_t* o2, __m512i va, __m512i vb) noexcept {
                const __m512i t = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
                _mm512_storeu_si512(o1, _mm512_xor_si512(va, t));
                _mm512_storeu_si512(o2, _mm512_xor_si512(vb, t));
            };
            cp64(p0 + static_cast<std::size_t>(l0[z1]) * sub_b, p1 + static_cast<std::size_t>(l1[z0]) * sub_b, ld_r(b1, 0u), ld_r(b0, 1u));
            cp64(p0 + static_cast<std::size_t>(l0[z2]) * sub_b, p2 + static_cast<std::size_t>(l2[z0]) * sub_b, ld_r(b2, 0u), ld_r(b0, 2u));
            cp64(p1 + static_cast<std::size_t>(l1[z2]) * sub_b, p2 + static_cast<std::size_t>(l2[z1]) * sub_b, ld_r(b2, 1u), ld_r(b1, 2u));
            cp64(p0 + static_cast<std::size_t>(l0[z3]) * sub_b, p3 + static_cast<std::size_t>(l3[z0]) * sub_b, ld_r(b3, 0u), ld_r(b0, 3u));
            cp64(p1 + static_cast<std::size_t>(l1[z3]) * sub_b, p3 + static_cast<std::size_t>(l3[z1]) * sub_b, ld_r(b3, 1u), ld_r(b1, 3u));
            cp64(p2 + static_cast<std::size_t>(l2[z3]) * sub_b, p3 + static_cast<std::size_t>(l3[z2]) * sub_b, ld_r(b3, 2u), ld_r(b2, 3u));
        }
        return;
    }

    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        const uint32_t base   = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
        const uint32_t z_f[4] = { base, base + s, base + 2u * s, base + 3u * s };
        const uint32_t bp_z[4] = {
            compact_bp ? ((fidx - fib_beg) * 4u + 0u) : z_f[0],
            compact_bp ? ((fidx - fib_beg) * 4u + 1u) : z_f[1],
            compact_bp ? ((fidx - fib_beg) * 4u + 2u) : z_f[2],
            compact_bp ? ((fidx - fib_beg) * 4u + 3u) : z_f[3]
        };
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint8_t* dst = args->parity_ptrs[u] +
                static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
            const uint8_t* src = args->b_par +
                (static_cast<std::size_t>(bp_z[u]) * 4u + u) * len;
            const bool sc_u = (rs[u] != 1u);
            const __m512i vr_u = avx512_gfni_bcast512(rs[u]);
            if (want_nt && ((reinterpret_cast<std::uintptr_t>(dst) & 63u) == 0u)) {
                did_nt = true;
                std::size_t i = 0u;
                for (; len - i >= 128u; i += 128u) {
                    __m512i v0 = _mm512_loadu_si512(src + i);
                    __m512i v1 = _mm512_loadu_si512(src + i + 64u);
                    if (sc_u) {
                        v0 = _mm512_gf2p8affine_epi64_epi8(v0, vr_u, 0);
                        v1 = _mm512_gf2p8affine_epi64_epi8(v1, vr_u, 0);
                    }
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v0);
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64u), v1);
                }
                for (; i < len; i += 64u) {
                    __m512i v0 = _mm512_loadu_si512(src + i);
                    if (sc_u) v0 = _mm512_gf2p8affine_epi64_epi8(v0, vr_u, 0);
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v0);
                }
            } else {
                std::size_t i = 0u;
                for (; len - i >= 128u; i += 128u) {
                    __m512i v0 = _mm512_loadu_si512(src + i);
                    __m512i v1 = _mm512_loadu_si512(src + i + 64u);
                    if (sc_u) {
                        v0 = _mm512_gf2p8affine_epi64_epi8(v0, vr_u, 0);
                        v1 = _mm512_gf2p8affine_epi64_epi8(v1, vr_u, 0);
                    }
                    _mm512_storeu_si512(dst + i, v0);
                    _mm512_storeu_si512(dst + i + 64u, v1);
                }
                for (; len - i >= 64u; i += 64u) {
                    __m512i v0 = _mm512_loadu_si512(src + i);
                    if (sc_u) v0 = _mm512_gf2p8affine_epi64_epi8(v0, vr_u, 0);
                    _mm512_storeu_si512(dst + i, v0);
                }
                if (i < len) {
                    const __mmask64 m = avx512_gfni_tail_mask(len - i);
                    __m512i v0 = _mm512_maskz_loadu_epi8(m, src + i);
                    if (sc_u) v0 = _mm512_gf2p8affine_epi64_epi8(v0, vr_u, 0);
                    _mm512_mask_storeu_epi8(dst + i, m, v0);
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
                    (static_cast<std::size_t>(bp_z[u]) * 4u + j) * len;
                const uint8_t* bp2 = args->b_par +
                    (static_cast<std::size_t>(bp_z[j]) * 4u + u) * len;
                const bool sc_j = (rs[j] != 1u);
                const bool sc_u = (rs[u] != 1u);
                const __m512i vr_j = avx512_gfni_bcast512(rs[j]);
                const __m512i vr_u = avx512_gfni_bcast512(rs[u]);
                const bool nt_pair = want_nt &&
                    ((reinterpret_cast<std::uintptr_t>(out1) & 63u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(out2) & 63u) == 0u);
                if (nt_pair) {
                    did_nt = true;
                    std::size_t i = 0u;
                    for (; len - i >= 128u; i += 128u) {
                        __m512i va0 = _mm512_loadu_si512(bp1 + i);
                        __m512i vb0 = _mm512_loadu_si512(bp2 + i);
                        __m512i va1 = _mm512_loadu_si512(bp1 + i + 64u);
                        __m512i vb1 = _mm512_loadu_si512(bp2 + i + 64u);
                        if (sc_j) { va0 = _mm512_gf2p8affine_epi64_epi8(va0, vr_j, 0); va1 = _mm512_gf2p8affine_epi64_epi8(va1, vr_j, 0); }
                        if (sc_u) { vb0 = _mm512_gf2p8affine_epi64_epi8(vb0, vr_u, 0); vb1 = _mm512_gf2p8affine_epi64_epi8(vb1, vr_u, 0); }
                        const __m512i t0  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va0, vb0), vc, 0);
                        const __m512i t1  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va1, vb1), vc, 0);
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(out1 + i), _mm512_xor_si512(va0, t0));
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(out2 + i), _mm512_xor_si512(vb0, t0));
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(out1 + i + 64u), _mm512_xor_si512(va1, t1));
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(out2 + i + 64u), _mm512_xor_si512(vb1, t1));
                    }
                    for (; i < len; i += 64u) {
                        __m512i va = _mm512_loadu_si512(bp1 + i);
                        __m512i vb = _mm512_loadu_si512(bp2 + i);
                        if (sc_j) va = _mm512_gf2p8affine_epi64_epi8(va, vr_j, 0);
                        if (sc_u) vb = _mm512_gf2p8affine_epi64_epi8(vb, vr_u, 0);
                        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(out1 + i), _mm512_xor_si512(va, t));
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(out2 + i), _mm512_xor_si512(vb, t));
                    }
                } else {
                    std::size_t i = 0u;
                    for (; len - i >= 128u; i += 128u) {
                        __m512i va0 = _mm512_loadu_si512(bp1 + i);
                        __m512i vb0 = _mm512_loadu_si512(bp2 + i);
                        __m512i va1 = _mm512_loadu_si512(bp1 + i + 64u);
                        __m512i vb1 = _mm512_loadu_si512(bp2 + i + 64u);
                        if (sc_j) { va0 = _mm512_gf2p8affine_epi64_epi8(va0, vr_j, 0); va1 = _mm512_gf2p8affine_epi64_epi8(va1, vr_j, 0); }
                        if (sc_u) { vb0 = _mm512_gf2p8affine_epi64_epi8(vb0, vr_u, 0); vb1 = _mm512_gf2p8affine_epi64_epi8(vb1, vr_u, 0); }
                        const __m512i t0  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va0, vb0), vc, 0);
                        const __m512i t1  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va1, vb1), vc, 0);
                        _mm512_storeu_si512(out1 + i, _mm512_xor_si512(va0, t0));
                        _mm512_storeu_si512(out2 + i, _mm512_xor_si512(vb0, t0));
                        _mm512_storeu_si512(out1 + i + 64u, _mm512_xor_si512(va1, t1));
                        _mm512_storeu_si512(out2 + i + 64u, _mm512_xor_si512(vb1, t1));
                    }
                    for (; len - i >= 64u; i += 64u) {
                        __m512i va = _mm512_loadu_si512(bp1 + i);
                        __m512i vb = _mm512_loadu_si512(bp2 + i);
                        if (sc_j) va = _mm512_gf2p8affine_epi64_epi8(va, vr_j, 0);
                        if (sc_u) vb = _mm512_gf2p8affine_epi64_epi8(vb, vr_u, 0);
                        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
                        _mm512_storeu_si512(out1 + i, _mm512_xor_si512(va, t));
                        _mm512_storeu_si512(out2 + i, _mm512_xor_si512(vb, t));
                    }
                    if (i < len) {
                        const __mmask64 m = avx512_gfni_tail_mask(len - i);
                        __m512i va = _mm512_maskz_loadu_epi8(m, bp1 + i);
                        __m512i vb = _mm512_maskz_loadu_epi8(m, bp2 + i);
                        if (sc_j) va = _mm512_gf2p8affine_epi64_epi8(va, vr_j, 0);
                        if (sc_u) vb = _mm512_gf2p8affine_epi64_epi8(vb, vr_u, 0);
                        const __m512i t  = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(va, vb), vc, 0);
                        _mm512_mask_storeu_epi8(out1 + i, m, _mm512_xor_si512(va, t));
                        _mm512_mask_storeu_epi8(out2 + i, m, _mm512_xor_si512(vb, t));
                    }
                }
            }
        }
    }
    if (did_nt && ((args->reserved[0] & 4u) == 0u)) {
        _mm_sfence();
    }
}

LYNX_NOINLINE void clay_encode_fused_pair_q4_avx512_gfni(
    const ClayEncodeFusedPairQ4Args* fargs) noexcept {
    if (!fargs || fargs->n_grps == 0u || fargs->n_grps > 3u || !fargs->grps[0]) {
        return;
    }
    const ClayEncodeGroupQ4Args* g0 = fargs->grps[0];
    const std::size_t full_len = g0->len;
    const uint32_t    alpha    = g0->alpha;
    const uint32_t    s        = g0->dim_stride;
    if (full_len == 0u || alpha < 4u || s == 0u) {
        return;
    }
    const uint32_t n_fib_tot = alpha >> 2u;
    const uint32_t fib_beg   = g0->fiber_begin;
    const uint32_t fib_end   = (g0->fiber_end == 0u || g0->fiber_end > n_fib_tot) ? n_fib_tot : g0->fiber_end;
    if (fib_beg >= fib_end) {
        return;
    }
    const uint32_t step = 4u * s;
    constexpr std::size_t kSub = 128u;
    alignas(64) uint8_t fbuf[16u * kSub];

    ClayEncodeGroupQ4Args lg[3]{};
    const uint8_t*        base_d[3][4]{};
    std::size_t           base_soff[3]{};
    for (uint32_t gi = 0u; gi < fargs->n_grps; ++gi) {
        lg[gi]            = *fargs->grps[gi];
        lg[gi].b_par      = fbuf;
        lg[gi].accumulate = (gi == 0u) ? g0->accumulate : 1u;
        lg[gi].reserved0  = static_cast<uint8_t>(lg[gi].reserved0 | 1u);
        base_soff[gi]     = lg[gi].subpkt_off;
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_d[gi][j] = lg[gi].data_ptrs[j];
        }
    }
    ClayUncoupleParityQ4Args lu{};
    uint8_t*                 base_p[4]{};
    uint8_t                  base_nt = 0u;
    if (fargs->uncouple != nullptr) {
        lu             = *fargs->uncouple;
        lu.b_par       = fbuf;
        lu.reserved[0] = static_cast<uint8_t>(lu.reserved[0] | 1u);
        base_nt        = lu.use_nt_stores;
        for (uint32_t u = 0u; u < 4u; ++u) {
            base_p[u] = lu.parity_ptrs[u];
        }
    }

    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        if (fargs->verify_nonzero != nullptr && *fargs->verify_nonzero != 0u) {
            return;
        }
        const uint32_t base = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
        for (std::size_t off = 0u; off < full_len; off += kSub) {
            const std::size_t slen = (full_len - off < kSub) ? (full_len - off) : kSub;
            if (g0->accumulate != 0u) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint8_t* src_bp = g0->b_par + static_cast<std::size_t>(base + u * s) * 4u * full_len + off;
                    uint8_t*       dst_fb = fbuf + static_cast<std::size_t>(u) * 4u * slen;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        const uint8_t* sp = src_bp + static_cast<std::size_t>(r) * full_len;
                        uint8_t*       dp = dst_fb + static_cast<std::size_t>(r) * slen;
                        std::size_t k = 0u;
                        for (; slen - k >= 64u; k += 64u) {
                            _mm512_storeu_si512(dp + k, _mm512_loadu_si512(sp + k));
                        }
                        if (k < slen) {
                            const __mmask64 m = avx512_gfni_tail_mask(slen - k);
                            _mm512_mask_storeu_epi8(dp + k, m, _mm512_maskz_loadu_epi8(m, sp + k));
                        }
                    }
                }
            }
            for (uint32_t gi = 0u; gi < fargs->n_grps; ++gi) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t j = 0u; j < lg[gi].real_cnt; ++j) {
                    if (base_d[gi][j] != nullptr) {
                        lg[gi].data_ptrs[j] = base_d[gi][j] + off;
                    }
                }
                lg[gi].subpkt_off  = base_soff[gi] + off;
                lg[gi].len         = slen;
                lg[gi].fiber_begin = fidx;
                lg[gi].fiber_end   = fidx + 1u;
                clay_encode_group_q4_avx512_gfni(&lg[gi]);
            }
            if (fargs->uncouple != nullptr) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t u = 0u; u < 4u; ++u) {
                    lu.parity_ptrs[u] = base_p[u] + off;
                }
                lu.len           = slen;
                lu.use_nt_stores = (base_nt != 0u && (off & 63u) == 0u && (slen & 63u) == 0u) ? 1u : 0u;
                lu.fiber_begin   = fidx;
                lu.fiber_end     = fidx + 1u;
                clay_uncouple_parity_q4_avx512_gfni(&lu);
            } else if (fargs->verify_nonzero != nullptr) {
                __m512i nz_v = _mm512_setzero_si512();
                const std::size_t tot = 16u * slen;
                std::size_t k = 0u;
                for (; tot - k >= 64u; k += 64u) {
                    nz_v = _mm512_or_si512(nz_v, _mm512_load_si512(fbuf + k));
                }
                if (k < tot) {
                    nz_v = _mm512_or_si512(nz_v, _mm512_maskz_loadu_epi8(avx512_gfni_tail_mask(tot - k), fbuf + k));
                }
                if (_mm512_test_epi64_mask(nz_v, nz_v) != 0u) {
                    *fargs->verify_nonzero = 1u;
                    return;
                }
            } else {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    uint8_t*       dst_bp = g0->b_par + static_cast<std::size_t>(base + u * s) * 4u * full_len + off;
                    const uint8_t* src_fb = fbuf + static_cast<std::size_t>(u) * 4u * slen;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        uint8_t*       dp = dst_bp + static_cast<std::size_t>(r) * full_len;
                        const uint8_t* sp = src_fb + static_cast<std::size_t>(r) * slen;
                        std::size_t k = 0u;
                        for (; slen - k >= 64u; k += 64u) {
                            _mm512_storeu_si512(dp + k, _mm512_loadu_si512(sp + k));
                        }
                        if (k < slen) {
                            const __mmask64 m = avx512_gfni_tail_mask(slen - k);
                            _mm512_mask_storeu_epi8(dp + k, m, _mm512_maskz_loadu_epi8(m, sp + k));
                        }
                    }
                }
            }
        }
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
                        const __m512i ov = (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u)
                            ? _mm512_xor_si512(pv, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(av, pv), vinv_c, 0))
                            : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(av, vinv_c, 0),
                                               _mm512_gf2p8affine_epi64_epi8(pv, vinv_c_c1, 0));
                        _mm512_storeu_si512(job.out_ptrs[j], ov);
                    } else {
                        _mm512_storeu_si512(job.out_ptrs[j], _mm512_gf2p8affine_epi64_epi8(av, vinv_c, 0));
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
            auto bcast_sw = [&](std::size_t kk, uint32_t rr) noexcept -> __m512i {
                return avx512_gfni_bcast512(job.single_w[kk * 4u + rr]);
            };
            auto bcast_pw = [&](std::size_t kk, uint32_t rr) noexcept -> __m512i {
                return avx512_gfni_bcast512(job.pair_w[kk * 4u + rr]);
            };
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
                    (void)w0; (void)w1;
                    {
                        const __m512i c0 = bcast_sw(k, 0u);
                        const __m512i c1 = bcast_sw(k + 1u, 0u);
                        a0a = _mm512_ternarylogic_epi32(a0a, _mm512_gf2p8affine_epi64_epi8(x0a, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1a, c1, 0), 0x96);
                        a0b = _mm512_ternarylogic_epi32(a0b, _mm512_gf2p8affine_epi64_epi8(x0b, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1b, c1, 0), 0x96);
                    }
                    {
                        const __m512i c0 = bcast_sw(k, 1u);
                        const __m512i c1 = bcast_sw(k + 1u, 1u);
                        a1a = _mm512_ternarylogic_epi32(a1a, _mm512_gf2p8affine_epi64_epi8(x0a, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1a, c1, 0), 0x96);
                        a1b = _mm512_ternarylogic_epi32(a1b, _mm512_gf2p8affine_epi64_epi8(x0b, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1b, c1, 0), 0x96);
                    }
                    {
                        const __m512i c0 = bcast_sw(k, 2u);
                        const __m512i c1 = bcast_sw(k + 1u, 2u);
                        a2a = _mm512_ternarylogic_epi32(a2a, _mm512_gf2p8affine_epi64_epi8(x0a, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1a, c1, 0), 0x96);
                        a2b = _mm512_ternarylogic_epi32(a2b, _mm512_gf2p8affine_epi64_epi8(x0b, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1b, c1, 0), 0x96);
                    }
                    {
                        const __m512i c0 = bcast_sw(k, 3u);
                        const __m512i c1 = bcast_sw(k + 1u, 3u);
                        a3a = _mm512_ternarylogic_epi32(a3a, _mm512_gf2p8affine_epi64_epi8(x0a, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1a, c1, 0), 0x96);
                        a3b = _mm512_ternarylogic_epi32(a3b, _mm512_gf2p8affine_epi64_epi8(x0b, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1b, c1, 0), 0x96);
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
                    a0a = _mm512_xor_si512(a0a, _mm512_gf2p8affine_epi64_epi8(xa, w0, 0));
                    a0b = _mm512_xor_si512(a0b, _mm512_gf2p8affine_epi64_epi8(xb, w0, 0));
                    a1a = _mm512_xor_si512(a1a, _mm512_gf2p8affine_epi64_epi8(xa, w1, 0));
                    a1b = _mm512_xor_si512(a1b, _mm512_gf2p8affine_epi64_epi8(xb, w1, 0));
                    a2a = _mm512_xor_si512(a2a, _mm512_gf2p8affine_epi64_epi8(xa, w2, 0));
                    a2b = _mm512_xor_si512(a2b, _mm512_gf2p8affine_epi64_epi8(xb, w2, 0));
                    a3a = _mm512_xor_si512(a3a, _mm512_gf2p8affine_epi64_epi8(xa, w3, 0));
                    a3b = _mm512_xor_si512(a3b, _mm512_gf2p8affine_epi64_epi8(xb, w3, 0));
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
                        v0a = _mm512_xor_si512(aa, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa, ba), vc, 0));
                        v0b = _mm512_xor_si512(ab, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(ab, bb), vc, 0));
                    }
                    {
                        const __m512i aa = _mm512_loadu_si512(pa1);
                        const __m512i ba = _mm512_loadu_si512(pb1);
                        const __m512i ab = _mm512_loadu_si512(pa1 + 64u);
                        const __m512i bb = _mm512_loadu_si512(pb1 + 64u);
                        v1a = _mm512_xor_si512(aa, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa, ba), vc, 0));
                        v1b = _mm512_xor_si512(ab, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(ab, bb), vc, 0));
                    }
                    const uint8_t* w0 = job.pair_w + k * 4u;
                    const uint8_t* w1 = w0 + 4u;
                    (void)w0; (void)w1;
                    {
                        const __m512i c0 = bcast_pw(k, 0u);
                        const __m512i c1 = bcast_pw(k + 1u, 0u);
                        a0a = _mm512_ternarylogic_epi32(a0a, _mm512_gf2p8affine_epi64_epi8(v0a, c0, 0), _mm512_gf2p8affine_epi64_epi8(v1a, c1, 0), 0x96);
                        a0b = _mm512_ternarylogic_epi32(a0b, _mm512_gf2p8affine_epi64_epi8(v0b, c0, 0), _mm512_gf2p8affine_epi64_epi8(v1b, c1, 0), 0x96);
                    }
                    {
                        const __m512i c0 = bcast_pw(k, 1u);
                        const __m512i c1 = bcast_pw(k + 1u, 1u);
                        a1a = _mm512_ternarylogic_epi32(a1a, _mm512_gf2p8affine_epi64_epi8(v0a, c0, 0), _mm512_gf2p8affine_epi64_epi8(v1a, c1, 0), 0x96);
                        a1b = _mm512_ternarylogic_epi32(a1b, _mm512_gf2p8affine_epi64_epi8(v0b, c0, 0), _mm512_gf2p8affine_epi64_epi8(v1b, c1, 0), 0x96);
                    }
                    {
                        const __m512i c0 = bcast_pw(k, 2u);
                        const __m512i c1 = bcast_pw(k + 1u, 2u);
                        a2a = _mm512_ternarylogic_epi32(a2a, _mm512_gf2p8affine_epi64_epi8(v0a, c0, 0), _mm512_gf2p8affine_epi64_epi8(v1a, c1, 0), 0x96);
                        a2b = _mm512_ternarylogic_epi32(a2b, _mm512_gf2p8affine_epi64_epi8(v0b, c0, 0), _mm512_gf2p8affine_epi64_epi8(v1b, c1, 0), 0x96);
                    }
                    {
                        const __m512i c0 = bcast_pw(k, 3u);
                        const __m512i c1 = bcast_pw(k + 1u, 3u);
                        a3a = _mm512_ternarylogic_epi32(a3a, _mm512_gf2p8affine_epi64_epi8(v0a, c0, 0), _mm512_gf2p8affine_epi64_epi8(v1a, c1, 0), 0x96);
                        a3b = _mm512_ternarylogic_epi32(a3b, _mm512_gf2p8affine_epi64_epi8(v0b, c0, 0), _mm512_gf2p8affine_epi64_epi8(v1b, c1, 0), 0x96);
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
                    const __m512i va = _mm512_xor_si512(aa, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa, ba), vc, 0));
                    const __m512i vb = _mm512_xor_si512(ab, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(ab, bb), vc, 0));
                    const __m512i w0 = avx512_gfni_bcast512(w[0]);
                    const __m512i w1 = avx512_gfni_bcast512(w[1]);
                    const __m512i w2 = avx512_gfni_bcast512(w[2]);
                    const __m512i w3 = avx512_gfni_bcast512(w[3]);
                    a0a = _mm512_xor_si512(a0a, _mm512_gf2p8affine_epi64_epi8(va, w0, 0));
                    a0b = _mm512_xor_si512(a0b, _mm512_gf2p8affine_epi64_epi8(vb, w0, 0));
                    a1a = _mm512_xor_si512(a1a, _mm512_gf2p8affine_epi64_epi8(va, w1, 0));
                    a1b = _mm512_xor_si512(a1b, _mm512_gf2p8affine_epi64_epi8(vb, w1, 0));
                    a2a = _mm512_xor_si512(a2a, _mm512_gf2p8affine_epi64_epi8(va, w2, 0));
                    a2b = _mm512_xor_si512(a2b, _mm512_gf2p8affine_epi64_epi8(vb, w2, 0));
                    a3a = _mm512_xor_si512(a3a, _mm512_gf2p8affine_epi64_epi8(va, w3, 0));
                    a3b = _mm512_xor_si512(a3b, _mm512_gf2p8affine_epi64_epi8(vb, w3, 0));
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
                        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x0, avx512_gfni_bcast512(w0[0]), 0), _mm512_gf2p8affine_epi64_epi8(x1, avx512_gfni_bcast512(w1[0]), 0), 0x96);
                        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x0, avx512_gfni_bcast512(w0[1]), 0), _mm512_gf2p8affine_epi64_epi8(x1, avx512_gfni_bcast512(w1[1]), 0), 0x96);
                        a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8affine_epi64_epi8(x0, avx512_gfni_bcast512(w0[2]), 0), _mm512_gf2p8affine_epi64_epi8(x1, avx512_gfni_bcast512(w1[2]), 0), 0x96);
                        a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8affine_epi64_epi8(x0, avx512_gfni_bcast512(w0[3]), 0), _mm512_gf2p8affine_epi64_epi8(x1, avx512_gfni_bcast512(w1[3]), 0), 0x96);
                    }
                    if (k < n_single) {
                        const __m512i x = _mm512_loadu_si512(job.single_ptrs[k] + i);
                        const uint8_t* w = job.single_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[0]), 0));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[1]), 0));
                        a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[2]), 0));
                        a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[3]), 0));
                    }
                    for (k = 0u; k + 2u <= n_pair; k += 2u) {
                        const __m512i aa0 = _mm512_loadu_si512(job.pair_a[k] + i);
                        const __m512i ba0 = _mm512_loadu_si512(job.pair_b[k] + i);
                        const __m512i aa1 = _mm512_loadu_si512(job.pair_a[k + 1u] + i);
                        const __m512i ba1 = _mm512_loadu_si512(job.pair_b[k + 1u] + i);
                        const __m512i v0  = _mm512_xor_si512(aa0, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa0, ba0), vc, 0));
                        const __m512i v1  = _mm512_xor_si512(aa1, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa1, ba1), vc, 0));
                        const uint8_t* w0 = job.pair_w + k * 4u;
                        const uint8_t* w1 = w0 + 4u;
                        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(v0, avx512_gfni_bcast512(w0[0]), 0), _mm512_gf2p8affine_epi64_epi8(v1, avx512_gfni_bcast512(w1[0]), 0), 0x96);
                        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(v0, avx512_gfni_bcast512(w0[1]), 0), _mm512_gf2p8affine_epi64_epi8(v1, avx512_gfni_bcast512(w1[1]), 0), 0x96);
                        a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8affine_epi64_epi8(v0, avx512_gfni_bcast512(w0[2]), 0), _mm512_gf2p8affine_epi64_epi8(v1, avx512_gfni_bcast512(w1[2]), 0), 0x96);
                        a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8affine_epi64_epi8(v0, avx512_gfni_bcast512(w0[3]), 0), _mm512_gf2p8affine_epi64_epi8(v1, avx512_gfni_bcast512(w1[3]), 0), 0x96);
                    }
                    if (k < n_pair) {
                        const __m512i aa = _mm512_loadu_si512(job.pair_a[k] + i);
                        const __m512i ba = _mm512_loadu_si512(job.pair_b[k] + i);
                        const __m512i v  = _mm512_xor_si512(aa, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa, ba), vc, 0));
                        const uint8_t* w = job.pair_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[0]), 0));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[1]), 0));
                        a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[2]), 0));
                        a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[3]), 0));
                    }
                } else {
                    for (std::size_t k = 0u; k < n_single; ++k) {
                        const __m512i x = avx512_gfni_load_chunk(job.single_ptrs[k], i, mb);
                        const uint8_t* w = job.single_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[0]), 0));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[1]), 0));
                        a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[2]), 0));
                        a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[3]), 0));
                    }
                    for (std::size_t k = 0u; k < n_pair; ++k) {
                        const __m512i aa = avx512_gfni_load_chunk(job.pair_a[k], i, mb);
                        const __m512i ba = avx512_gfni_load_chunk(job.pair_b[k], i, mb);
                        const __m512i v  = _mm512_xor_si512(aa, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa, ba), vc, 0));
                        const uint8_t* w = job.pair_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[0]), 0));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[1]), 0));
                        a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[2]), 0));
                        a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[3]), 0));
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
                    a0a = _mm512_xor_si512(a0a, _mm512_gf2p8affine_epi64_epi8(xa, w0, 0));
                    a0b = _mm512_xor_si512(a0b, _mm512_gf2p8affine_epi64_epi8(xb, w0, 0));
                    a1a = _mm512_xor_si512(a1a, _mm512_gf2p8affine_epi64_epi8(xa, w1, 0));
                    a1b = _mm512_xor_si512(a1b, _mm512_gf2p8affine_epi64_epi8(xb, w1, 0));
                }
                for (std::size_t k = 0u; k < n_pair; ++k) {
                    const uint8_t* pa = job.pair_a[k] + i;
                    const uint8_t* pb = job.pair_b[k] + i;
                    const uint8_t* w  = job.pair_w + k * 4u;
                    const __m512i aa = _mm512_loadu_si512(pa);
                    const __m512i ba = _mm512_loadu_si512(pb);
                    const __m512i ab = _mm512_loadu_si512(pa + 64u);
                    const __m512i bb = _mm512_loadu_si512(pb + 64u);
                    const __m512i va = _mm512_xor_si512(aa, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa, ba), vc, 0));
                    const __m512i vb = _mm512_xor_si512(ab, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(ab, bb), vc, 0));
                    const __m512i w0 = avx512_gfni_bcast512(w[0]);
                    const __m512i w1 = avx512_gfni_bcast512(w[1]);
                    a0a = _mm512_xor_si512(a0a, _mm512_gf2p8affine_epi64_epi8(va, w0, 0));
                    a0b = _mm512_xor_si512(a0b, _mm512_gf2p8affine_epi64_epi8(vb, w0, 0));
                    a1a = _mm512_xor_si512(a1a, _mm512_gf2p8affine_epi64_epi8(va, w1, 0));
                    a1b = _mm512_xor_si512(a1b, _mm512_gf2p8affine_epi64_epi8(vb, w1, 0));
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
                        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x0, avx512_gfni_bcast512(w0[0]), 0), _mm512_gf2p8affine_epi64_epi8(x1, avx512_gfni_bcast512(w1[0]), 0), 0x96);
                        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x0, avx512_gfni_bcast512(w0[1]), 0), _mm512_gf2p8affine_epi64_epi8(x1, avx512_gfni_bcast512(w1[1]), 0), 0x96);
                    }
                    if (k < n_single) {
                        const __m512i x = _mm512_loadu_si512(job.single_ptrs[k] + i);
                        const uint8_t* w = job.single_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[0]), 0));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[1]), 0));
                    }
                    for (k = 0u; k + 2u <= n_pair; k += 2u) {
                        const __m512i aa0 = _mm512_loadu_si512(job.pair_a[k] + i);
                        const __m512i ba0 = _mm512_loadu_si512(job.pair_b[k] + i);
                        const __m512i aa1 = _mm512_loadu_si512(job.pair_a[k + 1u] + i);
                        const __m512i ba1 = _mm512_loadu_si512(job.pair_b[k + 1u] + i);
                        const __m512i v0  = _mm512_xor_si512(aa0, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa0, ba0), vc, 0));
                        const __m512i v1  = _mm512_xor_si512(aa1, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa1, ba1), vc, 0));
                        const uint8_t* w0 = job.pair_w + k * 4u;
                        const uint8_t* w1 = w0 + 4u;
                        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(v0, avx512_gfni_bcast512(w0[0]), 0), _mm512_gf2p8affine_epi64_epi8(v1, avx512_gfni_bcast512(w1[0]), 0), 0x96);
                        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(v0, avx512_gfni_bcast512(w0[1]), 0), _mm512_gf2p8affine_epi64_epi8(v1, avx512_gfni_bcast512(w1[1]), 0), 0x96);
                    }
                    if (k < n_pair) {
                        const __m512i aa = _mm512_loadu_si512(job.pair_a[k] + i);
                        const __m512i ba = _mm512_loadu_si512(job.pair_b[k] + i);
                        const __m512i v  = _mm512_xor_si512(aa, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa, ba), vc, 0));
                        const uint8_t* w = job.pair_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[0]), 0));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[1]), 0));
                    }
                    _mm512_storeu_si512(job.out_ptrs[0] + i, a0);
                    _mm512_storeu_si512(job.out_ptrs[1] + i, a1);
                } else {
                    for (std::size_t k = 0u; k < n_single; ++k) {
                        const __m512i x = avx512_gfni_load_chunk(job.single_ptrs[k], i, mb);
                        const uint8_t* w = job.single_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[0]), 0));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[1]), 0));
                    }
                    for (std::size_t k = 0u; k < n_pair; ++k) {
                        const __m512i aa = avx512_gfni_load_chunk(job.pair_a[k], i, mb);
                        const __m512i ba = avx512_gfni_load_chunk(job.pair_b[k], i, mb);
                        const __m512i v  = _mm512_xor_si512(aa, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa, ba), vc, 0));
                        const uint8_t* w = job.pair_w + k * 4u;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[0]), 0));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[1]), 0));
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
                a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[0]), 0));
                if (n_rows > 1u) {
                    a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[1]), 0));
                }
                if (n_rows > 2u) {
                    a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w[2]), 0));
                }
            }
            for (std::size_t k = 0u; k < n_pair; ++k) {
                const __m512i aa = avx512_gfni_load_chunk(job.pair_a[k], i, mb);
                const __m512i ba = avx512_gfni_load_chunk(job.pair_b[k], i, mb);
                const __m512i v  = _mm512_xor_si512(aa, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(aa, ba), vc, 0));
                const uint8_t* w = job.pair_w + k * 4u;
                a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[0]), 0));
                if (n_rows > 1u) {
                    a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[1]), 0));
                }
                if (n_rows > 2u) {
                    a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(v, avx512_gfni_bcast512(w[2]), 0));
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

namespace {

inline __m512i avx512_gfni_sparse_acc1(__m512i acc, __m512i x, uint8_t w) noexcept {
    if (w == 0u) return acc;
    if (w == 1u) return _mm512_xor_si512(acc, x);
    return _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast512(w), 0));
}

} // namespace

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
            if (len >= 128u && n_cols <= 64u) {
                const uint8_t* m_ptrs[64];
                alignas(64) uint64_t m_m64[64][4];
                std::size_t    m_cnt = 0u;
                const uint8_t* s_ptrs[4][64];
                alignas(64) uint64_t s_m64[4][64];
                std::size_t    s_cnt[4] = { 0u, 0u, 0u, 0u };
                for (std::size_t c = 0u; c < n_cols; ++c) {
                    const uint8_t* w = t.col_w + c * 4u;
                    const uint32_t nz = static_cast<uint32_t>(w[0] != 0u) +
                                        static_cast<uint32_t>(w[1] != 0u) +
                                        static_cast<uint32_t>(w[2] != 0u) +
                                        static_cast<uint32_t>(w[3] != 0u);
                    if (nz == 0u) continue;
                    if (nz == 1u) {
                        const uint32_t d = (w[0] != 0u) ? 0u : ((w[1] != 0u) ? 1u : ((w[2] != 0u) ? 2u : 3u));
                        const std::size_t sk = s_cnt[d]++;
                        s_ptrs[d][sk] = t.col_ptrs[c];
                        s_m64[d][sk]  = lynx_internal::kGf8Tables.mul_mat_11d[w[d]];
                    } else {
                        m_ptrs[m_cnt]   = t.col_ptrs[c];
                        m_m64[m_cnt][0] = lynx_internal::kGf8Tables.mul_mat_11d[w[0]];
                        m_m64[m_cnt][1] = lynx_internal::kGf8Tables.mul_mat_11d[w[1]];
                        m_m64[m_cnt][2] = lynx_internal::kGf8Tables.mul_mat_11d[w[2]];
                        m_m64[m_cnt][3] = lynx_internal::kGf8Tables.mul_mat_11d[w[3]];
                        ++m_cnt;
                    }
                }
                for (; len - i >= 128u; i += 128u) {
                    __m512i a0a = _mm512_setzero_si512(), a0b = _mm512_setzero_si512();
                    __m512i a1a = _mm512_setzero_si512(), a1b = _mm512_setzero_si512();
                    __m512i a2a = _mm512_setzero_si512(), a2b = _mm512_setzero_si512();
                    __m512i a3a = _mm512_setzero_si512(), a3b = _mm512_setzero_si512();
                    std::size_t c = 0u;
                    for (; c + 2u <= m_cnt; c += 2u) {
                        const __m512i x0a = _mm512_loadu_si512(m_ptrs[c] + i);
                        const __m512i x0b = _mm512_loadu_si512(m_ptrs[c] + i + 64u);
                        const __m512i x1a = _mm512_loadu_si512(m_ptrs[c + 1u] + i);
                        const __m512i x1b = _mm512_loadu_si512(m_ptrs[c + 1u] + i + 64u);
                        const __m512i c00 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c][0])), c10 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c + 1u][0]));
                        a0a = _mm512_ternarylogic_epi32(a0a, _mm512_gf2p8affine_epi64_epi8(x0a, c00, 0), _mm512_gf2p8affine_epi64_epi8(x1a, c10, 0), 0x96);
                        a0b = _mm512_ternarylogic_epi32(a0b, _mm512_gf2p8affine_epi64_epi8(x0b, c00, 0), _mm512_gf2p8affine_epi64_epi8(x1b, c10, 0), 0x96);
                        const __m512i c01 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c][1])), c11 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c + 1u][1]));
                        a1a = _mm512_ternarylogic_epi32(a1a, _mm512_gf2p8affine_epi64_epi8(x0a, c01, 0), _mm512_gf2p8affine_epi64_epi8(x1a, c11, 0), 0x96);
                        a1b = _mm512_ternarylogic_epi32(a1b, _mm512_gf2p8affine_epi64_epi8(x0b, c01, 0), _mm512_gf2p8affine_epi64_epi8(x1b, c11, 0), 0x96);
                        const __m512i c02 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c][2])), c12 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c + 1u][2]));
                        a2a = _mm512_ternarylogic_epi32(a2a, _mm512_gf2p8affine_epi64_epi8(x0a, c02, 0), _mm512_gf2p8affine_epi64_epi8(x1a, c12, 0), 0x96);
                        a2b = _mm512_ternarylogic_epi32(a2b, _mm512_gf2p8affine_epi64_epi8(x0b, c02, 0), _mm512_gf2p8affine_epi64_epi8(x1b, c12, 0), 0x96);
                        const __m512i c03 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c][3])), c13 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c + 1u][3]));
                        a3a = _mm512_ternarylogic_epi32(a3a, _mm512_gf2p8affine_epi64_epi8(x0a, c03, 0), _mm512_gf2p8affine_epi64_epi8(x1a, c13, 0), 0x96);
                        a3b = _mm512_ternarylogic_epi32(a3b, _mm512_gf2p8affine_epi64_epi8(x0b, c03, 0), _mm512_gf2p8affine_epi64_epi8(x1b, c13, 0), 0x96);
                    }
                    if (c < m_cnt) {
                        const __m512i x0a = _mm512_loadu_si512(m_ptrs[c] + i);
                        const __m512i x0b = _mm512_loadu_si512(m_ptrs[c] + i + 64u);
                        const __m512i c0 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c][0]));
                        const __m512i c1 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c][1]));
                        const __m512i c2 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c][2]));
                        const __m512i c3 = clay_avx512g_bcast_i64(static_cast<int64_t>(m_m64[c][3]));
                        a0a = _mm512_xor_si512(a0a, _mm512_gf2p8affine_epi64_epi8(x0a, c0, 0));
                        a0b = _mm512_xor_si512(a0b, _mm512_gf2p8affine_epi64_epi8(x0b, c0, 0));
                        a1a = _mm512_xor_si512(a1a, _mm512_gf2p8affine_epi64_epi8(x0a, c1, 0));
                        a1b = _mm512_xor_si512(a1b, _mm512_gf2p8affine_epi64_epi8(x0b, c1, 0));
                        a2a = _mm512_xor_si512(a2a, _mm512_gf2p8affine_epi64_epi8(x0a, c2, 0));
                        a2b = _mm512_xor_si512(a2b, _mm512_gf2p8affine_epi64_epi8(x0b, c2, 0));
                        a3a = _mm512_xor_si512(a3a, _mm512_gf2p8affine_epi64_epi8(x0a, c3, 0));
                        a3b = _mm512_xor_si512(a3b, _mm512_gf2p8affine_epi64_epi8(x0b, c3, 0));
                    }
                    for (std::size_t k = 0u; k < s_cnt[0]; ++k) {
                        const __m512i cw = clay_avx512g_bcast_i64(static_cast<int64_t>(s_m64[0][k]));
                        a0a = _mm512_xor_si512(a0a, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s_ptrs[0][k] + i), cw, 0));
                        a0b = _mm512_xor_si512(a0b, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s_ptrs[0][k] + i + 64u), cw, 0));
                    }
                    for (std::size_t k = 0u; k < s_cnt[1]; ++k) {
                        const __m512i cw = clay_avx512g_bcast_i64(static_cast<int64_t>(s_m64[1][k]));
                        a1a = _mm512_xor_si512(a1a, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s_ptrs[1][k] + i), cw, 0));
                        a1b = _mm512_xor_si512(a1b, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s_ptrs[1][k] + i + 64u), cw, 0));
                    }
                    for (std::size_t k = 0u; k < s_cnt[2]; ++k) {
                        const __m512i cw = clay_avx512g_bcast_i64(static_cast<int64_t>(s_m64[2][k]));
                        a2a = _mm512_xor_si512(a2a, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s_ptrs[2][k] + i), cw, 0));
                        a2b = _mm512_xor_si512(a2b, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s_ptrs[2][k] + i + 64u), cw, 0));
                    }
                    for (std::size_t k = 0u; k < s_cnt[3]; ++k) {
                        const __m512i cw = clay_avx512g_bcast_i64(static_cast<int64_t>(s_m64[3][k]));
                        a3a = _mm512_xor_si512(a3a, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s_ptrs[3][k] + i), cw, 0));
                        a3b = _mm512_xor_si512(a3b, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s_ptrs[3][k] + i + 64u), cw, 0));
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
            }
            for (; i < len; i += 64u) {
                const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512();
                __m512i a3 = _mm512_setzero_si512();
                for (std::size_t c = 0u; c < n_cols; ++c) {
                    const uint8_t* w = t.col_w + c * 4u;
                    if ((w[0] | w[1] | w[2] | w[3]) == 0u) continue;
                    const __m512i x = avx512_gfni_load_chunk(t.col_ptrs[c], i, mb);
                    a0 = avx512_gfni_sparse_acc1(a0, x, w[0]);
                    a1 = avx512_gfni_sparse_acc1(a1, x, w[1]);
                    a2 = avx512_gfni_sparse_acc1(a2, x, w[2]);
                    a3 = avx512_gfni_sparse_acc1(a3, x, w[3]);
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
                const uint8_t* w = t.col_w + c * 4u;
                const __m512i x = avx512_gfni_load_chunk(t.col_ptrs[c], i, mb);
                a0 = avx512_gfni_sparse_acc1(a0, x, w[0]);
                if (n_rows > 1u) {
                    a1 = avx512_gfni_sparse_acc1(a1, x, w[1]);
                }
                if (n_rows > 2u) {
                    a2 = avx512_gfni_sparse_acc1(a2, x, w[2]);
                }
            }
            avx512_gfni_store_chunk(t.out_ptrs[0], i, mb, a0);
            if (n_rows > 1u) avx512_gfni_store_chunk(t.out_ptrs[1], i, mb, a1);
            if (n_rows > 2u) avx512_gfni_store_chunk(t.out_ptrs[2], i, mb, a2);
        }
    }
}


LYNX_NOINLINE void clay_uncouple_pair_q4_avx512_gfni(
    const ClayUncouplePairQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->alpha < 4u || args->dim_stride == 0u) return;
    const std::size_t len   = args->len;
    const std::size_t sub_b = args->subpacket_bytes;
    const uint32_t    s     = args->dim_stride;
    const uint32_t    step  = 4u * s;
    const uint32_t    n_tot = args->alpha >> 2u;
    const uint32_t    fb    = args->fiber_begin;
    const uint32_t    fe    = (args->fiber_end == 0u || args->fiber_end > n_tot) ? n_tot : args->fiber_end;
    if (fb >= fe) return;
    const uint32_t e0 = args->e0, e1 = args->e1, s0 = args->s0, s1 = args->s1;
    const bool     kf = (args->has_kfold != 0u);
    const bool     s_pow2 = ((s & (s - 1u)) == 0u);

    const __m512i mic1 = avx512_gfni_bcast512(args->inv_c1);
    const __m512i mc   = avx512_gfni_bcast512(args->coupling_c);
    const __m512i mk00 = avx512_gfni_bcast512(args->k00);
    const __m512i mk01 = avx512_gfni_bcast512(args->k01);
    const __m512i mk10 = avx512_gfni_bcast512(args->k10);
    const __m512i mk11 = avx512_gfni_bcast512(args->k11);

    for (uint32_t fidx = fb; fidx < fe; ++fidx) {
        const uint32_t base = s_pow2 ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u)))
                                     : ((fidx / s) * step + (fidx % s));
        const uint32_t zf[4] = { base, base + s, base + 2u * s, base + 3u * s };
        const uint8_t* const x0 = args->b_par + (static_cast<std::size_t>(zf[s0]) * 4u + e0) * len;
        const uint8_t* const x1 = args->b_par + (static_cast<std::size_t>(zf[s1]) * 4u + e0) * len;
        const uint8_t* const u0 = args->b_par + (static_cast<std::size_t>(zf[e0]) * 4u + e0) * len;
        const uint8_t* const v0 = args->b_par + (static_cast<std::size_t>(zf[e1]) * 4u + e0) * len;
        const uint8_t* const y0 = args->b_par + (static_cast<std::size_t>(zf[s0]) * 4u + e1) * len;
        const uint8_t* const y1 = args->b_par + (static_cast<std::size_t>(zf[s1]) * 4u + e1) * len;
        const uint8_t* const v1 = args->b_par + (static_cast<std::size_t>(zf[e0]) * 4u + e1) * len;
        const uint8_t* const u1 = args->b_par + (static_cast<std::size_t>(zf[e1]) * 4u + e1) * len;

        uint8_t* const d0_s0 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[s0]]) * sub_b;
        uint8_t* const d0_s1 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[s1]]) * sub_b;
        uint8_t* const d0_e0 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[e0]]) * sub_b;
        uint8_t* const d0_e1 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[e1]]) * sub_b;
        uint8_t* const d1_s0 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[s0]]) * sub_b;
        uint8_t* const d1_s1 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[s1]]) * sub_b;
        uint8_t* const d1_e0 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[e0]]) * sub_b;
        uint8_t* const d1_e1 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[e1]]) * sub_b;

        std::size_t i = 0u;
        const bool split_4k = (len >= 256u) && ((sub_b & 4095u) == 0u);
        if (split_4k) {
            for (std::size_t j = 0u; j + 64u <= len; j += 64u) {
                _mm512_storeu_si512(d0_s0 + j, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(x0 + j), mic1, 0));
                _mm512_storeu_si512(d0_s1 + j, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(x1 + j), mic1, 0));
                _mm512_storeu_si512(d1_s0 + j, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(y0 + j), mic1, 0));
                _mm512_storeu_si512(d1_s1 + j, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(y1 + j), mic1, 0));
            }
            if (!kf) {
                for (; i + 64u <= len; i += 64u) {
                    _mm512_storeu_si512(d0_e0 + i, _mm512_loadu_si512(u0 + i));
                    _mm512_storeu_si512(d1_e1 + i, _mm512_loadu_si512(u1 + i));
                    const __m512i b01 = _mm512_loadu_si512(v0 + i);
                    const __m512i b10 = _mm512_loadu_si512(v1 + i);
                    const __m512i t   = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(b01, b10), mc, 0);
                    _mm512_storeu_si512(d0_e1 + i, _mm512_xor_si512(b01, t));
                    _mm512_storeu_si512(d1_e0 + i, _mm512_xor_si512(b10, t));
                }
            } else {
                for (; i + 64u <= len; i += 64u) {
                    const __m512i vx0 = _mm512_loadu_si512(x0 + i);
                    const __m512i vx1 = _mm512_loadu_si512(x1 + i);
                    const __m512i vy0 = _mm512_loadu_si512(y0 + i);
                    const __m512i vy1 = _mm512_loadu_si512(y1 + i);
                    _mm512_storeu_si512(d0_e0 + i, _mm512_ternarylogic_epi32(
                        _mm512_loadu_si512(u0 + i),
                        _mm512_gf2p8affine_epi64_epi8(vx0, mk00, 0),
                        _mm512_gf2p8affine_epi64_epi8(vx1, mk01, 0), 0x96));
                    _mm512_storeu_si512(d1_e1 + i, _mm512_ternarylogic_epi32(
                        _mm512_loadu_si512(u1 + i),
                        _mm512_gf2p8affine_epi64_epi8(vy0, mk10, 0),
                        _mm512_gf2p8affine_epi64_epi8(vy1, mk11, 0), 0x96));
                    const __m512i b01 = _mm512_ternarylogic_epi32(
                        _mm512_loadu_si512(v0 + i),
                        _mm512_gf2p8affine_epi64_epi8(vy0, mk00, 0),
                        _mm512_gf2p8affine_epi64_epi8(vy1, mk01, 0), 0x96);
                    const __m512i b10 = _mm512_ternarylogic_epi32(
                        _mm512_loadu_si512(v1 + i),
                        _mm512_gf2p8affine_epi64_epi8(vx0, mk10, 0),
                        _mm512_gf2p8affine_epi64_epi8(vx1, mk11, 0), 0x96);
                    const __m512i t = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(b01, b10), mc, 0);
                    _mm512_storeu_si512(d0_e1 + i, _mm512_xor_si512(b01, t));
                    _mm512_storeu_si512(d1_e0 + i, _mm512_xor_si512(b10, t));
                }
            }
        } else if (!kf) {
            for (; i + 64u <= len; i += 64u) {
                _mm512_storeu_si512(d0_s0 + i, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(x0 + i), mic1, 0));
                _mm512_storeu_si512(d0_s1 + i, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(x1 + i), mic1, 0));
                _mm512_storeu_si512(d1_s0 + i, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(y0 + i), mic1, 0));
                _mm512_storeu_si512(d1_s1 + i, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(y1 + i), mic1, 0));
                _mm512_storeu_si512(d0_e0 + i, _mm512_loadu_si512(u0 + i));
                _mm512_storeu_si512(d1_e1 + i, _mm512_loadu_si512(u1 + i));
                const __m512i b01 = _mm512_loadu_si512(v0 + i);
                const __m512i b10 = _mm512_loadu_si512(v1 + i);
                const __m512i t   = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(b01, b10), mc, 0);
                _mm512_storeu_si512(d0_e1 + i, _mm512_xor_si512(b01, t));
                _mm512_storeu_si512(d1_e0 + i, _mm512_xor_si512(b10, t));
            }
        } else {
            for (; i + 64u <= len; i += 64u) {
                const __m512i vx0 = _mm512_loadu_si512(x0 + i);
                const __m512i vx1 = _mm512_loadu_si512(x1 + i);
                const __m512i vy0 = _mm512_loadu_si512(y0 + i);
                const __m512i vy1 = _mm512_loadu_si512(y1 + i);
                _mm512_storeu_si512(d0_s0 + i, _mm512_gf2p8affine_epi64_epi8(vx0, mic1, 0));
                _mm512_storeu_si512(d0_s1 + i, _mm512_gf2p8affine_epi64_epi8(vx1, mic1, 0));
                _mm512_storeu_si512(d1_s0 + i, _mm512_gf2p8affine_epi64_epi8(vy0, mic1, 0));
                _mm512_storeu_si512(d1_s1 + i, _mm512_gf2p8affine_epi64_epi8(vy1, mic1, 0));
                _mm512_storeu_si512(d0_e0 + i, _mm512_ternarylogic_epi32(
                    _mm512_loadu_si512(u0 + i),
                    _mm512_gf2p8affine_epi64_epi8(vx0, mk00, 0),
                    _mm512_gf2p8affine_epi64_epi8(vx1, mk01, 0), 0x96));
                _mm512_storeu_si512(d1_e1 + i, _mm512_ternarylogic_epi32(
                    _mm512_loadu_si512(u1 + i),
                    _mm512_gf2p8affine_epi64_epi8(vy0, mk10, 0),
                    _mm512_gf2p8affine_epi64_epi8(vy1, mk11, 0), 0x96));
                const __m512i b01 = _mm512_ternarylogic_epi32(
                    _mm512_loadu_si512(v0 + i),
                    _mm512_gf2p8affine_epi64_epi8(vy0, mk00, 0),
                    _mm512_gf2p8affine_epi64_epi8(vy1, mk01, 0), 0x96);
                const __m512i b10 = _mm512_ternarylogic_epi32(
                    _mm512_loadu_si512(v1 + i),
                    _mm512_gf2p8affine_epi64_epi8(vx0, mk10, 0),
                    _mm512_gf2p8affine_epi64_epi8(vx1, mk11, 0), 0x96);
                const __m512i t = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(b01, b10), mc, 0);
                _mm512_storeu_si512(d0_e1 + i, _mm512_xor_si512(b01, t));
                _mm512_storeu_si512(d1_e0 + i, _mm512_xor_si512(b10, t));
            }
        }
        if (i < len) {
            const std::size_t mb = len - i;
            const __m512i vx0 = avx512_gfni_load_chunk(x0, i, mb);
            const __m512i vx1 = avx512_gfni_load_chunk(x1, i, mb);
            const __m512i vy0 = avx512_gfni_load_chunk(y0, i, mb);
            const __m512i vy1 = avx512_gfni_load_chunk(y1, i, mb);
            avx512_gfni_store_chunk(d0_s0, i, mb, _mm512_gf2p8affine_epi64_epi8(vx0, mic1, 0));
            avx512_gfni_store_chunk(d0_s1, i, mb, _mm512_gf2p8affine_epi64_epi8(vx1, mic1, 0));
            avx512_gfni_store_chunk(d1_s0, i, mb, _mm512_gf2p8affine_epi64_epi8(vy0, mic1, 0));
            avx512_gfni_store_chunk(d1_s1, i, mb, _mm512_gf2p8affine_epi64_epi8(vy1, mic1, 0));
            if (!kf) {
                avx512_gfni_store_chunk(d0_e0, i, mb, avx512_gfni_load_chunk(u0, i, mb));
                avx512_gfni_store_chunk(d1_e1, i, mb, avx512_gfni_load_chunk(u1, i, mb));
                const __m512i b01 = avx512_gfni_load_chunk(v0, i, mb);
                const __m512i b10 = avx512_gfni_load_chunk(v1, i, mb);
                const __m512i t   = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(b01, b10), mc, 0);
                avx512_gfni_store_chunk(d0_e1, i, mb, _mm512_xor_si512(b01, t));
                avx512_gfni_store_chunk(d1_e0, i, mb, _mm512_xor_si512(b10, t));
            } else {
                const __m512i b00 = _mm512_ternarylogic_epi32(
                    avx512_gfni_load_chunk(u0, i, mb),
                    _mm512_gf2p8affine_epi64_epi8(vx0, mk00, 0),
                    _mm512_gf2p8affine_epi64_epi8(vx1, mk01, 0), 0x96);
                const __m512i b11 = _mm512_ternarylogic_epi32(
                    avx512_gfni_load_chunk(u1, i, mb),
                    _mm512_gf2p8affine_epi64_epi8(vy0, mk10, 0),
                    _mm512_gf2p8affine_epi64_epi8(vy1, mk11, 0), 0x96);
                avx512_gfni_store_chunk(d0_e0, i, mb, b00);
                avx512_gfni_store_chunk(d1_e1, i, mb, b11);
                const __m512i b01 = _mm512_ternarylogic_epi32(
                    avx512_gfni_load_chunk(v0, i, mb),
                    _mm512_gf2p8affine_epi64_epi8(vy0, mk00, 0),
                    _mm512_gf2p8affine_epi64_epi8(vy1, mk01, 0), 0x96);
                const __m512i b10 = _mm512_ternarylogic_epi32(
                    avx512_gfni_load_chunk(v1, i, mb),
                    _mm512_gf2p8affine_epi64_epi8(vx0, mk10, 0),
                    _mm512_gf2p8affine_epi64_epi8(vx1, mk11, 0), 0x96);
                const __m512i t = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(b01, b10), mc, 0);
                avx512_gfni_store_chunk(d0_e1, i, mb, _mm512_xor_si512(b01, t));
                avx512_gfni_store_chunk(d1_e0, i, mb, _mm512_xor_si512(b10, t));
            }
        }
    }
}

} // namespace lynx_clay

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
