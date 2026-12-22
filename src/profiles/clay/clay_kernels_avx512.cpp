#if defined(__x86_64__) || defined(_M_X64)
/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_avx512.cpp — Isolated x86-64 AVX-512 (F+BW+VL) Clay Kernels.
 * Uses strictly AVX-512F/BW/VL (masked xtime + vpshufb + vpternlogd);
 * 0 GFNI, 0 PCLMUL, 0 VBMI/VBMI2/CD/DQ/FMA/F16C, 0 %zmm spills.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include <cstring>
#include <type_traits>
#include <immintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sse4.1,sse4.2,avx,avx2,avx512f,avx512bw,avx512vl,avx512dq"))), apply_to=function)
#endif

namespace lynx_clay {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_CLAY_AVX512_FORCEINLINE __attribute__((always_inline)) inline
#define LYNX_CLAY_AVX512_RC4_STEP_ATTR __attribute__((always_inline)) inline
#else
#define LYNX_CLAY_AVX512_FORCEINLINE inline
#define LYNX_CLAY_AVX512_RC4_STEP_ATTR inline
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_CLAY_AVX512_FENCE(P) __asm__ volatile("" : "+r"(P))
#else
#define LYNX_CLAY_AVX512_FENCE(P) ((void)0)
#endif

using Gf8TablesRef = std::remove_reference_t<decltype(lynx_internal::kGf8Tables)>;

LYNX_CLAY_AVX512_FORCEINLINE __mmask64 avx512_tail_mask(std::size_t rem) noexcept {
    /* Caller guarantees 1 <= rem <= 63. */
    return static_cast<__mmask64>((UINT64_C(1) << rem) - UINT64_C(1));
}

LYNX_CLAY_AVX512_FORCEINLINE __m512i avx512_xtime_vec512(__m512i d, __m512i zero, __m512i poly) noexcept {
    const __m512i   sh  = _mm512_add_epi8(d, d);
    const __mmask64 hi  = _mm512_cmpgt_epi8_mask(zero, d);
    const __m512i   red = _mm512_maskz_mov_epi8(hi, poly);
    return _mm512_xor_si512(sh, red);
}

LYNX_CLAY_AVX512_FORCEINLINE __m512i avx512_load_lo512(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(
        reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.lo[c]));
    return _mm512_broadcast_i32x4(t);
}

LYNX_CLAY_AVX512_FORCEINLINE __m512i avx512_load_hi512(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(
        reinterpret_cast<const __m128i*>(lynx_internal::kGf8Tables.hi[c]));
    return _mm512_broadcast_i32x4(t);
}

LYNX_CLAY_AVX512_FORCEINLINE __m512i avx512_mul_vec512(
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

LYNX_CLAY_AVX512_FORCEINLINE __m512i avx512_muladd_vec512(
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

LYNX_NOINLINE void avx512_scale_one(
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
    if (c == 0x02u) {
        const __m512i zero = _mm512_setzero_si512();
        const __m512i poly = _mm512_set1_epi8(0x1D);
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i vx = _mm512_loadu_si512(src + i);
            _mm512_storeu_si512(out + i, avx512_xtime_vec512(vx, zero, poly));
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_tail_mask(bytes - i);
            const __m512i   vx = _mm512_maskz_loadu_epi8(m, src + i);
            _mm512_mask_storeu_epi8(out + i, m, avx512_xtime_vec512(vx, zero, poly));
        }
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo_tbl  = avx512_load_lo512(c);
    const __m512i hi_tbl  = avx512_load_hi512(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i vx = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(out + i, avx512_mul_vec512(vx, lo_tbl, hi_tbl, mask_0f));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_tail_mask(bytes - i);
        const __m512i   vx = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(out + i, m, avx512_mul_vec512(vx, lo_tbl, hi_tbl, mask_0f));
    }
}

} // namespace

LYNX_NOINLINE void clay_couple_pair_avx512(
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
            const __mmask64 m  = avx512_tail_mask(bytes - i);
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
            const __mmask64 m  = avx512_tail_mask(bytes - i);
            const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
            const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
            _mm512_mask_storeu_epi8(out_a + i, m, vb);
            _mm512_mask_storeu_epi8(out_b + i, m, va);
        }
        return;
    }
    if (c == 0x02u) {
        const __m512i zero = _mm512_setzero_si512();
        const __m512i poly = _mm512_set1_epi8(0x1D);
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i va = _mm512_loadu_si512(a + i);
            const __m512i vb = _mm512_loadu_si512(b + i);
            const __m512i u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            _mm512_storeu_si512(out_a + i, _mm512_xor_si512(va, u));
            _mm512_storeu_si512(out_b + i, _mm512_xor_si512(vb, u));
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_tail_mask(bytes - i);
            const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
            const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
            const __m512i   u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            _mm512_mask_storeu_epi8(out_a + i, m, _mm512_xor_si512(va, u));
            _mm512_mask_storeu_epi8(out_b + i, m, _mm512_xor_si512(vb, u));
        }
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo_tbl  = avx512_load_lo512(c);
    const __m512i hi_tbl  = avx512_load_hi512(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        const __m512i u  = avx512_mul_vec512(_mm512_xor_si512(va, vb), lo_tbl, hi_tbl, mask_0f);
        _mm512_storeu_si512(out_a + i, _mm512_xor_si512(va, u));
        _mm512_storeu_si512(out_b + i, _mm512_xor_si512(vb, u));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_tail_mask(bytes - i);
        const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
        const __m512i   u  = avx512_mul_vec512(_mm512_xor_si512(va, vb), lo_tbl, hi_tbl, mask_0f);
        _mm512_mask_storeu_epi8(out_a + i, m, _mm512_xor_si512(va, u));
        _mm512_mask_storeu_epi8(out_b + i, m, _mm512_xor_si512(vb, u));
    }
}

LYNX_NOINLINE void clay_couple_one_avx512(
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
    if (c == 0x02u) {
        const __m512i zero = _mm512_setzero_si512();
        const __m512i poly = _mm512_set1_epi8(0x1D);
        std::size_t i = 0u;
        for (; bytes - i >= 64u; i += 64u) {
            const __m512i va = _mm512_loadu_si512(a + i);
            const __m512i vb = _mm512_loadu_si512(b + i);
            const __m512i u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            _mm512_storeu_si512(out + i, _mm512_xor_si512(va, u));
        }
        if (i < bytes) {
            const __mmask64 m  = avx512_tail_mask(bytes - i);
            const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
            const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
            const __m512i   u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            _mm512_mask_storeu_epi8(out + i, m, _mm512_xor_si512(va, u));
        }
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo_tbl  = avx512_load_lo512(c);
    const __m512i hi_tbl  = avx512_load_hi512(c);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        const __m512i d  = _mm512_xor_si512(va, vb);
        _mm512_storeu_si512(out + i, avx512_muladd_vec512(va, d, lo_tbl, hi_tbl, mask_0f));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_tail_mask(bytes - i);
        const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
        const __m512i   d  = _mm512_xor_si512(va, vb);
        _mm512_mask_storeu_epi8(out + i, m, avx512_muladd_vec512(va, d, lo_tbl, hi_tbl, mask_0f));
    }
}

LYNX_NOINLINE void clay_lincomb2_avx512(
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
        avx512_scale_one(out, src1, c1, bytes);
        return;
    }
    if (c1 == 0u) {
        avx512_scale_one(out, src0, c0, bytes);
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
            const __mmask64 m  = avx512_tail_mask(bytes - i);
            const __m512i   v0 = _mm512_maskz_loadu_epi8(m, src0 + i);
            const __m512i   v1 = _mm512_maskz_loadu_epi8(m, src1 + i);
            _mm512_mask_storeu_epi8(out + i, m, _mm512_xor_si512(v0, v1));
        }
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo0     = avx512_load_lo512(c0);
    const __m512i hi0     = avx512_load_hi512(c0);
    const __m512i lo1     = avx512_load_lo512(c1);
    const __m512i hi1     = avx512_load_hi512(c1);
    std::size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i x0 = _mm512_loadu_si512(src0 + i);
        const __m512i x1 = _mm512_loadu_si512(src1 + i);
        const __m512i p0 = avx512_mul_vec512(x0, lo0, hi0, mask_0f);
        _mm512_storeu_si512(out + i, avx512_muladd_vec512(p0, x1, lo1, hi1, mask_0f));
    }
    if (i < bytes) {
        const __mmask64 m  = avx512_tail_mask(bytes - i);
        const __m512i   x0 = _mm512_maskz_loadu_epi8(m, src0 + i);
        const __m512i   x1 = _mm512_maskz_loadu_epi8(m, src1 + i);
        const __m512i   p0 = avx512_mul_vec512(x0, lo0, hi0, mask_0f);
        _mm512_mask_storeu_epi8(out + i, m, avx512_muladd_vec512(p0, x1, lo1, hi1, mask_0f));
    }
}

namespace {

inline __m512i avx512_load_chunk(const uint8_t* p, std::size_t off, std::size_t mb) noexcept {
    if (mb == 64u) {
        return _mm512_loadu_si512(p + off);
    }
    return _mm512_maskz_loadu_epi8(avx512_tail_mask(mb), p + off);
}

inline void avx512_store_chunk(uint8_t* p, std::size_t off, std::size_t mb, __m512i v) noexcept {
    if (mb == 64u) {
        _mm512_storeu_si512(p + off, v);
    } else {
        _mm512_mask_storeu_epi8(p + off, avx512_tail_mask(mb), v);
    }
}

template <bool kFull64>
LYNX_CLAY_AVX512_FORCEINLINE __m512i avx512_ld_vec(const uint8_t* p, std::size_t off, __mmask64 mask) noexcept {
    if constexpr (kFull64) {
        (void)mask;
        return _mm512_loadu_si512(p + off);
    } else {
        return _mm512_maskz_loadu_epi8(mask, p + off);
    }
}

template <bool kFull64>
LYNX_CLAY_AVX512_FORCEINLINE void avx512_st_vec(uint8_t* p, std::size_t off, __mmask64 mask, __m512i v) noexcept {
    if constexpr (kFull64) {
        (void)mask;
        _mm512_storeu_si512(p + off, v);
    } else {
        _mm512_mask_storeu_epi8(p + off, mask, v);
    }
}

LYNX_CLAY_AVX512_FORCEINLINE __m512i avx512_muladd_nibs(
    __m512i acc,
    __m512i x,
    __m512i x_lo,
    __m512i x_hi,
    uint8_t w) noexcept {
    if (w == 0u) {
        return acc;
    }
    if (w == 1u) {
        return _mm512_xor_si512(acc, x);
    }
    return _mm512_ternarylogic_epi32(
        acc,
        _mm512_shuffle_epi8(avx512_load_lo512(w), x_lo),
        _mm512_shuffle_epi8(avx512_load_hi512(w), x_hi),
        0x96);
}

inline const uint8_t* avx512_resolve_src(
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

LYNX_CLAY_AVX512_FORCEINLINE void avx512_acc_vec_r4(
    __m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3,
    __m512i x,
    uint8_t w0, uint8_t w1, uint8_t w2, uint8_t w3,
    __m512i mask_0f) noexcept {
    const __m512i x_lo = _mm512_and_si512(x, mask_0f);
    const __m512i x_hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    a0 = avx512_muladd_nibs(a0, x, x_lo, x_hi, w0);
    a1 = avx512_muladd_nibs(a1, x, x_lo, x_hi, w1);
    a2 = avx512_muladd_nibs(a2, x, x_lo, x_hi, w2);
    a3 = avx512_muladd_nibs(a3, x, x_lo, x_hi, w3);
}

/* Branchless dense PSHUFB mul-add for encode_plane_q (exact for all w in 0..255, 0 CFG diamonds -> 0 Clang/GCC ZMM spills!). */
LYNX_CLAY_AVX512_FORCEINLINE __m512i avx512_muladd_nibs_dense(
    __m512i acc,
    __m512i x_lo,
    __m512i x_hi,
    uint8_t w,
    const Gf8TablesRef* tbl) noexcept {
    LYNX_CLAY_AVX512_FENCE(tbl);
    const __m512i lo_t = _mm512_broadcast_i32x4(
        _mm_load_si128(reinterpret_cast<const __m128i*>(tbl->lo[w])));
    LYNX_CLAY_AVX512_FENCE(tbl);
    const __m512i hi_t = _mm512_broadcast_i32x4(
        _mm_load_si128(reinterpret_cast<const __m128i*>(tbl->hi[w])));
    return _mm512_ternarylogic_epi32(
        acc,
        _mm512_shuffle_epi8(lo_t, x_lo),
        _mm512_shuffle_epi8(hi_t, x_hi),
        0x96);
}

LYNX_CLAY_AVX512_FORCEINLINE void avx512_acc_vec_r4_dense(
    __m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3,
    __m512i x,
    uint8_t w0, uint8_t w1, uint8_t w2, uint8_t w3,
    __m512i mask_0f,
    const Gf8TablesRef* tbl) noexcept {
    const __m512i x_lo = _mm512_and_si512(x, mask_0f);
    const __m512i x_hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    a0 = avx512_muladd_nibs_dense(a0, x_lo, x_hi, w0, tbl);
    a1 = avx512_muladd_nibs_dense(a1, x_lo, x_hi, w1, tbl);
    a2 = avx512_muladd_nibs_dense(a2, x_lo, x_hi, w2, tbl);
    a3 = avx512_muladd_nibs_dense(a3, x_lo, x_hi, w3, tbl);
#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
#endif
}

inline uint8_t avx512_gf8_byte(uint8_t a, uint8_t b) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[a][b & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[a][b >> 4u]);
}

inline uint8_t avx512_gf_inv(uint8_t x) noexcept {
    if (x <= 1u) return x;
    const uint8_t x2   = avx512_gf8_byte(x, x);
    const uint8_t x4   = avx512_gf8_byte(x2, x2);
    const uint8_t x8   = avx512_gf8_byte(x4, x4);
    const uint8_t x16  = avx512_gf8_byte(x8, x8);
    const uint8_t x32  = avx512_gf8_byte(x16, x16);
    const uint8_t x64  = avx512_gf8_byte(x32, x32);
    const uint8_t x128 = avx512_gf8_byte(x64, x64);
    return avx512_gf8_byte(x2, avx512_gf8_byte(x4, avx512_gf8_byte(x8, avx512_gf8_byte(x16, avx512_gf8_byte(x32, avx512_gf8_byte(x64, x128))))));
}

inline bool avx512_is_xor_conv1(const uint8_t h[4][4]) noexcept {
    return (h[0][0] == h[1][1] && h[0][0] == h[2][2] && h[0][0] == h[3][3]) &&
           (h[0][1] == h[1][0] && h[0][1] == h[2][3] && h[0][1] == h[3][2]) &&
           (h[0][2] == h[2][0] && h[0][2] == h[1][3] && h[0][2] == h[3][1]) &&
           (h[0][3] == h[3][0] && h[0][3] == h[1][2] && h[0][3] == h[2][1]) &&
           (static_cast<uint8_t>(h[0][0] ^ h[0][1] ^ h[0][2] ^ h[0][3]) == 1u);
}

[[maybe_unused]] inline bool avx512_is_col_scaled_xorconv1(
    const uint8_t h[4][4],
    uint8_t       out_v[4],
    uint8_t       out_d[4]) noexcept {
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (h[r][j] == 0u) return false;
        }
    }
    const uint8_t inv_h00 = avx512_gf_inv(h[0][0]);
    const uint8_t dr[4] = {
        1u,
        avx512_gf8_byte(h[1][1], inv_h00),
        avx512_gf8_byte(h[2][2], inv_h00),
        avx512_gf8_byte(h[3][3], inv_h00)
    };
    const uint8_t d0 = static_cast<uint8_t>(
        h[0][0] ^ avx512_gf8_byte(h[0][1], avx512_gf_inv(dr[1])) ^
        avx512_gf8_byte(h[0][2], avx512_gf_inv(dr[2])) ^ avx512_gf8_byte(h[0][3], avx512_gf_inv(dr[3])));
    if (d0 == 0u) return false;
    for (uint32_t j = 0u; j < 4u; ++j) {
        out_d[j] = avx512_gf8_byte(d0, dr[j]);
        out_v[j] = avx512_gf8_byte(h[0][j], avx512_gf_inv(out_d[j]));
    }
    if (static_cast<uint8_t>(out_v[0] ^ out_v[1] ^ out_v[2] ^ out_v[3]) != 1u) return false;
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (avx512_gf8_byte(out_v[r ^ j], out_d[j]) != h[r][j]) return false;
        }
    }
    return true;
}

/* C5 5-product XOR-convolution plane emitter for non-GFNI AVX-512 shuffle (0 %zmm spills). */
template <bool kFull64, bool kAccum>
LYNX_CLAY_AVX512_FORCEINLINE void avx512_project5_plane(
    uint8_t* bp_q, std::size_t len, std::size_t i, __mmask64 mask,
    __m512i x0, __m512i x1, __m512i x2, __m512i x3,
    uint8_t b_c, uint8_t c_c, uint8_t d_c, __m512i mask_0f) noexcept {
    const __m512i u  = _mm512_xor_si512(x1, x3);
    const __m512i v  = _mm512_xor_si512(x2, x3);
    const __m512i s  = _mm512_ternarylogic_epi32(x0, x2, u, 0x96);
    const __m512i sl = _mm512_and_si512(s, mask_0f);
    const __m512i sh = _mm512_and_si512(_mm512_srli_epi16(s, 4), mask_0f);
    const __m512i lo_B = avx512_load_lo512(b_c), hi_B = avx512_load_hi512(b_c);
    const __m512i lo_C = avx512_load_lo512(c_c), hi_C = avx512_load_hi512(c_c);
    const __m512i p  = _mm512_xor_si512(_mm512_shuffle_epi8(lo_B, sl), _mm512_shuffle_epi8(hi_B, sh));
    const __m512i q  = _mm512_xor_si512(_mm512_shuffle_epi8(lo_C, sl), _mm512_shuffle_epi8(hi_C, sh));
    const __m512i ds = _mm512_xor_si512(_mm512_shuffle_epi8(avx512_load_lo512(d_c), sl),
                                        _mm512_shuffle_epi8(avx512_load_hi512(d_c), sh));
    const __m512i bv = avx512_mul_vec512(v, lo_B, hi_B, mask_0f);
    const __m512i cu = avx512_mul_vec512(u, lo_C, hi_C, mask_0f);
    const __m512i w  = _mm512_ternarylogic_epi32(bv, cu, ds, 0x96);
    const __m512i pq = _mm512_xor_si512(p, q);
    __m512i y0 = _mm512_ternarylogic_epi32(x0, pq, w, 0x96);
    __m512i y1 = _mm512_ternarylogic_epi32(x1, p,  w, 0x96);
    __m512i y2 = _mm512_ternarylogic_epi32(x2, q,  w, 0x96);
    __m512i y3 = _mm512_xor_si512(x3, w);
    if constexpr (kAccum) {
        y0 = _mm512_xor_si512(y0, avx512_ld_vec<kFull64>(bp_q, 0u * len + i, mask));
        y1 = _mm512_xor_si512(y1, avx512_ld_vec<kFull64>(bp_q, 1u * len + i, mask));
        y2 = _mm512_xor_si512(y2, avx512_ld_vec<kFull64>(bp_q, 2u * len + i, mask));
        y3 = _mm512_xor_si512(y3, avx512_ld_vec<kFull64>(bp_q, 3u * len + i, mask));
    }
    avx512_st_vec<kFull64>(bp_q, 0u * len + i, mask, y0);
    avx512_st_vec<kFull64>(bp_q, 1u * len + i, mask, y1);
    avx512_st_vec<kFull64>(bp_q, 2u * len + i, mask, y2);
    avx512_st_vec<kFull64>(bp_q, 3u * len + i, mask, y3);
}

template <bool kFull64, bool kAccum, bool kAllRows, int kXcMode = 0>
LYNX_CLAY_AVX512_FORCEINLINE void avx512_encode_plane_q(
    uint8_t*       bp_q,
    std::size_t    len,
    std::size_t    i,
    __mmask64      mask,
    __m512i        v0,
    __m512i        v1,
    __m512i        v2,
    __m512i        v3,
    uint32_t       row_mask,
    const uint8_t  h_grp[4][4],
    __m512i        mask_0f,
    const uint8_t* xc_p = nullptr) noexcept {
    const __m512i z = _mm512_setzero_si512();
    if constexpr (kAllRows) {
        (void)row_mask;
        if constexpr (kXcMode == 1) {
            (void)h_grp;
            avx512_project5_plane<kFull64, kAccum>(
                bp_q, len, i, mask, v0, v1, v2, v3,
                xc_p[0], xc_p[1], xc_p[2], mask_0f);
            return;
        } else if constexpr (kXcMode == 2) {
            (void)h_grp;
            const __m512i x0 = avx512_mul_vec512(v0, avx512_load_lo512(xc_p[3]), avx512_load_hi512(xc_p[3]), mask_0f);
            const __m512i x1 = avx512_mul_vec512(v1, avx512_load_lo512(xc_p[4]), avx512_load_hi512(xc_p[4]), mask_0f);
            const __m512i x2 = avx512_mul_vec512(v2, avx512_load_lo512(xc_p[5]), avx512_load_hi512(xc_p[5]), mask_0f);
            const __m512i x3 = avx512_mul_vec512(v3, avx512_load_lo512(xc_p[6]), avx512_load_hi512(xc_p[6]), mask_0f);
            avx512_project5_plane<kFull64, kAccum>(
                bp_q, len, i, mask, x0, x1, x2, x3,
                xc_p[0], xc_p[1], xc_p[2], mask_0f);
            return;
        }
        (void)xc_p;
        const Gf8TablesRef* tbl = &lynx_internal::kGf8Tables;
        const std::size_t o0 = i, o1 = len + i, o2 = 2u * len + i, o3 = 3u * len + i;
        __m512i a0 = z, a1 = z, a2 = z, a3 = z;
        avx512_acc_vec_r4_dense(a0, a1, a2, a3, v0, h_grp[0][0], h_grp[1][0], h_grp[2][0], h_grp[3][0], mask_0f, tbl);
        avx512_acc_vec_r4_dense(a0, a1, a2, a3, v1, h_grp[0][1], h_grp[1][1], h_grp[2][1], h_grp[3][1], mask_0f, tbl);
        avx512_acc_vec_r4_dense(a0, a1, a2, a3, v2, h_grp[0][2], h_grp[1][2], h_grp[2][2], h_grp[3][2], mask_0f, tbl);
        avx512_acc_vec_r4_dense(a0, a1, a2, a3, v3, h_grp[0][3], h_grp[1][3], h_grp[2][3], h_grp[3][3], mask_0f, tbl);
        if constexpr (kAccum) {
            a0 = _mm512_xor_si512(a0, avx512_ld_vec<kFull64>(bp_q, o0, mask));
            a1 = _mm512_xor_si512(a1, avx512_ld_vec<kFull64>(bp_q, o1, mask));
            a2 = _mm512_xor_si512(a2, avx512_ld_vec<kFull64>(bp_q, o2, mask));
            a3 = _mm512_xor_si512(a3, avx512_ld_vec<kFull64>(bp_q, o3, mask));
        }
        avx512_st_vec<kFull64>(bp_q, o0, mask, a0);
        avx512_st_vec<kFull64>(bp_q, o1, mask, a1);
        avx512_st_vec<kFull64>(bp_q, o2, mask, a2);
        avx512_st_vec<kFull64>(bp_q, o3, mask, a3);
        return;
    } else {
        const __m512i v0_lo = _mm512_and_si512(v0, mask_0f);
        const __m512i v0_hi = _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask_0f);
        const __m512i v1_lo = _mm512_and_si512(v1, mask_0f);
        const __m512i v1_hi = _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask_0f);
        const __m512i v2_lo = _mm512_and_si512(v2, mask_0f);
        const __m512i v2_hi = _mm512_and_si512(_mm512_srli_epi16(v2, 4), mask_0f);
        const __m512i v3_lo = _mm512_and_si512(v3, mask_0f);
        const __m512i v3_hi = _mm512_and_si512(_mm512_srli_epi16(v3, 4), mask_0f);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t r = 0u; r < 4u; ++r) {
            const std::size_t roff = static_cast<std::size_t>(r) * len + i;
            if (((row_mask >> r) & 1u) == 0u) {
                if constexpr (!kAccum) {
                    avx512_st_vec<kFull64>(bp_q, roff, mask, z);
                }
                continue;
            }
            const Gf8TablesRef* tbl = &lynx_internal::kGf8Tables;
            __m512i a = kAccum ? avx512_ld_vec<kFull64>(bp_q, roff, mask) : z;
            a = avx512_muladd_nibs_dense(a, v0_lo, v0_hi, h_grp[r][0], tbl);
            a = avx512_muladd_nibs_dense(a, v1_lo, v1_hi, h_grp[r][1], tbl);
            a = avx512_muladd_nibs_dense(a, v2_lo, v2_hi, h_grp[r][2], tbl);
            a = avx512_muladd_nibs_dense(a, v3_lo, v3_hi, h_grp[r][3], tbl);
            avx512_st_vec<kFull64>(bp_q, roff, mask, a);
        }
    }
}

template <bool kC2>
LYNX_CLAY_AVX512_FORCEINLINE void avx512_couple_pair_vecs_t(
    __m512i va,
    __m512i vb,
    __m512i zero,
    __m512i poly,
    __m512i lo_c,
    __m512i hi_c,
    __m512i mask_0f,
    __m512i& out_a,
    __m512i& out_b) noexcept {
    const __m512i d = _mm512_xor_si512(va, vb);
    const __m512i t = [&]() noexcept -> __m512i {
        if constexpr (kC2) {
            (void)lo_c;
            (void)hi_c;
            (void)mask_0f;
            return avx512_xtime_vec512(d, zero, poly);
        } else {
            (void)zero;
            (void)poly;
            return avx512_mul_vec512(d, lo_c, hi_c, mask_0f);
        }
    }();
    out_a = _mm512_xor_si512(va, t);
    out_b = _mm512_xor_si512(vb, t);
}

LYNX_CLAY_AVX512_FORCEINLINE __m512i avx512_couple_one_vec(
    uint8_t c,
    __m512i zero,
    __m512i poly,
    __m512i lo_c,
    __m512i hi_c,
    __m512i mask_0f,
    __m512i va,
    __m512i vb) noexcept {
    const __m512i d = _mm512_xor_si512(va, vb);
    const __m512i t = (c == 0x02u)
                          ? avx512_xtime_vec512(d, zero, poly)
                          : avx512_mul_vec512(d, lo_c, hi_c, mask_0f);
    return _mm512_xor_si512(va, t);
}

/*
 * Register-direct 6-pair couple-once schedule for a 4-node fiber:
 * couples each of the 6 off-diagonal pairs STRICTLY ONCE with peak <= 18 ZMMs
 * and zero internal CFG branches when kAllRows==true (0 %rsp ZMM spills on GCC 13 & Clang 20!).
 */
template <bool kFull64, bool kAccum>
LYNX_CLAY_AVX512_FORCEINLINE void avx512_encode_plane_q_c0hoist(
    uint8_t*       bp_q,
    std::size_t    len,
    std::size_t    i,
    __mmask64      mask,
    __m512i        v0,
    __m512i        v1,
    __m512i        v2,
    __m512i        v3,
    const uint8_t  h_grp[4][4],
    __m512i        mask_0f,
    __m512i        l00, __m512i h00,
    __m512i        l10, __m512i h10,
    __m512i        l20, __m512i h20,
    __m512i        l30, __m512i h30) noexcept {
    const Gf8TablesRef* tbl = &lynx_internal::kGf8Tables;
    const std::size_t o0 = i, o1 = len + i, o2 = 2u * len + i, o3 = 3u * len + i;
    const __m512i v0l = _mm512_and_si512(v0, mask_0f);
    const __m512i v0h = _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask_0f);
    __m512i a0 = _mm512_xor_si512(_mm512_shuffle_epi8(l00, v0l), _mm512_shuffle_epi8(h00, v0h));
    __m512i a1 = _mm512_xor_si512(_mm512_shuffle_epi8(l10, v0l), _mm512_shuffle_epi8(h10, v0h));
    __m512i a2 = _mm512_xor_si512(_mm512_shuffle_epi8(l20, v0l), _mm512_shuffle_epi8(h20, v0h));
    __m512i a3 = _mm512_xor_si512(_mm512_shuffle_epi8(l30, v0l), _mm512_shuffle_epi8(h30, v0h));
#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
#endif
    avx512_acc_vec_r4_dense(a0, a1, a2, a3, v1, h_grp[0][1], h_grp[1][1], h_grp[2][1], h_grp[3][1], mask_0f, tbl);
    avx512_acc_vec_r4_dense(a0, a1, a2, a3, v2, h_grp[0][2], h_grp[1][2], h_grp[2][2], h_grp[3][2], mask_0f, tbl);
    avx512_acc_vec_r4_dense(a0, a1, a2, a3, v3, h_grp[0][3], h_grp[1][3], h_grp[2][3], h_grp[3][3], mask_0f, tbl);
    if constexpr (kAccum) {
        a0 = _mm512_xor_si512(a0, avx512_ld_vec<kFull64>(bp_q, o0, mask));
        a1 = _mm512_xor_si512(a1, avx512_ld_vec<kFull64>(bp_q, o1, mask));
        a2 = _mm512_xor_si512(a2, avx512_ld_vec<kFull64>(bp_q, o2, mask));
        a3 = _mm512_xor_si512(a3, avx512_ld_vec<kFull64>(bp_q, o3, mask));
    }
    avx512_st_vec<kFull64>(bp_q, o0, mask, a0);
    avx512_st_vec<kFull64>(bp_q, o1, mask, a1);
    avx512_st_vec<kFull64>(bp_q, o2, mask, a2);
    avx512_st_vec<kFull64>(bp_q, o3, mask, a3);
}

template <bool kFull64, bool kAccum, bool kC2>
LYNX_CLAY_AVX512_RC4_STEP_ATTR void avx512_encode_fiber_rc4_dense_step(
    const uint8_t* const in_p[4][4],
    uint8_t* const       bp[4],
    std::size_t          len,
    std::size_t          i,
    __mmask64            mask,
    __m512i              zero,
    __m512i              poly,
    __m512i              lo_c,
    __m512i              hi_c,
    __m512i              mask_0f,
    const uint8_t        h_grp[4][4],
    __m512i              l00, __m512i h00,
    __m512i              l10, __m512i h10,
    __m512i              l20, __m512i h20,
    __m512i              l30, __m512i h30) noexcept {
    __m512i u10, u01, u20, u02, u30, u03;
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[1][0], i, mask), avx512_ld_vec<kFull64>(in_p[0][1], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u10, u01);
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[2][0], i, mask), avx512_ld_vec<kFull64>(in_p[0][2], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u20, u02);
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[3][0], i, mask), avx512_ld_vec<kFull64>(in_p[0][3], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u30, u03);
    avx512_encode_plane_q_c0hoist<kFull64, kAccum>(
        bp[0], len, i, mask, avx512_ld_vec<kFull64>(in_p[0][0], i, mask), u01, u02, u03,
        h_grp, mask_0f, l00, h00, l10, h10, l20, h20, l30, h30);
#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+v"(u10), "+v"(u20), "+v"(u30) :: "memory");
#endif
    __m512i u21, u12, u31, u13;
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[2][1], i, mask), avx512_ld_vec<kFull64>(in_p[1][2], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u21, u12);
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[3][1], i, mask), avx512_ld_vec<kFull64>(in_p[1][3], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u31, u13);
    avx512_encode_plane_q_c0hoist<kFull64, kAccum>(
        bp[1], len, i, mask, u10, avx512_ld_vec<kFull64>(in_p[1][1], i, mask), u12, u13,
        h_grp, mask_0f, l00, h00, l10, h10, l20, h20, l30, h30);
#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+v"(u20), "+v"(u30), "+v"(u21), "+v"(u31) :: "memory");
#endif
    __m512i u32, u23;
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[3][2], i, mask), avx512_ld_vec<kFull64>(in_p[2][3], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u32, u23);
    avx512_encode_plane_q_c0hoist<kFull64, kAccum>(
        bp[2], len, i, mask, u20, u21, avx512_ld_vec<kFull64>(in_p[2][2], i, mask), u23,
        h_grp, mask_0f, l00, h00, l10, h10, l20, h20, l30, h30);
#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+v"(u30), "+v"(u31), "+v"(u32) :: "memory");
#endif
    avx512_encode_plane_q_c0hoist<kFull64, kAccum>(
        bp[3], len, i, mask, u30, u31, u32, avx512_ld_vec<kFull64>(in_p[3][3], i, mask),
        h_grp, mask_0f, l00, h00, l10, h10, l20, h20, l30, h30);
}

template <bool kFull64, bool kAccum, bool kC2, bool kAllRows, int kXcMode = 0>
LYNX_CLAY_AVX512_FORCEINLINE void avx512_encode_fiber_rc4_step(
    const uint8_t* const in_p[4][4],
    uint8_t* const       bp[4],
    std::size_t          len,
    std::size_t          i,
    __mmask64            mask,
    __m512i              zero,
    __m512i              poly,
    __m512i              lo_c,
    __m512i              hi_c,
    __m512i              mask_0f,
    uint32_t             row_mask,
    const uint8_t        h_grp[4][4],
    const uint8_t*       xc_p = nullptr) noexcept {
    const uint32_t eff_mask = kAllRows ? 0x0Fu : row_mask;
    if constexpr (!kAllRows) {
        (void)xc_p;
        /* Partial-row dead-row skip path: per-plane schedule keeps live ZMMs <= 14 -> 0 spills on GCC 13 & Clang 20. */
        const uint8_t c_val = kC2 ? 0x02u : 0x03u;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const __m512i v0 = (q == 0u) ? avx512_ld_vec<kFull64>(in_p[0][0], i, mask)
                                         : avx512_couple_one_vec(c_val, zero, poly, lo_c, hi_c, mask_0f,
                                                                 avx512_ld_vec<kFull64>(in_p[q][0], i, mask),
                                                                 avx512_ld_vec<kFull64>(in_p[0][q], i, mask));
            const __m512i v1 = (q == 1u) ? avx512_ld_vec<kFull64>(in_p[1][1], i, mask)
                                         : avx512_couple_one_vec(c_val, zero, poly, lo_c, hi_c, mask_0f,
                                                                 avx512_ld_vec<kFull64>(in_p[q][1], i, mask),
                                                                 avx512_ld_vec<kFull64>(in_p[1][q], i, mask));
            const __m512i v2 = (q == 2u) ? avx512_ld_vec<kFull64>(in_p[2][2], i, mask)
                                         : avx512_couple_one_vec(c_val, zero, poly, lo_c, hi_c, mask_0f,
                                                                 avx512_ld_vec<kFull64>(in_p[q][2], i, mask),
                                                                 avx512_ld_vec<kFull64>(in_p[2][q], i, mask));
            const __m512i v3 = (q == 3u) ? avx512_ld_vec<kFull64>(in_p[3][3], i, mask)
                                         : avx512_couple_one_vec(c_val, zero, poly, lo_c, hi_c, mask_0f,
                                                                 avx512_ld_vec<kFull64>(in_p[q][3], i, mask),
                                                                 avx512_ld_vec<kFull64>(in_p[3][q], i, mask));
            avx512_encode_plane_q<kFull64, kAccum, false, 0>(
                bp[q], len, i, mask, v0, v1, v2, v3, eff_mask, h_grp, mask_0f, nullptr);
        }
        return;
    }
    if constexpr (kXcMode == 0) {
        (void)xc_p;
        avx512_encode_fiber_rc4_dense_step<kFull64, kAccum, kC2>(
            in_p, bp, len, i, mask, zero, poly, lo_c, hi_c, mask_0f, h_grp,
            avx512_load_lo512(h_grp[0][0]), avx512_load_hi512(h_grp[0][0]),
            avx512_load_lo512(h_grp[1][0]), avx512_load_hi512(h_grp[1][0]),
            avx512_load_lo512(h_grp[2][0]), avx512_load_hi512(h_grp[2][0]),
            avx512_load_lo512(h_grp[3][0]), avx512_load_hi512(h_grp[3][0]));
        return;
    }
    __m512i u10, u01, u20, u02, u30, u03;
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[1][0], i, mask), avx512_ld_vec<kFull64>(in_p[0][1], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u10, u01);
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[2][0], i, mask), avx512_ld_vec<kFull64>(in_p[0][2], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u20, u02);
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[3][0], i, mask), avx512_ld_vec<kFull64>(in_p[0][3], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u30, u03);
    avx512_encode_plane_q<kFull64, kAccum, true, kXcMode>(
        bp[0], len, i, mask, avx512_ld_vec<kFull64>(in_p[0][0], i, mask), u01, u02, u03,
        eff_mask, h_grp, mask_0f, xc_p);

    __m512i u21, u12, u31, u13;
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[2][1], i, mask), avx512_ld_vec<kFull64>(in_p[1][2], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u21, u12);
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[3][1], i, mask), avx512_ld_vec<kFull64>(in_p[1][3], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u31, u13);
    avx512_encode_plane_q<kFull64, kAccum, true, kXcMode>(
        bp[1], len, i, mask, u10, avx512_ld_vec<kFull64>(in_p[1][1], i, mask), u12, u13,
        eff_mask, h_grp, mask_0f, xc_p);

    __m512i u32, u23;
    avx512_couple_pair_vecs_t<kC2>(
        avx512_ld_vec<kFull64>(in_p[3][2], i, mask), avx512_ld_vec<kFull64>(in_p[2][3], i, mask),
        zero, poly, lo_c, hi_c, mask_0f, u32, u23);
    avx512_encode_plane_q<kFull64, kAccum, true, kXcMode>(
        bp[2], len, i, mask, u20, u21, avx512_ld_vec<kFull64>(in_p[2][2], i, mask), u23,
        eff_mask, h_grp, mask_0f, xc_p);

    avx512_encode_plane_q<kFull64, kAccum, true, kXcMode>(
        bp[3], len, i, mask, u30, u31, u32, avx512_ld_vec<kFull64>(in_p[3][3], i, mask),
        eff_mask, h_grp, mask_0f, xc_p);
}

template <bool kAccum, bool kC2, bool kAllRows, int kXcMode = 0>
LYNX_NOINLINE void avx512_encode_rc4_tail(
    const uint8_t* const in_p[4][4],
    uint8_t* const       bp[4],
    std::size_t          len,
    std::size_t          i,
    uint8_t              c,
    uint32_t             row_mask,
    const uint8_t        h_grp[4][4],
    const uint8_t*       xc_p = nullptr) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i poly    = _mm512_set1_epi8(0x1D);
    const __m512i lo_c    = kC2 ? zero : avx512_load_lo512(c);
    const __m512i hi_c    = kC2 ? zero : avx512_load_hi512(c);
    avx512_encode_fiber_rc4_step<false, kAccum, kC2, kAllRows, kXcMode>(
        in_p, bp, len, i, avx512_tail_mask(len - i),
        zero, poly, lo_c, hi_c, mask_0f, row_mask, h_grp, xc_p);
}

template <bool kAccum, bool kC2, bool kAllRows, int kXcMode = 0>
LYNX_NOINLINE void avx512_encode_rc4_loop_impl(
    const uint8_t* const in_p[4][4],
    uint8_t* const       bp[4],
    std::size_t          len,
    uint8_t              c,
    uint32_t             row_mask,
    const uint8_t        h_grp[4][4],
    const uint8_t*       xc_p = nullptr) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i poly    = _mm512_set1_epi8(0x1D);
    const __m512i lo_c    = kC2 ? zero : avx512_load_lo512(c);
    const __m512i hi_c    = kC2 ? zero : avx512_load_hi512(c);
    std::size_t i = 0u;
    if constexpr (kAllRows && kXcMode == 0) {
        const __m512i l00 = avx512_load_lo512(h_grp[0][0]), h00 = avx512_load_hi512(h_grp[0][0]);
        const __m512i l10 = avx512_load_lo512(h_grp[1][0]), h10 = avx512_load_hi512(h_grp[1][0]);
        const __m512i l20 = avx512_load_lo512(h_grp[2][0]), h20 = avx512_load_hi512(h_grp[2][0]);
        const __m512i l30 = avx512_load_lo512(h_grp[3][0]), h30 = avx512_load_hi512(h_grp[3][0]);
        for (; len - i >= 64u; i += 64u) {
            avx512_encode_fiber_rc4_dense_step<true, kAccum, kC2>(
                in_p, bp, len, i, static_cast<__mmask64>(~0ULL),
                zero, poly, lo_c, hi_c, mask_0f, h_grp,
                l00, h00, l10, h10, l20, h20, l30, h30);
        }
    } else {
        for (; len - i >= 64u; i += 64u) {
            avx512_encode_fiber_rc4_step<true, kAccum, kC2, kAllRows, kXcMode>(
                in_p, bp, len, i, static_cast<__mmask64>(~0ULL),
                zero, poly, lo_c, hi_c, mask_0f, row_mask, h_grp, xc_p);
        }
    }
    if (i < len) {
        avx512_encode_rc4_tail<kAccum, kC2, kAllRows, kXcMode>(in_p, bp, len, i, c, row_mask, h_grp, xc_p);
    }
}

template <bool kAccum>
inline void avx512_encode_rc4_loop(
    const uint8_t* const in_p[4][4],
    uint8_t* const       bp[4],
    std::size_t          len,
    uint8_t              c,
    uint32_t             row_mask,
    const uint8_t        h_grp[4][4],
    int                  xc_mode,
    const uint8_t        xc_p[7]) noexcept {
    if (row_mask == 0x0Fu) {
        if (xc_mode == 1) {
            if (c == 0x02u) avx512_encode_rc4_loop_impl<kAccum, true, true, 1>(in_p, bp, len, c, row_mask, h_grp, xc_p);
            else            avx512_encode_rc4_loop_impl<kAccum, false, true, 1>(in_p, bp, len, c, row_mask, h_grp, xc_p);
            return;
        }
        if (xc_mode == 2) {
            if (c == 0x02u) avx512_encode_rc4_loop_impl<kAccum, true, true, 2>(in_p, bp, len, c, row_mask, h_grp, xc_p);
            else            avx512_encode_rc4_loop_impl<kAccum, false, true, 2>(in_p, bp, len, c, row_mask, h_grp, xc_p);
            return;
        }
        if (c == 0x02u) {
            avx512_encode_rc4_loop_impl<kAccum, true, true, 0>(in_p, bp, len, c, row_mask, h_grp, nullptr);
        } else {
            avx512_encode_rc4_loop_impl<kAccum, false, true, 0>(in_p, bp, len, c, row_mask, h_grp, nullptr);
        }
    } else {
        if (c == 0x02u) {
            avx512_encode_rc4_loop_impl<kAccum, true, false, 0>(in_p, bp, len, c, row_mask, h_grp, nullptr);
        } else {
            avx512_encode_rc4_loop_impl<kAccum, false, false, 0>(in_p, bp, len, c, row_mask, h_grp, nullptr);
        }
    }
}

template <bool kAccum>
LYNX_NOINLINE void avx512_encode_short_loop(
    const ClayEncodeGroupQ4Args* args,
    const uint8_t* const         in_p[4][4],
    uint8_t* const               bp[4],
    uint32_t                     real_cnt,
    std::size_t                  len) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i poly    = _mm512_set1_epi8(0x1D);
    const uint8_t c       = args->coupling_c;
    const __m512i lo_c    = avx512_load_lo512(c);
    const __m512i hi_c    = avx512_load_hi512(c);

    for (std::size_t i = 0u; i < len; i += 64u) {
        const bool      full64 = (len - i >= 64u);
        const __mmask64 mask   = full64 ? static_cast<__mmask64>(~0ULL) : avx512_tail_mask(len - i);
        const std::size_t o0 = i, o1 = len + i, o2 = 2u * len + i, o3 = 3u * len + i;

        for (uint32_t u = 0u; u < 4u; ++u) {
            __m512i a0 = kAccum ? (full64 ? _mm512_loadu_si512(bp[u] + o0) : _mm512_maskz_loadu_epi8(mask, bp[u] + o0)) : zero;
            __m512i a1 = kAccum ? (full64 ? _mm512_loadu_si512(bp[u] + o1) : _mm512_maskz_loadu_epi8(mask, bp[u] + o1)) : zero;
            __m512i a2 = kAccum ? (full64 ? _mm512_loadu_si512(bp[u] + o2) : _mm512_maskz_loadu_epi8(mask, bp[u] + o2)) : zero;
            __m512i a3 = kAccum ? (full64 ? _mm512_loadu_si512(bp[u] + o3) : _mm512_maskz_loadu_epi8(mask, bp[u] + o3)) : zero;

            if (u < real_cnt) {
                for (uint32_t j = 0u; j < real_cnt; ++j) {
                    const __m512i x = (j == u)
                        ? (full64 ? _mm512_loadu_si512(in_p[u][u] + i) : _mm512_maskz_loadu_epi8(mask, in_p[u][u] + i))
                        : avx512_couple_one_vec(c, zero, poly, lo_c, hi_c, mask_0f,
                            full64 ? _mm512_loadu_si512(in_p[u][j] + i) : _mm512_maskz_loadu_epi8(mask, in_p[u][j] + i),
                            full64 ? _mm512_loadu_si512(in_p[j][u] + i) : _mm512_maskz_loadu_epi8(mask, in_p[j][u] + i));
                    avx512_acc_vec_r4(a0, a1, a2, a3, x,
                        args->h_grp[0][j], args->h_grp[1][j], args->h_grp[2][j], args->h_grp[3][j], mask_0f);
                }
                for (uint32_t j = real_cnt; j < 4u; ++j) {
                    const __m512i x = full64 ? _mm512_loadu_si512(in_p[j][u] + i) : _mm512_maskz_loadu_epi8(mask, in_p[j][u] + i);
                    avx512_acc_vec_r4(a0, a1, a2, a3, x,
                        args->h_grp_c[0][j], args->h_grp_c[1][j], args->h_grp_c[2][j], args->h_grp_c[3][j], mask_0f);
                }
            } else {
                for (uint32_t j = 0u; j < real_cnt; ++j) {
                    const __m512i x = full64 ? _mm512_loadu_si512(in_p[u][j] + i) : _mm512_maskz_loadu_epi8(mask, in_p[u][j] + i);
                    avx512_acc_vec_r4(a0, a1, a2, a3, x,
                        args->h_grp_c1[0][j], args->h_grp_c1[1][j], args->h_grp_c1[2][j], args->h_grp_c1[3][j], mask_0f);
                }
            }
            if (full64) {
                _mm512_storeu_si512(bp[u] + o0, a0);
                _mm512_storeu_si512(bp[u] + o1, a1);
                _mm512_storeu_si512(bp[u] + o2, a2);
                _mm512_storeu_si512(bp[u] + o3, a3);
            } else {
                _mm512_mask_storeu_epi8(bp[u] + o0, mask, a0);
                _mm512_mask_storeu_epi8(bp[u] + o1, mask, a1);
                _mm512_mask_storeu_epi8(bp[u] + o2, mask, a2);
                _mm512_mask_storeu_epi8(bp[u] + o3, mask, a3);
            }
        }
    }
}

inline void avx512_emit_mode1_chunk(
    const ClayCoupleMatvecR4Args& job,
    uint32_t j,
    std::size_t i,
    std::size_t mb,
    __m512i av,
    __m512i lo_ic,
    __m512i hi_ic,
    __m512i lo_ic1,
    __m512i hi_ic1,
    __m512i mask_0f) noexcept {
    if (j == job.uf_slot) {
        avx512_store_chunk(job.out_ptrs[j], i, mb, av);
    } else if (job.peer_ptrs[j] != nullptr) {
        const __m512i pv = avx512_load_chunk(job.peer_ptrs[j], i, mb);
        if (static_cast<uint8_t>(job.inv_c ^ job.inv_c_c1) == 1u) {
            avx512_store_chunk(job.out_ptrs[j], i, mb,
                avx512_muladd_vec512(pv, _mm512_xor_si512(av, pv), lo_ic, hi_ic, mask_0f));
        } else {
            const __m512i p0 = avx512_mul_vec512(av, lo_ic, hi_ic, mask_0f);
            avx512_store_chunk(job.out_ptrs[j], i, mb,
                avx512_muladd_vec512(p0, pv, lo_ic1, hi_ic1, mask_0f));
        }
    } else {
        avx512_store_chunk(job.out_ptrs[j], i, mb,
            avx512_mul_vec512(av, lo_ic, hi_ic, mask_0f));
    }
}

LYNX_NOINLINE void avx512_couple_pair_uncouple(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    std::size_t    len,
    uint8_t        c,
    bool           use_nt) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i poly    = _mm512_set1_epi8(0x1D);
    const __m512i lo_c    = avx512_load_lo512(c);
    const __m512i hi_c    = avx512_load_hi512(c);
    std::size_t i = 0u;
    if (c == 0x02u) {
        for (; len - i >= 64u; i += 64u) {
            const __m512i va = _mm512_loadu_si512(a + i);
            const __m512i vb = _mm512_loadu_si512(b + i);
            const __m512i u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            const __m512i oa = _mm512_xor_si512(va, u);
            const __m512i ob = _mm512_xor_si512(vb, u);
            if (use_nt) {
                _mm512_stream_si512(reinterpret_cast<__m512i*>(out_a + i), oa);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(out_b + i), ob);
            } else {
                _mm512_storeu_si512(out_a + i, oa);
                _mm512_storeu_si512(out_b + i, ob);
            }
        }
        if (i < len) {
            const __mmask64 m  = avx512_tail_mask(len - i);
            const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
            const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
            const __m512i   u  = avx512_xtime_vec512(_mm512_xor_si512(va, vb), zero, poly);
            _mm512_mask_storeu_epi8(out_a + i, m, _mm512_xor_si512(va, u));
            _mm512_mask_storeu_epi8(out_b + i, m, _mm512_xor_si512(vb, u));
        }
        return;
    }
    for (; len - i >= 64u; i += 64u) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        const __m512i u  = avx512_mul_vec512(_mm512_xor_si512(va, vb), lo_c, hi_c, mask_0f);
        const __m512i oa = _mm512_xor_si512(va, u);
        const __m512i ob = _mm512_xor_si512(vb, u);
        if (use_nt) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(out_a + i), oa);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(out_b + i), ob);
        } else {
            _mm512_storeu_si512(out_a + i, oa);
            _mm512_storeu_si512(out_b + i, ob);
        }
    }
    if (i < len) {
        const __mmask64 m  = avx512_tail_mask(len - i);
        const __m512i   va = _mm512_maskz_loadu_epi8(m, a + i);
        const __m512i   vb = _mm512_maskz_loadu_epi8(m, b + i);
        const __m512i   u  = avx512_mul_vec512(_mm512_xor_si512(va, vb), lo_c, hi_c, mask_0f);
        _mm512_mask_storeu_epi8(out_a + i, m, _mm512_xor_si512(va, u));
        _mm512_mask_storeu_epi8(out_b + i, m, _mm512_xor_si512(vb, u));
    }
}

} // namespace

LYNX_NOINLINE void clay_encode_group_q4_avx512(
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

    uint32_t row_mask = 0u;
    int      xc_mode  = 0;
    uint8_t  xc_p[7]{};
    if (real_cnt == 4u) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            if ((args->h_grp[r][0] | args->h_grp[r][1] | args->h_grp[r][2] | args->h_grp[r][3]) != 0u) {
                row_mask |= (1u << r);
            }
        }
        if (row_mask == 0x0Fu) {
            if (avx512_is_xor_conv1(args->h_grp)) {
                xc_mode = 1;
                xc_p[0] = static_cast<uint8_t>(args->h_grp[0][1] ^ args->h_grp[0][3]);
                xc_p[1] = static_cast<uint8_t>(args->h_grp[0][2] ^ args->h_grp[0][3]);
                xc_p[2] = args->h_grp[0][3];
            }
        }
    }

    const uint32_t n_fib_tot  = alpha >> 2u;
    const uint32_t fib_beg    = args->fiber_begin;
    const uint32_t n_fib      = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    const bool     compact_bp = ((args->reserved0 & 1u) != 0u);
    const bool     s_pow2     = ((s & (s - 1u)) == 0u);
    uint32_t       s_sh       = 0u;
    if (s_pow2) {
        uint32_t ts = s;
        while (ts > 1u) { ts >>= 1u; ++s_sh; }
    }
    const uint32_t s_mask    = s - 1u;
    const bool     do_fib_pf = (len <= 64u && (n_fib - fib_beg) >= 16u);

    for (uint32_t fidx = fib_beg; fidx < n_fib; ++fidx) {
        if (do_fib_pf && fidx + 8u < n_fib) {
            const uint32_t nf    = fidx + 8u;
            const uint32_t nbase = s_pow2
                ? (((nf >> s_sh) << (s_sh + 2u)) + (nf & s_mask))
                : ((((s & (s - 1u)) == 0u) ? (((nf & ~(s - 1u)) << 2u) | (nf & (s - 1u))) : ((nf / s) * step + (nf % s))));
            const uint32_t nz[4] = { nbase + sp0, nbase + sp1, nbase + sp2, nbase + sp3 };
            for (uint32_t j = 0u; j < real_cnt; ++j) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    _mm_prefetch(reinterpret_cast<const char*>(avx512_resolve_src(args, j, nz[u])), _MM_HINT_T0);
                }
            }
        }
        const uint32_t base = s_pow2
            ? (((fidx >> s_sh) << (s_sh + 2u)) + (fidx & s_mask))
            : ((((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s))));
        const uint32_t z_f[4] = { base + sp0, base + sp1, base + sp2, base + sp3 };
        const uint8_t* in_p[4][4]{};
        for (uint32_t j = 0u; j < real_cnt; ++j) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                in_p[u][j] = avx512_resolve_src(args, j, z_f[u]);
            }
        }
        const uint32_t bp_z[4] = {
            compact_bp ? ((fidx - fib_beg) * 4u + (has_perm ? static_cast<uint32_t>(args->slot_perm[0]) : 0u)) : z_f[0],
            compact_bp ? ((fidx - fib_beg) * 4u + (has_perm ? static_cast<uint32_t>(args->slot_perm[1]) : 1u)) : z_f[1],
            compact_bp ? ((fidx - fib_beg) * 4u + (has_perm ? static_cast<uint32_t>(args->slot_perm[2]) : 2u)) : z_f[2],
            compact_bp ? ((fidx - fib_beg) * 4u + (has_perm ? static_cast<uint32_t>(args->slot_perm[3]) : 3u)) : z_f[3]
        };
        uint8_t* const bp[4] = {
            args->b_par + static_cast<std::size_t>(bp_z[0]) * 4u * len,
            args->b_par + static_cast<std::size_t>(bp_z[1]) * 4u * len,
            args->b_par + static_cast<std::size_t>(bp_z[2]) * 4u * len,
            args->b_par + static_cast<std::size_t>(bp_z[3]) * 4u * len
        };

        if (real_cnt == 4u) {
            if (accum) {
                avx512_encode_rc4_loop<true>(in_p, bp, len, c, row_mask, args->h_grp, xc_mode, xc_p);
            } else {
                avx512_encode_rc4_loop<false>(in_p, bp, len, c, row_mask, args->h_grp, xc_mode, xc_p);
            }

        } else {
            if (accum) {
                avx512_encode_short_loop<true>(args, in_p, bp, real_cnt, len);
            } else {
                avx512_encode_short_loop<false>(args, in_p, bp, real_cnt, len);
            }
        }
    }
}

LYNX_NOINLINE void clay_uncouple_parity_q4_avx512(
    const ClayUncoupleParityQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->alpha < 4u || args->dim_stride == 0u) {
        return;
    }
    const std::size_t len     = args->len;
    const std::size_t sub_b   = args->subpacket_bytes;
    const uint32_t    alpha   = args->alpha;
    const uint32_t    s       = args->dim_stride;
    const uint32_t    step    = 4u * s;
    const uint8_t     c       = args->coupling_c;

    const bool want_nt = (args->use_nt_stores != 0u) && ((len & 63u) == 0u) && ((sub_b & 63u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(args->parity_ptrs[0]) & 63u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(args->parity_ptrs[1]) & 63u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(args->parity_ptrs[2]) & 63u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(args->parity_ptrs[3]) & 63u) == 0u);
    bool did_nt = false;

    const uint32_t n_fib_tot  = alpha >> 2u;
    const uint32_t fib_beg    = args->fiber_begin;
    const uint32_t fib_end    = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    const bool     compact_bp = ((args->reserved[0] & 1u) != 0u);
    const bool     has_rs     = ((args->row_scale[0] | args->row_scale[1] | args->row_scale[2] | args->row_scale[3]) != 0u) &&
                                !(args->row_scale[0] == 1u && args->row_scale[1] == 1u &&
                                  args->row_scale[2] == 1u && args->row_scale[3] == 1u);

    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        const uint32_t base = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
        const uint32_t z_f[4] = { base, base + s, base + 2u * s, base + 3u * s };
        const uint32_t bp_z[4] = {
            compact_bp ? ((fidx - fib_beg) * 4u + 0u) : z_f[0],
            compact_bp ? ((fidx - fib_beg) * 4u + 1u) : z_f[1],
            compact_bp ? ((fidx - fib_beg) * 4u + 2u) : z_f[2],
            compact_bp ? ((fidx - fib_beg) * 4u + 3u) : z_f[3]
        };
        if (has_rs) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint8_t* dst = args->parity_ptrs[u] +
                    static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
                const uint8_t* src = args->b_par +
                    (static_cast<std::size_t>(bp_z[u]) * 4u + u) * len;
                avx512_scale_one(dst, src, args->row_scale[u], len);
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
                    avx512_scale_one(out1, bp1, args->row_scale[j], len);
                    avx512_scale_one(out2, bp2, args->row_scale[u], len);
                    avx512_couple_pair_uncouple(out1, out2, out1, out2, len, c, false);
                }
            }
            continue;
        }
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint8_t* dst = args->parity_ptrs[u] +
                static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
            const uint8_t* src = args->b_par +
                (static_cast<std::size_t>(bp_z[u]) * 4u + u) * len;
            if (want_nt) {
                did_nt = true;
                for (std::size_t i = 0u; i < len; i += 64u) {
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_loadu_si512(src + i));
                }
            } else {
                std::size_t i = 0u;
                for (; len - i >= 64u; i += 64u) {
                    _mm512_storeu_si512(dst + i, _mm512_loadu_si512(src + i));
                }
                if (i < len) {
                    const __mmask64 m = avx512_tail_mask(len - i);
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
                    (static_cast<std::size_t>(bp_z[u]) * 4u + j) * len;
                const uint8_t* bp2 = args->b_par +
                    (static_cast<std::size_t>(bp_z[j]) * 4u + u) * len;
                if (want_nt) {
                    did_nt = true;
                }
                avx512_couple_pair_uncouple(out1, out2, bp1, bp2, len, c, want_nt);
            }
        }
    }
    if (did_nt && ((args->reserved[0] & 4u) == 0u)) {
        _mm_sfence();
    }
}

LYNX_NOINLINE void clay_encode_fused_pair_q4_avx512(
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
        lg[gi]           = *fargs->grps[gi];
        lg[gi].b_par     = fbuf;
        lg[gi].accumulate = (gi == 0u) ? g0->accumulate : 1u;
        lg[gi].reserved0 = static_cast<uint8_t>(lg[gi].reserved0 | 1u);
        base_soff[gi]    = lg[gi].subpkt_off;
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
                        std::memcpy(dst_fb + static_cast<std::size_t>(r) * slen,
                                    src_bp + static_cast<std::size_t>(r) * full_len, slen);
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
                clay_encode_group_q4_avx512(&lg[gi]);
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
                clay_uncouple_parity_q4_avx512(&lu);
            } else if (fargs->verify_nonzero != nullptr) {
                uint64_t nz = 0u;
                const std::size_t tot = (slen <= kSub) ? (16u * slen) : (16u * kSub);
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
                for (std::size_t k = 0u; k + 8u <= tot; k += 8u) {
                    uint64_t v = 0u;
                    std::memcpy(&v, fbuf + k, 8u);
                    nz |= v;
                }
                if (nz != 0u) {
                    *fargs->verify_nonzero = 1u;
                    return;
                }
            } else {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    uint8_t*       dst_bp = g0->b_par + static_cast<std::size_t>(base + u * s) * 4u * full_len + off;
                    const uint8_t* src_fb = fbuf + static_cast<std::size_t>(u) * 4u * slen;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        std::memcpy(dst_bp + static_cast<std::size_t>(r) * full_len,
                                    src_fb + static_cast<std::size_t>(r) * slen, slen);
                    }
                }
            }
        }
    }
}


LYNX_NOINLINE void clay_couple_matvec_r4_batch_avx512(
    const ClayCoupleMatvecR4Args* jobs,
    std::size_t                   job_count) noexcept {
    if (!jobs || job_count == 0u) {
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i poly    = _mm512_set1_epi8(0x1D);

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
            const __m512i lo_ic  = avx512_load_lo512(job.inv_c);
            const __m512i hi_ic  = avx512_load_hi512(job.inv_c);
            const __m512i lo_ic1 = avx512_load_lo512(job.inv_c_c1);
            const __m512i hi_ic1 = avx512_load_hi512(job.inv_c_c1);
            for (std::size_t i = 0u; i < len; i += 64u) {
                const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
                avx512_emit_mode1_chunk(job, 0u, i, mb, avx512_load_chunk(job.single_ptrs[0], i, mb), lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 1u, i, mb, avx512_load_chunk(job.single_ptrs[1], i, mb), lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 2u, i, mb, avx512_load_chunk(job.single_ptrs[2], i, mb), lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 3u, i, mb, avx512_load_chunk(job.single_ptrs[3], i, mb), lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
            }
            continue;
        }

        const uint8_t c      = job.coupling_c;
        const __m512i lo_c   = avx512_load_lo512(c);
        const __m512i hi_c   = avx512_load_hi512(c);
        const __m512i lo_ic  = (mode == 1u) ? avx512_load_lo512(job.inv_c)    : zero;
        const __m512i hi_ic  = (mode == 1u) ? avx512_load_hi512(job.inv_c)    : zero;
        const __m512i lo_ic1 = (mode == 1u) ? avx512_load_lo512(job.inv_c_c1) : zero;
        const __m512i hi_ic1 = (mode == 1u) ? avx512_load_hi512(job.inv_c_c1) : zero;
        __m512i nz_vec = zero;

        for (std::size_t i = 0u; i < len; i += 64u) {
            const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
            const bool do_pf = (len - i >= 576u);
            __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;

            for (std::size_t k = 0u; k < job.n_single; ++k) {
                if (do_pf) {
                    _mm_prefetch(reinterpret_cast<const char*>(job.single_ptrs[k] + i + 512u), _MM_HINT_T0);
                }
                const __m512i x    = avx512_load_chunk(job.single_ptrs[k], i, mb);
                const __m512i x_lo = _mm512_and_si512(x, mask_0f);
                const __m512i x_hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
                const uint8_t* w   = job.single_w + k * 4u;
                a0 = avx512_muladd_nibs(a0, x, x_lo, x_hi, w[0]);
                if (n_rows > 1u) a1 = avx512_muladd_nibs(a1, x, x_lo, x_hi, w[1]);
                if (n_rows > 2u) a2 = avx512_muladd_nibs(a2, x, x_lo, x_hi, w[2]);
                if (n_rows > 3u) a3 = avx512_muladd_nibs(a3, x, x_lo, x_hi, w[3]);
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                if (do_pf) {
                    _mm_prefetch(reinterpret_cast<const char*>(job.pair_a[k] + i + 512u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(job.pair_b[k] + i + 512u), _MM_HINT_T0);
                }
                const __m512i aa   = avx512_load_chunk(job.pair_a[k], i, mb);
                const __m512i ba   = avx512_load_chunk(job.pair_b[k], i, mb);
                const __m512i d    = _mm512_xor_si512(aa, ba);
                const __m512i t    = (c == 0x02u)
                                         ? avx512_xtime_vec512(d, zero, poly)
                                         : avx512_mul_vec512(d, lo_c, hi_c, mask_0f);
                const __m512i v    = _mm512_xor_si512(aa, t);
                const __m512i v_lo = _mm512_and_si512(v, mask_0f);
                const __m512i v_hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_0f);
                const uint8_t* w   = job.pair_w + k * 4u;
                a0 = avx512_muladd_nibs(a0, v, v_lo, v_hi, w[0]);
                if (n_rows > 1u) a1 = avx512_muladd_nibs(a1, v, v_lo, v_hi, w[1]);
                if (n_rows > 2u) a2 = avx512_muladd_nibs(a2, v, v_lo, v_hi, w[2]);
                if (n_rows > 3u) a3 = avx512_muladd_nibs(a3, v, v_lo, v_hi, w[3]);
            }

            if (mode == 0u) {
                avx512_store_chunk(job.out_ptrs[0], i, mb, a0);
                if (n_rows > 1u) avx512_store_chunk(job.out_ptrs[1], i, mb, a1);
                if (n_rows > 2u) avx512_store_chunk(job.out_ptrs[2], i, mb, a2);
                if (n_rows > 3u) avx512_store_chunk(job.out_ptrs[3], i, mb, a3);
            } else if (mode == 1u) {
                avx512_emit_mode1_chunk(job, 0u, i, mb, a0, lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 1u, i, mb, a1, lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 2u, i, mb, a2, lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
                avx512_emit_mode1_chunk(job, 3u, i, mb, a3, lo_ic, hi_ic, lo_ic1, hi_ic1, mask_0f);
            } else {
                const __m512i t0 = _mm512_ternarylogic_epi32(a0, a1, a2, 0xFE);
                nz_vec = _mm512_ternarylogic_epi32(nz_vec, t0, a3, 0xFE);
            }
        }
        if (mode == 2u && _mm512_test_epi64_mask(nz_vec, nz_vec) != 0u) {
            if (job.out_nonzero != nullptr) {
                *job.out_nonzero = 1u;
                return;
            }
        }
    }
}

LYNX_NOINLINE void clay_sparse_matvec_4row_batch_avx512(
    const ClaySparse4RowTile* tiles,
    std::size_t               tile_count,
    std::size_t               len) noexcept {
    if (!tiles || tile_count == 0u || len == 0u) {
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i zero    = _mm512_setzero_si512();

    for (std::size_t ti = 0u; ti < tile_count; ++ti) {
        const ClaySparse4RowTile& t = tiles[ti];
        if (t.n_rows == 0u || t.n_rows > 4u) {
            continue;
        }
        if (t.n_cols == 0u) {
            for (uint32_t r = 0u; r < t.n_rows; ++r) {
                for (std::size_t i = 0u; i < len; i += 64u) {
                    avx512_store_chunk(t.out_ptrs[r], i, (len - i >= 64u) ? 64u : (len - i), zero);
                }
            }
            continue;
        }
        const uint32_t n_rows = t.n_rows;
        std::size_t i = 0u;
        if (n_rows == 4u && t.n_cols <= 64u) {
            const uint8_t* m_ptrs[64];
            uint8_t        m_w[64][4];
            std::size_t    m_cnt  = 0u;
            std::size_t    mu_cnt = 0u;
            const uint8_t* s_ptrs[4][64];
            uint8_t        s_w[4][64];
            std::size_t    s1_cnt[4] = { 0u, 0u, 0u, 0u };
            std::size_t    sm_cnt[4] = { 0u, 0u, 0u, 0u };
            for (std::size_t c = 0u; c < t.n_cols; ++c) {
                const uint8_t* w = t.col_w + c * 4u;
                const uint32_t nz = static_cast<uint32_t>(w[0] != 0u) +
                                    static_cast<uint32_t>(w[1] != 0u) +
                                    static_cast<uint32_t>(w[2] != 0u) +
                                    static_cast<uint32_t>(w[3] != 0u);
                if (nz == 0u) continue;
                if (nz == 1u) {
                    const uint32_t d = (w[0] != 0u) ? 0u : ((w[1] != 0u) ? 1u : ((w[2] != 0u) ? 2u : 3u));
                    if (w[d] == 1u) {
                        s_ptrs[d][s1_cnt[d]++] = t.col_ptrs[c];
                    } else {
                        const std::size_t idx = 63u - (sm_cnt[d]++);
                        s_ptrs[d][idx] = t.col_ptrs[c];
                        s_w[d][idx]    = w[d];
                    }
                } else if ((w[0] | w[1] | w[2] | w[3]) == 1u) {
                    const std::size_t idx = 63u - (mu_cnt++);
                    m_ptrs[idx]   = t.col_ptrs[c];
                    m_w[idx][0]   = w[0]; m_w[idx][1] = w[1];
                    m_w[idx][2]   = w[2]; m_w[idx][3] = w[3];
                } else {
                    m_ptrs[m_cnt] = t.col_ptrs[c];
                    m_w[m_cnt][0] = w[0]; m_w[m_cnt][1] = w[1];
                    m_w[m_cnt][2] = w[2]; m_w[m_cnt][3] = w[3];
                    ++m_cnt;
                }
            }
            const Gf8TablesRef* tbl = &lynx_internal::kGf8Tables;
            const std::size_t mu_beg = 64u - mu_cnt;
            for (; len - i >= 128u; i += 128u) {
                __m512i a00 = zero, a01 = zero;
                __m512i a10 = zero, a11 = zero;
                __m512i a20 = zero, a21 = zero;
                __m512i a30 = zero, a31 = zero;
                for (std::size_t c = mu_beg; c < 64u; ++c) {
                    const uint8_t* const p = m_ptrs[c] + i;
                    const __m512i x0 = _mm512_loadu_si512(p);
                    const __m512i x1 = _mm512_loadu_si512(p + 64u);
                    const uint8_t* const w = m_w[c];
                    if (w[0] != 0u) { a00 = _mm512_xor_si512(a00, x0); a01 = _mm512_xor_si512(a01, x1); }
                    if (w[1] != 0u) { a10 = _mm512_xor_si512(a10, x0); a11 = _mm512_xor_si512(a11, x1); }
                    if (w[2] != 0u) { a20 = _mm512_xor_si512(a20, x0); a21 = _mm512_xor_si512(a21, x1); }
                    if (w[3] != 0u) { a30 = _mm512_xor_si512(a30, x0); a31 = _mm512_xor_si512(a31, x1); }
                }
                for (std::size_t c = 0u; c < m_cnt; ++c) {
                    const uint8_t* const p = m_ptrs[c] + i;
                    const __m512i x0  = _mm512_loadu_si512(p);
                    const __m512i x1  = _mm512_loadu_si512(p + 64u);
                    const __m512i xl0 = _mm512_and_si512(x0, mask_0f);
                    const __m512i xh0 = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
                    const __m512i xl1 = _mm512_and_si512(x1, mask_0f);
                    const __m512i xh1 = _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f);
                    const uint8_t* const w = m_w[c];
                    auto mac2 = [&](uint8_t wr, __m512i& r0, __m512i& r1) noexcept {
                        if (wr == 0u) return;
                        LYNX_CLAY_AVX512_FENCE(tbl);
                        const __m512i lo = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl->lo[wr])));
                        const __m512i hi = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl->hi[wr])));
                        r0 = _mm512_ternarylogic_epi32(r0, _mm512_shuffle_epi8(lo, xl0), _mm512_shuffle_epi8(hi, xh0), 0x96);
                        r1 = _mm512_ternarylogic_epi32(r1, _mm512_shuffle_epi8(lo, xl1), _mm512_shuffle_epi8(hi, xh1), 0x96);
                    };
                    mac2(w[0], a00, a01);
                    mac2(w[1], a10, a11);
                    mac2(w[2], a20, a21);
                    mac2(w[3], a30, a31);
                }
                auto acc_single2 = [&](uint32_t d, __m512i& r0, __m512i& r1) noexcept {
                    for (std::size_t k = 0u; k < s1_cnt[d]; ++k) {
                        const uint8_t* const p = s_ptrs[d][k] + i;
                        r0 = _mm512_xor_si512(r0, _mm512_loadu_si512(p));
                        r1 = _mm512_xor_si512(r1, _mm512_loadu_si512(p + 64u));
                    }
                    const std::size_t beg = 64u - sm_cnt[d];
                    for (std::size_t k = beg; k < 64u; ++k) {
                        const uint8_t* const p = s_ptrs[d][k] + i;
                        const uint8_t wr = s_w[d][k];
                        const __m512i x0 = _mm512_loadu_si512(p);
                        const __m512i x1 = _mm512_loadu_si512(p + 64u);
                        LYNX_CLAY_AVX512_FENCE(tbl);
                        const __m512i lo = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl->lo[wr])));
                        const __m512i hi = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tbl->hi[wr])));
                        r0 = _mm512_ternarylogic_epi32(r0, _mm512_shuffle_epi8(lo, _mm512_and_si512(x0, mask_0f)), _mm512_shuffle_epi8(hi, _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f)), 0x96);
                        r1 = _mm512_ternarylogic_epi32(r1, _mm512_shuffle_epi8(lo, _mm512_and_si512(x1, mask_0f)), _mm512_shuffle_epi8(hi, _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f)), 0x96);
                    }
                };
                acc_single2(0u, a00, a01);
                acc_single2(1u, a10, a11);
                acc_single2(2u, a20, a21);
                acc_single2(3u, a30, a31);
                _mm512_storeu_si512(t.out_ptrs[0] + i, a00); _mm512_storeu_si512(t.out_ptrs[0] + i + 64u, a01);
                _mm512_storeu_si512(t.out_ptrs[1] + i, a10); _mm512_storeu_si512(t.out_ptrs[1] + i + 64u, a11);
                _mm512_storeu_si512(t.out_ptrs[2] + i, a20); _mm512_storeu_si512(t.out_ptrs[2] + i + 64u, a21);
                _mm512_storeu_si512(t.out_ptrs[3] + i, a30); _mm512_storeu_si512(t.out_ptrs[3] + i + 64u, a31);
            }
            for (; len - i >= 64u; i += 64u) {
                __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
                for (std::size_t c = mu_beg; c < 64u; ++c) {
                    const __m512i x = _mm512_loadu_si512(m_ptrs[c] + i);
                    const uint8_t* const w = m_w[c];
                    if (w[0] != 0u) a0 = _mm512_xor_si512(a0, x);
                    if (w[1] != 0u) a1 = _mm512_xor_si512(a1, x);
                    if (w[2] != 0u) a2 = _mm512_xor_si512(a2, x);
                    if (w[3] != 0u) a3 = _mm512_xor_si512(a3, x);
                }
                for (std::size_t c = 0u; c < m_cnt; ++c) {
                    const __m512i x  = _mm512_loadu_si512(m_ptrs[c] + i);
                    const __m512i xl = _mm512_and_si512(x, mask_0f);
                    const __m512i xh = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
                    const uint8_t* const w = m_w[c];
                    if (w[0] != 0u) a0 = avx512_muladd_nibs_dense(a0, xl, xh, w[0], tbl);
                    if (w[1] != 0u) a1 = avx512_muladd_nibs_dense(a1, xl, xh, w[1], tbl);
                    if (w[2] != 0u) a2 = avx512_muladd_nibs_dense(a2, xl, xh, w[2], tbl);
                    if (w[3] != 0u) a3 = avx512_muladd_nibs_dense(a3, xl, xh, w[3], tbl);
                }
                auto acc_single64 = [&](uint32_t d, __m512i& ad) noexcept {
                    for (std::size_t k = 0u; k < s1_cnt[d]; ++k) {
                        ad = _mm512_xor_si512(ad, _mm512_loadu_si512(s_ptrs[d][k] + i));
                    }
                    const std::size_t beg = 64u - sm_cnt[d];
                    for (std::size_t k = beg; k < 64u; ++k) {
                        const __m512i x = _mm512_loadu_si512(s_ptrs[d][k] + i);
                        ad = avx512_muladd_nibs_dense(ad, _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), s_w[d][k], tbl);
                    }
                };
                acc_single64(0u, a0);
                acc_single64(1u, a1);
                acc_single64(2u, a2);
                acc_single64(3u, a3);
                _mm512_storeu_si512(t.out_ptrs[0] + i, a0);
                _mm512_storeu_si512(t.out_ptrs[1] + i, a1);
                _mm512_storeu_si512(t.out_ptrs[2] + i, a2);
                _mm512_storeu_si512(t.out_ptrs[3] + i, a3);
            }
        }
        for (; i < len; i += 64u) {
            const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
            __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (std::size_t c = 0u; c < t.n_cols; ++c) {
                const uint8_t* w = t.col_w + c * 4u;
                const uint8_t w_or = static_cast<uint8_t>(
                    w[0] | ((n_rows > 1u) ? w[1] : 0u) |
                    ((n_rows > 2u) ? w[2] : 0u) | ((n_rows > 3u) ? w[3] : 0u));
                if (w_or == 0u) continue;
                const __m512i x = avx512_load_chunk(t.col_ptrs[c], i, mb);
                if (w_or == 1u) {
                    if (w[0] != 0u) a0 = _mm512_xor_si512(a0, x);
                    if (n_rows > 1u && w[1] != 0u) a1 = _mm512_xor_si512(a1, x);
                    if (n_rows > 2u && w[2] != 0u) a2 = _mm512_xor_si512(a2, x);
                    if (n_rows > 3u && w[3] != 0u) a3 = _mm512_xor_si512(a3, x);
                    continue;
                }
                const __m512i x_lo = _mm512_and_si512(x, mask_0f);
                const __m512i x_hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
                a0 = avx512_muladd_nibs(a0, x, x_lo, x_hi, w[0]);
                if (n_rows > 1u) a1 = avx512_muladd_nibs(a1, x, x_lo, x_hi, w[1]);
                if (n_rows > 2u) a2 = avx512_muladd_nibs(a2, x, x_lo, x_hi, w[2]);
                if (n_rows > 3u) a3 = avx512_muladd_nibs(a3, x, x_lo, x_hi, w[3]);
            }
            avx512_store_chunk(t.out_ptrs[0], i, mb, a0);
            if (n_rows > 1u) avx512_store_chunk(t.out_ptrs[1], i, mb, a1);
            if (n_rows > 2u) avx512_store_chunk(t.out_ptrs[2], i, mb, a2);
            if (n_rows > 3u) avx512_store_chunk(t.out_ptrs[3], i, mb, a3);
        }
    }
}


LYNX_NOINLINE void clay_uncouple_pair_q4_avx512(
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
    const uint8_t  c = args->coupling_c, ic1 = args->inv_c1;
    const bool     kf = (args->has_kfold != 0u);
    const bool     s_pow2 = ((s & (s - 1u)) == 0u);

    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo_ic1  = avx512_load_lo512(ic1),       hi_ic1  = avx512_load_hi512(ic1);
    const __m512i lo_c    = avx512_load_lo512(c),         hi_c    = avx512_load_hi512(c);
    const __m512i lo_k00  = avx512_load_lo512(args->k00), hi_k00  = avx512_load_hi512(args->k00);
    const __m512i lo_k01  = avx512_load_lo512(args->k01), hi_k01  = avx512_load_hi512(args->k01);
    const __m512i lo_k10  = avx512_load_lo512(args->k10), hi_k10  = avx512_load_hi512(args->k10);
    const __m512i lo_k11  = avx512_load_lo512(args->k11), hi_k11  = avx512_load_hi512(args->k11);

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
                _mm512_storeu_si512(d0_s0 + j, avx512_mul_vec512(_mm512_loadu_si512(x0 + j), lo_ic1, hi_ic1, mask_0f));
                _mm512_storeu_si512(d0_s1 + j, avx512_mul_vec512(_mm512_loadu_si512(x1 + j), lo_ic1, hi_ic1, mask_0f));
                _mm512_storeu_si512(d1_s0 + j, avx512_mul_vec512(_mm512_loadu_si512(y0 + j), lo_ic1, hi_ic1, mask_0f));
                _mm512_storeu_si512(d1_s1 + j, avx512_mul_vec512(_mm512_loadu_si512(y1 + j), lo_ic1, hi_ic1, mask_0f));
            }
            if (!kf) {
                for (; i + 64u <= len; i += 64u) {
                    _mm512_storeu_si512(d0_e0 + i, _mm512_loadu_si512(u0 + i));
                    _mm512_storeu_si512(d1_e1 + i, _mm512_loadu_si512(u1 + i));
                    const __m512i b01 = _mm512_loadu_si512(v0 + i);
                    const __m512i b10 = _mm512_loadu_si512(v1 + i);
                    const __m512i t   = avx512_mul_vec512(_mm512_xor_si512(b01, b10), lo_c, hi_c, mask_0f);
                    _mm512_storeu_si512(d0_e1 + i, _mm512_xor_si512(b01, t));
                    _mm512_storeu_si512(d1_e0 + i, _mm512_xor_si512(b10, t));
                }
            } else {
                for (; i + 64u <= len; i += 64u) {
                    const __m512i vx0 = _mm512_loadu_si512(x0 + i), vx1 = _mm512_loadu_si512(x1 + i);
                    const __m512i vy0 = _mm512_loadu_si512(y0 + i), vy1 = _mm512_loadu_si512(y1 + i);
                    const __m512i x0l = _mm512_and_si512(vx0, mask_0f), x0h = _mm512_and_si512(_mm512_srli_epi16(vx0, 4), mask_0f);
                    const __m512i x1l = _mm512_and_si512(vx1, mask_0f), x1h = _mm512_and_si512(_mm512_srli_epi16(vx1, 4), mask_0f);
                    const __m512i y0l = _mm512_and_si512(vy0, mask_0f), y0h = _mm512_and_si512(_mm512_srli_epi16(vy0, 4), mask_0f);
                    const __m512i y1l = _mm512_and_si512(vy1, mask_0f), y1h = _mm512_and_si512(_mm512_srli_epi16(vy1, 4), mask_0f);
                    _mm512_storeu_si512(d0_e0 + i, _mm512_ternarylogic_epi32(
                        _mm512_loadu_si512(u0 + i),
                        _mm512_xor_si512(_mm512_shuffle_epi8(lo_k00, x0l), _mm512_shuffle_epi8(hi_k00, x0h)),
                        _mm512_xor_si512(_mm512_shuffle_epi8(lo_k01, x1l), _mm512_shuffle_epi8(hi_k01, x1h)), 0x96));
                    _mm512_storeu_si512(d1_e1 + i, _mm512_ternarylogic_epi32(
                        _mm512_loadu_si512(u1 + i),
                        _mm512_xor_si512(_mm512_shuffle_epi8(lo_k10, y0l), _mm512_shuffle_epi8(hi_k10, y0h)),
                        _mm512_xor_si512(_mm512_shuffle_epi8(lo_k11, y1l), _mm512_shuffle_epi8(hi_k11, y1h)), 0x96));
                    const __m512i b01 = _mm512_ternarylogic_epi32(
                        _mm512_loadu_si512(v0 + i),
                        _mm512_xor_si512(_mm512_shuffle_epi8(lo_k00, y0l), _mm512_shuffle_epi8(hi_k00, y0h)),
                        _mm512_xor_si512(_mm512_shuffle_epi8(lo_k01, y1l), _mm512_shuffle_epi8(hi_k01, y1h)), 0x96);
                    const __m512i b10 = _mm512_ternarylogic_epi32(
                        _mm512_loadu_si512(v1 + i),
                        _mm512_xor_si512(_mm512_shuffle_epi8(lo_k10, x0l), _mm512_shuffle_epi8(hi_k10, x0h)),
                        _mm512_xor_si512(_mm512_shuffle_epi8(lo_k11, x1l), _mm512_shuffle_epi8(hi_k11, x1h)), 0x96);
                    const __m512i t = avx512_mul_vec512(_mm512_xor_si512(b01, b10), lo_c, hi_c, mask_0f);
                    _mm512_storeu_si512(d0_e1 + i, _mm512_xor_si512(b01, t));
                    _mm512_storeu_si512(d1_e0 + i, _mm512_xor_si512(b10, t));
                }
            }
        }
        for (; i < len; i += 64u) {
            const std::size_t mb = (len - i >= 64u) ? 64u : (len - i);
            const __m512i vx0 = avx512_load_chunk(x0, i, mb);
            const __m512i vx1 = avx512_load_chunk(x1, i, mb);
            const __m512i vy0 = avx512_load_chunk(y0, i, mb);
            const __m512i vy1 = avx512_load_chunk(y1, i, mb);
            if (!kf) {
                avx512_store_chunk(d0_s0, i, mb, avx512_mul_vec512(vx0, lo_ic1, hi_ic1, mask_0f));
                avx512_store_chunk(d0_s1, i, mb, avx512_mul_vec512(vx1, lo_ic1, hi_ic1, mask_0f));
                avx512_store_chunk(d1_s0, i, mb, avx512_mul_vec512(vy0, lo_ic1, hi_ic1, mask_0f));
                avx512_store_chunk(d1_s1, i, mb, avx512_mul_vec512(vy1, lo_ic1, hi_ic1, mask_0f));
                avx512_store_chunk(d0_e0, i, mb, avx512_load_chunk(u0, i, mb));
                avx512_store_chunk(d1_e1, i, mb, avx512_load_chunk(u1, i, mb));
                const __m512i b01 = avx512_load_chunk(v0, i, mb);
                const __m512i b10 = avx512_load_chunk(v1, i, mb);
                const __m512i t   = avx512_mul_vec512(_mm512_xor_si512(b01, b10), lo_c, hi_c, mask_0f);
                avx512_store_chunk(d0_e1, i, mb, _mm512_xor_si512(b01, t));
                avx512_store_chunk(d1_e0, i, mb, _mm512_xor_si512(b10, t));
            } else {
                const __m512i x0l = _mm512_and_si512(vx0, mask_0f), x0h = _mm512_and_si512(_mm512_srli_epi16(vx0, 4), mask_0f);
                const __m512i x1l = _mm512_and_si512(vx1, mask_0f), x1h = _mm512_and_si512(_mm512_srli_epi16(vx1, 4), mask_0f);
                const __m512i y0l = _mm512_and_si512(vy0, mask_0f), y0h = _mm512_and_si512(_mm512_srli_epi16(vy0, 4), mask_0f);
                const __m512i y1l = _mm512_and_si512(vy1, mask_0f), y1h = _mm512_and_si512(_mm512_srli_epi16(vy1, 4), mask_0f);
                avx512_store_chunk(d0_s0, i, mb, _mm512_xor_si512(_mm512_shuffle_epi8(lo_ic1, x0l), _mm512_shuffle_epi8(hi_ic1, x0h)));
                avx512_store_chunk(d0_s1, i, mb, _mm512_xor_si512(_mm512_shuffle_epi8(lo_ic1, x1l), _mm512_shuffle_epi8(hi_ic1, x1h)));
                avx512_store_chunk(d1_s0, i, mb, _mm512_xor_si512(_mm512_shuffle_epi8(lo_ic1, y0l), _mm512_shuffle_epi8(hi_ic1, y0h)));
                avx512_store_chunk(d1_s1, i, mb, _mm512_xor_si512(_mm512_shuffle_epi8(lo_ic1, y1l), _mm512_shuffle_epi8(hi_ic1, y1h)));
                const __m512i b00 = _mm512_ternarylogic_epi32(
                    avx512_load_chunk(u0, i, mb),
                    _mm512_xor_si512(_mm512_shuffle_epi8(lo_k00, x0l), _mm512_shuffle_epi8(hi_k00, x0h)),
                    _mm512_xor_si512(_mm512_shuffle_epi8(lo_k01, x1l), _mm512_shuffle_epi8(hi_k01, x1h)), 0x96);
                const __m512i b11 = _mm512_ternarylogic_epi32(
                    avx512_load_chunk(u1, i, mb),
                    _mm512_xor_si512(_mm512_shuffle_epi8(lo_k10, y0l), _mm512_shuffle_epi8(hi_k10, y0h)),
                    _mm512_xor_si512(_mm512_shuffle_epi8(lo_k11, y1l), _mm512_shuffle_epi8(hi_k11, y1h)), 0x96);
                avx512_store_chunk(d0_e0, i, mb, b00);
                avx512_store_chunk(d1_e1, i, mb, b11);
                const __m512i b01 = _mm512_ternarylogic_epi32(
                    avx512_load_chunk(v0, i, mb),
                    _mm512_xor_si512(_mm512_shuffle_epi8(lo_k00, y0l), _mm512_shuffle_epi8(hi_k00, y0h)),
                    _mm512_xor_si512(_mm512_shuffle_epi8(lo_k01, y1l), _mm512_shuffle_epi8(hi_k01, y1h)), 0x96);
                const __m512i b10 = _mm512_ternarylogic_epi32(
                    avx512_load_chunk(v1, i, mb),
                    _mm512_xor_si512(_mm512_shuffle_epi8(lo_k10, x0l), _mm512_shuffle_epi8(hi_k10, x0h)),
                    _mm512_xor_si512(_mm512_shuffle_epi8(lo_k11, x1l), _mm512_shuffle_epi8(hi_k11, x1h)), 0x96);
                const __m512i t = avx512_mul_vec512(_mm512_xor_si512(b01, b10), lo_c, hi_c, mask_0f);
                avx512_store_chunk(d0_e1, i, mb, _mm512_xor_si512(b01, t));
                avx512_store_chunk(d1_e0, i, mb, _mm512_xor_si512(b10, t));
            }
        }
    }
}

#undef LYNX_CLAY_AVX512_FENCE
#undef LYNX_CLAY_AVX512_RC4_STEP_ATTR
#undef LYNX_CLAY_AVX512_FORCEINLINE

} // namespace lynx_clay

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
