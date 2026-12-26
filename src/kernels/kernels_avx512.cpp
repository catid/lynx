#if defined(__x86_64__) || defined(_M_X64)
/*
 * kernels_avx512.cpp — Isolated x86-64 AVX-512 (F+BW+VL+DQ) SIMD Kernel Leaf.
 * Uses strictly AVX-512F/BW/VL/DQ (vpshufb + vpternlogd); 0 GFNI, 0 PCLMUL,
 * 0 VBMI/VBMI2/CD/FMA/F16C/VAES, 0 ZMM spills, 0 COMDATs, 0 .init_array.
 */

#include "core/lynx_internal.hpp"
#include "kernels/lrc_tables.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sse4.1,sse4.2,avx,avx2,avx512f,avx512bw,avx512vl,avx512dq"))), apply_to=function)
#endif

namespace lynx_internal {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_AVX512_FORCEINLINE __attribute__((always_inline)) inline
#else
#define LYNX_AVX512_FORCEINLINE inline
#endif

inline uint8_t avx512_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}





inline __mmask64 avx512_tail_mask(std::size_t rem) noexcept {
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

inline __m256i avx512_load_lo256(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[c]));
    return _mm256_broadcastsi128_si256(t);
}

inline __m256i avx512_load_hi256(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[c]));
    return _mm256_broadcastsi128_si256(t);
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

inline __m512i avx512_gf8_mul_nib512(
    __m512i x_lo,
    __m512i x_hi,
    __m512i lo_tbl,
    __m512i hi_tbl) noexcept {
    return _mm512_xor_si512(
        _mm512_shuffle_epi8(lo_tbl, x_lo),
        _mm512_shuffle_epi8(hi_tbl, x_hi));
}

inline __m512i avx512_gf8_muladd_nib512(
    __m512i acc,
    __m512i x_lo,
    __m512i x_hi,
    __m512i lo_tbl,
    __m512i hi_tbl) noexcept {
    return _mm512_ternarylogic_epi32(
        acc,
        _mm512_shuffle_epi8(lo_tbl, x_lo),
        _mm512_shuffle_epi8(hi_tbl, x_hi),
        0x96);
}

inline __m256i avx512_gf8_mul_vec256(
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

inline __m128i avx512_gf8_mul_vec128(
    __m128i x,
    __m128i lo_tbl,
    __m128i hi_tbl,
    __m128i mask_0f) noexcept {
    const __m128i lo = _mm_and_si128(x, mask_0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(
        _mm_shuffle_epi8(lo_tbl, lo),
        _mm_shuffle_epi8(hi_tbl, hi));
}

inline __m512i avx512_deint_mask512() noexcept {
    const __m128i m = _mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    return _mm512_broadcast_i32x4(m);
}

inline __m256i avx512_deint_mask256() noexcept {
    return _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
}

inline __m128i avx512_deint_mask128() noexcept {
    return _mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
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
    std::size_t i = start;
    if (i + 64u <= end) {
        const __m256i deint   = avx512_deint_mask256();
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i lo0     = avx512_load_lo256(k0);
        const __m256i hi0     = avx512_load_hi256(k0);
        const __m256i lo1     = avx512_load_lo256(k1b);
        const __m256i hi1     = avx512_load_hi256(k1b);
        const __m256i lo2     = avx512_load_lo256(k01);
        const __m256i hi2     = avx512_load_hi256(k01);
        const __m256i s0  = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), deint);
        const __m256i s1  = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), deint);
        const __m256i x0  = _mm256_unpacklo_epi64(s0, s1);
        const __m256i x1  = _mm256_unpackhi_epi64(s0, s1);
        const __m256i t0  = avx512_gf8_mul_vec256(x0, lo0, hi0, mask_0f);
        const __m256i t1  = avx512_gf8_mul_vec256(x1, lo1, hi1, mask_0f);
        const __m256i t2  = avx512_gf8_mul_vec256(_mm256_xor_si256(x0, x1), lo2, hi2, mask_0f);
        const __m256i y0  = _mm256_xor_si256(t0, t1);
        const __m256i y1  = _mm256_xor_si256(t2, t0);
        __m256i r0 = _mm256_unpacklo_epi8(y0, y1);
        __m256i r1 = _mm256_unpackhi_epi8(y0, y1);
        if (add_to_dst) {
            r0 = _mm256_xor_si256(r0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)));
            r1 = _mm256_xor_si256(r1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), r1);
        i += 64u;
    }
    if (i + 32u <= end) {
        const __m128i deint   = avx512_deint_mask128();
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i lo0 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[k0]));
        const __m128i hi0 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[k0]));
        const __m128i lo1 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[k1b]));
        const __m128i hi1 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[k1b]));
        const __m128i lo2 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[k01]));
        const __m128i hi2 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[k01]));
        const __m128i s0  = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), deint);
        const __m128i s1  = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u)), deint);
        const __m128i x0  = _mm_unpacklo_epi64(s0, s1);
        const __m128i x1  = _mm_unpackhi_epi64(s0, s1);
        const __m128i t0  = avx512_gf8_mul_vec128(x0, lo0, hi0, mask_0f);
        const __m128i t1  = avx512_gf8_mul_vec128(x1, lo1, hi1, mask_0f);
        const __m128i t2  = avx512_gf8_mul_vec128(_mm_xor_si128(x0, x1), lo2, hi2, mask_0f);
        const __m128i y0  = _mm_xor_si128(t0, t1);
        const __m128i y1  = _mm_xor_si128(t2, t0);
        __m128i r0 = _mm_unpacklo_epi8(y0, y1);
        __m128i r1 = _mm_unpackhi_epi8(y0, y1);
        if (add_to_dst) {
            r0 = _mm_xor_si128(r0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)));
            r1 = _mm_xor_si128(r1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16u)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), r0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), r1);
        i += 32u;
    }
    if (i + 16u <= end) {
        const __m128i deint   = avx512_deint_mask128();
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i lo0 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[k0]));
        const __m128i hi0 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[k0]));
        const __m128i lo1 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[k1b]));
        const __m128i hi1 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[k1b]));
        const __m128i lo2 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[k01]));
        const __m128i hi2 = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[k01]));
        const __m128i s0  = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), deint);
        const __m128i x0  = s0;
        const __m128i x1  = _mm_srli_si128(s0, 8);
        const __m128i t0  = avx512_gf8_mul_vec128(x0, lo0, hi0, mask_0f);
        const __m128i t1  = avx512_gf8_mul_vec128(x1, lo1, hi1, mask_0f);
        const __m128i t2  = avx512_gf8_mul_vec128(_mm_xor_si128(x0, x1), lo2, hi2, mask_0f);
        const __m128i y0  = _mm_xor_si128(t0, t1);
        const __m128i y1  = _mm_xor_si128(t2, t0);
        __m128i r0 = _mm_unpacklo_epi8(y0, y1);
        if (add_to_dst) {
            r0 = _mm_xor_si128(r0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), r0);
        i += 16u;
    }
    for (; i < end; i += 2u) {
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

constexpr std::size_t kAvx512XorStripBytes  = 4096u;
constexpr std::size_t kAvx512StripBytes     = 8192u;
constexpr std::size_t kAvx512Gf16Strip      = 4096u;
constexpr std::size_t kAvx512Gf16AccStride  = 2112u; /* 33 * 64 B -> 0 4K aliasing, 8,448 B L1D stack */
constexpr std::size_t kAvx512Gf16R1Strip    = 8192u;
constexpr std::size_t kAvx512Gf16R1Stride   = 4160u; /* 65 * 64 B -> 0 4K aliasing */

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("align-loops=64")
#endif

template <std::size_t CNT, bool Acc>
LYNX_NOINLINE void avx512_xor_nway_impl(
    uint8_t*              dst,
    const uint8_t* const* s,
    std::size_t           off,
    std::size_t           len) noexcept {
    const uint8_t* const s0 = s[0] + off;
    const uint8_t* const s1 = (CNT > 1u) ? (s[1] + off) : s0;
    const uint8_t* const s2 = (CNT > 2u) ? (s[2] + off) : s0;
    const uint8_t* const s3 = (CNT > 3u) ? (s[3] + off) : s0;
    const uint8_t* const s4 = (CNT > 4u) ? (s[4] + off) : s0;
    const uint8_t* const s5 = (CNT > 5u) ? (s[5] + off) : s0;
    const uint8_t* const s6 = (CNT > 6u) ? (s[6] + off) : s0;
    const uint8_t* const s7 = (CNT > 7u) ? (s[7] + off) : s0;

    const std::size_t vec_end = len & ~std::size_t(63u);
    const std::size_t u2_end  = len & ~std::size_t(127u);
    std::size_t i = 0u;
    for (; i < u2_end; i += 128u) {
        __m512i a0 = _mm512_loadu_si512(s0 + i);
        __m512i a1 = _mm512_loadu_si512(s0 + i + 64u);
        if constexpr (CNT == 1u) {
            if constexpr (Acc) {
                a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(dst + i));
                a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(dst + i + 64u));
            }
        } else if constexpr (CNT == 2u) {
            if constexpr (Acc) {
                a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s1 + i), _mm512_loadu_si512(dst + i), 0x96);
                a1 = _mm512_ternarylogic_epi32(a1, _mm512_loadu_si512(s1 + i + 64u), _mm512_loadu_si512(dst + i + 64u), 0x96);
            } else {
                a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s1 + i));
                a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(s1 + i + 64u));
            }
        } else {
            a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s1 + i), _mm512_loadu_si512(s2 + i), 0x96);
            a1 = _mm512_ternarylogic_epi32(a1, _mm512_loadu_si512(s1 + i + 64u), _mm512_loadu_si512(s2 + i + 64u), 0x96);
            if constexpr (CNT == 4u) {
                if constexpr (Acc) {
                    a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s3 + i), _mm512_loadu_si512(dst + i), 0x96);
                    a1 = _mm512_ternarylogic_epi32(a1, _mm512_loadu_si512(s3 + i + 64u), _mm512_loadu_si512(dst + i + 64u), 0x96);
                } else {
                    a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s3 + i));
                    a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(s3 + i + 64u));
                }
            } else if constexpr (CNT >= 5u) {
                if constexpr (CNT == 5u) {
                    a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s3 + i), _mm512_loadu_si512(s4 + i), 0x96);
                    a1 = _mm512_ternarylogic_epi32(a1, _mm512_loadu_si512(s3 + i + 64u), _mm512_loadu_si512(s4 + i + 64u), 0x96);
                } else {
                    __m512i b0 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s3 + i), _mm512_loadu_si512(s4 + i), _mm512_loadu_si512(s5 + i), 0x96);
                    __m512i b1 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s3 + i + 64u), _mm512_loadu_si512(s4 + i + 64u), _mm512_loadu_si512(s5 + i + 64u), 0x96);
                    if constexpr (CNT == 6u) {
                        if constexpr (Acc) {
                            a0 = _mm512_ternarylogic_epi32(a0, b0, _mm512_loadu_si512(dst + i), 0x96);
                            a1 = _mm512_ternarylogic_epi32(a1, b1, _mm512_loadu_si512(dst + i + 64u), 0x96);
                        } else {
                            a0 = _mm512_xor_si512(a0, b0);
                            a1 = _mm512_xor_si512(a1, b1);
                        }
                    } else if constexpr (CNT == 7u) {
                        a0 = _mm512_ternarylogic_epi32(a0, b0, _mm512_loadu_si512(s6 + i), 0x96);
                        a1 = _mm512_ternarylogic_epi32(a1, b1, _mm512_loadu_si512(s6 + i + 64u), 0x96);
                    } else {
                        a0 = _mm512_ternarylogic_epi32(a0, b0, _mm512_loadu_si512(s6 + i), 0x96);
                        a1 = _mm512_ternarylogic_epi32(a1, b1, _mm512_loadu_si512(s6 + i + 64u), 0x96);
                        if constexpr (Acc) {
                            a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s7 + i), _mm512_loadu_si512(dst + i), 0x96);
                            a1 = _mm512_ternarylogic_epi32(a1, _mm512_loadu_si512(s7 + i + 64u), _mm512_loadu_si512(dst + i + 64u), 0x96);
                        } else {
                            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s7 + i));
                            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(s7 + i + 64u));
                        }
                    }
                }
            }
            if constexpr (Acc && (CNT == 3u || CNT == 5u || CNT == 7u)) {
                a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(dst + i));
                a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(dst + i + 64u));
            }
        }
        _mm512_storeu_si512(dst + i, a0);
        _mm512_storeu_si512(dst + i + 64u, a1);
    }
    for (; i < vec_end; i += 64u) {
        __m512i a0 = Acc ? _mm512_loadu_si512(dst + i) : _mm512_loadu_si512(s0 + i);
        if constexpr (Acc) {
            if constexpr (CNT >= 2u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s0 + i), _mm512_loadu_si512(s1 + i), 0x96);
            else                     a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s0 + i));
            if constexpr (CNT >= 4u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s2 + i), _mm512_loadu_si512(s3 + i), 0x96);
            else if constexpr (CNT == 3u) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s2 + i));
            if constexpr (CNT >= 6u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s4 + i), _mm512_loadu_si512(s5 + i), 0x96);
            else if constexpr (CNT == 5u) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s4 + i));
            if constexpr (CNT == 8u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s6 + i), _mm512_loadu_si512(s7 + i), 0x96);
            else if constexpr (CNT == 7u) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s6 + i));
        } else {
            if constexpr (CNT >= 3u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s1 + i), _mm512_loadu_si512(s2 + i), 0x96);
            else if constexpr (CNT == 2u) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s1 + i));
            if constexpr (CNT >= 5u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s3 + i), _mm512_loadu_si512(s4 + i), 0x96);
            else if constexpr (CNT == 4u) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s3 + i));
            if constexpr (CNT >= 7u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_loadu_si512(s5 + i), _mm512_loadu_si512(s6 + i), 0x96);
            else if constexpr (CNT == 6u) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s5 + i));
            if constexpr (CNT == 8u) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s7 + i));
        }
        _mm512_storeu_si512(dst + i, a0);
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_tail_mask(len - vec_end);
        __m512i a0 = Acc ? _mm512_maskz_loadu_epi8(m, dst + vec_end) : _mm512_maskz_loadu_epi8(m, s0 + vec_end);
        if constexpr (Acc) {
            if constexpr (CNT >= 2u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_maskz_loadu_epi8(m, s0 + vec_end), _mm512_maskz_loadu_epi8(m, s1 + vec_end), 0x96);
            else                     a0 = _mm512_xor_si512(a0, _mm512_maskz_loadu_epi8(m, s0 + vec_end));
            if constexpr (CNT >= 4u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_maskz_loadu_epi8(m, s2 + vec_end), _mm512_maskz_loadu_epi8(m, s3 + vec_end), 0x96);
            else if constexpr (CNT == 3u) a0 = _mm512_xor_si512(a0, _mm512_maskz_loadu_epi8(m, s2 + vec_end));
            if constexpr (CNT >= 6u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_maskz_loadu_epi8(m, s4 + vec_end), _mm512_maskz_loadu_epi8(m, s5 + vec_end), 0x96);
            else if constexpr (CNT == 5u) a0 = _mm512_xor_si512(a0, _mm512_maskz_loadu_epi8(m, s4 + vec_end));
            if constexpr (CNT == 8u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_maskz_loadu_epi8(m, s6 + vec_end), _mm512_maskz_loadu_epi8(m, s7 + vec_end), 0x96);
            else if constexpr (CNT == 7u) a0 = _mm512_xor_si512(a0, _mm512_maskz_loadu_epi8(m, s6 + vec_end));
        } else {
            if constexpr (CNT >= 3u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_maskz_loadu_epi8(m, s1 + vec_end), _mm512_maskz_loadu_epi8(m, s2 + vec_end), 0x96);
            else if constexpr (CNT == 2u) a0 = _mm512_xor_si512(a0, _mm512_maskz_loadu_epi8(m, s1 + vec_end));
            if constexpr (CNT >= 5u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_maskz_loadu_epi8(m, s3 + vec_end), _mm512_maskz_loadu_epi8(m, s4 + vec_end), 0x96);
            else if constexpr (CNT == 4u) a0 = _mm512_xor_si512(a0, _mm512_maskz_loadu_epi8(m, s3 + vec_end));
            if constexpr (CNT >= 7u) a0 = _mm512_ternarylogic_epi32(a0, _mm512_maskz_loadu_epi8(m, s5 + vec_end), _mm512_maskz_loadu_epi8(m, s6 + vec_end), 0x96);
            else if constexpr (CNT == 6u) a0 = _mm512_xor_si512(a0, _mm512_maskz_loadu_epi8(m, s5 + vec_end));
            if constexpr (CNT == 8u) a0 = _mm512_xor_si512(a0, _mm512_maskz_loadu_epi8(m, s7 + vec_end));
        }
        _mm512_mask_storeu_epi8(dst + vec_end, m, a0);
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

inline void avx512_xor_chunk(
    uint8_t*              dst,
    const uint8_t* const* s,
    std::size_t           cnt,
    std::size_t           off,
    std::size_t           len,
    bool                  acc) noexcept {
    switch (cnt) {
        case 2u:
            if (acc) avx512_xor_nway_impl<2u, true>(dst, s, off, len);
            else     avx512_xor_nway_impl<2u, false>(dst, s, off, len);
            return;
        case 3u:
            if (acc) avx512_xor_nway_impl<3u, true>(dst, s, off, len);
            else     avx512_xor_nway_impl<3u, false>(dst, s, off, len);
            return;
        case 4u:
            if (acc) avx512_xor_nway_impl<4u, true>(dst, s, off, len);
            else     avx512_xor_nway_impl<4u, false>(dst, s, off, len);
            return;
        case 5u:
            if (acc) avx512_xor_nway_impl<5u, true>(dst, s, off, len);
            else     avx512_xor_nway_impl<5u, false>(dst, s, off, len);
            return;
        case 6u:
            if (acc) avx512_xor_nway_impl<6u, true>(dst, s, off, len);
            else     avx512_xor_nway_impl<6u, false>(dst, s, off, len);
            return;
        case 7u:
            if (acc) avx512_xor_nway_impl<7u, true>(dst, s, off, len);
            else     avx512_xor_nway_impl<7u, false>(dst, s, off, len);
            return;
        case 8u:
            if (acc) avx512_xor_nway_impl<8u, true>(dst, s, off, len);
            else     avx512_xor_nway_impl<8u, false>(dst, s, off, len);
            return;
        default:
            if (cnt == 1u) {
                if (acc) avx512_xor_nway_impl<1u, true>(dst, s, off, len);
                else if (dst != s[0] + off) std::memmove(dst, s[0] + off, len);
            }
            return;
    }
}

/* 2-row x 4-col hoisted-LUT vpshufb GF(2^8) tile (16 LUTs + mask_0f + 5 tmp = 22 ZMMs -> 0 spills). */
template <bool Acc>
LYNX_NOINLINE void avx512_gf8_tile_2x4_impl(
    uint8_t* const       outs[2],
    const uint8_t* const srcs[4],
    const uint8_t        cm[2][4],
    std::size_t          len) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i l00 = avx512_load_lo512(cm[0][0]); const __m512i h00 = avx512_load_hi512(cm[0][0]);
    const __m512i l01 = avx512_load_lo512(cm[0][1]); const __m512i h01 = avx512_load_hi512(cm[0][1]);
    const __m512i l02 = avx512_load_lo512(cm[0][2]); const __m512i h02 = avx512_load_hi512(cm[0][2]);
    const __m512i l03 = avx512_load_lo512(cm[0][3]); const __m512i h03 = avx512_load_hi512(cm[0][3]);
    const __m512i l10 = avx512_load_lo512(cm[1][0]); const __m512i h10 = avx512_load_hi512(cm[1][0]);
    const __m512i l11 = avx512_load_lo512(cm[1][1]); const __m512i h11 = avx512_load_hi512(cm[1][1]);
    const __m512i l12 = avx512_load_lo512(cm[1][2]); const __m512i h12 = avx512_load_hi512(cm[1][2]);
    const __m512i l13 = avx512_load_lo512(cm[1][3]); const __m512i h13 = avx512_load_hi512(cm[1][3]);

    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = srcs[1];
    const uint8_t* const s2 = srcs[2];
    const uint8_t* const s3 = srcs[3];
    uint8_t* const o0 = outs[0];
    uint8_t* const o1 = outs[1];

    const std::size_t vec_end = len & ~std::size_t(63u);
    for (std::size_t i = 0u; i < vec_end; i += 64u) {
        __m512i a0 = Acc ? _mm512_loadu_si512(o0 + i) : _mm512_setzero_si512();
        __m512i a1 = Acc ? _mm512_loadu_si512(o1 + i) : _mm512_setzero_si512();

        const __m512i x0  = _mm512_loadu_si512(s0 + i);
        const __m512i x0l = _mm512_and_si512(x0, mask_0f);
        const __m512i x0h = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
        a0 = Acc ? avx512_gf8_muladd_nib512(a0, x0l, x0h, l00, h00) : avx512_gf8_mul_nib512(x0l, x0h, l00, h00);
        a1 = Acc ? avx512_gf8_muladd_nib512(a1, x0l, x0h, l10, h10) : avx512_gf8_mul_nib512(x0l, x0h, l10, h10);

        const __m512i x1  = _mm512_loadu_si512(s1 + i);
        const __m512i x1l = _mm512_and_si512(x1, mask_0f);
        const __m512i x1h = _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f);
        a0 = avx512_gf8_muladd_nib512(a0, x1l, x1h, l01, h01);
        a1 = avx512_gf8_muladd_nib512(a1, x1l, x1h, l11, h11);

        const __m512i x2  = _mm512_loadu_si512(s2 + i);
        const __m512i x2l = _mm512_and_si512(x2, mask_0f);
        const __m512i x2h = _mm512_and_si512(_mm512_srli_epi16(x2, 4), mask_0f);
        a0 = avx512_gf8_muladd_nib512(a0, x2l, x2h, l02, h02);
        a1 = avx512_gf8_muladd_nib512(a1, x2l, x2h, l12, h12);

        const __m512i x3  = _mm512_loadu_si512(s3 + i);
        const __m512i x3l = _mm512_and_si512(x3, mask_0f);
        const __m512i x3h = _mm512_and_si512(_mm512_srli_epi16(x3, 4), mask_0f);
        a0 = avx512_gf8_muladd_nib512(a0, x3l, x3h, l03, h03);
        a1 = avx512_gf8_muladd_nib512(a1, x3l, x3h, l13, h13);

        _mm512_storeu_si512(o0 + i, a0);
        _mm512_storeu_si512(o1 + i, a1);
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_tail_mask(len - vec_end);
        __m512i a0 = Acc ? _mm512_maskz_loadu_epi8(m, o0 + vec_end) : _mm512_setzero_si512();
        __m512i a1 = Acc ? _mm512_maskz_loadu_epi8(m, o1 + vec_end) : _mm512_setzero_si512();

        const __m512i x0  = _mm512_maskz_loadu_epi8(m, s0 + vec_end);
        const __m512i x0l = _mm512_and_si512(x0, mask_0f);
        const __m512i x0h = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
        a0 = Acc ? avx512_gf8_muladd_nib512(a0, x0l, x0h, l00, h00) : avx512_gf8_mul_nib512(x0l, x0h, l00, h00);
        a1 = Acc ? avx512_gf8_muladd_nib512(a1, x0l, x0h, l10, h10) : avx512_gf8_mul_nib512(x0l, x0h, l10, h10);

        const __m512i x1  = _mm512_maskz_loadu_epi8(m, s1 + vec_end);
        const __m512i x1l = _mm512_and_si512(x1, mask_0f);
        const __m512i x1h = _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f);
        a0 = avx512_gf8_muladd_nib512(a0, x1l, x1h, l01, h01);
        a1 = avx512_gf8_muladd_nib512(a1, x1l, x1h, l11, h11);

        const __m512i x2  = _mm512_maskz_loadu_epi8(m, s2 + vec_end);
        const __m512i x2l = _mm512_and_si512(x2, mask_0f);
        const __m512i x2h = _mm512_and_si512(_mm512_srli_epi16(x2, 4), mask_0f);
        a0 = avx512_gf8_muladd_nib512(a0, x2l, x2h, l02, h02);
        a1 = avx512_gf8_muladd_nib512(a1, x2l, x2h, l12, h12);

        const __m512i x3  = _mm512_maskz_loadu_epi8(m, s3 + vec_end);
        const __m512i x3l = _mm512_and_si512(x3, mask_0f);
        const __m512i x3h = _mm512_and_si512(_mm512_srli_epi16(x3, 4), mask_0f);
        a0 = avx512_gf8_muladd_nib512(a0, x3l, x3h, l03, h03);
        a1 = avx512_gf8_muladd_nib512(a1, x3l, x3h, l13, h13);

        _mm512_mask_storeu_epi8(o0 + vec_end, m, a0);
        _mm512_mask_storeu_epi8(o1 + vec_end, m, a1);
    }
}

/* 4-row x 2-col hoisted-LUT vpshufb GF(2^8) tile (16 LUTs + mask_0f + 4 nibs + 2 tmp = 23 ZMMs -> 0 spills). */
template <bool Acc>
LYNX_NOINLINE void avx512_gf8_tile_4x2_impl(
    uint8_t* const       outs[4],
    const uint8_t* const srcs[2],
    const uint8_t        cm[4][2],
    std::size_t          len) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i l00 = avx512_load_lo512(cm[0][0]); const __m512i h00 = avx512_load_hi512(cm[0][0]);
    const __m512i l01 = avx512_load_lo512(cm[0][1]); const __m512i h01 = avx512_load_hi512(cm[0][1]);
    const __m512i l10 = avx512_load_lo512(cm[1][0]); const __m512i h10 = avx512_load_hi512(cm[1][0]);
    const __m512i l11 = avx512_load_lo512(cm[1][1]); const __m512i h11 = avx512_load_hi512(cm[1][1]);
    const __m512i l20 = avx512_load_lo512(cm[2][0]); const __m512i h20 = avx512_load_hi512(cm[2][0]);
    const __m512i l21 = avx512_load_lo512(cm[2][1]); const __m512i h21 = avx512_load_hi512(cm[2][1]);
    const __m512i l30 = avx512_load_lo512(cm[3][0]); const __m512i h30 = avx512_load_hi512(cm[3][0]);
    const __m512i l31 = avx512_load_lo512(cm[3][1]); const __m512i h31 = avx512_load_hi512(cm[3][1]);

    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = srcs[1];
    uint8_t* const o0 = outs[0];
    uint8_t* const o1 = outs[1];
    uint8_t* const o2 = outs[2];
    uint8_t* const o3 = outs[3];

    const std::size_t vec_end = len & ~std::size_t(63u);
    for (std::size_t i = 0u; i < vec_end; i += 64u) {
        const __m512i x0  = _mm512_loadu_si512(s0 + i);
        const __m512i x0l = _mm512_and_si512(x0, mask_0f);
        const __m512i x0h = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
        const __m512i x1  = _mm512_loadu_si512(s1 + i);
        const __m512i x1l = _mm512_and_si512(x1, mask_0f);
        const __m512i x1h = _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f);

        __m512i a0 = Acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(o0 + i), x0l, x0h, l00, h00)
                         : avx512_gf8_mul_nib512(x0l, x0h, l00, h00);
        _mm512_storeu_si512(o0 + i, avx512_gf8_muladd_nib512(a0, x1l, x1h, l01, h01));

        __m512i a1 = Acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(o1 + i), x0l, x0h, l10, h10)
                         : avx512_gf8_mul_nib512(x0l, x0h, l10, h10);
        _mm512_storeu_si512(o1 + i, avx512_gf8_muladd_nib512(a1, x1l, x1h, l11, h11));

        __m512i a2 = Acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(o2 + i), x0l, x0h, l20, h20)
                         : avx512_gf8_mul_nib512(x0l, x0h, l20, h20);
        _mm512_storeu_si512(o2 + i, avx512_gf8_muladd_nib512(a2, x1l, x1h, l21, h21));

        __m512i a3 = Acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(o3 + i), x0l, x0h, l30, h30)
                         : avx512_gf8_mul_nib512(x0l, x0h, l30, h30);
        _mm512_storeu_si512(o3 + i, avx512_gf8_muladd_nib512(a3, x1l, x1h, l31, h31));
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_tail_mask(len - vec_end);
        const __m512i x0  = _mm512_maskz_loadu_epi8(m, s0 + vec_end);
        const __m512i x0l = _mm512_and_si512(x0, mask_0f);
        const __m512i x0h = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
        const __m512i x1  = _mm512_maskz_loadu_epi8(m, s1 + vec_end);
        const __m512i x1l = _mm512_and_si512(x1, mask_0f);
        const __m512i x1h = _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f);

        __m512i a0 = Acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, o0 + vec_end), x0l, x0h, l00, h00)
                         : avx512_gf8_mul_nib512(x0l, x0h, l00, h00);
        _mm512_mask_storeu_epi8(o0 + vec_end, m, avx512_gf8_muladd_nib512(a0, x1l, x1h, l01, h01));

        __m512i a1 = Acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, o1 + vec_end), x0l, x0h, l10, h10)
                         : avx512_gf8_mul_nib512(x0l, x0h, l10, h10);
        _mm512_mask_storeu_epi8(o1 + vec_end, m, avx512_gf8_muladd_nib512(a1, x1l, x1h, l11, h11));

        __m512i a2 = Acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, o2 + vec_end), x0l, x0h, l20, h20)
                         : avx512_gf8_mul_nib512(x0l, x0h, l20, h20);
        _mm512_mask_storeu_epi8(o2 + vec_end, m, avx512_gf8_muladd_nib512(a2, x1l, x1h, l21, h21));

        __m512i a3 = Acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, o3 + vec_end), x0l, x0h, l30, h30)
                         : avx512_gf8_mul_nib512(x0l, x0h, l30, h30);
        _mm512_mask_storeu_epi8(o3 + vec_end, m, avx512_gf8_muladd_nib512(a3, x1l, x1h, l31, h31));
    }
}

inline void avx512_gf8_tile_4x2(
    uint8_t* const       outs[4],
    const uint8_t* const srcs[2],
    const uint8_t        cm[4][2],
    std::size_t          len,
    bool                 acc) noexcept {
    if (acc) {
        avx512_gf8_tile_4x2_impl<true>(outs, srcs, cm, len);
    } else {
        avx512_gf8_tile_4x2_impl<false>(outs, srcs, cm, len);
    }
}

LYNX_NOINLINE void avx512_gf8_tile_small(
    uint8_t* const*       outs,
    std::size_t           rb,
    const uint8_t* const* srcs,
    std::size_t           cb,
    const uint8_t         cm[4][2],
    std::size_t           len,
    bool                  acc) noexcept {
    if (rb == 0u || cb == 0u || len == 0u) {
        return;
    }
    if (rb == 4u && cb == 2u) {
        avx512_gf8_tile_4x2(outs, srcs, cm, len, acc);
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const std::size_t vec_end = len & ~std::size_t(63u);
    if (cb == 1u) {
        const __m512i lo0 = avx512_load_lo512(cm[0][0]);
        const __m512i hi0 = avx512_load_hi512(cm[0][0]);
        const __m512i lo1 = (rb > 1u) ? avx512_load_lo512(cm[1][0]) : lo0;
        const __m512i hi1 = (rb > 1u) ? avx512_load_hi512(cm[1][0]) : hi0;
        const __m512i lo2 = (rb > 2u) ? avx512_load_lo512(cm[2][0]) : lo0;
        const __m512i hi2 = (rb > 2u) ? avx512_load_hi512(cm[2][0]) : hi0;
        const __m512i lo3 = (rb > 3u) ? avx512_load_lo512(cm[3][0]) : lo0;
        const __m512i hi3 = (rb > 3u) ? avx512_load_hi512(cm[3][0]) : hi0;
        const uint8_t* const s0 = srcs[0];
        uint8_t* const d0 = outs[0];
        uint8_t* const d1 = (rb > 1u) ? outs[1] : nullptr;
        uint8_t* const d2 = (rb > 2u) ? outs[2] : nullptr;
        uint8_t* const d3 = (rb > 3u) ? outs[3] : nullptr;
        for (std::size_t i = 0u; i < vec_end; i += 64u) {
            const __m512i x  = _mm512_loadu_si512(s0 + i);
            const __m512i xl = _mm512_and_si512(x, mask_0f);
            const __m512i xh = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
            _mm512_storeu_si512(d0 + i, acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(d0 + i), xl, xh, lo0, hi0)
                                            : avx512_gf8_mul_nib512(xl, xh, lo0, hi0));
            if (rb > 1u) {
                _mm512_storeu_si512(d1 + i, acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(d1 + i), xl, xh, lo1, hi1)
                                                : avx512_gf8_mul_nib512(xl, xh, lo1, hi1));
            }
            if (rb > 2u) {
                _mm512_storeu_si512(d2 + i, acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(d2 + i), xl, xh, lo2, hi2)
                                                : avx512_gf8_mul_nib512(xl, xh, lo2, hi2));
            }
            if (rb > 3u) {
                _mm512_storeu_si512(d3 + i, acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(d3 + i), xl, xh, lo3, hi3)
                                                : avx512_gf8_mul_nib512(xl, xh, lo3, hi3));
            }
        }
        if (vec_end < len) {
            const __mmask64 m = avx512_tail_mask(len - vec_end);
            const __m512i x  = _mm512_maskz_loadu_epi8(m, s0 + vec_end);
            const __m512i xl = _mm512_and_si512(x, mask_0f);
            const __m512i xh = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
            _mm512_mask_storeu_epi8(d0 + vec_end, m, acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, d0 + vec_end), xl, xh, lo0, hi0)
                                                         : avx512_gf8_mul_nib512(xl, xh, lo0, hi0));
            if (rb > 1u) {
                _mm512_mask_storeu_epi8(d1 + vec_end, m, acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, d1 + vec_end), xl, xh, lo1, hi1)
                                                             : avx512_gf8_mul_nib512(xl, xh, lo1, hi1));
            }
            if (rb > 2u) {
                _mm512_mask_storeu_epi8(d2 + vec_end, m, acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, d2 + vec_end), xl, xh, lo2, hi2)
                                                             : avx512_gf8_mul_nib512(xl, xh, lo2, hi2));
            }
            if (rb > 3u) {
                _mm512_mask_storeu_epi8(d3 + vec_end, m, acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, d3 + vec_end), xl, xh, lo3, hi3)
                                                             : avx512_gf8_mul_nib512(xl, xh, lo3, hi3));
            }
        }
        return;
    }

    /* cb == 2u, rb in {1, 2, 3} */
    const __m512i lo00 = avx512_load_lo512(cm[0][0]);
    const __m512i hi00 = avx512_load_hi512(cm[0][0]);
    const __m512i lo01 = avx512_load_lo512(cm[0][1]);
    const __m512i hi01 = avx512_load_hi512(cm[0][1]);
    const __m512i lo10 = (rb > 1u) ? avx512_load_lo512(cm[1][0]) : lo00;
    const __m512i hi10 = (rb > 1u) ? avx512_load_hi512(cm[1][0]) : hi00;
    const __m512i lo11 = (rb > 1u) ? avx512_load_lo512(cm[1][1]) : lo01;
    const __m512i hi11 = (rb > 1u) ? avx512_load_hi512(cm[1][1]) : hi01;
    const __m512i lo20 = (rb > 2u) ? avx512_load_lo512(cm[2][0]) : lo00;
    const __m512i hi20 = (rb > 2u) ? avx512_load_hi512(cm[2][0]) : hi00;
    const __m512i lo21 = (rb > 2u) ? avx512_load_lo512(cm[2][1]) : lo01;
    const __m512i hi21 = (rb > 2u) ? avx512_load_hi512(cm[2][1]) : hi01;
    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = srcs[1];
    uint8_t* const d0 = outs[0];
    uint8_t* const d1 = (rb > 1u) ? outs[1] : nullptr;
    uint8_t* const d2 = (rb > 2u) ? outs[2] : nullptr;
    for (std::size_t i = 0u; i < vec_end; i += 64u) {
        const __m512i x0  = _mm512_loadu_si512(s0 + i);
        const __m512i xl0 = _mm512_and_si512(x0, mask_0f);
        const __m512i xh0 = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
        const __m512i x1  = _mm512_loadu_si512(s1 + i);
        const __m512i xl1 = _mm512_and_si512(x1, mask_0f);
        const __m512i xh1 = _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f);

        __m512i a0 = acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(d0 + i), xl0, xh0, lo00, hi00)
                         : avx512_gf8_mul_nib512(xl0, xh0, lo00, hi00);
        a0 = avx512_gf8_muladd_nib512(a0, xl1, xh1, lo01, hi01);
        _mm512_storeu_si512(d0 + i, a0);
        if (rb > 1u) {
            __m512i a1 = acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(d1 + i), xl0, xh0, lo10, hi10)
                             : avx512_gf8_mul_nib512(xl0, xh0, lo10, hi10);
            a1 = avx512_gf8_muladd_nib512(a1, xl1, xh1, lo11, hi11);
            _mm512_storeu_si512(d1 + i, a1);
        }
        if (rb > 2u) {
            __m512i a2 = acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(d2 + i), xl0, xh0, lo20, hi20)
                             : avx512_gf8_mul_nib512(xl0, xh0, lo20, hi20);
            a2 = avx512_gf8_muladd_nib512(a2, xl1, xh1, lo21, hi21);
            _mm512_storeu_si512(d2 + i, a2);
        }
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_tail_mask(len - vec_end);
        const __m512i x0  = _mm512_maskz_loadu_epi8(m, s0 + vec_end);
        const __m512i xl0 = _mm512_and_si512(x0, mask_0f);
        const __m512i xh0 = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
        const __m512i x1  = _mm512_maskz_loadu_epi8(m, s1 + vec_end);
        const __m512i xl1 = _mm512_and_si512(x1, mask_0f);
        const __m512i xh1 = _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f);

        __m512i a0 = acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, d0 + vec_end), xl0, xh0, lo00, hi00)
                         : avx512_gf8_mul_nib512(xl0, xh0, lo00, hi00);
        a0 = avx512_gf8_muladd_nib512(a0, xl1, xh1, lo01, hi01);
        _mm512_mask_storeu_epi8(d0 + vec_end, m, a0);
        if (rb > 1u) {
            __m512i a1 = acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, d1 + vec_end), xl0, xh0, lo10, hi10)
                             : avx512_gf8_mul_nib512(xl0, xh0, lo10, hi10);
            a1 = avx512_gf8_muladd_nib512(a1, xl1, xh1, lo11, hi11);
            _mm512_mask_storeu_epi8(d1 + vec_end, m, a1);
        }
        if (rb > 2u) {
            __m512i a2 = acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, d2 + vec_end), xl0, xh0, lo20, hi20)
                             : avx512_gf8_mul_nib512(xl0, xh0, lo20, hi20);
            a2 = avx512_gf8_muladd_nib512(a2, xl1, xh1, lo21, hi21);
            _mm512_mask_storeu_epi8(d2 + vec_end, m, a2);
        }
    }
}

/* Compile-time hoisted-LUT pure AVX-512 GF(2^8) linear combination (CNT in 1..6 -> 0 ZMM spills!). */
template <std::size_t CNT, bool Acc>
LYNX_NOINLINE void avx512_gf8_lincomb_nway_impl(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        cf,
    std::size_t           len) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i l0 = avx512_load_lo512(cf[0]); const __m512i h0 = avx512_load_hi512(cf[0]);
    const __m512i l1 = (CNT > 1u) ? avx512_load_lo512(cf[1]) : l0;
    const __m512i h1 = (CNT > 1u) ? avx512_load_hi512(cf[1]) : h0;
    const __m512i l2 = (CNT > 2u) ? avx512_load_lo512(cf[2]) : l0;
    const __m512i h2 = (CNT > 2u) ? avx512_load_hi512(cf[2]) : h0;
    const __m512i l3 = (CNT > 3u) ? avx512_load_lo512(cf[3]) : l0;
    const __m512i h3 = (CNT > 3u) ? avx512_load_hi512(cf[3]) : h0;
    const __m512i l4 = (CNT > 4u) ? avx512_load_lo512(cf[4]) : l0;
    const __m512i h4 = (CNT > 4u) ? avx512_load_hi512(cf[4]) : h0;
    const __m512i l5 = (CNT > 5u) ? avx512_load_lo512(cf[5]) : l0;
    const __m512i h5 = (CNT > 5u) ? avx512_load_hi512(cf[5]) : h0;

    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = (CNT > 1u) ? srcs[1] : s0;
    const uint8_t* const s2 = (CNT > 2u) ? srcs[2] : s0;
    const uint8_t* const s3 = (CNT > 3u) ? srcs[3] : s0;
    const uint8_t* const s4 = (CNT > 4u) ? srcs[4] : s0;
    const uint8_t* const s5 = (CNT > 5u) ? srcs[5] : s0;

    const std::size_t vec_end = len & ~std::size_t(63u);
    std::size_t i = 0u;
    if constexpr (CNT <= 4u) {
        const std::size_t u2_end = len & ~std::size_t(127u);
        for (; i < u2_end; i += 128u) {
            const __m512i x00 = _mm512_loadu_si512(s0 + i);
            const __m512i x01 = _mm512_loadu_si512(s0 + i + 64u);
            __m512i a0 = Acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(dst + i), _mm512_and_si512(x00, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x00, 4), mask_0f), l0, h0)
                             : avx512_gf8_mul_nib512(_mm512_and_si512(x00, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x00, 4), mask_0f), l0, h0);
            __m512i a1 = Acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(dst + i + 64u), _mm512_and_si512(x01, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x01, 4), mask_0f), l0, h0)
                             : avx512_gf8_mul_nib512(_mm512_and_si512(x01, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x01, 4), mask_0f), l0, h0);
            if constexpr (CNT > 1u) {
                const __m512i y0 = _mm512_loadu_si512(s1 + i);
                const __m512i y1 = _mm512_loadu_si512(s1 + i + 64u);
                a0 = avx512_gf8_muladd_nib512(a0, _mm512_and_si512(y0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(y0, 4), mask_0f), l1, h1);
                a1 = avx512_gf8_muladd_nib512(a1, _mm512_and_si512(y1, mask_0f), _mm512_and_si512(_mm512_srli_epi16(y1, 4), mask_0f), l1, h1);
            }
            if constexpr (CNT > 2u) {
                const __m512i y0 = _mm512_loadu_si512(s2 + i);
                const __m512i y1 = _mm512_loadu_si512(s2 + i + 64u);
                a0 = avx512_gf8_muladd_nib512(a0, _mm512_and_si512(y0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(y0, 4), mask_0f), l2, h2);
                a1 = avx512_gf8_muladd_nib512(a1, _mm512_and_si512(y1, mask_0f), _mm512_and_si512(_mm512_srli_epi16(y1, 4), mask_0f), l2, h2);
            }
            if constexpr (CNT > 3u) {
                const __m512i y0 = _mm512_loadu_si512(s3 + i);
                const __m512i y1 = _mm512_loadu_si512(s3 + i + 64u);
                a0 = avx512_gf8_muladd_nib512(a0, _mm512_and_si512(y0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(y0, 4), mask_0f), l3, h3);
                a1 = avx512_gf8_muladd_nib512(a1, _mm512_and_si512(y1, mask_0f), _mm512_and_si512(_mm512_srli_epi16(y1, 4), mask_0f), l3, h3);
            }
            _mm512_storeu_si512(dst + i, a0);
            _mm512_storeu_si512(dst + i + 64u, a1);
        }
    }
    for (; i < vec_end; i += 64u) {
        const __m512i x0 = _mm512_loadu_si512(s0 + i);
        __m512i a = Acc ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(dst + i), _mm512_and_si512(x0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f), l0, h0)
                        : avx512_gf8_mul_nib512(_mm512_and_si512(x0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f), l0, h0);
        if constexpr (CNT > 1u) { const __m512i x = _mm512_loadu_si512(s1 + i); a = avx512_gf8_muladd_nib512(a, _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), l1, h1); }
        if constexpr (CNT > 2u) { const __m512i x = _mm512_loadu_si512(s2 + i); a = avx512_gf8_muladd_nib512(a, _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), l2, h2); }
        if constexpr (CNT > 3u) { const __m512i x = _mm512_loadu_si512(s3 + i); a = avx512_gf8_muladd_nib512(a, _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), l3, h3); }
        if constexpr (CNT > 4u) { const __m512i x = _mm512_loadu_si512(s4 + i); a = avx512_gf8_muladd_nib512(a, _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), l4, h4); }
        if constexpr (CNT > 5u) { const __m512i x = _mm512_loadu_si512(s5 + i); a = avx512_gf8_muladd_nib512(a, _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), l5, h5); }
        _mm512_storeu_si512(dst + i, a);
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_tail_mask(len - vec_end);
        const __m512i x0 = _mm512_maskz_loadu_epi8(m, s0 + vec_end);
        __m512i a = Acc ? avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, dst + vec_end), _mm512_and_si512(x0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f), l0, h0)
                        : avx512_gf8_mul_nib512(_mm512_and_si512(x0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f), l0, h0);
        if constexpr (CNT > 1u) { const __m512i x = _mm512_maskz_loadu_epi8(m, s1 + vec_end); a = avx512_gf8_muladd_nib512(a, _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), l1, h1); }
        if constexpr (CNT > 2u) { const __m512i x = _mm512_maskz_loadu_epi8(m, s2 + vec_end); a = avx512_gf8_muladd_nib512(a, _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), l2, h2); }
        if constexpr (CNT > 3u) { const __m512i x = _mm512_maskz_loadu_epi8(m, s3 + vec_end); a = avx512_gf8_muladd_nib512(a, _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), l3, h3); }
        if constexpr (CNT > 4u) { const __m512i x = _mm512_maskz_loadu_epi8(m, s4 + vec_end); a = avx512_gf8_muladd_nib512(a, _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), l4, h4); }
        if constexpr (CNT > 5u) { const __m512i x = _mm512_maskz_loadu_epi8(m, s5 + vec_end); a = avx512_gf8_muladd_nib512(a, _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), l5, h5); }
        _mm512_mask_storeu_epi8(dst + vec_end, m, a);
    }
}

LYNX_NOINLINE void avx512_gf8_lincomb_chunk(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        cf,
    std::size_t           cnt,
    std::size_t           len,
    bool                  acc) noexcept {
    switch (cnt) {
        case 1u:
            if (acc) avx512_gf8_lincomb_nway_impl<1u, true>(dst, srcs, cf, len);
            else     avx512_gf8_lincomb_nway_impl<1u, false>(dst, srcs, cf, len);
            return;
        case 2u:
            if (acc) avx512_gf8_lincomb_nway_impl<2u, true>(dst, srcs, cf, len);
            else     avx512_gf8_lincomb_nway_impl<2u, false>(dst, srcs, cf, len);
            return;
        case 3u:
            if (acc) avx512_gf8_lincomb_nway_impl<3u, true>(dst, srcs, cf, len);
            else     avx512_gf8_lincomb_nway_impl<3u, false>(dst, srcs, cf, len);
            return;
        case 4u:
            if (acc) avx512_gf8_lincomb_nway_impl<4u, true>(dst, srcs, cf, len);
            else     avx512_gf8_lincomb_nway_impl<4u, false>(dst, srcs, cf, len);
            return;
        case 5u:
            if (acc) avx512_gf8_lincomb_nway_impl<5u, true>(dst, srcs, cf, len);
            else     avx512_gf8_lincomb_nway_impl<5u, false>(dst, srcs, cf, len);
            return;
        case 6u:
            if (acc) avx512_gf8_lincomb_nway_impl<6u, true>(dst, srcs, cf, len);
            else     avx512_gf8_lincomb_nway_impl<6u, false>(dst, srcs, cf, len);
            return;
        default:
            return;
    }
}

/* Direct in-register 1-row x 2-col GF(2^16) lane MAC (0 stack x_lo/x_hi/x_01 buffers, 0 ZMM spills). */
template <bool Acc>
LYNX_NOINLINE void avx512_gf16_row1_2col(
    uint8_t*       acc_lo,
    uint8_t*       acc_hi,
    const uint8_t* src0,
    const uint8_t* src1,
    uint16_t       cf0,
    uint16_t       cf1,
    std::size_t    vec_end) noexcept {
    const __m512i deint   = avx512_deint_mask512();
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);

    const uint8_t a0 = static_cast<uint8_t>(cf0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
    const __m512i l00 = avx512_load_lo512(a0);               const __m512i h00 = avx512_load_hi512(a0);
    const __m512i l01 = avx512_load_lo512(kGf8Tables.x20[a1]); const __m512i h01 = avx512_load_hi512(kGf8Tables.x20[a1]);
    const __m512i l02 = avx512_load_lo512(static_cast<uint8_t>(a0 ^ a1)); const __m512i h02 = avx512_load_hi512(static_cast<uint8_t>(a0 ^ a1));

    const uint8_t b0 = static_cast<uint8_t>(cf1 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((cf1 >> 8u) & 0xFFu);
    const __m512i l10 = avx512_load_lo512(b0);               const __m512i h10 = avx512_load_hi512(b0);
    const __m512i l11 = avx512_load_lo512(kGf8Tables.x20[b1]); const __m512i h11 = avx512_load_hi512(kGf8Tables.x20[b1]);
    const __m512i l12 = avx512_load_lo512(static_cast<uint8_t>(b0 ^ b1)); const __m512i h12 = avx512_load_hi512(static_cast<uint8_t>(b0 ^ b1));

    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
        const __m512i s0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src0 + i), deint);
        const __m512i s1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src0 + i + 64u), deint);
        const __m512i x0 = _mm512_unpacklo_epi64(s0, s1);
        const __m512i x1 = _mm512_unpackhi_epi64(s0, s1);
        const __m512i t0 = avx512_gf8_mul_vec512(x0, l00, h00, mask_0f);
        const __m512i t1 = avx512_gf8_mul_vec512(x1, l01, h01, mask_0f);
        const __m512i t2 = avx512_gf8_mul_vec512(_mm512_xor_si512(x0, x1), l02, h02, mask_0f);
        __m512i alo = Acc ? _mm512_ternarylogic_epi32(_mm512_load_si512(acc_lo + li), t0, t1, 0x96)
                          : _mm512_xor_si512(t0, t1);
        __m512i ahi = Acc ? _mm512_ternarylogic_epi32(_mm512_load_si512(acc_hi + li), t0, t2, 0x96)
                          : _mm512_xor_si512(t0, t2);

        const __m512i q0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src1 + i), deint);
        const __m512i q1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src1 + i + 64u), deint);
        const __m512i z0 = _mm512_unpacklo_epi64(q0, q1);
        const __m512i z1 = _mm512_unpackhi_epi64(q0, q1);
        const __m512i u0 = avx512_gf8_mul_vec512(z0, l10, h10, mask_0f);
        const __m512i u1 = avx512_gf8_mul_vec512(z1, l11, h11, mask_0f);
        const __m512i u2 = avx512_gf8_mul_vec512(_mm512_xor_si512(z0, z1), l12, h12, mask_0f);
        _mm512_store_si512(acc_lo + li, _mm512_ternarylogic_epi32(alo, u0, u1, 0x96));
        _mm512_store_si512(acc_hi + li, _mm512_ternarylogic_epi32(ahi, u0, u2, 0x96));
    }
}

template <bool Acc>
LYNX_NOINLINE void avx512_gf16_row1_3col(
    uint8_t*       acc_lo,
    uint8_t*       acc_hi,
    const uint8_t* src0,
    const uint8_t* src1,
    const uint8_t* src2,
    uint16_t       cf0,
    uint16_t       cf1,
    uint16_t       cf2,
    std::size_t    vec_end) noexcept {
    const __m512i deint   = avx512_deint_mask512();
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);

    const uint8_t a0 = static_cast<uint8_t>(cf0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
    const __m512i l00 = avx512_load_lo512(a0);               const __m512i h00 = avx512_load_hi512(a0);
    const __m512i l01 = avx512_load_lo512(kGf8Tables.x20[a1]); const __m512i h01 = avx512_load_hi512(kGf8Tables.x20[a1]);
    const __m512i l02 = avx512_load_lo512(static_cast<uint8_t>(a0 ^ a1)); const __m512i h02 = avx512_load_hi512(static_cast<uint8_t>(a0 ^ a1));

    const uint8_t b0 = static_cast<uint8_t>(cf1 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((cf1 >> 8u) & 0xFFu);
    const __m512i l10 = avx512_load_lo512(b0);               const __m512i h10 = avx512_load_hi512(b0);
    const __m512i l11 = avx512_load_lo512(kGf8Tables.x20[b1]); const __m512i h11 = avx512_load_hi512(kGf8Tables.x20[b1]);
    const __m512i l12 = avx512_load_lo512(static_cast<uint8_t>(b0 ^ b1)); const __m512i h12 = avx512_load_hi512(static_cast<uint8_t>(b0 ^ b1));

    const uint8_t c0 = static_cast<uint8_t>(cf2 & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>((cf2 >> 8u) & 0xFFu);
    const __m512i l20 = avx512_load_lo512(c0);               const __m512i h20 = avx512_load_hi512(c0);
    const __m512i l21 = avx512_load_lo512(kGf8Tables.x20[c1]); const __m512i h21 = avx512_load_hi512(kGf8Tables.x20[c1]);
    const __m512i l22 = avx512_load_lo512(static_cast<uint8_t>(c0 ^ c1)); const __m512i h22 = avx512_load_hi512(static_cast<uint8_t>(c0 ^ c1));

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
        __m512i alo, ahi;
        {
            const __m512i s0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src0 + i), deint);
            const __m512i s1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src0 + i + 64u), deint);
            const __m512i x0 = _mm512_unpacklo_epi64(s0, s1);
            const __m512i x1 = _mm512_unpackhi_epi64(s0, s1);
            const __m512i t0 = avx512_gf8_mul_vec512(x0, l00, h00, mask_0f);
            const __m512i t1 = avx512_gf8_mul_vec512(x1, l01, h01, mask_0f);
            const __m512i t2 = avx512_gf8_mul_vec512(_mm512_xor_si512(x0, x1), l02, h02, mask_0f);
            alo = Acc ? _mm512_ternarylogic_epi32(_mm512_load_si512(acc_lo + li), t0, t1, 0x96)
                      : _mm512_xor_si512(t0, t1);
            ahi = Acc ? _mm512_ternarylogic_epi32(_mm512_load_si512(acc_hi + li), t0, t2, 0x96)
                      : _mm512_xor_si512(t0, t2);
        }
        LYNX_COMPILER_BARRIER();
        {
            const __m512i q0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src1 + i), deint);
            const __m512i q1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src1 + i + 64u), deint);
            const __m512i z0 = _mm512_unpacklo_epi64(q0, q1);
            const __m512i z1 = _mm512_unpackhi_epi64(q0, q1);
            const __m512i u0 = avx512_gf8_mul_vec512(z0, l10, h10, mask_0f);
            const __m512i u1 = avx512_gf8_mul_vec512(z1, l11, h11, mask_0f);
            const __m512i u2 = avx512_gf8_mul_vec512(_mm512_xor_si512(z0, z1), l12, h12, mask_0f);
            alo = _mm512_ternarylogic_epi32(alo, u0, u1, 0x96);
            ahi = _mm512_ternarylogic_epi32(ahi, u0, u2, 0x96);
        }
        LYNX_COMPILER_BARRIER();
        {
            const __m512i r0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src2 + i), deint);
            const __m512i r1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src2 + i + 64u), deint);
            const __m512i w0 = _mm512_unpacklo_epi64(r0, r1);
            const __m512i w1 = _mm512_unpackhi_epi64(r0, r1);
            const __m512i v0 = avx512_gf8_mul_vec512(w0, l20, h20, mask_0f);
            const __m512i v1 = avx512_gf8_mul_vec512(w1, l21, h21, mask_0f);
            const __m512i v2 = avx512_gf8_mul_vec512(_mm512_xor_si512(w0, w1), l22, h22, mask_0f);
            _mm512_store_si512(acc_lo + li, _mm512_ternarylogic_epi32(alo, v0, v1, 0x96));
            _mm512_store_si512(acc_hi + li, _mm512_ternarylogic_epi32(ahi, v0, v2, 0x96));
        }
    }
}

template <bool Acc>
LYNX_NOINLINE void avx512_gf16_row1_1col(
    uint8_t*       acc_lo,
    uint8_t*       acc_hi,
    const uint8_t* src0,
    uint16_t       cf0,
    std::size_t    vec_end) noexcept {
    const __m512i deint   = avx512_deint_mask512();
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const uint8_t a0 = static_cast<uint8_t>(cf0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
    const __m512i l00 = avx512_load_lo512(a0);               const __m512i h00 = avx512_load_hi512(a0);
    const __m512i l01 = avx512_load_lo512(kGf8Tables.x20[a1]); const __m512i h01 = avx512_load_hi512(kGf8Tables.x20[a1]);
    const __m512i l02 = avx512_load_lo512(static_cast<uint8_t>(a0 ^ a1)); const __m512i h02 = avx512_load_hi512(static_cast<uint8_t>(a0 ^ a1));

    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
        const __m512i s0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src0 + i), deint);
        const __m512i s1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src0 + i + 64u), deint);
        const __m512i x0 = _mm512_unpacklo_epi64(s0, s1);
        const __m512i x1 = _mm512_unpackhi_epi64(s0, s1);
        const __m512i t0 = avx512_gf8_mul_vec512(x0, l00, h00, mask_0f);
        const __m512i t1 = avx512_gf8_mul_vec512(x1, l01, h01, mask_0f);
        const __m512i t2 = avx512_gf8_mul_vec512(_mm512_xor_si512(x0, x1), l02, h02, mask_0f);
        if constexpr (Acc) {
            _mm512_store_si512(acc_lo + li, _mm512_ternarylogic_epi32(_mm512_load_si512(acc_lo + li), t0, t1, 0x96));
            _mm512_store_si512(acc_hi + li, _mm512_ternarylogic_epi32(_mm512_load_si512(acc_hi + li), t0, t2, 0x96));
        } else {
            _mm512_store_si512(acc_lo + li, _mm512_xor_si512(t0, t1));
            _mm512_store_si512(acc_hi + li, _mm512_xor_si512(t0, t2));
        }
    }
}

/* Deinterleaved Karatsuba GF(2^32) lane MAC using <= 16 ZMMs (0 ZMM spills on GCC & Clang). */

inline void avx512_gf16_matvec_tail(
    const uint16_t*       matrix,
    std::size_t           r_start,
    std::size_t           rb,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           byte_off,
    std::size_t           rem_len,
    bool                  accumulate) noexcept {
    if (rem_len == 0u) {
        return;
    }
    for (std::size_t rr = 0u; rr < rb; ++rr) {
        uint8_t* const out = outputs[r_start + rr] + byte_off;
        const uint16_t* const row = matrix + (r_start + rr) * cols;
        bool init = accumulate;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint16_t cf = row[c];
            if (cf == 0u) continue;
            const uint8_t* const inp = inputs[c] + byte_off;
            if (cf == 1u) {
                if (!init) { std::memcpy(out, inp, rem_len); init = true; }
                else { xor_avx512(out, inp, rem_len); }
            } else if ((cf >> 8u) == 0u) {
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                if (!init) { gf8_mul_avx512(out, inp, k0, rem_len); init = true; }
                else { gf8_muladd_avx512(out, inp, k0, rem_len); }
            } else {
                const uint8_t k0  = static_cast<uint8_t>(cf & 0xFFu);
                const uint8_t k1  = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                avx512_gf16_tail(out, inp, k0, kGf8Tables.x20[k1], static_cast<uint8_t>(k0 ^ k1), 0u, rem_len, init);
                init = true;
            }
        }
        if (!init) std::memset(out, 0, rem_len);
    }
}

LYNX_AVX512_FORCEINLINE void avx512_transpose16x16_x4_s123(
    __m512i& r0,  __m512i& r1,  __m512i& r2,  __m512i& r3,
    __m512i& r4,  __m512i& r5,  __m512i& r6,  __m512i& r7,
    __m512i& r8,  __m512i& r9,  __m512i& r10, __m512i& r11,
    __m512i& r12, __m512i& r13, __m512i& r14, __m512i& r15) noexcept {
    __m512i u, v, w, z;
    u = _mm512_unpacklo_epi8(r0,  r1);  v = _mm512_unpackhi_epi8(r0,  r1);  r0  = u; r1  = v;
    u = _mm512_unpacklo_epi8(r2,  r3);  v = _mm512_unpackhi_epi8(r2,  r3);  r2  = u; r3  = v;
    u = _mm512_unpacklo_epi8(r4,  r5);  v = _mm512_unpackhi_epi8(r4,  r5);  r4  = u; r5  = v;
    u = _mm512_unpacklo_epi8(r6,  r7);  v = _mm512_unpackhi_epi8(r6,  r7);  r6  = u; r7  = v;
    u = _mm512_unpacklo_epi8(r8,  r9);  v = _mm512_unpackhi_epi8(r8,  r9);  r8  = u; r9  = v;
    u = _mm512_unpacklo_epi8(r10, r11); v = _mm512_unpackhi_epi8(r10, r11); r10 = u; r11 = v;
    u = _mm512_unpacklo_epi8(r12, r13); v = _mm512_unpackhi_epi8(r12, r13); r12 = u; r13 = v;
    u = _mm512_unpacklo_epi8(r14, r15); v = _mm512_unpackhi_epi8(r14, r15); r14 = u; r15 = v;

    u = _mm512_unpacklo_epi16(r0,  r2);  v = _mm512_unpackhi_epi16(r0,  r2);
    w = _mm512_unpacklo_epi16(r1,  r3);  z = _mm512_unpackhi_epi16(r1,  r3);
    r0 = u; r1 = v; r2 = w; r3 = z;
    u = _mm512_unpacklo_epi16(r4,  r6);  v = _mm512_unpackhi_epi16(r4,  r6);
    w = _mm512_unpacklo_epi16(r5,  r7);  z = _mm512_unpackhi_epi16(r5,  r7);
    r4 = u; r5 = v; r6 = w; r7 = z;
    u = _mm512_unpacklo_epi16(r8,  r10); v = _mm512_unpackhi_epi16(r8,  r10);
    w = _mm512_unpacklo_epi16(r9,  r11); z = _mm512_unpackhi_epi16(r9,  r11);
    r8 = u; r9 = v; r10 = w; r11 = z;
    u = _mm512_unpacklo_epi16(r12, r14); v = _mm512_unpackhi_epi16(r12, r14);
    w = _mm512_unpacklo_epi16(r13, r15); z = _mm512_unpackhi_epi16(r13, r15);
    r12 = u; r13 = v; r14 = w; r15 = z;

    {
        const __m512i a0 = _mm512_unpacklo_epi32(r0, r4); const __m512i a1 = _mm512_unpackhi_epi32(r0, r4);
        const __m512i a2 = _mm512_unpacklo_epi32(r1, r5); const __m512i a3 = _mm512_unpackhi_epi32(r1, r5);
        const __m512i a4 = _mm512_unpacklo_epi32(r2, r6); const __m512i a5 = _mm512_unpackhi_epi32(r2, r6);
        const __m512i a6 = _mm512_unpacklo_epi32(r3, r7); const __m512i a7 = _mm512_unpackhi_epi32(r3, r7);
        r0 = a0; r1 = a1; r2 = a2; r3 = a3; r4 = a4; r5 = a5; r6 = a6; r7 = a7;
    }
    {
        const __m512i a0 = _mm512_unpacklo_epi32(r8,  r12); const __m512i a1 = _mm512_unpackhi_epi32(r8,  r12);
        const __m512i a2 = _mm512_unpacklo_epi32(r9,  r13); const __m512i a3 = _mm512_unpackhi_epi32(r9,  r13);
        const __m512i a4 = _mm512_unpacklo_epi32(r10, r14); const __m512i a5 = _mm512_unpackhi_epi32(r10, r14);
        const __m512i a6 = _mm512_unpacklo_epi32(r11, r15); const __m512i a7 = _mm512_unpackhi_epi32(r11, r15);
        r8 = a0; r9 = a1; r10 = a2; r11 = a3; r12 = a4; r13 = a5; r14 = a6; r15 = a7;
    }
}

LYNX_AVX512_FORCEINLINE __m512i avx512_load_4lanes16(const uint8_t* src, std::size_t s, std::size_t k) noexcept {
    const __m128i l0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + k) * 16u));
    const __m128i l1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + k + 16u) * 16u));
    const __m128i l2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + k + 32u) * 16u));
    const __m128i l3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + k + 48u) * 16u));
    __m512i z = _mm512_castsi128_si512(l0);
    z = _mm512_inserti32x4(z, l1, 1);
    z = _mm512_inserti32x4(z, l2, 2);
    z = _mm512_inserti32x4(z, l3, 3);
    return z;
}

LYNX_AVX512_FORCEINLINE void avx512_store_4lanes16(uint8_t* dst, std::size_t s, std::size_t k, __m512i z) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + k) * 16u), _mm512_castsi512_si128(z));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + k + 16u) * 16u), _mm512_extracti32x4_epi32(z, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + k + 32u) * 16u), _mm512_extracti32x4_epi32(z, 2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + k + 48u) * 16u), _mm512_extracti32x4_epi32(z, 3));
}

LYNX_AVX512_FORCEINLINE void avx512_transpose16x16_x1(
    __m128i& r0,  __m128i& r1,  __m128i& r2,  __m128i& r3,
    __m128i& r4,  __m128i& r5,  __m128i& r6,  __m128i& r7,
    __m128i& r8,  __m128i& r9,  __m128i& r10, __m128i& r11,
    __m128i& r12, __m128i& r13, __m128i& r14, __m128i& r15) noexcept {
    __m128i t0  = _mm_unpacklo_epi8(r0,  r1);  __m128i t1  = _mm_unpackhi_epi8(r0,  r1);
    __m128i t2  = _mm_unpacklo_epi8(r2,  r3);  __m128i t3  = _mm_unpackhi_epi8(r2,  r3);
    __m128i t4  = _mm_unpacklo_epi8(r4,  r5);  __m128i t5  = _mm_unpackhi_epi8(r4,  r5);
    __m128i t6  = _mm_unpacklo_epi8(r6,  r7);  __m128i t7  = _mm_unpackhi_epi8(r6,  r7);
    __m128i t8  = _mm_unpacklo_epi8(r8,  r9);  __m128i t9  = _mm_unpackhi_epi8(r8,  r9);
    __m128i t10 = _mm_unpacklo_epi8(r10, r11); __m128i t11 = _mm_unpackhi_epi8(r10, r11);
    __m128i t12 = _mm_unpacklo_epi8(r12, r13); __m128i t13 = _mm_unpackhi_epi8(r12, r13);
    __m128i t14 = _mm_unpacklo_epi8(r14, r15); __m128i t15 = _mm_unpackhi_epi8(r14, r15);

    r0  = _mm_unpacklo_epi16(t0,  t2);  r1  = _mm_unpackhi_epi16(t0,  t2);
    r2  = _mm_unpacklo_epi16(t1,  t3);  r3  = _mm_unpackhi_epi16(t1,  t3);
    r4  = _mm_unpacklo_epi16(t4,  t6);  r5  = _mm_unpackhi_epi16(t4,  t6);
    r6  = _mm_unpacklo_epi16(t5,  t7);  r7  = _mm_unpackhi_epi16(t5,  t7);
    r8  = _mm_unpacklo_epi16(t8,  t10); r9  = _mm_unpackhi_epi16(t8,  t10);
    r10 = _mm_unpacklo_epi16(t9,  t11); r11 = _mm_unpackhi_epi16(t9,  t11);
    r12 = _mm_unpacklo_epi16(t12, t14); r13 = _mm_unpackhi_epi16(t12, t14);
    r14 = _mm_unpacklo_epi16(t13, t15); r15 = _mm_unpackhi_epi16(t13, t15);

    t0  = _mm_unpacklo_epi32(r0,  r4);  t1  = _mm_unpackhi_epi32(r0,  r4);
    t2  = _mm_unpacklo_epi32(r1,  r5);  t3  = _mm_unpackhi_epi32(r1,  r5);
    t4  = _mm_unpacklo_epi32(r2,  r6);  t5  = _mm_unpackhi_epi32(r2,  r6);
    t6  = _mm_unpacklo_epi32(r3,  r7);  t7  = _mm_unpackhi_epi32(r3,  r7);
    t8  = _mm_unpacklo_epi32(r8,  r12); t9  = _mm_unpackhi_epi32(r8,  r12);
    t10 = _mm_unpacklo_epi32(r9,  r13); t11 = _mm_unpackhi_epi32(r9,  r13);
    t12 = _mm_unpacklo_epi32(r10, r14); t13 = _mm_unpackhi_epi32(r10, r14);
    t14 = _mm_unpacklo_epi32(r11, r15); t15 = _mm_unpackhi_epi32(r11, r15);

    r0  = _mm_unpacklo_epi64(t0, t8);   r1  = _mm_unpackhi_epi64(t0, t8);
    r2  = _mm_unpacklo_epi64(t1, t9);   r3  = _mm_unpackhi_epi64(t1, t9);
    r4  = _mm_unpacklo_epi64(t2, t10);  r5  = _mm_unpackhi_epi64(t2, t10);
    r6  = _mm_unpacklo_epi64(t3, t11);  r7  = _mm_unpackhi_epi64(t3, t11);
    r8  = _mm_unpacklo_epi64(t4, t12);  r9  = _mm_unpackhi_epi64(t4, t12);
    r10 = _mm_unpacklo_epi64(t5, t13);  r11 = _mm_unpackhi_epi64(t5, t13);
    r12 = _mm_unpacklo_epi64(t6, t14);  r13 = _mm_unpackhi_epi64(t6, t14);
    r14 = _mm_unpacklo_epi64(t7, t15);  r15 = _mm_unpackhi_epi64(t7, t15);
}


} // namespace

/* ========================================================================== */
/* Exported Pure AVX-512 (F+BW+VL+DQ, 0 GFNI) Leaf Kernels                    */
/* ========================================================================== */

LYNX_NOINLINE void xor_avx512(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 256u <= bytes; i += 256u) {
        const __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_loadu_si512(src + i));
        const __m512i d1 = _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u), _mm512_loadu_si512(src + i + 64u));
        const __m512i d2 = _mm512_xor_si512(_mm512_loadu_si512(dst + i + 128u), _mm512_loadu_si512(src + i + 128u));
        const __m512i d3 = _mm512_xor_si512(_mm512_loadu_si512(dst + i + 192u), _mm512_loadu_si512(src + i + 192u));
        _mm512_storeu_si512(dst + i, d0);
        _mm512_storeu_si512(dst + i + 64u, d1);
        _mm512_storeu_si512(dst + i + 128u, d2);
        _mm512_storeu_si512(dst + i + 192u, d3);
    }
    for (; i + 64u <= bytes; i += 64u) {
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_loadu_si512(src + i)));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, dst + i), _mm512_maskz_loadu_epi8(m, src + i)));
    }
}

LYNX_NOINLINE void xor_diff_avx512(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 256u <= bytes; i += 256u) {
        const __m512i c0 = _mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
        const __m512i c1 = _mm512_xor_si512(_mm512_loadu_si512(a + i + 64u), _mm512_loadu_si512(b + i + 64u));
        const __m512i c2 = _mm512_xor_si512(_mm512_loadu_si512(a + i + 128u), _mm512_loadu_si512(b + i + 128u));
        const __m512i c3 = _mm512_xor_si512(_mm512_loadu_si512(a + i + 192u), _mm512_loadu_si512(b + i + 192u));
        _mm512_storeu_si512(dst + i, c0);
        _mm512_storeu_si512(dst + i + 64u, c1);
        _mm512_storeu_si512(dst + i + 128u, c2);
        _mm512_storeu_si512(dst + i + 192u, c3);
    }
    for (; i + 64u <= bytes; i += 64u) {
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, a + i), _mm512_maskz_loadu_epi8(m, b + i)));
    }
}

LYNX_NOINLINE void gf8_mul_avx512(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, bytes); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, bytes); return; }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo_tbl  = avx512_load_lo512(coeff);
    const __m512i hi_tbl  = avx512_load_hi512(coeff);
    std::size_t i = 0u;
    for (; i + 128u <= bytes; i += 128u) {
        const __m512i p0 = avx512_gf8_mul_vec512(_mm512_loadu_si512(src + i), lo_tbl, hi_tbl, mask_0f);
        const __m512i p1 = avx512_gf8_mul_vec512(_mm512_loadu_si512(src + i + 64u), lo_tbl, hi_tbl, mask_0f);
        _mm512_storeu_si512(dst + i, p0);
        _mm512_storeu_si512(dst + i + 64u, p1);
    }
    for (; i + 64u <= bytes; i += 64u) {
        _mm512_storeu_si512(dst + i, avx512_gf8_mul_vec512(_mm512_loadu_si512(src + i), lo_tbl, hi_tbl, mask_0f));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        _mm512_mask_storeu_epi8(dst + i, m, avx512_gf8_mul_vec512(_mm512_maskz_loadu_epi8(m, src + i), lo_tbl, hi_tbl, mask_0f));
    }
}

LYNX_NOINLINE void gf8_muladd_avx512(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_avx512(dst, src, bytes); return; }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo_tbl  = avx512_load_lo512(coeff);
    const __m512i hi_tbl  = avx512_load_hi512(coeff);
    std::size_t i = 0u;
    for (; i + 128u <= bytes; i += 128u) {
        const __m512i x0 = _mm512_loadu_si512(src + i);
        const __m512i x1 = _mm512_loadu_si512(src + i + 64u);
        const __m512i d0 = avx512_gf8_muladd_nib512(_mm512_loadu_si512(dst + i), _mm512_and_si512(x0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f), lo_tbl, hi_tbl);
        const __m512i d1 = avx512_gf8_muladd_nib512(_mm512_loadu_si512(dst + i + 64u), _mm512_and_si512(x1, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f), lo_tbl, hi_tbl);
        _mm512_storeu_si512(dst + i, d0);
        _mm512_storeu_si512(dst + i + 64u, d1);
    }
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i x = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, avx512_gf8_muladd_nib512(_mm512_loadu_si512(dst + i), _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), lo_tbl, hi_tbl));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        const __m512i x = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, avx512_gf8_muladd_nib512(_mm512_maskz_loadu_epi8(m, dst + i), _mm512_and_si512(x, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f), lo_tbl, hi_tbl));
    }
}

LYNX_NOINLINE void gf8_muladd_2way_avx512(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo0 = avx512_load_lo512(c0); const __m512i hi0 = avx512_load_hi512(c0);
    const __m512i lo1 = avx512_load_lo512(c1); const __m512i hi1 = avx512_load_hi512(c1);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i x0 = _mm512_loadu_si512(src0 + i);
        const __m512i x1 = _mm512_loadu_si512(src1 + i);
        __m512i acc = _mm512_loadu_si512(dst + i);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f), lo0, hi0);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x1, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f), lo1, hi1);
        _mm512_storeu_si512(dst + i, acc);
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        const __m512i x0 = _mm512_maskz_loadu_epi8(m, src0 + i);
        const __m512i x1 = _mm512_maskz_loadu_epi8(m, src1 + i);
        __m512i acc = _mm512_maskz_loadu_epi8(m, dst + i);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f), lo0, hi0);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x1, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f), lo1, hi1);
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
    if (bytes == 0u) return;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo0 = avx512_load_lo512(c0); const __m512i hi0 = avx512_load_hi512(c0);
    const __m512i lo1 = avx512_load_lo512(c1); const __m512i hi1 = avx512_load_hi512(c1);
    const __m512i lo2 = avx512_load_lo512(c2); const __m512i hi2 = avx512_load_hi512(c2);
    const __m512i lo3 = avx512_load_lo512(c3); const __m512i hi3 = avx512_load_hi512(c3);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        __m512i acc = _mm512_loadu_si512(dst + i);
        const __m512i x0 = _mm512_loadu_si512(src0 + i);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f), lo0, hi0);
        const __m512i x1 = _mm512_loadu_si512(src1 + i);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x1, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f), lo1, hi1);
        const __m512i x2 = _mm512_loadu_si512(src2 + i);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x2, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x2, 4), mask_0f), lo2, hi2);
        const __m512i x3 = _mm512_loadu_si512(src3 + i);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x3, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x3, 4), mask_0f), lo3, hi3);
        _mm512_storeu_si512(dst + i, acc);
    }
    if (i < bytes) {
        const __mmask64 m = avx512_tail_mask(bytes - i);
        __m512i acc = _mm512_maskz_loadu_epi8(m, dst + i);
        const __m512i x0 = _mm512_maskz_loadu_epi8(m, src0 + i);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x0, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f), lo0, hi0);
        const __m512i x1 = _mm512_maskz_loadu_epi8(m, src1 + i);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x1, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f), lo1, hi1);
        const __m512i x2 = _mm512_maskz_loadu_epi8(m, src2 + i);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x2, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x2, 4), mask_0f), lo2, hi2);
        const __m512i x3 = _mm512_maskz_loadu_epi8(m, src3 + i);
        acc = avx512_gf8_muladd_nib512(acc, _mm512_and_si512(x3, mask_0f), _mm512_and_si512(_mm512_srli_epi16(x3, 4), mask_0f), lo3, hi3);
        _mm512_mask_storeu_epi8(dst + i, m, acc);
    }
}

LYNX_NOINLINE void xor_multi_region_avx512(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (bytes == 0u) return;
    if (src_count == 0u) { if (!accumulate) std::memset(dst, 0, bytes); return; }
    if (src_count == 1u) {
        if (accumulate) xor_avx512(dst, srcs[0], bytes);
        else if (dst != srcs[0]) std::memmove(dst, srcs[0], bytes);
        return;
    }
    if (src_count == 2u && !accumulate) { xor_diff_avx512(srcs[0], srcs[1], dst, bytes); return; }
    std::size_t self_cnt = 0u;
    for (std::size_t k = 0u; k < src_count; ++k) {
        self_cnt += (srcs[k] == dst) ? 1u : 0u;
    }
    if (self_cnt == 0u && src_count <= 8u) {
        avx512_xor_chunk(dst, srcs, src_count, 0u, bytes, accumulate);
        return;
    }
    const bool eff_acc = accumulate ^ ((self_cnt & 1u) != 0u);
    if (self_cnt == src_count) {
        if (!eff_acc) std::memset(dst, 0, bytes);
        return;
    }
    for (std::size_t off = 0u; off < bytes; off += kAvx512XorStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kAvx512XorStripBytes) ? rem : kAvx512XorStripBytes;
        uint8_t* const d = dst + off;
        bool acc = eff_acc;
        std::size_t k = 0u;
        while (k < src_count) {
            if (self_cnt == 0u) {
                const std::size_t chunk = (src_count - k >= 8u) ? 8u : (src_count - k);
                avx512_xor_chunk(d, srcs + k, chunk, off, len, acc);
                acc = true;
                k += chunk;
            } else {
                const uint8_t* batch[8];
                std::size_t chunk = 0u;
                while (k < src_count && chunk < 8u) {
                    if (srcs[k] != dst) batch[chunk++] = srcs[k];
                    ++k;
                }
                if (chunk == 0u) break;
                avx512_xor_chunk(d, batch, chunk, off, len, acc);
                acc = true;
            }
        }
    }
}

LYNX_NOINLINE void gf8_lincomb_avx512(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (bytes == 0u) return;
    if (src_count == 0u) { if (!accumulate) std::memset(dst, 0, bytes); return; }
    uint8_t c_self = accumulate ? 1u : 0u;
    bool has_self = false;
    std::size_t ones_n = 0u, mul_n = 0u;
    for (std::size_t c = 0u; c < src_count; ++c) {
        const uint8_t v = coeffs[c];
        if (v == 0u) continue;
        if (srcs[c] == dst) { c_self = static_cast<uint8_t>(c_self ^ v); has_self = true; continue; }
        if (v == 1u) ++ones_n;
        else ++mul_n;
    }
    if (has_self) {
        if (c_self > 1u) gf8_mul_avx512(dst, dst, c_self, bytes);
        accumulate = (c_self != 0u);
    }
    if ((ones_n | mul_n) == 0u) {
        if (!accumulate) std::memset(dst, 0, bytes);
        return;
    }
    constexpr std::size_t strip_b = 4096u;
    const bool split_ones = (mul_n == 0u) || (ones_n >= 2u);
    for (std::size_t off = 0u; off < bytes; off += strip_b) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;
        uint8_t* const d = dst + off;
        bool out_init = accumulate;

        /* Pass 1: Fuse all coeff == 1 sources via up-to-8-way vpternlogd XOR when worthwhile. */
        if (split_ones && ones_n > 0u) {
            std::size_t c = 0u;
            while (c < src_count) {
                const uint8_t* ones[8];
                std::size_t oc = 0u;
                while (c < src_count && oc < 8u) {
                    if (coeffs[c] == 1u && (!has_self || srcs[c] != dst)) ones[oc++] = srcs[c];
                    ++c;
                }
                if (oc > 0u) {
                    avx512_xor_chunk(d, ones, oc, off, len, out_init);
                    out_init = true;
                }
            }
        }

        /* Pass 2: Fuse remaining sources via up-to-6-way hoisted-LUT vpshufb. */
        if (mul_n > 0u) {
            std::size_t c = 0u;
            while (c < src_count) {
                const uint8_t* s_ptrs[6];
                uint8_t cf[6];
                std::size_t cnt = 0u;
                while (c < src_count && cnt < 6u) {
                    const uint8_t v = coeffs[c];
                    const bool keep = split_ones ? (v > 1u) : (v != 0u);
                    if (keep && (!has_self || srcs[c] != dst)) { s_ptrs[cnt] = srcs[c] + off; cf[cnt] = v; ++cnt; }
                    ++c;
                }
                if (cnt == 0u) break;
                avx512_gf8_lincomb_chunk(d, s_ptrs, cf, cnt, len, out_init);
                out_init = true;
            }
        }
        if (!out_init) std::memset(d, 0, len);
    }
}

LYNX_NOINLINE void gf8_mul_add_batch_avx512(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (rows == 0u || bytes == 0u) return;
    if (cols == 0u) {
        if (!accumulate) {
            for (std::size_t r = 0u; r < rows; ++r) std::memset(outputs[r], 0, bytes);
        }
        return;
    }
    if (rows == 1u) {
        gf8_lincomb_avx512(outputs[0], inputs, matrix, cols, bytes, accumulate);
        return;
    }

    const std::size_t strip_b = (rows <= 2u && cols < 32u) ? kAvx512StripBytes : 4096u;
    for (std::size_t off = 0u; off < bytes; off += strip_b) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        std::size_t r = 0u;
        while (r < rows) {
            const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
            if (rb == 1u) {
                const uint8_t* const row0 = matrix + r * cols;
                uint8_t* const d = outputs[r] + off;
                bool out_init = accumulate;
                std::size_t c = 0u;
                while (c < cols) {
                    const uint8_t* s_ptrs[6];
                    uint8_t cf[6];
                    std::size_t cnt = 0u;
                    while (c < cols && cnt < 6u) {
                        const uint8_t v = row0[c];
                        if (v != 0u) { s_ptrs[cnt] = inputs[c] + off; cf[cnt] = v; ++cnt; }
                        ++c;
                    }
                    if (cnt == 0u) break;
                    avx512_gf8_lincomb_chunk(d, s_ptrs, cf, cnt, len, out_init);
                    out_init = true;
                }
                if (!out_init) std::memset(d, 0, len);
                r += 1u;
                continue;
            }
            if (rb == 2u) {
                uint8_t* outs2[2] = {outputs[r] + off, outputs[r + 1u] + off};
                const uint8_t* const r0 = matrix + r * cols;
                const uint8_t* const r1 = matrix + (r + 1u) * cols;
                bool out_init = accumulate;
                std::size_t c = 0u;
                while (c < cols) {
                    const uint8_t* s_ptrs[4];
                    uint8_t cm4[2][4];
                    std::size_t cb = 0u;
                    while (c < cols && cb < 4u) {
                        const uint8_t v0 = r0[c];
                        const uint8_t v1 = r1[c];
                        if ((v0 | v1) != 0u) {
                            s_ptrs[cb] = inputs[c] + off;
                            cm4[0][cb] = v0;
                            cm4[1][cb] = v1;
                            ++cb;
                        }
                        ++c;
                    }
                    if (cb == 0u) break;
                    if (cb == 4u) {
                        if (out_init) avx512_gf8_tile_2x4_impl<true>(outs2, s_ptrs, cm4, len);
                        else          avx512_gf8_tile_2x4_impl<false>(outs2, s_ptrs, cm4, len);
                    } else {
                        std::size_t k = 0u;
                        bool cur_acc = out_init;
                        while (k < cb) {
                            const std::size_t sub = (cb - k >= 2u) ? 2u : 1u;
                            uint8_t cm2[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
                            for (std::size_t j = 0u; j < sub; ++j) {
                                cm2[0][j] = cm4[0][k + j];
                                cm2[1][j] = cm4[1][k + j];
                            }
                            avx512_gf8_tile_small(outs2, 2u, s_ptrs + k, sub, cm2, len, cur_acc);
                            cur_acc = true;
                            k += sub;
                        }
                    }
                    out_init = true;
                }
                if (!out_init) {
                    std::memset(outs2[0], 0, len);
                    std::memset(outs2[1], 0, len);
                }
                r += 2u;
                continue;
            }
            uint8_t* outs[4];
            const uint8_t* rptr[4];
            for (std::size_t j = 0u; j < rb; ++j) {
                outs[j] = outputs[r + j] + off;
                rptr[j] = matrix + (r + j) * cols;
            }
            bool out_init = accumulate;
            std::size_t c = 0u;
            while (c < cols) {
                const uint8_t* s_ptrs[2];
                uint8_t cm[4][2];
                std::size_t cb = 0u;
                while (c < cols && cb < 2u) {
                    uint8_t m = 0u;
                    for (std::size_t j = 0u; j < rb; ++j) {
                        const uint8_t v = rptr[j][c];
                        cm[j][cb] = v;
                        m = static_cast<uint8_t>(m | v);
                    }
                    if (m != 0u) { s_ptrs[cb] = inputs[c] + off; ++cb; }
                    ++c;
                }
                if (cb == 0u) break;
                avx512_gf8_tile_small(outs, rb, s_ptrs, cb, cm, len, out_init);
                out_init = true;
            }
            if (!out_init) {
                for (std::size_t j = 0u; j < rb; ++j) std::memset(outs[j], 0, len);
            }
            r += rb;
        }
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
    gf8_mul_add_batch_avx512(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf16_mul_avx512(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, n); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) { gf8_mul_avx512(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n); return; }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    const __m512i deint   = avx512_deint_mask512();
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo0 = avx512_load_lo512(k0);  const __m512i hi0 = avx512_load_hi512(k0);
    const __m512i lo1 = avx512_load_lo512(k1b); const __m512i hi1 = avx512_load_hi512(k1b);
    const __m512i lo2 = avx512_load_lo512(k01); const __m512i hi2 = avx512_load_hi512(k01);
    std::size_t i = 0u;
    for (; i + 128u <= n; i += 128u) {
        const __m512i s0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), deint);
        const __m512i s1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), deint);
        const __m512i x0 = _mm512_unpacklo_epi64(s0, s1);
        const __m512i x1 = _mm512_unpackhi_epi64(s0, s1);
        const __m512i t0 = avx512_gf8_mul_vec512(x0, lo0, hi0, mask_0f);
        const __m512i t1 = avx512_gf8_mul_vec512(x1, lo1, hi1, mask_0f);
        const __m512i t2 = avx512_gf8_mul_vec512(_mm512_xor_si512(x0, x1), lo2, hi2, mask_0f);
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
    if (n == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_avx512(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) { gf8_muladd_avx512(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n); return; }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    const __m512i deint   = avx512_deint_mask512();
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i lo0 = avx512_load_lo512(k0);  const __m512i hi0 = avx512_load_hi512(k0);
    const __m512i lo1 = avx512_load_lo512(k1b); const __m512i hi1 = avx512_load_hi512(k1b);
    const __m512i lo2 = avx512_load_lo512(k01); const __m512i hi2 = avx512_load_hi512(k01);
    std::size_t i = 0u;
    for (; i + 128u <= n; i += 128u) {
        const __m512i s0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), deint);
        const __m512i s1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), deint);
        const __m512i x0 = _mm512_unpacklo_epi64(s0, s1);
        const __m512i x1 = _mm512_unpackhi_epi64(s0, s1);
        const __m512i t0 = avx512_gf8_mul_vec512(x0, lo0, hi0, mask_0f);
        const __m512i t1 = avx512_gf8_mul_vec512(x1, lo1, hi1, mask_0f);
        const __m512i t2 = avx512_gf8_mul_vec512(_mm512_xor_si512(x0, x1), lo2, hi2, mask_0f);
        const __m512i y0 = _mm512_xor_si512(t0, t1);
        const __m512i y1 = _mm512_xor_si512(t2, t0);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_unpacklo_epi8(y0, y1)));
        _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u), _mm512_unpackhi_epi8(y0, y1)));
    }
    avx512_gf16_tail(dst, src, k0, k1b, k01, i, n, true);
}

namespace {

template <bool Init>
static LYNX_NOINLINE void avx512_gf16_row2_1col(
    uint8_t*       alo0,
    uint8_t*       ahi0,
    uint8_t*       alo1,
    uint8_t*       ahi1,
    const uint8_t* src,
    uint16_t       cf0,
    uint16_t       cf1,
    std::size_t    vec_end) noexcept {
    const __m512i deint   = avx512_deint_mask512();
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);

    const uint8_t a0_0 = static_cast<uint8_t>(cf0 & 0xFFu);
    const uint8_t a1_0 = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
    const uint8_t b1_0 = kGf8Tables.x20[a1_0];
    const uint8_t m_0  = static_cast<uint8_t>(a0_0 ^ a1_0);
    const __m512i l0_0 = avx512_load_lo512(a0_0), h0_0 = avx512_load_hi512(a0_0);
    const __m512i l1_0 = avx512_load_lo512(b1_0), h1_0 = avx512_load_hi512(b1_0);
    const __m512i l2_0 = avx512_load_lo512(m_0),  h2_0 = avx512_load_hi512(m_0);

    const uint8_t a0_1 = static_cast<uint8_t>(cf1 & 0xFFu);
    const uint8_t a1_1 = static_cast<uint8_t>((cf1 >> 8u) & 0xFFu);
    const uint8_t b1_1 = kGf8Tables.x20[a1_1];
    const uint8_t m_1  = static_cast<uint8_t>(a0_1 ^ a1_1);
    const __m512i l0_1 = avx512_load_lo512(a0_1), h0_1 = avx512_load_hi512(a0_1);
    const __m512i l1_1 = avx512_load_lo512(b1_1), h1_1 = avx512_load_hi512(b1_1);
    const __m512i l2_1 = avx512_load_lo512(m_1),  h2_1 = avx512_load_hi512(m_1);

    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
        const __m512i s0  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i),       deint);
        const __m512i s1  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), deint);
        const __m512i x0  = _mm512_unpacklo_epi64(s0, s1);
        const __m512i x1  = _mm512_unpackhi_epi64(s0, s1);
        const __m512i x01 = _mm512_xor_si512(x0, x1);

        {
            const __m512i t0 = avx512_gf8_mul_vec512(x0,  l0_0, h0_0, mask_0f);
            const __m512i t1 = avx512_gf8_mul_vec512(x1,  l1_0, h1_0, mask_0f);
            const __m512i t2 = avx512_gf8_mul_vec512(x01, l2_0, h2_0, mask_0f);
            if constexpr (Init) {
                _mm512_store_si512(alo0 + li, _mm512_ternarylogic_epi32(_mm512_load_si512(alo0 + li), t0, t1, 0x96));
                _mm512_store_si512(ahi0 + li, _mm512_ternarylogic_epi32(_mm512_load_si512(ahi0 + li), t0, t2, 0x96));
            } else {
                _mm512_store_si512(alo0 + li, _mm512_xor_si512(t0, t1));
                _mm512_store_si512(ahi0 + li, _mm512_xor_si512(t0, t2));
            }
        }
        {
            const __m512i t0 = avx512_gf8_mul_vec512(x0,  l0_1, h0_1, mask_0f);
            const __m512i t1 = avx512_gf8_mul_vec512(x1,  l1_1, h1_1, mask_0f);
            const __m512i t2 = avx512_gf8_mul_vec512(x01, l2_1, h2_1, mask_0f);
            if constexpr (Init) {
                _mm512_store_si512(alo1 + li, _mm512_ternarylogic_epi32(_mm512_load_si512(alo1 + li), t0, t1, 0x96));
                _mm512_store_si512(ahi1 + li, _mm512_ternarylogic_epi32(_mm512_load_si512(ahi1 + li), t0, t2, 0x96));
            } else {
                _mm512_store_si512(alo1 + li, _mm512_xor_si512(t0, t1));
                _mm512_store_si512(ahi1 + li, _mm512_xor_si512(t0, t2));
            }
        }
    }
}

static LYNX_NOINLINE void avx512_gf16_batch_multi(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           n,
    bool                  accumulate) noexcept {
    alignas(64) uint8_t acc_lo[2][kAvx512Gf16AccStride];
    alignas(64) uint8_t acc_hi[2][kAvx512Gf16AccStride];

    for (std::size_t off = 0u; off < n; off += kAvx512Gf16Strip) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < kAvx512Gf16Strip) ? rem : kAvx512Gf16Strip;
        const std::size_t vec_end = len & ~std::size_t(127u);

        for (std::size_t r = 0u; r + 2u <= rows; r += 2u) {
            if (vec_end > 0u) {
                bool init = false;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf0 = matrix[r * cols + c];
                    const uint16_t cf1 = matrix[(r + 1u) * cols + c];
                    if ((cf0 | cf1) == 0u) continue;
                    if (init) {
                        avx512_gf16_row2_1col<true>(acc_lo[0], acc_hi[0], acc_lo[1], acc_hi[1], inputs[c] + off, cf0, cf1, vec_end);
                    } else {
                        avx512_gf16_row2_1col<false>(acc_lo[0], acc_hi[0], acc_lo[1], acc_hi[1], inputs[c] + off, cf0, cf1, vec_end);
                        init = true;
                    }
                }
                for (std::size_t j = 0u; j < 2u; ++j) {
                    uint8_t* const out = outputs[r + j] + off;
                    if (!init) {
                        if (!accumulate) std::memset(out, 0, vec_end);
                    } else if (accumulate) {
                        for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                            const __m512i lo = _mm512_load_si512(acc_lo[j] + li);
                            const __m512i hi = _mm512_load_si512(acc_hi[j] + li);
                            _mm512_storeu_si512(out + i,       _mm512_xor_si512(_mm512_loadu_si512(out + i),       _mm512_unpacklo_epi8(lo, hi)));
                            _mm512_storeu_si512(out + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(out + i + 64u), _mm512_unpackhi_epi8(lo, hi)));
                        }
                    } else {
                        for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                            const __m512i lo = _mm512_load_si512(acc_lo[j] + li);
                            const __m512i hi = _mm512_load_si512(acc_hi[j] + li);
                            _mm512_storeu_si512(out + i,       _mm512_unpacklo_epi8(lo, hi));
                            _mm512_storeu_si512(out + i + 64u, _mm512_unpackhi_epi8(lo, hi));
                        }
                    }
                }
            }
            if (vec_end < len) {
                avx512_gf16_matvec_tail(matrix, r, 2u, cols, inputs, outputs, off + vec_end, len - vec_end, accumulate);
            }
        }
    }
}

} // namespace

static LYNX_NOINLINE void gf16_lincomb_avx512(
    uint8_t* dst, const uint8_t* const* srcs, const uint16_t* coeffs,
    std::size_t src_count, std::size_t bytes, bool accumulate) noexcept;

LYNX_NOINLINE void gf16_mul_add_batch_avx512(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (rows == 0u || n == 0u) return;
    if (cols == 0u) {
        if (!accumulate) {
            for (std::size_t r = 0u; r < rows; ++r) std::memset(outputs[r], 0, n);
        }
        return;
    }
    if (rows == 1u) {
        gf16_lincomb_avx512(outputs[0], inputs, matrix, cols, n, accumulate);
        return;
    }
    if (n < 128u) {
        avx512_gf16_matvec_tail(matrix, 0u, rows, cols, inputs, outputs, 0u, n, accumulate);
        return;
    }
    const std::size_t rem_one    = rows & 1u;
    const std::size_t multi_rows = rows - rem_one;
    if (multi_rows > 0u) {
        avx512_gf16_batch_multi(matrix, multi_rows, cols, inputs, outputs, n, accumulate);
    }
    if (rem_one != 0u) {
        gf16_lincomb_avx512(
            outputs[multi_rows], inputs, matrix + multi_rows * cols, cols, n, accumulate);
    }
}

LYNX_NOINLINE void gf16_matvec_avx512(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_mul_add_batch_avx512(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

static LYNX_NOINLINE void avx512_gf16_lincomb_core(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint16_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate,
    uint8_t*              acc_lo,
    uint8_t*              acc_hi,
    std::size_t           strip_bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) return;
    if (src_count == 0u) {
        if (!accumulate) std::memset(dst, 0, n);
        return;
    }
    uint16_t c_self = accumulate ? 1u : 0u;
    bool has_self = false;
    for (std::size_t c = 0u; c < src_count; ++c) {
        if (srcs[c] == dst) { c_self = static_cast<uint16_t>(c_self ^ coeffs[c]); has_self = true; }
    }
    if (has_self) {
        if (c_self > 1u) gf16_mul_avx512(dst, dst, c_self, n);
        accumulate = (c_self != 0u);
    }
    auto do_tail = [&](std::size_t toff, std::size_t tlen) noexcept {
        uint8_t* const out = dst + toff;
        bool init = accumulate;
        for (std::size_t c = 0u; c < src_count; ++c) {
            const uint16_t cf = coeffs[c];
            if (cf == 0u || (has_self && srcs[c] == dst)) continue;
            const uint8_t* const inp = srcs[c] + toff;
            if (cf == 1u) {
                if (!init) { std::memcpy(out, inp, tlen); init = true; }
                else { xor_avx512(out, inp, tlen); }
            } else if ((cf >> 8u) == 0u) {
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                if (!init) { gf8_mul_avx512(out, inp, k0, tlen); init = true; }
                else { gf8_muladd_avx512(out, inp, k0, tlen); }
            } else {
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                const uint8_t k1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                avx512_gf16_tail(out, inp, k0, kGf8Tables.x20[k1], static_cast<uint8_t>(k0 ^ k1), 0u, tlen, init);
                init = true;
            }
        }
        if (!init) std::memset(out, 0, tlen);
    };
    if (n < 128u) {
        do_tail(0u, n);
        return;
    }

#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+r"(acc_lo), "+r"(acc_hi));
#endif

    for (std::size_t off = 0u; off < n; off += strip_bytes) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < strip_bytes) ? rem : strip_bytes;
        const std::size_t vec_end = len & ~std::size_t(127u);
        uint8_t* const d = dst + off;

        if (vec_end > 0u) {
            bool out_init = accumulate;
            /* Pass 1: coeff == 1 -> vpternlogd 8-way XOR directly into dst. */
            std::size_t c = 0u;
            while (c < src_count) {
                const uint8_t* ones[8];
                std::size_t oc = 0u;
                while (c < src_count && oc < 8u) {
                    if (coeffs[c] == 1u && (!has_self || srcs[c] != dst)) ones[oc++] = srcs[c];
                    ++c;
                }
                if (oc > 0u) {
                    avx512_xor_chunk(d, ones, oc, off, vec_end, out_init);
                    out_init = true;
                }
            }
            /* Pass 2: pure-GF8 (1 < coeff < 256) -> 6-way vpshufb directly into dst. */
            c = 0u;
            while (c < src_count) {
                const uint8_t* sp[6];
                uint8_t cf8[6];
                std::size_t cnt = 0u;
                while (c < src_count && cnt < 6u) {
                    const uint16_t v = coeffs[c];
                    if (v > 1u && (v >> 8u) == 0u && (!has_self || srcs[c] != dst)) {
                        sp[cnt] = srcs[c] + off;
                        cf8[cnt] = static_cast<uint8_t>(v & 0xFFu);
                        ++cnt;
                    }
                    ++c;
                }
                if (cnt == 0u) break;
                avx512_gf8_lincomb_chunk(d, sp, cf8, cnt, vec_end, out_init);
                out_init = true;
            }
            /* Pass 3: general GF(2^16) (coeff >= 256) -> 3-col fused in-register into padded acc_lo/acc_hi. */
            bool has_gf16 = false;
            c = 0u;
            while (c < src_count) {
                const uint8_t* sp[3];
                uint16_t cf16[3];
                std::size_t cnt = 0u;
                while (c < src_count && cnt < 3u) {
                    const uint16_t v = coeffs[c];
                    if ((v >> 8u) != 0u && (!has_self || srcs[c] != dst)) {
                        sp[cnt] = srcs[c] + off;
                        cf16[cnt] = v;
                        ++cnt;
                    }
                    ++c;
                }
                if (cnt == 0u) break;
                if (cnt == 3u) {
                    if (has_gf16) avx512_gf16_row1_3col<true>(acc_lo, acc_hi, sp[0], sp[1], sp[2], cf16[0], cf16[1], cf16[2], vec_end);
                    else          avx512_gf16_row1_3col<false>(acc_lo, acc_hi, sp[0], sp[1], sp[2], cf16[0], cf16[1], cf16[2], vec_end);
                } else if (cnt == 2u) {
                    if (has_gf16) avx512_gf16_row1_2col<true>(acc_lo, acc_hi, sp[0], sp[1], cf16[0], cf16[1], vec_end);
                    else          avx512_gf16_row1_2col<false>(acc_lo, acc_hi, sp[0], sp[1], cf16[0], cf16[1], vec_end);
                } else {
                    if (has_gf16) avx512_gf16_row1_1col<true>(acc_lo, acc_hi, sp[0], cf16[0], vec_end);
                    else          avx512_gf16_row1_1col<false>(acc_lo, acc_hi, sp[0], cf16[0], vec_end);
                }
                has_gf16 = true;
            }
            if (has_gf16) {
                if (out_init) {
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                        const __m512i lo = _mm512_load_si512(acc_lo + li);
                        const __m512i hi = _mm512_load_si512(acc_hi + li);
                        _mm512_storeu_si512(d + i, _mm512_xor_si512(_mm512_loadu_si512(d + i), _mm512_unpacklo_epi8(lo, hi)));
                        _mm512_storeu_si512(d + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(d + i + 64u), _mm512_unpackhi_epi8(lo, hi)));
                    }
                } else {
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                        const __m512i lo = _mm512_load_si512(acc_lo + li);
                        const __m512i hi = _mm512_load_si512(acc_hi + li);
                        _mm512_storeu_si512(d + i, _mm512_unpacklo_epi8(lo, hi));
                        _mm512_storeu_si512(d + i + 64u, _mm512_unpackhi_epi8(lo, hi));
                    }
                }
            } else if (!out_init) {
                std::memset(d, 0, vec_end);
            }
        }
        if (vec_end < len) {
            do_tail(off + vec_end, len - vec_end);
        }
    }
}

static LYNX_NOINLINE void gf16_lincomb_avx512(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint16_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    alignas(64) uint8_t acc_lo_buf[kAvx512Gf16R1Stride];
    alignas(64) uint8_t acc_hi_buf[kAvx512Gf16R1Stride];
    avx512_gf16_lincomb_core(
        dst, srcs, coeffs, src_count, bytes, accumulate,
        acc_lo_buf, acc_hi_buf, kAvx512Gf16R1Strip);
}

LYNX_NOINLINE void gf16_row1_ws_avx512(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           bytes,
    uint8_t*              ws64) noexcept {
    avx512_gf16_lincomb_core(
        out_row, inputs, row, cols, bytes, false,
        ws64, ws64 + 4160u, 8192u);
}

LYNX_NOINLINE void aos16_to_soa16_avx512(
    const uint8_t*  src,
    uint8_t* const* dst_lanes,
    std::size_t     n_stripes) noexcept {
    std::size_t s = 0u;
    for (; s + 64u <= n_stripes; s += 64u) {
        __m512i r0  = avx512_load_4lanes16(src, s, 0u);
        __m512i r1  = avx512_load_4lanes16(src, s, 1u);
        __m512i r2  = avx512_load_4lanes16(src, s, 2u);
        __m512i r3  = avx512_load_4lanes16(src, s, 3u);
        __m512i r4  = avx512_load_4lanes16(src, s, 4u);
        __m512i r5  = avx512_load_4lanes16(src, s, 5u);
        __m512i r6  = avx512_load_4lanes16(src, s, 6u);
        __m512i r7  = avx512_load_4lanes16(src, s, 7u);
        __m512i r8  = avx512_load_4lanes16(src, s, 8u);
        __m512i r9  = avx512_load_4lanes16(src, s, 9u);
        __m512i r10 = avx512_load_4lanes16(src, s, 10u);
        __m512i r11 = avx512_load_4lanes16(src, s, 11u);
        __m512i r12 = avx512_load_4lanes16(src, s, 12u);
        __m512i r13 = avx512_load_4lanes16(src, s, 13u);
        __m512i r14 = avx512_load_4lanes16(src, s, 14u);
        __m512i r15 = avx512_load_4lanes16(src, s, 15u);
        avx512_transpose16x16_x4_s123(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
        _mm512_storeu_si512(dst_lanes[0]  + s, _mm512_unpacklo_epi64(r0, r8));
        _mm512_storeu_si512(dst_lanes[1]  + s, _mm512_unpackhi_epi64(r0, r8));
        _mm512_storeu_si512(dst_lanes[2]  + s, _mm512_unpacklo_epi64(r1, r9));
        _mm512_storeu_si512(dst_lanes[3]  + s, _mm512_unpackhi_epi64(r1, r9));
        _mm512_storeu_si512(dst_lanes[4]  + s, _mm512_unpacklo_epi64(r2, r10));
        _mm512_storeu_si512(dst_lanes[5]  + s, _mm512_unpackhi_epi64(r2, r10));
        _mm512_storeu_si512(dst_lanes[6]  + s, _mm512_unpacklo_epi64(r3, r11));
        _mm512_storeu_si512(dst_lanes[7]  + s, _mm512_unpackhi_epi64(r3, r11));
        _mm512_storeu_si512(dst_lanes[8]  + s, _mm512_unpacklo_epi64(r4, r12));
        _mm512_storeu_si512(dst_lanes[9]  + s, _mm512_unpackhi_epi64(r4, r12));
        _mm512_storeu_si512(dst_lanes[10] + s, _mm512_unpacklo_epi64(r5, r13));
        _mm512_storeu_si512(dst_lanes[11] + s, _mm512_unpackhi_epi64(r5, r13));
        _mm512_storeu_si512(dst_lanes[12] + s, _mm512_unpacklo_epi64(r6, r14));
        _mm512_storeu_si512(dst_lanes[13] + s, _mm512_unpackhi_epi64(r6, r14));
        _mm512_storeu_si512(dst_lanes[14] + s, _mm512_unpacklo_epi64(r7, r15));
        _mm512_storeu_si512(dst_lanes[15] + s, _mm512_unpackhi_epi64(r7, r15));
    }
    for (; s + 16u <= n_stripes; s += 16u) {
        __m128i r0  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 0u)  * 16u));
        __m128i r1  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 1u)  * 16u));
        __m128i r2  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 2u)  * 16u));
        __m128i r3  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 3u)  * 16u));
        __m128i r4  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 4u)  * 16u));
        __m128i r5  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 5u)  * 16u));
        __m128i r6  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 6u)  * 16u));
        __m128i r7  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 7u)  * 16u));
        __m128i r8  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 8u)  * 16u));
        __m128i r9  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 9u)  * 16u));
        __m128i r10 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 10u) * 16u));
        __m128i r11 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 11u) * 16u));
        __m128i r12 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 12u) * 16u));
        __m128i r13 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 13u) * 16u));
        __m128i r14 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 14u) * 16u));
        __m128i r15 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 15u) * 16u));
        avx512_transpose16x16_x1(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[0]  + s), r0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[1]  + s), r1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[2]  + s), r2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[3]  + s), r3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[4]  + s), r4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[5]  + s), r5);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[6]  + s), r6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[7]  + s), r7);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[8]  + s), r8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[9]  + s), r9);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[10] + s), r10);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[11] + s), r11);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[12] + s), r12);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[13] + s), r13);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[14] + s), r14);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[15] + s), r15);
    }
    for (; s < n_stripes; ++s) {
        const uint8_t* const p = src + s * 16u;
        for (std::size_t lane = 0u; lane < 16u; ++lane) dst_lanes[lane][s] = p[lane];
    }
}

LYNX_NOINLINE void soa16_to_aos16_avx512(
    const uint8_t* const* src_lanes,
    uint8_t*              dst,
    std::size_t           n_stripes) noexcept {
    std::size_t s = 0u;
    for (; s + 64u <= n_stripes; s += 64u) {
        __m512i r0  = _mm512_loadu_si512(src_lanes[0]  + s);
        __m512i r1  = _mm512_loadu_si512(src_lanes[1]  + s);
        __m512i r2  = _mm512_loadu_si512(src_lanes[2]  + s);
        __m512i r3  = _mm512_loadu_si512(src_lanes[3]  + s);
        __m512i r4  = _mm512_loadu_si512(src_lanes[4]  + s);
        __m512i r5  = _mm512_loadu_si512(src_lanes[5]  + s);
        __m512i r6  = _mm512_loadu_si512(src_lanes[6]  + s);
        __m512i r7  = _mm512_loadu_si512(src_lanes[7]  + s);
        __m512i r8  = _mm512_loadu_si512(src_lanes[8]  + s);
        __m512i r9  = _mm512_loadu_si512(src_lanes[9]  + s);
        __m512i r10 = _mm512_loadu_si512(src_lanes[10] + s);
        __m512i r11 = _mm512_loadu_si512(src_lanes[11] + s);
        __m512i r12 = _mm512_loadu_si512(src_lanes[12] + s);
        __m512i r13 = _mm512_loadu_si512(src_lanes[13] + s);
        __m512i r14 = _mm512_loadu_si512(src_lanes[14] + s);
        __m512i r15 = _mm512_loadu_si512(src_lanes[15] + s);
        avx512_transpose16x16_x4_s123(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
        avx512_store_4lanes16(dst, s, 0u,  _mm512_unpacklo_epi64(r0, r8));
        avx512_store_4lanes16(dst, s, 1u,  _mm512_unpackhi_epi64(r0, r8));
        avx512_store_4lanes16(dst, s, 2u,  _mm512_unpacklo_epi64(r1, r9));
        avx512_store_4lanes16(dst, s, 3u,  _mm512_unpackhi_epi64(r1, r9));
        avx512_store_4lanes16(dst, s, 4u,  _mm512_unpacklo_epi64(r2, r10));
        avx512_store_4lanes16(dst, s, 5u,  _mm512_unpackhi_epi64(r2, r10));
        avx512_store_4lanes16(dst, s, 6u,  _mm512_unpacklo_epi64(r3, r11));
        avx512_store_4lanes16(dst, s, 7u,  _mm512_unpackhi_epi64(r3, r11));
        avx512_store_4lanes16(dst, s, 8u,  _mm512_unpacklo_epi64(r4, r12));
        avx512_store_4lanes16(dst, s, 9u,  _mm512_unpackhi_epi64(r4, r12));
        avx512_store_4lanes16(dst, s, 10u, _mm512_unpacklo_epi64(r5, r13));
        avx512_store_4lanes16(dst, s, 11u, _mm512_unpackhi_epi64(r5, r13));
        avx512_store_4lanes16(dst, s, 12u, _mm512_unpacklo_epi64(r6, r14));
        avx512_store_4lanes16(dst, s, 13u, _mm512_unpackhi_epi64(r6, r14));
        avx512_store_4lanes16(dst, s, 14u, _mm512_unpacklo_epi64(r7, r15));
        avx512_store_4lanes16(dst, s, 15u, _mm512_unpackhi_epi64(r7, r15));
    }
    for (; s + 16u <= n_stripes; s += 16u) {
        __m128i r0  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[0]  + s));
        __m128i r1  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[1]  + s));
        __m128i r2  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[2]  + s));
        __m128i r3  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[3]  + s));
        __m128i r4  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[4]  + s));
        __m128i r5  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[5]  + s));
        __m128i r6  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[6]  + s));
        __m128i r7  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[7]  + s));
        __m128i r8  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[8]  + s));
        __m128i r9  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[9]  + s));
        __m128i r10 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[10] + s));
        __m128i r11 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[11] + s));
        __m128i r12 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[12] + s));
        __m128i r13 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[13] + s));
        __m128i r14 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[14] + s));
        __m128i r15 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[15] + s));
        avx512_transpose16x16_x1(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 0u)  * 16u), r0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 1u)  * 16u), r1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 2u)  * 16u), r2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 3u)  * 16u), r3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 4u)  * 16u), r4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 5u)  * 16u), r5);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 6u)  * 16u), r6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 7u)  * 16u), r7);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 8u)  * 16u), r8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 9u)  * 16u), r9);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 10u) * 16u), r10);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 11u) * 16u), r11);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 12u) * 16u), r12);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 13u) * 16u), r13);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 14u) * 16u), r14);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 15u) * 16u), r15);
    }
    for (; s < n_stripes; ++s) {
        uint8_t* const p = dst + s * 16u;
        for (std::size_t lane = 0u; lane < 16u; ++lane) p[lane] = src_lanes[lane][s];
    }
}


namespace {

struct T16AffTwiddles {
    uint8_t s0[8];
    uint8_t s1[4];
    uint8_t s2[2];
    uint8_t s3;
};

constexpr T16AffTwiddles kT16DataTw[4] = {
    {{0x10u, 0x12u, 0x14u, 0x16u, 0x18u, 0x1au, 0x1cu, 0x1eu}, {0x78u, 0x7eu, 0x64u, 0x62u}, {0x61u, 0x77u}, 0x0bu},
    {{0x20u, 0x22u, 0x24u, 0x26u, 0x28u, 0x2au, 0x2cu, 0x2eu}, {0xedu, 0xebu, 0xf1u, 0xf7u}, {0x26u, 0x30u}, 0xaeu},
    {{0x30u, 0x32u, 0x34u, 0x36u, 0x38u, 0x3au, 0x3cu, 0x3eu}, {0x95u, 0x93u, 0x89u, 0x8fu}, {0x47u, 0x51u}, 0xa5u},
    {{0x40u, 0x42u, 0x44u, 0x46u, 0x48u, 0x4au, 0x4cu, 0x4eu}, {0xb3u, 0xb5u, 0xafu, 0xa9u}, {0xb7u, 0xa1u}, 0x21u},
};

template <bool kFull, bool kFirstGroup>
LYNX_NOINLINE void avx512_t16_inv_group_strip(
    const uint8_t* const* LYNX_RESTRICT dm,
    uint8_t* const*       LYNX_RESTRICT acc,
    uint8_t* const*       LYNX_RESTRICT dx_acc,
    const T16AffTwiddles&              tw_in,
    std::size_t                        base_off,
    std::size_t                        strip_len,
    __mmask64                          tail_m) noexcept {
#if defined(_MSC_VER)
    #define LYNX_T16_FORCE_U8(a) do { _ReadWriteBarrier(); (void)(a); } while (0)
#elif defined(__GNUC__) || defined(__clang__)
    #define LYNX_T16_FORCE_U8(a) __asm__ volatile("" : "+r"(a))
#else
    #define LYNX_T16_FORCE_U8(a) do { (void)(a); } while (0)
#endif
    const T16AffTwiddles* volatile tw_p = &tw_in;
    #define tw (*tw_p)
    #define LYNX_T16_LD(PTR) ((( PTR ) == nullptr) ? _mm512_setzero_si512() : (kFull ? _mm512_loadu_si512((PTR) + off) : _mm512_maskz_loadu_epi8(mask, (PTR) + off)))
    #define LYNX_T16_LDU_NN(PTR) (kFull ? _mm512_loadu_si512((PTR) + off) : _mm512_maskz_loadu_epi8(mask, (PTR) + off))
    #define LYNX_T16_STU(PTR, V) do { if constexpr (kFull) _mm512_storeu_si512((PTR) + off, (V)); else _mm512_mask_storeu_epi8((PTR) + off, mask, (V)); } while (0)
    #define LYNX_AFF_INV_BF(A, B, C_U8) do { \
        uint8_t c_tmp_ = static_cast<uint8_t>(C_U8); \
        LYNX_T16_FORCE_U8(c_tmp_); \
        (B) = _mm512_xor_si512((A), (B)); \
        (A) = _mm512_xor_si512((A), avx512_gf8_mul_vec512((B), avx512_load_lo512(c_tmp_), avx512_load_hi512(c_tmp_), m0f_v)); \
        LYNX_FORCE_VEC_REG(A); \
    } while (0)
    #define LYNX_AFF_INV_BF2(A0, B0, A1, B1, C_U8) do { \
        uint8_t c_tmp_ = static_cast<uint8_t>(C_U8); \
        LYNX_T16_FORCE_U8(c_tmp_); \
        const __m512i lo_v_ = avx512_load_lo512(c_tmp_), hi_v_ = avx512_load_hi512(c_tmp_); \
        (B0) = _mm512_xor_si512((A0), (B0)); \
        (A0) = _mm512_xor_si512((A0), avx512_gf8_mul_vec512((B0), lo_v_, hi_v_, m0f_v)); \
        (B1) = _mm512_xor_si512((A1), (B1)); \
        (A1) = _mm512_xor_si512((A1), avx512_gf8_mul_vec512((B1), lo_v_, hi_v_, m0f_v)); \
        LYNX_FORCE_VEC_REG(A0); LYNX_FORCE_VEC_REG(A1); \
    } while (0)
    #define LYNX_AFF_INV_BF4(A0, B0, A1, B1, A2, B2, A3, B3, C_U8) do { \
        uint8_t c_tmp_ = static_cast<uint8_t>(C_U8); \
        LYNX_T16_FORCE_U8(c_tmp_); \
        const __m512i lo_v_ = avx512_load_lo512(c_tmp_), hi_v_ = avx512_load_hi512(c_tmp_); \
        (B0) = _mm512_xor_si512((A0), (B0)); (A0) = _mm512_xor_si512((A0), avx512_gf8_mul_vec512((B0), lo_v_, hi_v_, m0f_v)); \
        (B1) = _mm512_xor_si512((A1), (B1)); (A1) = _mm512_xor_si512((A1), avx512_gf8_mul_vec512((B1), lo_v_, hi_v_, m0f_v)); \
        (B2) = _mm512_xor_si512((A2), (B2)); (A2) = _mm512_xor_si512((A2), avx512_gf8_mul_vec512((B2), lo_v_, hi_v_, m0f_v)); \
        (B3) = _mm512_xor_si512((A3), (B3)); (A3) = _mm512_xor_si512((A3), avx512_gf8_mul_vec512((B3), lo_v_, hi_v_, m0f_v)); \
        LYNX_FORCE_VEC_REG(A0); LYNX_FORCE_VEC_REG(A1); LYNX_FORCE_VEC_REG(A2); LYNX_FORCE_VEC_REG(A3); \
    } while (0)
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (std::size_t s = 0u; s < strip_len; s += 64u) {
        LYNX_COMPILER_BARRIER();
        const std::size_t off = base_off + s;
        const __mmask64 mask = tail_m;
        (void)mask;
        __m512i x0  = LYNX_T16_LD(dm[0]);  __m512i x1  = LYNX_T16_LD(dm[1]);
        __m512i x2  = LYNX_T16_LD(dm[2]);  __m512i x3  = LYNX_T16_LD(dm[3]);
        __m512i x4  = LYNX_T16_LD(dm[4]);  __m512i x5  = LYNX_T16_LD(dm[5]);
        __m512i x6  = LYNX_T16_LD(dm[6]);  __m512i x7  = LYNX_T16_LD(dm[7]);
        __m512i x8  = LYNX_T16_LD(dm[8]);  __m512i x9  = LYNX_T16_LD(dm[9]);
        __m512i x10 = LYNX_T16_LD(dm[10]); __m512i x11 = LYNX_T16_LD(dm[11]);
        __m512i x12 = LYNX_T16_LD(dm[12]); __m512i x13 = LYNX_T16_LD(dm[13]);
        __m512i x14 = LYNX_T16_LD(dm[14]); __m512i x15 = LYNX_T16_LD(dm[15]);

        if (dx_acc != nullptr) {
            if constexpr (kFirstGroup) {
                LYNX_T16_STU(dx_acc[0],  x0);  LYNX_T16_STU(dx_acc[1],  x1);
                LYNX_T16_STU(dx_acc[2],  x2);  LYNX_T16_STU(dx_acc[3],  x3);
                LYNX_T16_STU(dx_acc[4],  x4);  LYNX_T16_STU(dx_acc[5],  x5);
                LYNX_T16_STU(dx_acc[6],  x6);  LYNX_T16_STU(dx_acc[7],  x7);
                LYNX_T16_STU(dx_acc[8],  x8);  LYNX_T16_STU(dx_acc[9],  x9);
                LYNX_T16_STU(dx_acc[10], x10); LYNX_T16_STU(dx_acc[11], x11);
                LYNX_T16_STU(dx_acc[12], x12); LYNX_T16_STU(dx_acc[13], x13);
                LYNX_T16_STU(dx_acc[14], x14); LYNX_T16_STU(dx_acc[15], x15);
            } else {
                LYNX_T16_STU(dx_acc[0],  _mm512_xor_si512(x0,  LYNX_T16_LDU_NN(dx_acc[0])));
                LYNX_T16_STU(dx_acc[1],  _mm512_xor_si512(x1,  LYNX_T16_LDU_NN(dx_acc[1])));
                LYNX_T16_STU(dx_acc[2],  _mm512_xor_si512(x2,  LYNX_T16_LDU_NN(dx_acc[2])));
                LYNX_T16_STU(dx_acc[3],  _mm512_xor_si512(x3,  LYNX_T16_LDU_NN(dx_acc[3])));
                LYNX_T16_STU(dx_acc[4],  _mm512_xor_si512(x4,  LYNX_T16_LDU_NN(dx_acc[4])));
                LYNX_T16_STU(dx_acc[5],  _mm512_xor_si512(x5,  LYNX_T16_LDU_NN(dx_acc[5])));
                LYNX_T16_STU(dx_acc[6],  _mm512_xor_si512(x6,  LYNX_T16_LDU_NN(dx_acc[6])));
                LYNX_T16_STU(dx_acc[7],  _mm512_xor_si512(x7,  LYNX_T16_LDU_NN(dx_acc[7])));
                LYNX_T16_STU(dx_acc[8],  _mm512_xor_si512(x8,  LYNX_T16_LDU_NN(dx_acc[8])));
                LYNX_T16_STU(dx_acc[9],  _mm512_xor_si512(x9,  LYNX_T16_LDU_NN(dx_acc[9])));
                LYNX_T16_STU(dx_acc[10], _mm512_xor_si512(x10, LYNX_T16_LDU_NN(dx_acc[10])));
                LYNX_T16_STU(dx_acc[11], _mm512_xor_si512(x11, LYNX_T16_LDU_NN(dx_acc[11])));
                LYNX_T16_STU(dx_acc[12], _mm512_xor_si512(x12, LYNX_T16_LDU_NN(dx_acc[12])));
                LYNX_T16_STU(dx_acc[13], _mm512_xor_si512(x13, LYNX_T16_LDU_NN(dx_acc[13])));
                LYNX_T16_STU(dx_acc[14], _mm512_xor_si512(x14, LYNX_T16_LDU_NN(dx_acc[14])));
                LYNX_T16_STU(dx_acc[15], _mm512_xor_si512(x15, LYNX_T16_LDU_NN(dx_acc[15])));
            }
        }

        LYNX_COMPILER_BARRIER();
        uint8_t m0f_b = 0x0Fu;
        LYNX_T16_FORCE_U8(m0f_b);
        const __m512i m0f_v = _mm512_set1_epi8(static_cast<char>(m0f_b));
        LYNX_AFF_INV_BF(x0,  x1,  tw.s0[0]); LYNX_AFF_INV_BF(x2,  x3,  tw.s0[1]);
        LYNX_AFF_INV_BF(x4,  x5,  tw.s0[2]); LYNX_AFF_INV_BF(x6,  x7,  tw.s0[3]);
        LYNX_COMPILER_BARRIER();
        LYNX_AFF_INV_BF(x8,  x9,  tw.s0[4]); LYNX_AFF_INV_BF(x10, x11, tw.s0[5]);
        LYNX_AFF_INV_BF(x12, x13, tw.s0[6]); LYNX_AFF_INV_BF(x14, x15, tw.s0[7]);
        LYNX_COMPILER_BARRIER();

        LYNX_AFF_INV_BF2(x0,  x2,  x1,  x3,  tw.s1[0]);
        LYNX_AFF_INV_BF2(x4,  x6,  x5,  x7,  tw.s1[1]);
        LYNX_COMPILER_BARRIER();
        LYNX_AFF_INV_BF2(x8,  x10, x9,  x11, tw.s1[2]);
        LYNX_AFF_INV_BF2(x12, x14, x13, x15, tw.s1[3]);
        LYNX_COMPILER_BARRIER();

        LYNX_AFF_INV_BF4(x0, x4, x1, x5, x2, x6, x3, x7,     tw.s2[0]);
        LYNX_COMPILER_BARRIER();
        LYNX_AFF_INV_BF4(x8, x12, x9, x13, x10, x14, x11, x15, tw.s2[1]);
        LYNX_COMPILER_BARRIER();

        LYNX_AFF_INV_BF4(x0, x8, x1, x9, x2, x10, x3, x11, tw.s3);
        LYNX_COMPILER_BARRIER();
        LYNX_AFF_INV_BF4(x4, x12, x5, x13, x6, x14, x7, x15, tw.s3);
        LYNX_COMPILER_BARRIER();

        if constexpr (kFirstGroup) {
            LYNX_T16_STU(acc[0],  x0);  LYNX_T16_STU(acc[1],  x1);
            LYNX_T16_STU(acc[2],  x2);  LYNX_T16_STU(acc[3],  x3);
            LYNX_T16_STU(acc[4],  x4);  LYNX_T16_STU(acc[5],  x5);
            LYNX_T16_STU(acc[6],  x6);  LYNX_T16_STU(acc[7],  x7);
            LYNX_T16_STU(acc[8],  x8);  LYNX_T16_STU(acc[9],  x9);
            LYNX_T16_STU(acc[10], x10); LYNX_T16_STU(acc[11], x11);
            LYNX_T16_STU(acc[12], x12); LYNX_T16_STU(acc[13], x13);
            LYNX_T16_STU(acc[14], x14); LYNX_T16_STU(acc[15], x15);
        } else {
            LYNX_T16_STU(acc[0],  _mm512_xor_si512(x0,  LYNX_T16_LDU_NN(acc[0])));
            LYNX_T16_STU(acc[1],  _mm512_xor_si512(x1,  LYNX_T16_LDU_NN(acc[1])));
            LYNX_T16_STU(acc[2],  _mm512_xor_si512(x2,  LYNX_T16_LDU_NN(acc[2])));
            LYNX_T16_STU(acc[3],  _mm512_xor_si512(x3,  LYNX_T16_LDU_NN(acc[3])));
            LYNX_T16_STU(acc[4],  _mm512_xor_si512(x4,  LYNX_T16_LDU_NN(acc[4])));
            LYNX_T16_STU(acc[5],  _mm512_xor_si512(x5,  LYNX_T16_LDU_NN(acc[5])));
            LYNX_T16_STU(acc[6],  _mm512_xor_si512(x6,  LYNX_T16_LDU_NN(acc[6])));
            LYNX_T16_STU(acc[7],  _mm512_xor_si512(x7,  LYNX_T16_LDU_NN(acc[7])));
            LYNX_T16_STU(acc[8],  _mm512_xor_si512(x8,  LYNX_T16_LDU_NN(acc[8])));
            LYNX_T16_STU(acc[9],  _mm512_xor_si512(x9,  LYNX_T16_LDU_NN(acc[9])));
            LYNX_T16_STU(acc[10], _mm512_xor_si512(x10, LYNX_T16_LDU_NN(acc[10])));
            LYNX_T16_STU(acc[11], _mm512_xor_si512(x11, LYNX_T16_LDU_NN(acc[11])));
            LYNX_T16_STU(acc[12], _mm512_xor_si512(x12, LYNX_T16_LDU_NN(acc[12])));
            LYNX_T16_STU(acc[13], _mm512_xor_si512(x13, LYNX_T16_LDU_NN(acc[13])));
            LYNX_T16_STU(acc[14], _mm512_xor_si512(x14, LYNX_T16_LDU_NN(acc[14])));
            LYNX_T16_STU(acc[15], _mm512_xor_si512(x15, LYNX_T16_LDU_NN(acc[15])));
        }
    }

    #undef LYNX_AFF_INV_BF4
    #undef LYNX_AFF_INV_BF2
    #undef LYNX_AFF_INV_BF
    #undef LYNX_T16_STU
    #undef LYNX_T16_LDU_NN
    #undef LYNX_T16_LD
    #undef tw
}

template <bool kFull>
LYNX_NOINLINE void avx512_t16_fwd_strip(
    uint8_t* const*       LYNX_RESTRICT y_out,
    const uint8_t* const* LYNX_RESTRICT dx_acc,
    bool                               xor_diag_into_y,
    std::size_t                        base_off,
    std::size_t                        strip_len,
    __mmask64                          tail_m) noexcept {
    #define LYNX_T16_LDU_NN(PTR) (kFull ? _mm512_loadu_si512((PTR) + off) : _mm512_maskz_loadu_epi8(mask, (PTR) + off))
    #define LYNX_T16_STU(PTR, V) do { if constexpr (kFull) _mm512_storeu_si512((PTR) + off, (V)); else _mm512_mask_storeu_epi8((PTR) + off, mask, (V)); } while (0)
    #define LYNX_AFF_FWD_BF(A, B, C_U8) do { \
        uint8_t c_tmp_ = static_cast<uint8_t>((C_U8) ^ (s & 0u)); \
        LYNX_T16_FORCE_U8(c_tmp_); \
        (A) = _mm512_xor_si512((A), avx512_gf8_mul_vec512((B), avx512_load_lo512(c_tmp_), avx512_load_hi512(c_tmp_), m0f_v)); \
        (B) = _mm512_xor_si512((A), (B)); \
        LYNX_FORCE_VEC_REG(B); \
    } while (0)
    #define LYNX_AFF_FWD_BF2(A0, B0, A1, B1, C_U8) do { \
        uint8_t c_tmp_ = static_cast<uint8_t>((C_U8) ^ (s & 0u)); \
        LYNX_T16_FORCE_U8(c_tmp_); \
        const __m512i lo_v_ = avx512_load_lo512(c_tmp_), hi_v_ = avx512_load_hi512(c_tmp_); \
        (A0) = _mm512_xor_si512((A0), avx512_gf8_mul_vec512((B0), lo_v_, hi_v_, m0f_v)); (B0) = _mm512_xor_si512((A0), (B0)); \
        (A1) = _mm512_xor_si512((A1), avx512_gf8_mul_vec512((B1), lo_v_, hi_v_, m0f_v)); (B1) = _mm512_xor_si512((A1), (B1)); \
        LYNX_FORCE_VEC_REG(B0); LYNX_FORCE_VEC_REG(B1); \
    } while (0)
    #define LYNX_AFF_FWD_BF4(A0, B0, A1, B1, A2, B2, A3, B3, C_U8) do { \
        uint8_t c_tmp_ = static_cast<uint8_t>((C_U8) ^ (s & 0u)); \
        LYNX_T16_FORCE_U8(c_tmp_); \
        const __m512i lo_v_ = avx512_load_lo512(c_tmp_), hi_v_ = avx512_load_hi512(c_tmp_); \
        (A0) = _mm512_xor_si512((A0), avx512_gf8_mul_vec512((B0), lo_v_, hi_v_, m0f_v)); (B0) = _mm512_xor_si512((A0), (B0)); \
        (A1) = _mm512_xor_si512((A1), avx512_gf8_mul_vec512((B1), lo_v_, hi_v_, m0f_v)); (B1) = _mm512_xor_si512((A1), (B1)); \
        (A2) = _mm512_xor_si512((A2), avx512_gf8_mul_vec512((B2), lo_v_, hi_v_, m0f_v)); (B2) = _mm512_xor_si512((A2), (B2)); \
        (A3) = _mm512_xor_si512((A3), avx512_gf8_mul_vec512((B3), lo_v_, hi_v_, m0f_v)); (B3) = _mm512_xor_si512((A3), (B3)); \
        LYNX_FORCE_VEC_REG(B0); LYNX_FORCE_VEC_REG(B1); LYNX_FORCE_VEC_REG(B2); LYNX_FORCE_VEC_REG(B3); \
    } while (0)
    #define LYNX_AFF_FWD_BF0(A, B) do { \
        (B) = _mm512_xor_si512((A), (B)); \
    } while (0)
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (std::size_t s = 0u; s < strip_len; s += 64u) {
        LYNX_COMPILER_BARRIER();
        const std::size_t off = base_off + s;
        const __mmask64 mask = tail_m;
        (void)mask;
        __m512i x0  = LYNX_T16_LDU_NN(y_out[0]);  __m512i x1  = LYNX_T16_LDU_NN(y_out[1]);
        __m512i x2  = LYNX_T16_LDU_NN(y_out[2]);  __m512i x3  = LYNX_T16_LDU_NN(y_out[3]);
        __m512i x4  = LYNX_T16_LDU_NN(y_out[4]);  __m512i x5  = LYNX_T16_LDU_NN(y_out[5]);
        __m512i x6  = LYNX_T16_LDU_NN(y_out[6]);  __m512i x7  = LYNX_T16_LDU_NN(y_out[7]);
        __m512i x8  = LYNX_T16_LDU_NN(y_out[8]);  __m512i x9  = LYNX_T16_LDU_NN(y_out[9]);
        __m512i x10 = LYNX_T16_LDU_NN(y_out[10]); __m512i x11 = LYNX_T16_LDU_NN(y_out[11]);
        __m512i x12 = LYNX_T16_LDU_NN(y_out[12]); __m512i x13 = LYNX_T16_LDU_NN(y_out[13]);
        __m512i x14 = LYNX_T16_LDU_NN(y_out[14]); __m512i x15 = LYNX_T16_LDU_NN(y_out[15]);

        LYNX_AFF_FWD_BF0(x0, x8);  LYNX_AFF_FWD_BF0(x1, x9);
        LYNX_AFF_FWD_BF0(x2, x10); LYNX_AFF_FWD_BF0(x3, x11);
        LYNX_AFF_FWD_BF0(x4, x12); LYNX_AFF_FWD_BF0(x5, x13);
        LYNX_AFF_FWD_BF0(x6, x14); LYNX_AFF_FWD_BF0(x7, x15);

        LYNX_AFF_FWD_BF0(x0, x4); LYNX_AFF_FWD_BF0(x1, x5);
        LYNX_AFF_FWD_BF0(x2, x6); LYNX_AFF_FWD_BF0(x3, x7);
        uint8_t m0f_b = 0x0Fu;
        LYNX_T16_FORCE_U8(m0f_b);
        const __m512i m0f_v = _mm512_set1_epi8(static_cast<char>(m0f_b));
        LYNX_AFF_FWD_BF4(x8, x12, x9, x13, x10, x14, x11, x15, 0x16u);

        LYNX_AFF_FWD_BF0(x0, x2); LYNX_AFF_FWD_BF0(x1, x3);
        LYNX_AFF_FWD_BF2(x4,  x6,  x5,  x7,  0x06u);
        LYNX_AFF_FWD_BF2(x8,  x10, x9,  x11, 0x1cu);
        LYNX_AFF_FWD_BF2(x12, x14, x13, x15, 0x1au);

        LYNX_AFF_FWD_BF0(x0, x1);
        LYNX_AFF_FWD_BF(x2,  x3,  0x02u); LYNX_AFF_FWD_BF(x4,  x5,  0x04u);
        LYNX_AFF_FWD_BF(x6,  x7,  0x06u); LYNX_AFF_FWD_BF(x8,  x9,  0x08u);
        LYNX_AFF_FWD_BF(x10, x11, 0x0au); LYNX_AFF_FWD_BF(x12, x13, 0x0cu);
        LYNX_AFF_FWD_BF(x14, x15, 0x0eu);

        if (xor_diag_into_y) {
            x0  = _mm512_xor_si512(x0,  LYNX_T16_LDU_NN(dx_acc[0]));
            x1  = _mm512_xor_si512(x1,  LYNX_T16_LDU_NN(dx_acc[1]));
            x2  = _mm512_xor_si512(x2,  LYNX_T16_LDU_NN(dx_acc[2]));
            x3  = _mm512_xor_si512(x3,  LYNX_T16_LDU_NN(dx_acc[3]));
            x4  = _mm512_xor_si512(x4,  LYNX_T16_LDU_NN(dx_acc[4]));
            x5  = _mm512_xor_si512(x5,  LYNX_T16_LDU_NN(dx_acc[5]));
            x6  = _mm512_xor_si512(x6,  LYNX_T16_LDU_NN(dx_acc[6]));
            x7  = _mm512_xor_si512(x7,  LYNX_T16_LDU_NN(dx_acc[7]));
            x8  = _mm512_xor_si512(x8,  LYNX_T16_LDU_NN(dx_acc[8]));
            x9  = _mm512_xor_si512(x9,  LYNX_T16_LDU_NN(dx_acc[9]));
            x10 = _mm512_xor_si512(x10, LYNX_T16_LDU_NN(dx_acc[10]));
            x11 = _mm512_xor_si512(x11, LYNX_T16_LDU_NN(dx_acc[11]));
            x12 = _mm512_xor_si512(x12, LYNX_T16_LDU_NN(dx_acc[12]));
            x13 = _mm512_xor_si512(x13, LYNX_T16_LDU_NN(dx_acc[13]));
            x14 = _mm512_xor_si512(x14, LYNX_T16_LDU_NN(dx_acc[14]));
            x15 = _mm512_xor_si512(x15, LYNX_T16_LDU_NN(dx_acc[15]));
        }
        LYNX_T16_STU(y_out[0],  x0);  LYNX_T16_STU(y_out[1],  x1);
        LYNX_T16_STU(y_out[2],  x2);  LYNX_T16_STU(y_out[3],  x3);
        LYNX_T16_STU(y_out[4],  x4);  LYNX_T16_STU(y_out[5],  x5);
        LYNX_T16_STU(y_out[6],  x6);  LYNX_T16_STU(y_out[7],  x7);
        LYNX_T16_STU(y_out[8],  x8);  LYNX_T16_STU(y_out[9],  x9);
        LYNX_T16_STU(y_out[10], x10); LYNX_T16_STU(y_out[11], x11);
        LYNX_T16_STU(y_out[12], x12); LYNX_T16_STU(y_out[13], x13);
        LYNX_T16_STU(y_out[14], x14); LYNX_T16_STU(y_out[15], x15);
    }

    #undef LYNX_AFF_FWD_BF0
    #undef LYNX_AFF_FWD_BF4
    #undef LYNX_AFF_FWD_BF2
    #undef LYNX_AFF_FWD_BF
    #undef LYNX_T16_FORCE_U8
    #undef LYNX_T16_STU
    #undef LYNX_T16_LDU_NN
}




} // namespace

namespace {
LYNX_NOINLINE void avx512_t16_cauchy145_diag_nodx(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    std::size_t          bytes) noexcept {
    alignas(64) uint8_t dx_local[16][64];
    uint8_t* dx_p[16];
    for (std::size_t u = 0u; u < 16u; ++u) dx_p[u] = dx_local[u];
    const uint8_t* dm_sub[64];
    uint8_t* y_sub[16];
    for (std::size_t off = 0u; off < bytes; off += 64u) {
        const std::size_t chunk = (bytes - off < 64u) ? (bytes - off) : 64u;
        for (std::size_t d = 0u; d < 64u; ++d) dm_sub[d] = (data_in[d] != nullptr) ? (data_in[d] + off) : nullptr;
        for (std::size_t u = 0u; u < 16u; ++u) y_sub[u] = y_out[u] + off;
        t16_cauchy145_avx512(dm_sub, y_sub, dx_p, true, chunk);
    }
}
} // namespace

LYNX_NOINLINE void t16_cauchy145_avx512(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept {
    if (xor_diag_into_y && dxor_out == nullptr) {
        avx512_t16_cauchy145_diag_nodx(data_in, y_out, bytes);
        return;
    }
    const uint8_t* const* dx_ro = dxor_out;
    static constexpr std::size_t kGroupTile = 2048u;
    std::size_t off = 0u;
    for (; off < bytes; off += kGroupTile) {
        const std::size_t tile_len = (bytes - off < kGroupTile) ? (bytes - off) : kGroupTile;
        const std::size_t full_len = (tile_len / 64u) * 64u;
        if (full_len > 0u) {
            avx512_t16_inv_group_strip<true, true>(data_in + 0u,  y_out, dxor_out, kT16DataTw[0], off, full_len, static_cast<__mmask64>(~0ULL));
            avx512_t16_inv_group_strip<true, false>(data_in + 16u, y_out, dxor_out, kT16DataTw[1], off, full_len, static_cast<__mmask64>(~0ULL));
            avx512_t16_inv_group_strip<true, false>(data_in + 32u, y_out, dxor_out, kT16DataTw[2], off, full_len, static_cast<__mmask64>(~0ULL));
            avx512_t16_inv_group_strip<true, false>(data_in + 48u, y_out, dxor_out, kT16DataTw[3], off, full_len, static_cast<__mmask64>(~0ULL));
            avx512_t16_fwd_strip<true>(y_out, dx_ro, xor_diag_into_y, off, full_len, static_cast<__mmask64>(~0ULL));
        }
        if (full_len < tile_len) {
            const std::size_t rem = tile_len - full_len;
            const std::size_t toff = off + full_len;
            const __mmask64 m = avx512_tail_mask(rem);
            avx512_t16_inv_group_strip<false, true>(data_in + 0u,  y_out, dxor_out, kT16DataTw[0], toff, 64u, m);
            avx512_t16_inv_group_strip<false, false>(data_in + 16u, y_out, dxor_out, kT16DataTw[1], toff, 64u, m);
            avx512_t16_inv_group_strip<false, false>(data_in + 32u, y_out, dxor_out, kT16DataTw[2], toff, 64u, m);
            avx512_t16_inv_group_strip<false, false>(data_in + 48u, y_out, dxor_out, kT16DataTw[3], toff, 64u, m);
            avx512_t16_fwd_strip<false>(y_out, dx_ro, xor_diag_into_y, toff, 64u, m);
        }
    }
}


LYNX_NOINLINE void e16_mul_gamma_aos_avx512(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m128i lo128  = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[kE16PolyC0]));
    const __m128i hi128  = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[kE16PolyC0]));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m128i sb0_1  = _mm_setr_epi8(15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i sb13_1 = _mm_setr_epi8(-1, 15, -1, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m512i lo512  = _mm512_broadcast_i32x4(lo128);
    const __m512i hi512  = _mm512_broadcast_i32x4(hi128);
    const __m512i m0f512 = _mm512_set1_epi8(0x0F);
    const __m512i sb0_5  = _mm512_broadcast_i32x4(sb0_1);
    const __m512i sb13_5 = _mm512_broadcast_i32x4(sb13_1);
    std::size_t off = 0u;
    for (; off + 64u <= bytes; off += 64u) {
        const __m512i a   = _mm512_loadu_si512(src + off);
        const __m512i p06 = avx512_gf8_mul_vec512(a, lo512, hi512, m0f512);
        const __m512i t0  = _mm512_shuffle_epi8(p06, sb0_5);
        const __m512i t13 = _mm512_shuffle_epi8(a,   sb13_5);
        const __m512i s   = _mm512_bslli_epi128(a, 1);
        const __m512i o   = _mm512_xor_si512(_mm512_ternarylogic_epi32(a, s, t0, 0x96), t13);
        _mm512_storeu_si512(dst + off, o);
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i a   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        const __m128i al  = _mm_and_si128(a, m0f128);
        const __m128i ah  = _mm_and_si128(_mm_srli_epi16(a, 4), m0f128);
        const __m128i p06 = _mm_xor_si128(_mm_shuffle_epi8(lo128, al), _mm_shuffle_epi8(hi128, ah));
        const __m128i t0  = _mm_shuffle_epi8(p06, sb0_1);
        const __m128i t13 = _mm_shuffle_epi8(a,   sb13_1);
        const __m128i s   = _mm_bslli_si128(a, 1);
        const __m128i o   = _mm_xor_si128(_mm_ternarylogic_epi32(a, s, t0, 0x96), t13);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), o);
    }
}

LYNX_NOINLINE void e16_mul_gamma_inv_aos_avx512(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m128i lo128  = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[kE16Inv07]));
    const __m128i hi128  = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[kE16Inv07]));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m128i sh128  = _mm_setr_epi8(0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i lo512  = _mm512_broadcast_i32x4(lo128);
    const __m512i hi512  = _mm512_broadcast_i32x4(hi128);
    const __m512i m0f512 = _mm512_set1_epi8(0x0F);
    const __m512i sh512  = _mm512_broadcast_i32x4(sh128);
    std::size_t off = 0u;
    for (; off + 64u <= bytes; off += 64u) {
        const __m512i a  = _mm512_loadu_si512(src + off);
        const __m512i x1 = _mm512_xor_si512(a,  _mm512_bsrli_epi128(a,  8));
        const __m512i x2 = _mm512_xor_si512(x1, _mm512_bsrli_epi128(x1, 4));
        const __m512i x3 = _mm512_xor_si512(x2, _mm512_bsrli_epi128(x2, 2));
        const __m512i x4 = _mm512_xor_si512(x3, _mm512_bsrli_epi128(x3, 1));
        const __m512i S  = _mm512_bsrli_epi128(x4, 1);
        const __m512i pd = avx512_gf8_mul_vec512(x4, lo512, hi512, m0f512);
        const __m512i bv = _mm512_shuffle_epi8(pd, sh512);
        _mm512_storeu_si512(dst + off, _mm512_xor_si512(S, bv));
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        const __m128i x1 = _mm_xor_si128(a,  _mm_bsrli_si128(a,  8));
        const __m128i x2 = _mm_xor_si128(x1, _mm_bsrli_si128(x1, 4));
        const __m128i x3 = _mm_xor_si128(x2, _mm_bsrli_si128(x2, 2));
        const __m128i x4 = _mm_xor_si128(x3, _mm_bsrli_si128(x3, 1));
        const __m128i S  = _mm_bsrli_si128(x4, 1);
        const __m128i xl = _mm_and_si128(x4, m0f128);
        const __m128i xh = _mm_and_si128(_mm_srli_epi16(x4, 4), m0f128);
        const __m128i pd = _mm_xor_si128(_mm_shuffle_epi8(lo128, xl), _mm_shuffle_epi8(hi128, xh));
        const __m128i bv = _mm_shuffle_epi8(pd, sh128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(S, bv));
    }
}

LYNX_NOINLINE void e16_coupled_pair_inv_shift_aos_avx512(
    const uint8_t* a_src, const uint8_t* b_src,
    const uint8_t* dx_src, const uint8_t* dy_src,
    uint8_t* out_x, uint8_t* out_y, std::size_t bytes) noexcept {
    const __m128i lo128  = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[kE16Inv06]));
    const __m128i hi128  = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[kE16Inv06]));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m128i sh128  = _mm_setr_epi8(0, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0);
    const __m512i lo512  = _mm512_broadcast_i32x4(lo128);
    const __m512i hi512  = _mm512_broadcast_i32x4(hi128);
    const __m512i m0f512 = _mm512_set1_epi8(0x0F);
    const __m512i sh512  = _mm512_broadcast_i32x4(sh128);
    const bool has_diag  = (dx_src != nullptr && dy_src != nullptr);
    std::size_t off = 0u;
    if (has_diag) {
        for (; off + 64u <= bytes; off += 64u) {
            const __m512i a  = _mm512_loadu_si512(a_src + off);
            const __m512i ab = _mm512_xor_si512(a, _mm512_loadu_si512(b_src + off));
            const __m512i s  = _mm512_xor_si512(_mm512_bsrli_epi128(ab, 1),
                                   _mm512_shuffle_epi8(avx512_gf8_mul_vec512(ab, lo512, hi512, m0f512), sh512));
            const __m512i as = _mm512_xor_si512(a, s);
            const __m512i x  = _mm512_xor_si512(_mm512_bsrli_epi128(as, 1),
                                   _mm512_shuffle_epi8(avx512_gf8_mul_vec512(as, lo512, hi512, m0f512), sh512));
            _mm512_storeu_si512(out_x + off, _mm512_xor_si512(_mm512_loadu_si512(dx_src + off), x));
            _mm512_storeu_si512(out_y + off, _mm512_ternarylogic_epi64(_mm512_loadu_si512(dy_src + off), x, s, 0x96));
        }
    } else {
        for (; off + 64u <= bytes; off += 64u) {
            const __m512i a  = _mm512_loadu_si512(a_src + off);
            const __m512i ab = _mm512_xor_si512(a, _mm512_loadu_si512(b_src + off));
            const __m512i s  = _mm512_xor_si512(_mm512_bsrli_epi128(ab, 1),
                                   _mm512_shuffle_epi8(avx512_gf8_mul_vec512(ab, lo512, hi512, m0f512), sh512));
            const __m512i as = _mm512_xor_si512(a, s);
            const __m512i x  = _mm512_xor_si512(_mm512_bsrli_epi128(as, 1),
                                   _mm512_shuffle_epi8(avx512_gf8_mul_vec512(as, lo512, hi512, m0f512), sh512));
            _mm512_storeu_si512(out_x + off, x);
            _mm512_storeu_si512(out_y + off, _mm512_xor_si512(x, s));
        }
    }
    for (; off + 16u <= bytes; off += 16u) {
        auto z128 = [&](__m128i v) noexcept {
            const __m128i pd = _mm_xor_si128(_mm_shuffle_epi8(lo128, _mm_and_si128(v, m0f128)),
                                             _mm_shuffle_epi8(hi128, _mm_and_si128(_mm_srli_epi16(v, 4), m0f128)));
            return _mm_xor_si128(_mm_bsrli_si128(v, 1), _mm_shuffle_epi8(pd, sh128));
        };
        const __m128i a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_src + off));
        const __m128i s  = z128(_mm_xor_si128(a, _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_src + off))));
        const __m128i x  = z128(_mm_xor_si128(a, s));
        const __m128i ox = has_diag ? _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dx_src + off)), x) : x;
        const __m128i oy = has_diag ? _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dy_src + off)), _mm_xor_si128(x, s)) : _mm_xor_si128(x, s);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_x + off), ox);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_y + off), oy);
    }
}

LYNX_NOINLINE void e16_mul_z_inv_aos_avx512(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m128i lo128  = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[kE16Inv06]));
    const __m128i hi128  = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[kE16Inv06]));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m128i sh128  = _mm_setr_epi8(0, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0);
    const __m512i lo512  = _mm512_broadcast_i32x4(lo128);
    const __m512i hi512  = _mm512_broadcast_i32x4(hi128);
    const __m512i m0f512 = _mm512_set1_epi8(0x0F);
    const __m512i sh512  = _mm512_broadcast_i32x4(sh128);
    std::size_t off = 0u;
    for (; off + 64u <= bytes; off += 64u) {
        const __m512i a  = _mm512_loadu_si512(src + off);
        const __m512i pd = avx512_gf8_mul_vec512(a, lo512, hi512, m0f512);
        const __m512i bv = _mm512_shuffle_epi8(pd, sh512);
        const __m512i s  = _mm512_bsrli_epi128(a, 1);
        _mm512_storeu_si512(dst + off, _mm512_xor_si512(s, bv));
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        const __m128i al = _mm_and_si128(a, m0f128);
        const __m128i ah = _mm_and_si128(_mm_srli_epi16(a, 4), m0f128);
        const __m128i pd = _mm_xor_si128(_mm_shuffle_epi8(lo128, al), _mm_shuffle_epi8(hi128, ah));
        const __m128i bv = _mm_shuffle_epi8(pd, sh128);
        const __m128i s  = _mm_bsrli_si128(a, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(s, bv));
    }
}





namespace {

template <std::size_t Cols, bool AccLoc, bool AccGlob>
LYNX_NOINLINE void avx512_gf8_lrc_r2_fused_chunk(
    const uint8_t* const* d_in,
    const uint8_t*        r0_c,
    const uint8_t*        r1_c,
    uint8_t*              l_out,
    uint8_t*              g0_out,
    uint8_t*              g1_out,
    std::size_t           off,
    std::size_t           vec_end) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i l00 = avx512_load_lo512(r0_c[0]), h00 = avx512_load_hi512(r0_c[0]);
    const __m512i l10 = avx512_load_lo512(r1_c[0]), h10 = avx512_load_hi512(r1_c[0]);
    const __m512i l01 = (Cols > 1u) ? avx512_load_lo512(r0_c[1]) : l00;
    const __m512i h01 = (Cols > 1u) ? avx512_load_hi512(r0_c[1]) : h00;
    const __m512i l11 = (Cols > 1u) ? avx512_load_lo512(r1_c[1]) : l10;
    const __m512i h11 = (Cols > 1u) ? avx512_load_hi512(r1_c[1]) : h10;
    const __m512i l02 = (Cols > 2u) ? avx512_load_lo512(r0_c[2]) : l00;
    const __m512i h02 = (Cols > 2u) ? avx512_load_hi512(r0_c[2]) : h00;
    const __m512i l12 = (Cols > 2u) ? avx512_load_lo512(r1_c[2]) : l10;
    const __m512i h12 = (Cols > 2u) ? avx512_load_hi512(r1_c[2]) : h10;

    const uint8_t* const s0 = d_in[0] + off;
    const uint8_t* const s1 = (Cols > 1u) ? (d_in[1] + off) : s0;
    const uint8_t* const s2 = (Cols > 2u) ? (d_in[2] + off) : s0;
    uint8_t* const lo = l_out + off;
    uint8_t* const g0 = g0_out + off;
    uint8_t* const g1 = g1_out + off;

    for (std::size_t i = 0u; i < vec_end; i += 64u) {
        const __m512i x0  = _mm512_loadu_si512(s0 + i);
        const __m512i xl0 = _mm512_and_si512(x0, mask_0f);
        const __m512i xh0 = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
        __m512i loc = AccLoc ? _mm512_xor_si512(_mm512_loadu_si512(lo + i), x0) : x0;
        __m512i a0  = AccGlob ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(g0 + i), xl0, xh0, l00, h00)
                              : avx512_gf8_mul_nib512(xl0, xh0, l00, h00);
        __m512i a1  = AccGlob ? avx512_gf8_muladd_nib512(_mm512_loadu_si512(g1 + i), xl0, xh0, l10, h10)
                              : avx512_gf8_mul_nib512(xl0, xh0, l10, h10);
        if constexpr (Cols > 1u) {
            const __m512i x1  = _mm512_loadu_si512(s1 + i);
            const __m512i xl1 = _mm512_and_si512(x1, mask_0f);
            const __m512i xh1 = _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f);
            if constexpr (Cols > 2u) {
                const __m512i x2  = _mm512_loadu_si512(s2 + i);
                const __m512i xl2 = _mm512_and_si512(x2, mask_0f);
                const __m512i xh2 = _mm512_and_si512(_mm512_srli_epi16(x2, 4), mask_0f);
                loc = _mm512_ternarylogic_epi32(loc, x1, x2, 0x96);
                a0  = avx512_gf8_muladd_nib512(avx512_gf8_muladd_nib512(a0, xl1, xh1, l01, h01), xl2, xh2, l02, h02);
                a1  = avx512_gf8_muladd_nib512(avx512_gf8_muladd_nib512(a1, xl1, xh1, l11, h11), xl2, xh2, l12, h12);
            } else {
                loc = _mm512_xor_si512(loc, x1);
                a0  = avx512_gf8_muladd_nib512(a0, xl1, xh1, l01, h01);
                a1  = avx512_gf8_muladd_nib512(a1, xl1, xh1, l11, h11);
            }
        }
        _mm512_storeu_si512(lo + i, loc);
        _mm512_storeu_si512(g0 + i, a0);
        _mm512_storeu_si512(g1 + i, a1);
    }
}

} // namespace

namespace {

template <unsigned Rows>
LYNX_NOINLINE void lrc_fused16_avx512(
    const uint8_t* tables, std::size_t groups, const uint32_t* sizes,
    const uint8_t* const* data, uint8_t* const* local, uint8_t* const* global,
    std::size_t bytes) noexcept {
    using V = __m512i;
    const V zero = _mm512_setzero_si512();
    const V deint = avx512_deint_mask512();
    const V mask = _mm512_set1_epi8(15);
    const auto mul = [mask](V x, const uint8_t* m) noexcept {
        const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m));
        const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m + 16u));
        return avx512_gf8_mul_vec512(x, _mm512_broadcast_i32x4(a), _mm512_broadcast_i32x4(b), mask);
    };
    for (std::size_t i = 0; i < bytes; i += 128u) {
        V lo0 = zero, hi0 = zero, lo1 = zero, hi1 = zero;
        V lo2 = zero, hi2 = zero, lo3 = zero, hi3 = zero;
        std::size_t c = 0;
        for (std::size_t g = 0; g < groups; ++g) {
            V a = zero, b = zero;
            const auto end = c + sizes[g];
            for (; c < end; ++c) {
                if (bytes - i >= 384u) {
                    _mm_prefetch(reinterpret_cast<const char*>(data[c] + i + 256u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(data[c] + i + 320u), _MM_HINT_T0);
                }
                const auto* ptr = reinterpret_cast<const V*>(data[c] + i);
                const V u = _mm512_loadu_si512(ptr);
                const V v = _mm512_loadu_si512(ptr + 1);
                a = _mm512_xor_si512(a, u);
                b = _mm512_xor_si512(b, v);
                const V t = _mm512_shuffle_epi8(u, deint);
                const V w = _mm512_shuffle_epi8(v, deint);
                const V x = _mm512_unpacklo_epi64(t, w);
                const V y = _mm512_unpackhi_epi64(t, w);
                const V xy = _mm512_xor_si512(x, y);
                const auto add = [&](V& lo, V& hi, unsigned r) noexcept {
                    const auto* m = tables + 96u * (c * Rows + r);
                    const V p = mul(x, m);
                    lo = _mm512_ternarylogic_epi32(lo, p, mul(y, m + 32u), 0x96);
                    hi = _mm512_ternarylogic_epi32(hi, p, mul(xy, m + 64u), 0x96);
                };
                add(lo0, hi0, 0u);
                add(lo1, hi1, 1u);
                add(lo2, hi2, 2u);
                if constexpr (Rows == 4u) add(lo3, hi3, 3u);
            }
            _mm512_storeu_si512(reinterpret_cast<V*>(local[g] + i), a);
            _mm512_storeu_si512(reinterpret_cast<V*>(local[g] + i + 64u), b);
        }
        const auto store = [&](unsigned r, V lo, V hi) noexcept {
            _mm512_storeu_si512(reinterpret_cast<V*>(global[r] + i), _mm512_unpacklo_epi8(lo, hi));
            _mm512_storeu_si512(reinterpret_cast<V*>(global[r] + i + 64u), _mm512_unpackhi_epi8(lo, hi));
        };
        store(0u, lo0, hi0);
        store(1u, lo1, hi1);
        store(2u, lo2, hi2);
        if constexpr (Rows == 4u) store(3u, lo3, hi3);
    }
}

} // namespace

LYNX_NOINLINE void gf16_lrc_fused_encode_avx512(
    const uint16_t* matrix, std::size_t rows, std::size_t groups, const uint32_t* sizes,
    const uint8_t* const* data, uint8_t* const* local, uint8_t* const* global,
    std::size_t bytes, uint8_t* scratch) noexcept {
    std::size_t cols = 0u;
    for (std::size_t g = 0; g < groups; ++g) cols += sizes[g];
    pack_lrc_gf16_tables(matrix, rows, cols, scratch);
    if (rows == 4u) lrc_fused16_avx512<4u>(scratch, groups, sizes, data, local, global, bytes);
    else lrc_fused16_avx512<3u>(scratch, groups, sizes, data, local, global, bytes);
}

LYNX_NOINLINE void gf8_lrc_fused_encode_avx512(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           num_groups,
    const uint32_t*       group_sizes,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t* const*       global_out,
    std::size_t           bytes,
    bool                  accumulate_globals) noexcept {
    if (bytes == 0u || rows > 4u) {
        return;
    }
    std::size_t total_k = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (std::size_t g = 0u; g < num_groups; ++g) {
        total_k += group_sizes[g];
    }
    if (total_k == 0u) {
        for (std::size_t g = 0u; g < num_groups; ++g) {
            std::memset(local_out[g], 0, bytes);
        }
        if (!accumulate_globals) {
            for (std::size_t r = 0u; r < rows; ++r) {
                std::memset(global_out[r], 0, bytes);
            }
        }
        return;
    }
    std::size_t start_off = 0u;
    if (rows == 2u && bytes >= 8192u && bytes <= 65536u) {
        const std::size_t vec_all = bytes & ~std::size_t(63u);
        if (vec_all > 0u) {
            constexpr std::size_t kL1Strip = 16384u;
            for (std::size_t off = 0u; off < vec_all; off += kL1Strip) {
                const std::size_t tlen = (vec_all - off > kL1Strip) ? kL1Strip : (vec_all - off);
                std::size_t col = 0u;
                bool acc_g = accumulate_globals;
                for (std::size_t g = 0u; g < num_groups; ++g) {
                    const std::size_t sz = group_sizes[g];
                    if (sz == 0u) {
                        std::memset(local_out[g] + off, 0, tlen);
                        continue;
                    }
                    bool acc_l = false;
                    std::size_t s = 0u;
                    while (s < sz) {
                        const std::size_t cb = (sz - s >= 3u) ? 3u : (sz - s);
                        const uint8_t* const* d_sub = data_in + col + s;
                        const uint8_t* const r0_c   = matrix + col + s;
                        const uint8_t* const r1_c   = matrix + total_k + col + s;
                        if (cb == 3u) {
                            if (acc_l)      avx512_gf8_lrc_r2_fused_chunk<3u, true, true>(d_sub, r0_c, r1_c, local_out[g], global_out[0], global_out[1], off, tlen);
                            else if (acc_g) avx512_gf8_lrc_r2_fused_chunk<3u, false, true>(d_sub, r0_c, r1_c, local_out[g], global_out[0], global_out[1], off, tlen);
                            else            avx512_gf8_lrc_r2_fused_chunk<3u, false, false>(d_sub, r0_c, r1_c, local_out[g], global_out[0], global_out[1], off, tlen);
                        } else if (cb == 2u) {
                            if (acc_l)      avx512_gf8_lrc_r2_fused_chunk<2u, true, true>(d_sub, r0_c, r1_c, local_out[g], global_out[0], global_out[1], off, tlen);
                            else if (acc_g) avx512_gf8_lrc_r2_fused_chunk<2u, false, true>(d_sub, r0_c, r1_c, local_out[g], global_out[0], global_out[1], off, tlen);
                            else            avx512_gf8_lrc_r2_fused_chunk<2u, false, false>(d_sub, r0_c, r1_c, local_out[g], global_out[0], global_out[1], off, tlen);
                        } else {
                            if (acc_l)      avx512_gf8_lrc_r2_fused_chunk<1u, true, true>(d_sub, r0_c, r1_c, local_out[g], global_out[0], global_out[1], off, tlen);
                            else if (acc_g) avx512_gf8_lrc_r2_fused_chunk<1u, false, true>(d_sub, r0_c, r1_c, local_out[g], global_out[0], global_out[1], off, tlen);
                            else            avx512_gf8_lrc_r2_fused_chunk<1u, false, false>(d_sub, r0_c, r1_c, local_out[g], global_out[0], global_out[1], off, tlen);
                        }
                        acc_l = true;
                        acc_g = true;
                        s += cb;
                    }
                    col += sz;
                }
            }
            if (vec_all == bytes) {
                return;
            }
            start_off = vec_all;
        }
    }
    constexpr std::size_t kStrip = 4096u;
    for (std::size_t strip_off = start_off; strip_off < bytes; strip_off += kStrip) {
        const std::size_t len = (bytes - strip_off > kStrip) ? kStrip : (bytes - strip_off);
        uint8_t* g_outs[4] = {
            (rows >= 1u) ? (global_out[0] + strip_off) : nullptr,
            (rows >= 2u) ? (global_out[1] + strip_off) : nullptr,
            (rows >= 3u) ? (global_out[2] + strip_off) : nullptr,
            (rows >= 4u) ? (global_out[3] + strip_off) : nullptr,
        };
        std::size_t col = 0u;
        bool acc_glob = accumulate_globals;
        for (std::size_t g = 0u; g < num_groups; ++g) {
            const std::size_t sz = group_sizes[g];
            if (sz == 0u) {
                std::memset(local_out[g] + strip_off, 0, len);
                continue;
            }
            for (std::size_t s = 0u; s < sz; s += 16u) {
                const std::size_t cb = (sz - s > 16u) ? 16u : (sz - s);
                const uint8_t* g_srcs[16];
                uint8_t g_mat[4 * 16];
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
                for (std::size_t c = 0u; c < cb; ++c) {
                    g_srcs[c] = data_in[col + c] + strip_off;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
                    for (std::size_t r = 0u; r < rows; ++r) {
                        g_mat[r * cb + c] = matrix[r * total_k + col + c];
                    }
                }
                xor_multi_region_avx512(local_out[g] + strip_off, g_srcs, cb, len, s > 0u);
                if (rows > 0u) {
                    gf8_matvec_avx512(g_mat, rows, cb, g_srcs, g_outs, len, acc_glob);
                }
                col += cb;
                acc_glob = true;
            }
        }
    }
}


namespace {

#define LYNX_T4_UNZIP8(a, b)  do { const __m512i t_ = (a); (a) = _mm512_unpacklo_epi8(t_, (b));  (b) = _mm512_unpackhi_epi8(t_, (b));  } while (0)
#define LYNX_T4_UNZIP16(a, b) do { const __m512i t_ = (a); (a) = _mm512_unpacklo_epi16(t_, (b)); (b) = _mm512_unpackhi_epi16(t_, (b)); } while (0)
#define LYNX_T4_UNZIP32(a, b) do { const __m512i t_ = (a); (a) = _mm512_unpacklo_epi32(t_, (b)); (b) = _mm512_unpackhi_epi32(t_, (b)); } while (0)
#define LYNX_T4_UNZIP64(a, b) do { const __m512i t_ = (a); (a) = _mm512_unpacklo_epi64(t_, (b)); (b) = _mm512_unpackhi_epi64(t_, (b)); } while (0)
#define LYNX_T4_STAGE_ALL() do { \
    LYNX_T4_UNZIP8(x0,x1);   LYNX_T4_UNZIP8(x2,x3);   LYNX_T4_UNZIP8(x4,x5);   LYNX_T4_UNZIP8(x6,x7); \
    LYNX_T4_UNZIP8(x8,x9);   LYNX_T4_UNZIP8(x10,x11); LYNX_T4_UNZIP8(x12,x13); LYNX_T4_UNZIP8(x14,x15); \
    LYNX_T4_UNZIP16(x0,x2);  LYNX_T4_UNZIP16(x1,x3);  LYNX_T4_UNZIP16(x4,x6);  LYNX_T4_UNZIP16(x5,x7); \
    LYNX_T4_UNZIP16(x8,x10); LYNX_T4_UNZIP16(x9,x11); LYNX_T4_UNZIP16(x12,x14);LYNX_T4_UNZIP16(x13,x15); \
    LYNX_T4_UNZIP32(x0,x4);  LYNX_T4_UNZIP32(x1,x5);  LYNX_T4_UNZIP32(x2,x6);  LYNX_T4_UNZIP32(x3,x7); \
    LYNX_T4_UNZIP32(x8,x12); LYNX_T4_UNZIP32(x9,x13); LYNX_T4_UNZIP32(x10,x14);LYNX_T4_UNZIP32(x11,x15); \
    LYNX_T4_UNZIP64(x0,x8);  LYNX_T4_UNZIP64(x1,x9);  LYNX_T4_UNZIP64(x2,x10); LYNX_T4_UNZIP64(x3,x11); \
    LYNX_T4_UNZIP64(x4,x12); LYNX_T4_UNZIP64(x5,x13); LYNX_T4_UNZIP64(x6,x14); LYNX_T4_UNZIP64(x7,x15); \
} while (0)

LYNX_NOINLINE void avx512_wire64_transpose_in(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
    __m512i x0  = _mm512_loadu_si512(src +  0 * 64), x1  = _mm512_loadu_si512(src +  1 * 64);
    __m512i x2  = _mm512_loadu_si512(src +  2 * 64), x3  = _mm512_loadu_si512(src +  3 * 64);
    __m512i x4  = _mm512_loadu_si512(src +  4 * 64), x5  = _mm512_loadu_si512(src +  5 * 64);
    __m512i x6  = _mm512_loadu_si512(src +  6 * 64), x7  = _mm512_loadu_si512(src +  7 * 64);
    __m512i x8  = _mm512_loadu_si512(src +  8 * 64), x9  = _mm512_loadu_si512(src +  9 * 64);
    __m512i x10 = _mm512_loadu_si512(src + 10 * 64), x11 = _mm512_loadu_si512(src + 11 * 64);
    __m512i x12 = _mm512_loadu_si512(src + 12 * 64), x13 = _mm512_loadu_si512(src + 13 * 64);
    __m512i x14 = _mm512_loadu_si512(src + 14 * 64), x15 = _mm512_loadu_si512(src + 15 * 64);
    LYNX_T4_STAGE_ALL();
    x0 = _mm512_xor_si512(x0, x8);  x1 = _mm512_xor_si512(x1, x9);  x2 = _mm512_xor_si512(x2, x10); x3 = _mm512_xor_si512(x3, x11);
    x4 = _mm512_xor_si512(x4, x12); x5 = _mm512_xor_si512(x5, x13); x6 = _mm512_xor_si512(x6, x14); x7 = _mm512_xor_si512(x7, x15);
    x0 = _mm512_xor_si512(x0, x4);  x1 = _mm512_xor_si512(x1, x5);  x2 = _mm512_xor_si512(x2, x6);  x3 = _mm512_xor_si512(x3, x7);
    x8 = _mm512_xor_si512(x8, x12); x9 = _mm512_xor_si512(x9, x13); x10= _mm512_xor_si512(x10,x14); x11= _mm512_xor_si512(x11,x15);
    x0 = _mm512_xor_si512(x0, x2);  x1 = _mm512_xor_si512(x1, x3);  x4 = _mm512_xor_si512(x4, x6);  x5 = _mm512_xor_si512(x5, x7);
    x8 = _mm512_xor_si512(x8, x10); x9 = _mm512_xor_si512(x9, x11); x12= _mm512_xor_si512(x12,x14); x13= _mm512_xor_si512(x13,x15);
    x0 = _mm512_xor_si512(x0, x1);  x2 = _mm512_xor_si512(x2, x3);  x4 = _mm512_xor_si512(x4, x5);  x6 = _mm512_xor_si512(x6, x7);
    x8 = _mm512_xor_si512(x8, x9);  x10= _mm512_xor_si512(x10,x11); x12= _mm512_xor_si512(x12,x13); x14= _mm512_xor_si512(x14,x15);
    _mm512_storeu_si512(dst +  0 * pitch, x0);  _mm512_storeu_si512(dst +  1 * pitch, x8);
    _mm512_storeu_si512(dst +  2 * pitch, x4);  _mm512_storeu_si512(dst +  3 * pitch, x12);
    _mm512_storeu_si512(dst +  4 * pitch, x2);  _mm512_storeu_si512(dst +  5 * pitch, x10);
    _mm512_storeu_si512(dst +  6 * pitch, x6);  _mm512_storeu_si512(dst +  7 * pitch, x14);
    _mm512_storeu_si512(dst +  8 * pitch, x1);  _mm512_storeu_si512(dst +  9 * pitch, x9);
    _mm512_storeu_si512(dst + 10 * pitch, x5);  _mm512_storeu_si512(dst + 11 * pitch, x13);
    _mm512_storeu_si512(dst + 12 * pitch, x3);  _mm512_storeu_si512(dst + 13 * pitch, x11);
    _mm512_storeu_si512(dst + 14 * pitch, x7);  _mm512_storeu_si512(dst + 15 * pitch, x15);
}

LYNX_NOINLINE void avx512_wire64_transpose_out(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
    __m512i x0  = _mm512_loadu_si512(src +  0 * pitch), x1  = _mm512_loadu_si512(src +  1 * pitch);
    __m512i x2  = _mm512_loadu_si512(src +  2 * pitch), x3  = _mm512_loadu_si512(src +  3 * pitch);
    __m512i x4  = _mm512_loadu_si512(src +  4 * pitch), x5  = _mm512_loadu_si512(src +  5 * pitch);
    __m512i x6  = _mm512_loadu_si512(src +  6 * pitch), x7  = _mm512_loadu_si512(src +  7 * pitch);
    __m512i x8  = _mm512_loadu_si512(src +  8 * pitch), x9  = _mm512_loadu_si512(src +  9 * pitch);
    __m512i x10 = _mm512_loadu_si512(src + 10 * pitch), x11 = _mm512_loadu_si512(src + 11 * pitch);
    __m512i x12 = _mm512_loadu_si512(src + 12 * pitch), x13 = _mm512_loadu_si512(src + 13 * pitch);
    __m512i x14 = _mm512_loadu_si512(src + 14 * pitch), x15 = _mm512_loadu_si512(src + 15 * pitch);
    x0 = _mm512_xor_si512(x0, x1);  x2 = _mm512_xor_si512(x2, x3);  x4 = _mm512_xor_si512(x4, x5);  x6 = _mm512_xor_si512(x6, x7);
    x8 = _mm512_xor_si512(x8, x9);  x10= _mm512_xor_si512(x10,x11); x12= _mm512_xor_si512(x12,x13); x14= _mm512_xor_si512(x14,x15);
    x0 = _mm512_xor_si512(x0, x2);  x1 = _mm512_xor_si512(x1, x3);  x4 = _mm512_xor_si512(x4, x6);  x5 = _mm512_xor_si512(x5, x7);
    x8 = _mm512_xor_si512(x8, x10); x9 = _mm512_xor_si512(x9, x11); x12= _mm512_xor_si512(x12,x14); x13= _mm512_xor_si512(x13,x15);
    x0 = _mm512_xor_si512(x0, x4);  x1 = _mm512_xor_si512(x1, x5);  x2 = _mm512_xor_si512(x2, x6);  x3 = _mm512_xor_si512(x3, x7);
    x8 = _mm512_xor_si512(x8, x12); x9 = _mm512_xor_si512(x9, x13); x10= _mm512_xor_si512(x10,x14); x11= _mm512_xor_si512(x11,x15);
    x0 = _mm512_xor_si512(x0, x8);  x1 = _mm512_xor_si512(x1, x9);  x2 = _mm512_xor_si512(x2, x10); x3 = _mm512_xor_si512(x3, x11);
    x4 = _mm512_xor_si512(x4, x12); x5 = _mm512_xor_si512(x5, x13); x6 = _mm512_xor_si512(x6, x14); x7 = _mm512_xor_si512(x7, x15);
    LYNX_T4_STAGE_ALL();
    _mm512_storeu_si512(dst +  0 * 64, x0);  _mm512_storeu_si512(dst +  1 * 64, x8);
    _mm512_storeu_si512(dst +  2 * 64, x4);  _mm512_storeu_si512(dst +  3 * 64, x12);
    _mm512_storeu_si512(dst +  4 * 64, x2);  _mm512_storeu_si512(dst +  5 * 64, x10);
    _mm512_storeu_si512(dst +  6 * 64, x6);  _mm512_storeu_si512(dst +  7 * 64, x14);
    _mm512_storeu_si512(dst +  8 * 64, x1);  _mm512_storeu_si512(dst +  9 * 64, x9);
    _mm512_storeu_si512(dst + 10 * 64, x5);  _mm512_storeu_si512(dst + 11 * 64, x13);
    _mm512_storeu_si512(dst + 12 * 64, x3);  _mm512_storeu_si512(dst + 13 * 64, x11);
    _mm512_storeu_si512(dst + 14 * 64, x7);  _mm512_storeu_si512(dst + 15 * 64, x15);
}

#undef LYNX_T4_STAGE_ALL
#undef LYNX_T4_UNZIP64
#undef LYNX_T4_UNZIP32
#undef LYNX_T4_UNZIP16
#undef LYNX_T4_UNZIP8

inline void avx512_wire16_xmm_transpose_in(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
    static constexpr uint8_t kRev4[16] = {0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15};
    __m128i x[16];
    for (int j = 0; j < 16; ++j) x[j] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + j * 16));
    for (int b = 0; b < 16; b += 2) { __m128i a = x[b]; x[b] = _mm_unpacklo_epi8(a, x[b+1]); x[b+1] = _mm_unpackhi_epi8(a, x[b+1]); }
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) { __m128i a = x[b+o]; x[b+o] = _mm_unpacklo_epi16(a, x[b+o+2]); x[b+o+2] = _mm_unpackhi_epi16(a, x[b+o+2]); }
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) { __m128i a = x[b+o]; x[b+o] = _mm_unpacklo_epi32(a, x[b+o+4]); x[b+o+4] = _mm_unpackhi_epi32(a, x[b+o+4]); }
    for (int o = 0; o < 8; ++o) { __m128i a = x[o]; x[o] = _mm_unpacklo_epi64(a, x[o+8]); x[o+8] = _mm_unpackhi_epi64(a, x[o+8]); }
    for (int o = 0; o < 8; ++o) x[o] = _mm_xor_si128(x[o], x[o+8]);
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) x[b+o] = _mm_xor_si128(x[b+o], x[b+o+4]);
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) x[b+o] = _mm_xor_si128(x[b+o], x[b+o+2]);
    for (int b = 0; b < 16; b += 2) x[b] = _mm_xor_si128(x[b], x[b+1]);
    for (int h = 0; h < 16; ++h) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<std::size_t>(h) * pitch), x[kRev4[h]]);
}

inline void avx512_wire16_xmm_transpose_out(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
    static constexpr uint8_t kRev4[16] = {0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15};
    __m128i x[16];
    for (int h = 0; h < 16; ++h) x[h] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<std::size_t>(h) * pitch));
    for (int b = 0; b < 16; b += 2) x[b] = _mm_xor_si128(x[b], x[b+1]);
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) x[b+o] = _mm_xor_si128(x[b+o], x[b+o+2]);
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) x[b+o] = _mm_xor_si128(x[b+o], x[b+o+4]);
    for (int o = 0; o < 8; ++o) x[o] = _mm_xor_si128(x[o], x[o+8]);
    for (int b = 0; b < 16; b += 2) { __m128i a = x[b]; x[b] = _mm_unpacklo_epi8(a, x[b+1]); x[b+1] = _mm_unpackhi_epi8(a, x[b+1]); }
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) { __m128i a = x[b+o]; x[b+o] = _mm_unpacklo_epi16(a, x[b+o+2]); x[b+o+2] = _mm_unpackhi_epi16(a, x[b+o+2]); }
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) { __m128i a = x[b+o]; x[b+o] = _mm_unpacklo_epi32(a, x[b+o+4]); x[b+o+4] = _mm_unpackhi_epi32(a, x[b+o+4]); }
    for (int o = 0; o < 8; ++o) { __m128i a = x[o]; x[o] = _mm_unpacklo_epi64(a, x[o+8]); x[o+8] = _mm_unpackhi_epi64(a, x[o+8]); }
    for (int j = 0; j < 16; ++j) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + j * 16), x[kRev4[j]]);
}

inline __m128i avx512_mul128_c(uint8_t c, __m128i v) noexcept {
    const __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[c]));
    const __m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[c]));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    return _mm_xor_si128(_mm_shuffle_epi8(lo, _mm_and_si128(v, m0f)),
                         _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(v, 4), m0f)));
}

LYNX_NOINLINE void avx512_wire64_step(
    uint32_t       dim,
    const uint8_t* B,
    const uint8_t* x,
    const uint8_t* rhs,
    uint8_t*       out,
    const uint8_t* extra) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const uint32_t dim_c4 = dim & ~3u;
    const uint32_t dim_r2 = dim & ~1u;
    for (uint32_t j = 0u; j < dim_c4; j += 4u) {
        for (uint32_t i = 0u; i < dim_r2; i += 2u) {
            const std::size_t r0 = static_cast<std::size_t>(i * dim + j) * 64u;
            const std::size_t r1 = static_cast<std::size_t>((i + 1u) * dim + j) * 64u;
            __m512i y00 = rhs ? _mm512_loadu_si512(rhs + r0 + 0 * 64) : _mm512_setzero_si512();
            __m512i y01 = rhs ? _mm512_loadu_si512(rhs + r0 + 1 * 64) : _mm512_setzero_si512();
            __m512i y02 = rhs ? _mm512_loadu_si512(rhs + r0 + 2 * 64) : _mm512_setzero_si512();
            __m512i y03 = rhs ? _mm512_loadu_si512(rhs + r0 + 3 * 64) : _mm512_setzero_si512();
            __m512i y10 = rhs ? _mm512_loadu_si512(rhs + r1 + 0 * 64) : _mm512_setzero_si512();
            __m512i y11 = rhs ? _mm512_loadu_si512(rhs + r1 + 1 * 64) : _mm512_setzero_si512();
            __m512i y12 = rhs ? _mm512_loadu_si512(rhs + r1 + 2 * 64) : _mm512_setzero_si512();
            __m512i y13 = rhs ? _mm512_loadu_si512(rhs + r1 + 3 * 64) : _mm512_setzero_si512();
            if (extra != nullptr) {
                y00 = _mm512_xor_si512(y00, _mm512_loadu_si512(extra + r0 + 0 * 64));
                y01 = _mm512_xor_si512(y01, _mm512_loadu_si512(extra + r0 + 1 * 64));
                y02 = _mm512_xor_si512(y02, _mm512_loadu_si512(extra + r0 + 2 * 64));
                y03 = _mm512_xor_si512(y03, _mm512_loadu_si512(extra + r0 + 3 * 64));
                y10 = _mm512_xor_si512(y10, _mm512_loadu_si512(extra + r1 + 0 * 64));
                y11 = _mm512_xor_si512(y11, _mm512_loadu_si512(extra + r1 + 1 * 64));
                y12 = _mm512_xor_si512(y12, _mm512_loadu_si512(extra + r1 + 2 * 64));
                y13 = _mm512_xor_si512(y13, _mm512_loadu_si512(extra + r1 + 3 * 64));
            }
            for (uint32_t k = 0u; k < dim; ++k) {
                const uint8_t b0 = B[i * dim + k];
                const uint8_t b1 = B[(i + 1u) * dim + k];
                if ((b0 | b1) == 0u) continue;
                const __m512i x0 = _mm512_loadu_si512(x + static_cast<std::size_t>((j + 0u) * dim + k) * 64u);
                const __m512i x1 = _mm512_loadu_si512(x + static_cast<std::size_t>((j + 1u) * dim + k) * 64u);
                const __m512i x2 = _mm512_loadu_si512(x + static_cast<std::size_t>((j + 2u) * dim + k) * 64u);
                const __m512i x3 = _mm512_loadu_si512(x + static_cast<std::size_t>((j + 3u) * dim + k) * 64u);
                const __m512i x0l = _mm512_and_si512(x0, m0f), x0h = _mm512_and_si512(_mm512_srli_epi16(x0, 4), m0f);
                const __m512i x1l = _mm512_and_si512(x1, m0f), x1h = _mm512_and_si512(_mm512_srli_epi16(x1, 4), m0f);
                const __m512i x2l = _mm512_and_si512(x2, m0f), x2h = _mm512_and_si512(_mm512_srli_epi16(x2, 4), m0f);
                const __m512i x3l = _mm512_and_si512(x3, m0f), x3h = _mm512_and_si512(_mm512_srli_epi16(x3, 4), m0f);
                if (b0 != 0u) {
                    const __m512i lo = avx512_load_lo512(b0), hi = avx512_load_hi512(b0);
                    y00 = _mm512_ternarylogic_epi64(y00, _mm512_shuffle_epi8(lo, x0l), _mm512_shuffle_epi8(hi, x0h), 0x96);
                    y01 = _mm512_ternarylogic_epi64(y01, _mm512_shuffle_epi8(lo, x1l), _mm512_shuffle_epi8(hi, x1h), 0x96);
                    y02 = _mm512_ternarylogic_epi64(y02, _mm512_shuffle_epi8(lo, x2l), _mm512_shuffle_epi8(hi, x2h), 0x96);
                    y03 = _mm512_ternarylogic_epi64(y03, _mm512_shuffle_epi8(lo, x3l), _mm512_shuffle_epi8(hi, x3h), 0x96);
                }
                if (b1 != 0u) {
                    const __m512i lo = avx512_load_lo512(b1), hi = avx512_load_hi512(b1);
                    y10 = _mm512_ternarylogic_epi64(y10, _mm512_shuffle_epi8(lo, x0l), _mm512_shuffle_epi8(hi, x0h), 0x96);
                    y11 = _mm512_ternarylogic_epi64(y11, _mm512_shuffle_epi8(lo, x1l), _mm512_shuffle_epi8(hi, x1h), 0x96);
                    y12 = _mm512_ternarylogic_epi64(y12, _mm512_shuffle_epi8(lo, x2l), _mm512_shuffle_epi8(hi, x2h), 0x96);
                    y13 = _mm512_ternarylogic_epi64(y13, _mm512_shuffle_epi8(lo, x3l), _mm512_shuffle_epi8(hi, x3h), 0x96);
                }
            }
            _mm512_storeu_si512(out + r0 + 0 * 64, y00);
            _mm512_storeu_si512(out + r0 + 1 * 64, y01);
            _mm512_storeu_si512(out + r0 + 2 * 64, y02);
            _mm512_storeu_si512(out + r0 + 3 * 64, y03);
            _mm512_storeu_si512(out + r1 + 0 * 64, y10);
            _mm512_storeu_si512(out + r1 + 1 * 64, y11);
            _mm512_storeu_si512(out + r1 + 2 * 64, y12);
            _mm512_storeu_si512(out + r1 + 3 * 64, y13);
        }
    }
    if (dim_c4 < dim || dim_r2 < dim) {
        for (uint32_t i = 0u; i < dim; ++i) {
            for (uint32_t j = 0u; j < dim; ++j) {
                if (i < dim_r2 && j < dim_c4) continue;
                const std::size_t off = static_cast<std::size_t>(i * dim + j) * 64u;
                __m512i y = rhs ? _mm512_loadu_si512(rhs + off) : _mm512_setzero_si512();
                if (extra != nullptr) y = _mm512_xor_si512(y, _mm512_loadu_si512(extra + off));
                for (uint32_t k = 0u; k < dim; ++k) {
                    const uint8_t bik = B[i * dim + k];
                    if (!bik) continue;
                    const __m512i xk = _mm512_loadu_si512(x + static_cast<std::size_t>(j * dim + k) * 64u);
                    y = _mm512_xor_si512(y, avx512_gf8_mul_vec512(xk, avx512_load_lo512(bik), avx512_load_hi512(bik), m0f));
                }
                _mm512_storeu_si512(out + off, y);
            }
        }
    }
}

LYNX_NOINLINE void avx512_wire64_dense(
    uint32_t       dim2,
    const uint8_t* mat,
    const uint8_t* src,
    uint8_t*       out) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    uint32_t r = 0u;
    for (; r + 8u <= dim2; r += 8u) {
        __m512i y0 = _mm512_setzero_si512(), y1 = _mm512_setzero_si512(), y2 = _mm512_setzero_si512(), y3 = _mm512_setzero_si512();
        __m512i y4 = _mm512_setzero_si512(), y5 = _mm512_setzero_si512(), y6 = _mm512_setzero_si512(), y7 = _mm512_setzero_si512();
        for (uint32_t c = 0u; c < dim2; ++c) {
            const __m512i xv = _mm512_loadu_si512(src + static_cast<std::size_t>(c) * 64u);
            const __m512i xl = _mm512_and_si512(xv, m0f), xh = _mm512_and_si512(_mm512_srli_epi16(xv, 4), m0f);
            const uint8_t m0 = mat[static_cast<std::size_t>(r) * dim2 + c];
            const uint8_t m1 = mat[static_cast<std::size_t>(r + 1u) * dim2 + c];
            const uint8_t m2 = mat[static_cast<std::size_t>(r + 2u) * dim2 + c];
            const uint8_t m3 = mat[static_cast<std::size_t>(r + 3u) * dim2 + c];
            const uint8_t m4 = mat[static_cast<std::size_t>(r + 4u) * dim2 + c];
            const uint8_t m5 = mat[static_cast<std::size_t>(r + 5u) * dim2 + c];
            const uint8_t m6 = mat[static_cast<std::size_t>(r + 6u) * dim2 + c];
            const uint8_t m7 = mat[static_cast<std::size_t>(r + 7u) * dim2 + c];
            if (m0) y0 = _mm512_ternarylogic_epi64(y0, _mm512_shuffle_epi8(avx512_load_lo512(m0), xl), _mm512_shuffle_epi8(avx512_load_hi512(m0), xh), 0x96);
            if (m1) y1 = _mm512_ternarylogic_epi64(y1, _mm512_shuffle_epi8(avx512_load_lo512(m1), xl), _mm512_shuffle_epi8(avx512_load_hi512(m1), xh), 0x96);
            if (m2) y2 = _mm512_ternarylogic_epi64(y2, _mm512_shuffle_epi8(avx512_load_lo512(m2), xl), _mm512_shuffle_epi8(avx512_load_hi512(m2), xh), 0x96);
            if (m3) y3 = _mm512_ternarylogic_epi64(y3, _mm512_shuffle_epi8(avx512_load_lo512(m3), xl), _mm512_shuffle_epi8(avx512_load_hi512(m3), xh), 0x96);
            if (m4) y4 = _mm512_ternarylogic_epi64(y4, _mm512_shuffle_epi8(avx512_load_lo512(m4), xl), _mm512_shuffle_epi8(avx512_load_hi512(m4), xh), 0x96);
            if (m5) y5 = _mm512_ternarylogic_epi64(y5, _mm512_shuffle_epi8(avx512_load_lo512(m5), xl), _mm512_shuffle_epi8(avx512_load_hi512(m5), xh), 0x96);
            if (m6) y6 = _mm512_ternarylogic_epi64(y6, _mm512_shuffle_epi8(avx512_load_lo512(m6), xl), _mm512_shuffle_epi8(avx512_load_hi512(m6), xh), 0x96);
            if (m7) y7 = _mm512_ternarylogic_epi64(y7, _mm512_shuffle_epi8(avx512_load_lo512(m7), xl), _mm512_shuffle_epi8(avx512_load_hi512(m7), xh), 0x96);
        }
        _mm512_storeu_si512(out + static_cast<std::size_t>(r) * 64u, y0);
        _mm512_storeu_si512(out + static_cast<std::size_t>(r + 1u) * 64u, y1);
        _mm512_storeu_si512(out + static_cast<std::size_t>(r + 2u) * 64u, y2);
        _mm512_storeu_si512(out + static_cast<std::size_t>(r + 3u) * 64u, y3);
        _mm512_storeu_si512(out + static_cast<std::size_t>(r + 4u) * 64u, y4);
        _mm512_storeu_si512(out + static_cast<std::size_t>(r + 5u) * 64u, y5);
        _mm512_storeu_si512(out + static_cast<std::size_t>(r + 6u) * 64u, y6);
        _mm512_storeu_si512(out + static_cast<std::size_t>(r + 7u) * 64u, y7);
    }
    for (; r < dim2; ++r) {
        __m512i y0 = _mm512_setzero_si512();
        for (uint32_t c = 0u; c < dim2; ++c) {
            const uint8_t m0 = mat[static_cast<std::size_t>(r) * dim2 + c];
            if (!m0) continue;
            const __m512i xv = _mm512_loadu_si512(src + static_cast<std::size_t>(c) * 64u);
            y0 = _mm512_xor_si512(y0, avx512_gf8_mul_vec512(xv, avx512_load_lo512(m0), avx512_load_hi512(m0), m0f));
        }
        _mm512_storeu_si512(out + static_cast<std::size_t>(r) * 64u, y0);
    }
}

LYNX_NOINLINE void avx512_wire16_step(
    uint32_t       dim,
    const uint8_t* B,
    const uint8_t* x,
    const uint8_t* rhs,
    uint8_t*       out,
    const uint8_t* extra) noexcept {
    for (uint32_t i = 0u; i < dim; ++i) {
        for (uint32_t j = 0u; j < dim; ++j) {
            const std::size_t off = static_cast<std::size_t>(i * dim + j) * 16u;
            __m128i y = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + off)) : _mm_setzero_si128();
            if (extra != nullptr) y = _mm_xor_si128(y, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + off)));
            for (uint32_t k = 0u; k < dim; ++k) {
                const uint8_t bik = B[i * dim + k];
                if (!bik) continue;
                const __m128i xk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + static_cast<std::size_t>(j * dim + k) * 16u));
                y = _mm_xor_si128(y, avx512_mul128_c(bik, xk));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + off), y);
        }
    }
}

LYNX_NOINLINE void avx512_wire16_dense(
    uint32_t       dim2,
    const uint8_t* mat,
    const uint8_t* src,
    uint8_t*       out) noexcept {
    for (uint32_t r = 0u; r < dim2; ++r) {
        __m128i y0 = _mm_setzero_si128();
        for (uint32_t c = 0u; c < dim2; ++c) {
            const uint8_t m0 = mat[static_cast<std::size_t>(r) * dim2 + c];
            if (!m0) continue;
            const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<std::size_t>(c) * 16u));
            y0 = _mm_xor_si128(y0, avx512_mul128_c(m0, xv));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(r) * 16u), y0);
    }
}

} // namespace

LYNX_NOINLINE void e16_xor_mul_gamma_pow_aos_avx512(
    uint32_t       exp_pow,
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m512i lo06 = avx512_load_lo512(0x06u), hi06 = avx512_load_hi512(0x06u);
    const __m512i lo07 = avx512_load_lo512(0x07u), hi07 = avx512_load_hi512(0x07u);
    const __m512i m0f  = _mm512_set1_epi8(0x0F);
    std::size_t off = 0u;
    for (; off + 64u <= bytes; off += 64u) {
        const __m512i x = _mm512_loadu_si512(src + off);
        const __m512i d = _mm512_loadu_si512(dst + off);
        __m512i g;
        if (exp_pow == 2u) {
            const __m512i v = _mm512_bsrli_epi128(x, 14);
            const __m512i s1 = _mm512_ternarylogic_epi64(x, _mm512_bslli_epi128(x, 2), _mm512_bslli_epi128(v, 3), 0x96);
            g = _mm512_ternarylogic_epi64(s1, _mm512_bslli_epi128(v, 1), avx512_gf8_mul_vec512(v, lo06, hi06, m0f), 0x96);
        } else if (exp_pow == 4u) {
            const __m512i v = _mm512_bsrli_epi128(x, 12);
            const __m512i s1 = _mm512_ternarylogic_epi64(x, _mm512_bslli_epi128(x, 4), _mm512_bslli_epi128(v, 3), 0x96);
            g = _mm512_ternarylogic_epi64(s1, _mm512_bslli_epi128(v, 1), avx512_gf8_mul_vec512(v, lo06, hi06, m0f), 0x96);
        } else if (exp_pow == 8u) {
            const __m512i v = _mm512_bsrli_epi128(x, 8);
            const __m512i s1 = _mm512_ternarylogic_epi64(x, _mm512_bslli_epi128(x, 8), _mm512_bslli_epi128(v, 3), 0x96);
            g = _mm512_ternarylogic_epi64(s1, _mm512_bslli_epi128(v, 1), avx512_gf8_mul_vec512(v, lo06, hi06, m0f), 0x96);
        } else {
            const __m512i v31 = _mm512_xor_si512(_mm512_bsrli_epi128(x, 13), _mm512_bsrli_epi128(x, 15));
            const __m512i s1  = _mm512_ternarylogic_epi64(_mm512_bslli_epi128(x, 3), _mm512_bslli_epi128(x, 1), _mm512_bslli_epi128(v31, 3), 0x96);
            const __m512i s2  = _mm512_ternarylogic_epi64(s1, _mm512_bslli_epi128(v31, 1), avx512_gf8_mul_vec512(v31, lo06, hi06, m0f), 0x96);
            g = _mm512_xor_si512(s2, avx512_gf8_mul_vec512(x, lo07, hi07, m0f));
        }
        _mm512_storeu_si512(dst + off, _mm512_xor_si512(d, g));
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + off));
        __m128i g;
        if (exp_pow == 2u) {
            const __m128i v = _mm_bsrli_si128(x, 14);
            g = _mm_ternarylogic_epi64(_mm_ternarylogic_epi64(x, _mm_bslli_si128(x, 2), _mm_bslli_si128(v, 3), 0x96),
                                       _mm_bslli_si128(v, 1), avx512_mul128_c(0x06u, v), 0x96);
        } else if (exp_pow == 4u) {
            const __m128i v = _mm_bsrli_si128(x, 12);
            g = _mm_ternarylogic_epi64(_mm_ternarylogic_epi64(x, _mm_bslli_si128(x, 4), _mm_bslli_si128(v, 3), 0x96),
                                       _mm_bslli_si128(v, 1), avx512_mul128_c(0x06u, v), 0x96);
        } else if (exp_pow == 8u) {
            const __m128i v = _mm_bsrli_si128(x, 8);
            g = _mm_ternarylogic_epi64(_mm_ternarylogic_epi64(x, _mm_bslli_si128(x, 8), _mm_bslli_si128(v, 3), 0x96),
                                       _mm_bslli_si128(v, 1), avx512_mul128_c(0x06u, v), 0x96);
        } else {
            const __m128i v31 = _mm_xor_si128(_mm_bsrli_si128(x, 13), _mm_bsrli_si128(x, 15));
            const __m128i s1  = _mm_ternarylogic_epi64(_mm_bslli_si128(x, 3), _mm_bslli_si128(x, 1), _mm_bslli_si128(v31, 3), 0x96);
            g = _mm_xor_si128(_mm_ternarylogic_epi64(s1, _mm_bslli_si128(v31, 1), avx512_mul128_c(0x06u, v31), 0x96),
                              avx512_mul128_c(0x07u, x));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(d, g));
    }
}

LYNX_NOINLINE void t16_wire_reciprocal_avx512(
    uint32_t       dim,
    const uint8_t* B,
    const uint8_t* inv,
    uint8_t*       D_aos,
    uint8_t*       work,
    std::size_t    m_stride,
    std::size_t    n_st,
    std::size_t    tile_bytes) noexcept {
    if (dim == 0u || n_st == 0u) return;
    const uint32_t dim2 = dim * dim;
    std::size_t st_off = 0u;
    if (n_st >= 64u) {
        const std::size_t active64 = static_cast<std::size_t>(dim2) * 64u;
        const std::size_t pitch64  = active64 + 64u;
        uint8_t* p = work + 16u * pitch64;
        uint8_t* last = p + 2u * pitch64;
        for (; st_off + 64u <= n_st; st_off += 64u) {
            const std::size_t byte_off = st_off * 16u;
            for (uint32_t i = 0u; i < dim; ++i) {
                for (uint32_t j = 0u; j < dim; ++j) {
                    avx512_wire64_transpose_in(
                        D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off,
                        work + static_cast<std::size_t>(i * dim + j) * 64u, pitch64);
                }
            }
            for (uint32_t h = 1u; h <= 15u; ++h) {
                const uint8_t* x_in = (h == 1u) ? work : (p + ((h - 1u) & 1u) * pitch64);
                avx512_wire64_step(dim, B, x_in, work + h * pitch64, p + (h & 1u) * pitch64, nullptr);
            }
            avx512_wire64_dense(dim2, inv, p + pitch64, last);
            avx512_wire64_step(dim, B, last, nullptr, p + pitch64, nullptr);
            gf8_muladd_avx512(work, p + pitch64, 0x07u, active64);
            for (uint32_t h = 1u; h < 15u; ++h) {
                const uint8_t* ext = (h == 2u || h == 3u) ? (p + pitch64) : nullptr;
                avx512_wire64_step(dim, B, work + (h - 1u) * pitch64, work + h * pitch64, work + h * pitch64, ext);
            }
            std::memcpy(work + 15u * pitch64, last, active64);
            for (uint32_t i = 0u; i < dim; ++i) {
                for (uint32_t j = 0u; j < dim; ++j) {
                    avx512_wire64_transpose_out(
                        work + static_cast<std::size_t>(i * dim + j) * 64u,
                        D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off, pitch64);
                }
            }
        }
    }
    if (st_off < n_st) {
        const std::size_t active16 = static_cast<std::size_t>(dim2) * 16u;
        const std::size_t pitch16  = active16 + 64u;
        uint8_t* p = work + 16u * pitch16;
        uint8_t* last = p + 2u * pitch16;
        for (; st_off < n_st; st_off += 16u) {
            const std::size_t rem = (n_st - st_off < 16u) ? (n_st - st_off) : 16u;
            const std::size_t byte_off = st_off * 16u;
            for (uint32_t i = 0u; i < dim; ++i) {
                for (uint32_t j = 0u; j < dim; ++j) {
                    const uint8_t* cell = D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off;
                    uint8_t* wcell = work + static_cast<std::size_t>(i * dim + j) * 16u;
                    if (rem == 16u) {
                        avx512_wire16_xmm_transpose_in(cell, wcell, pitch16);
                    } else {
                        alignas(64) uint8_t pad[256];
                        std::memcpy(pad, cell, rem * 16u);
                        std::memset(pad + rem * 16u, 0, (16u - rem) * 16u);
                        avx512_wire16_xmm_transpose_in(pad, wcell, pitch16);
                    }
                }
            }
            for (uint32_t h = 1u; h <= 15u; ++h) {
                const uint8_t* x_in = (h == 1u) ? work : (p + ((h - 1u) & 1u) * pitch16);
                avx512_wire16_step(dim, B, x_in, work + h * pitch16, p + (h & 1u) * pitch16, nullptr);
            }
            avx512_wire16_dense(dim2, inv, p + pitch16, last);
            avx512_wire16_step(dim, B, last, nullptr, p + pitch16, nullptr);
            gf8_muladd_avx512(work, p + pitch16, 0x07u, active16);
            for (uint32_t h = 1u; h < 15u; ++h) {
                const uint8_t* ext = (h == 2u || h == 3u) ? (p + pitch16) : nullptr;
                avx512_wire16_step(dim, B, work + (h - 1u) * pitch16, work + h * pitch16, work + h * pitch16, ext);
            }
            std::memcpy(work + 15u * pitch16, last, active16);
            for (uint32_t i = 0u; i < dim; ++i) {
                for (uint32_t j = 0u; j < dim; ++j) {
                    uint8_t* cell = D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off;
                    const uint8_t* wcell = work + static_cast<std::size_t>(i * dim + j) * 16u;
                    if (rem == 16u) {
                        avx512_wire16_xmm_transpose_out(wcell, cell, pitch16);
                    } else {
                        alignas(64) uint8_t pad[256];
                        avx512_wire16_xmm_transpose_out(wcell, pad, pitch16);
                        std::memcpy(cell, pad, rem * 16u);
                    }
                }
            }
        }
    }
}

} // namespace lynx_internal

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
