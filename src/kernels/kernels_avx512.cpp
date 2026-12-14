/*
 * kernels_avx512.cpp — Isolated x86-64 AVX-512 (F+BW+VL+DQ) SIMD Kernel Leaf.
 * Uses strictly AVX-512F/BW/VL/DQ (vpshufb + vpternlogd); 0 GFNI, 0 PCLMUL,
 * 0 VBMI/VBMI2/CD/FMA/F16C/VAES, 0 ZMM spills, 0 COMDATs, 0 .init_array.
 */

#include "core/lynx_internal.hpp"

#include <cstring>
#include <immintrin.h>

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

inline uint16_t avx512_gf16_mul_u16(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
    const uint8_t p0 = avx512_gf8_scalar_byte(a0, b0);
    const uint8_t p1 = avx512_gf8_scalar_byte(a1, b1);
    const uint8_t pm = avx512_gf8_scalar_byte(
        static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ kGf8Tables.x20[p1]);
    const uint8_t hi = static_cast<uint8_t>(pm ^ p0);
    return static_cast<uint16_t>(
        static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

inline uint16_t avx512_gf16_x2000(uint16_t a) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t lo = kGf8Tables.x20[kGf8Tables.x20[a1]];
    const uint8_t hi = kGf8Tables.x20[static_cast<uint8_t>(a0 ^ a1)];
    return static_cast<uint16_t>(
        static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

inline uint16_t avx512_load_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline void avx512_store_u16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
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

inline __m512i avx512_deint4_mask512() noexcept {
    const __m128i m = _mm_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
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

constexpr std::size_t kAvx512StripBytes    = 4096u;
constexpr std::size_t kAvx512Gf16Strip     = 2048u;
constexpr std::size_t kAvx512Gf32LaneStrip = 512u;

inline void avx512_xor_chunk(
    uint8_t*              dst,
    const uint8_t* const* s,
    std::size_t           cnt,
    std::size_t           off,
    std::size_t           len,
    bool                  acc) noexcept {
    const std::size_t vec_end = len & ~std::size_t(63u);
    const std::size_t u2_end  = len & ~std::size_t(127u);
    if (cnt == 8u) {
        const uint8_t* const s0 = s[0] + off;
        const uint8_t* const s1 = s[1] + off;
        const uint8_t* const s2 = s[2] + off;
        const uint8_t* const s3 = s[3] + off;
        const uint8_t* const s4 = s[4] + off;
        const uint8_t* const s5 = s[5] + off;
        const uint8_t* const s6 = s[6] + off;
        const uint8_t* const s7 = s[7] + off;
        std::size_t i = 0u;
        for (; i < u2_end; i += 128u) {
            __m512i a0 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s0 + i), _mm512_loadu_si512(s1 + i), _mm512_loadu_si512(s2 + i), 0x96);
            __m512i b0 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s3 + i), _mm512_loadu_si512(s4 + i), _mm512_loadu_si512(s5 + i), 0x96);
            __m512i c0 = _mm512_ternarylogic_epi32(a0, b0, _mm512_loadu_si512(s6 + i), 0x96);
            __m512i r0 = acc ? _mm512_ternarylogic_epi32(_mm512_loadu_si512(dst + i), c0, _mm512_loadu_si512(s7 + i), 0x96)
                             : _mm512_xor_si512(c0, _mm512_loadu_si512(s7 + i));
            _mm512_storeu_si512(dst + i, r0);

            __m512i a1 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s0 + i + 64u), _mm512_loadu_si512(s1 + i + 64u), _mm512_loadu_si512(s2 + i + 64u), 0x96);
            __m512i b1 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s3 + i + 64u), _mm512_loadu_si512(s4 + i + 64u), _mm512_loadu_si512(s5 + i + 64u), 0x96);
            __m512i c1 = _mm512_ternarylogic_epi32(a1, b1, _mm512_loadu_si512(s6 + i + 64u), 0x96);
            __m512i r1 = acc ? _mm512_ternarylogic_epi32(_mm512_loadu_si512(dst + i + 64u), c1, _mm512_loadu_si512(s7 + i + 64u), 0x96)
                             : _mm512_xor_si512(c1, _mm512_loadu_si512(s7 + i + 64u));
            _mm512_storeu_si512(dst + i + 64u, r1);
        }
        for (; i < vec_end; i += 64u) {
            __m512i a0 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s0 + i), _mm512_loadu_si512(s1 + i), _mm512_loadu_si512(s2 + i), 0x96);
            __m512i b0 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s3 + i), _mm512_loadu_si512(s4 + i), _mm512_loadu_si512(s5 + i), 0x96);
            __m512i c0 = _mm512_ternarylogic_epi32(a0, b0, _mm512_loadu_si512(s6 + i), 0x96);
            __m512i r0 = acc ? _mm512_ternarylogic_epi32(_mm512_loadu_si512(dst + i), c0, _mm512_loadu_si512(s7 + i), 0x96)
                             : _mm512_xor_si512(c0, _mm512_loadu_si512(s7 + i));
            _mm512_storeu_si512(dst + i, r0);
        }
        if (vec_end < len) {
            const __mmask64 m = avx512_tail_mask(len - vec_end);
            __m512i a0 = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, s0 + vec_end), _mm512_maskz_loadu_epi8(m, s1 + vec_end), _mm512_maskz_loadu_epi8(m, s2 + vec_end), 0x96);
            __m512i b0 = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, s3 + vec_end), _mm512_maskz_loadu_epi8(m, s4 + vec_end), _mm512_maskz_loadu_epi8(m, s5 + vec_end), 0x96);
            __m512i c0 = _mm512_ternarylogic_epi32(a0, b0, _mm512_maskz_loadu_epi8(m, s6 + vec_end), 0x96);
            __m512i r0 = acc ? _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, dst + vec_end), c0, _mm512_maskz_loadu_epi8(m, s7 + vec_end), 0x96)
                             : _mm512_xor_si512(c0, _mm512_maskz_loadu_epi8(m, s7 + vec_end));
            _mm512_mask_storeu_epi8(dst + vec_end, m, r0);
        }
        return;
    }
    for (std::size_t i = 0u; i < vec_end; i += 64u) {
        __m512i v = acc ? _mm512_loadu_si512(dst + i) : _mm512_loadu_si512(s[0] + off + i);
        std::size_t k = acc ? 0u : 1u;
        for (; k + 2u <= cnt; k += 2u) {
            v = _mm512_ternarylogic_epi32(
                v, _mm512_loadu_si512(s[k] + off + i), _mm512_loadu_si512(s[k + 1u] + off + i), 0x96);
        }
        if (k < cnt) {
            v = _mm512_xor_si512(v, _mm512_loadu_si512(s[k] + off + i));
        }
        _mm512_storeu_si512(dst + i, v);
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_tail_mask(len - vec_end);
        __m512i v = acc ? _mm512_maskz_loadu_epi8(m, dst + vec_end)
                        : _mm512_maskz_loadu_epi8(m, s[0] + off + vec_end);
        std::size_t k = acc ? 0u : 1u;
        for (; k + 2u <= cnt; k += 2u) {
            v = _mm512_ternarylogic_epi32(
                v, _mm512_maskz_loadu_epi8(m, s[k] + off + vec_end), _mm512_maskz_loadu_epi8(m, s[k + 1u] + off + vec_end), 0x96);
        }
        if (k < cnt) {
            v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(m, s[k] + off + vec_end));
        }
        _mm512_mask_storeu_epi8(dst + vec_end, m, v);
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

inline void avx512_gf8_tile_small(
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

inline void avx512_gf8_lincomb_chunk(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        cf,
    std::size_t           cnt,
    std::size_t           len,
    bool                  acc) noexcept {
    bool all_ones = true;
    for (std::size_t k = 0u; k < cnt; ++k) {
        if (cf[k] != 1u) {
            all_ones = false;
            break;
        }
    }
    if (all_ones) {
        avx512_xor_chunk(dst, srcs, cnt, 0u, len, acc);
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    __m512i lo_t[4], hi_t[4];
    for (std::size_t k = 0u; k < cnt; ++k) {
        lo_t[k] = avx512_load_lo512(cf[k]);
        hi_t[k] = avx512_load_hi512(cf[k]);
    }
    const std::size_t vec_end = len & ~std::size_t(63u);
    for (std::size_t i = 0u; i < vec_end; i += 64u) {
        __m512i a = acc ? _mm512_loadu_si512(dst + i) : _mm512_setzero_si512();
        for (std::size_t k = 0u; k < cnt; ++k) {
            const __m512i x = _mm512_loadu_si512(srcs[k] + i);
            const __m512i lo = _mm512_and_si512(x, mask_0f);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
            a = avx512_gf8_muladd_nib512(a, lo, hi, lo_t[k], hi_t[k]);
        }
        _mm512_storeu_si512(dst + i, a);
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_tail_mask(len - vec_end);
        __m512i a = acc ? _mm512_maskz_loadu_epi8(m, dst + vec_end) : _mm512_setzero_si512();
        for (std::size_t k = 0u; k < cnt; ++k) {
            const __m512i x = _mm512_maskz_loadu_epi8(m, srcs[k] + vec_end);
            const __m512i lo = _mm512_and_si512(x, mask_0f);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
            a = avx512_gf8_muladd_nib512(a, lo, hi, lo_t[k], hi_t[k]);
        }
        _mm512_mask_storeu_epi8(dst + vec_end, m, a);
    }
}

LYNX_NOINLINE void avx512_gf16_lane_mac(
    uint8_t*       acc_lo,
    uint8_t*       acc_hi,
    const uint8_t* x_lo,
    const uint8_t* x_hi,
    const uint8_t* x_01,
    uint16_t       cf,
    std::size_t    lane_bytes) noexcept {
    if (cf == 1u) {
        for (std::size_t i = 0u; i < lane_bytes; i += 64u) {
            _mm512_store_si512(acc_lo + i, _mm512_xor_si512(_mm512_load_si512(acc_lo + i), _mm512_load_si512(x_lo + i)));
            _mm512_store_si512(acc_hi + i, _mm512_xor_si512(_mm512_load_si512(acc_hi + i), _mm512_load_si512(x_hi + i)));
        }
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
    const uint8_t k1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
    if (k1 == 0u) {
        const __m512i l0 = avx512_load_lo512(k0);
        const __m512i h0 = avx512_load_hi512(k0);
        for (std::size_t i = 0u; i < lane_bytes; i += 64u) {
            const __m512i t0 = avx512_gf8_mul_vec512(_mm512_load_si512(x_lo + i), l0, h0, mask_0f);
            const __m512i t1 = avx512_gf8_mul_vec512(_mm512_load_si512(x_hi + i), l0, h0, mask_0f);
            _mm512_store_si512(acc_lo + i, _mm512_xor_si512(_mm512_load_si512(acc_lo + i), t0));
            _mm512_store_si512(acc_hi + i, _mm512_xor_si512(_mm512_load_si512(acc_hi + i), t1));
        }
        return;
    }
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    const __m512i l0 = avx512_load_lo512(k0);  const __m512i h0 = avx512_load_hi512(k0);
    const __m512i l1 = avx512_load_lo512(k1b); const __m512i h1 = avx512_load_hi512(k1b);
    const __m512i l2 = avx512_load_lo512(k01); const __m512i h2 = avx512_load_hi512(k01);
    for (std::size_t i = 0u; i < lane_bytes; i += 64u) {
        const __m512i t0 = avx512_gf8_mul_vec512(_mm512_load_si512(x_lo + i), l0, h0, mask_0f);
        const __m512i t1 = avx512_gf8_mul_vec512(_mm512_load_si512(x_hi + i), l1, h1, mask_0f);
        const __m512i t2 = avx512_gf8_mul_vec512(_mm512_load_si512(x_01 + i), l2, h2, mask_0f);
        _mm512_store_si512(acc_lo + i, _mm512_ternarylogic_epi32(_mm512_load_si512(acc_lo + i), t0, t1, 0x96));
        _mm512_store_si512(acc_hi + i, _mm512_ternarylogic_epi32(_mm512_load_si512(acc_hi + i), t0, t2, 0x96));
    }
}

/* Deinterleaved Karatsuba GF(2^32) lane MAC using <= 16 ZMMs (0 ZMM spills on GCC & Clang). */
LYNX_NOINLINE void avx512_gf32_lane_mac(
    uint8_t*       a0,
    uint8_t*       a1,
    uint8_t*       a2,
    uint8_t*       a3,
    const uint8_t* x0,
    const uint8_t* x1,
    const uint8_t* x2,
    const uint8_t* x3,
    uint32_t       cf,
    std::size_t    lane_bytes) noexcept {
    if (cf == 1u) {
        for (std::size_t i = 0u; i < lane_bytes; i += 64u) {
            _mm512_store_si512(a0 + i, _mm512_xor_si512(_mm512_load_si512(a0 + i), _mm512_load_si512(x0 + i)));
            _mm512_store_si512(a1 + i, _mm512_xor_si512(_mm512_load_si512(a1 + i), _mm512_load_si512(x1 + i)));
            _mm512_store_si512(a2 + i, _mm512_xor_si512(_mm512_load_si512(a2 + i), _mm512_load_si512(x2 + i)));
            _mm512_store_si512(a3 + i, _mm512_xor_si512(_mm512_load_si512(a3 + i), _mm512_load_si512(x3 + i)));
        }
        return;
    }
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const uint16_t k0  = static_cast<uint16_t>(cf & 0xFFFFu);
    const uint16_t k1  = static_cast<uint16_t>((cf >> 16u) & 0xFFFFu);
    const uint16_t k1x = avx512_gf16_x2000(k1);
    const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);

    /* Sub-pass 1: t0 = k0 * (x0, x1) -> accumulate into BOTH (a0, a1) and (a2, a3). */
    if (k0 != 0u) {
        const uint8_t c0  = static_cast<uint8_t>(k0 & 0xFFu);
        const uint8_t c1  = static_cast<uint8_t>((k0 >> 8u) & 0xFFu);
        const uint8_t c1b = kGf8Tables.x20[c1];
        const uint8_t c01 = static_cast<uint8_t>(c0 ^ c1);
        const __m512i l0 = avx512_load_lo512(c0);  const __m512i h0 = avx512_load_hi512(c0);
        const __m512i l1 = avx512_load_lo512(c1b); const __m512i h1 = avx512_load_hi512(c1b);
        const __m512i l2 = avx512_load_lo512(c01); const __m512i h2 = avx512_load_hi512(c01);
        for (std::size_t i = 0u; i < lane_bytes; i += 64u) {
            const __m512i b0 = _mm512_load_si512(x0 + i);
            const __m512i b1 = _mm512_load_si512(x1 + i);
            const __m512i p0 = avx512_gf8_mul_vec512(b0, l0, h0, mask_0f);
            const __m512i t0 = _mm512_xor_si512(p0, avx512_gf8_mul_vec512(b1, l1, h1, mask_0f));
            const __m512i t1 = _mm512_xor_si512(p0, avx512_gf8_mul_vec512(_mm512_xor_si512(b0, b1), l2, h2, mask_0f));
            _mm512_store_si512(a0 + i, _mm512_xor_si512(_mm512_load_si512(a0 + i), t0));
            _mm512_store_si512(a1 + i, _mm512_xor_si512(_mm512_load_si512(a1 + i), t1));
            _mm512_store_si512(a2 + i, _mm512_xor_si512(_mm512_load_si512(a2 + i), t0));
            _mm512_store_si512(a3 + i, _mm512_xor_si512(_mm512_load_si512(a3 + i), t1));
        }
    }
    /* Sub-pass 2: t1 = k1x * (x2, x3) -> accumulate into (a0, a1). */
    if (k1x != 0u) {
        const uint8_t c0  = static_cast<uint8_t>(k1x & 0xFFu);
        const uint8_t c1  = static_cast<uint8_t>((k1x >> 8u) & 0xFFu);
        const uint8_t c1b = kGf8Tables.x20[c1];
        const uint8_t c01 = static_cast<uint8_t>(c0 ^ c1);
        const __m512i l0 = avx512_load_lo512(c0);  const __m512i h0 = avx512_load_hi512(c0);
        const __m512i l1 = avx512_load_lo512(c1b); const __m512i h1 = avx512_load_hi512(c1b);
        const __m512i l2 = avx512_load_lo512(c01); const __m512i h2 = avx512_load_hi512(c01);
        for (std::size_t i = 0u; i < lane_bytes; i += 64u) {
            const __m512i b2 = _mm512_load_si512(x2 + i);
            const __m512i b3 = _mm512_load_si512(x3 + i);
            const __m512i p0 = avx512_gf8_mul_vec512(b2, l0, h0, mask_0f);
            const __m512i t0 = _mm512_xor_si512(p0, avx512_gf8_mul_vec512(b3, l1, h1, mask_0f));
            const __m512i t1 = _mm512_xor_si512(p0, avx512_gf8_mul_vec512(_mm512_xor_si512(b2, b3), l2, h2, mask_0f));
            _mm512_store_si512(a0 + i, _mm512_xor_si512(_mm512_load_si512(a0 + i), t0));
            _mm512_store_si512(a1 + i, _mm512_xor_si512(_mm512_load_si512(a1 + i), t1));
        }
    }
    /* Sub-pass 3: t2 = k01 * (x0^x2, x1^x3) -> accumulate into (a2, a3). */
    if (k01 != 0u) {
        const uint8_t c0  = static_cast<uint8_t>(k01 & 0xFFu);
        const uint8_t c1  = static_cast<uint8_t>((k01 >> 8u) & 0xFFu);
        const uint8_t c1b = kGf8Tables.x20[c1];
        const uint8_t c01 = static_cast<uint8_t>(c0 ^ c1);
        const __m512i l0 = avx512_load_lo512(c0);  const __m512i h0 = avx512_load_hi512(c0);
        const __m512i l1 = avx512_load_lo512(c1b); const __m512i h1 = avx512_load_hi512(c1b);
        const __m512i l2 = avx512_load_lo512(c01); const __m512i h2 = avx512_load_hi512(c01);
        for (std::size_t i = 0u; i < lane_bytes; i += 64u) {
            const __m512i s0 = _mm512_xor_si512(_mm512_load_si512(x0 + i), _mm512_load_si512(x2 + i));
            const __m512i s1 = _mm512_xor_si512(_mm512_load_si512(x1 + i), _mm512_load_si512(x3 + i));
            const __m512i p0 = avx512_gf8_mul_vec512(s0, l0, h0, mask_0f);
            const __m512i t0 = _mm512_xor_si512(p0, avx512_gf8_mul_vec512(s1, l1, h1, mask_0f));
            const __m512i t1 = _mm512_xor_si512(p0, avx512_gf8_mul_vec512(_mm512_xor_si512(s0, s1), l2, h2, mask_0f));
            _mm512_store_si512(a2 + i, _mm512_xor_si512(_mm512_load_si512(a2 + i), t0));
            _mm512_store_si512(a3 + i, _mm512_xor_si512(_mm512_load_si512(a3 + i), t1));
        }
    }
}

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

LYNX_NOINLINE void avx512_deint_split_blocks(
    uint8_t*       x0,
    uint8_t*       x1,
    uint8_t*       x2,
    uint8_t*       x3,
    const uint8_t* inp_base,
    std::size_t    plane_bytes,
    std::size_t    block_stride,
    std::size_t    half_n,
    std::size_t    nb) noexcept {
    const __m512i deint = avx512_deint_mask512();
    std::size_t li = 0u;
    for (std::size_t b = 0u; b < nb; ++b) {
        const uint8_t* const s0 = inp_base + b * block_stride;
        const uint8_t* const s1 = s0 + plane_bytes;
        for (std::size_t i = 0u; i < half_n; i += 128u, li += 64u) {
            const __m512i a0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s0 + i), deint);
            const __m512i a1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s0 + i + 64u), deint);
            const __m512i b0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s1 + i), deint);
            const __m512i b1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s1 + i + 64u), deint);
            _mm512_store_si512(x0 + li, _mm512_unpacklo_epi64(a0, a1));
            _mm512_store_si512(x1 + li, _mm512_unpackhi_epi64(a0, a1));
            _mm512_store_si512(x2 + li, _mm512_unpacklo_epi64(b0, b1));
            _mm512_store_si512(x3 + li, _mm512_unpackhi_epi64(b0, b1));
        }
    }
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
    for (std::size_t off = 0u; off < bytes; off += kAvx512StripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kAvx512StripBytes) ? rem : kAvx512StripBytes;
        uint8_t* const d = dst + off;
        bool acc = accumulate;
        std::size_t k = 0u;
        while (k < src_count) {
            const std::size_t chunk = (src_count - k >= 8u) ? 8u : (src_count - k);
            avx512_xor_chunk(d, srcs + k, chunk, off, len, acc);
            acc = true;
            k += chunk;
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
    for (std::size_t off = 0u; off < bytes; off += kAvx512StripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kAvx512StripBytes) ? rem : kAvx512StripBytes;
        uint8_t* const d = dst + off;
        bool out_init = accumulate;
        std::size_t c = 0u;
        while (c < src_count) {
            const uint8_t* s_ptrs[4];
            uint8_t cf[4];
            std::size_t cnt = 0u;
            while (c < src_count && cnt < 4u) {
                const uint8_t v = coeffs[c];
                if (v != 0u) { s_ptrs[cnt] = srcs[c] + off; cf[cnt] = v; ++cnt; }
                ++c;
            }
            if (cnt == 0u) break;
            avx512_gf8_lincomb_chunk(d, s_ptrs, cf, cnt, len, out_init);
            out_init = true;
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

    const std::size_t strip_b = (cols >= 32u) ? 2048u : kAvx512StripBytes;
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
                    const uint8_t* s_ptrs[4];
                    uint8_t cf[4];
                    std::size_t cnt = 0u;
                    while (c < cols && cnt < 4u) {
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
    if (n < 128u) {
        avx512_gf16_matvec_tail(matrix, 0u, rows, cols, inputs, outputs, 0u, n, accumulate);
        return;
    }

    alignas(64) uint8_t acc_lo[4][kAvx512Gf16Strip / 2u];
    alignas(64) uint8_t acc_hi[4][kAvx512Gf16Strip / 2u];
    alignas(64) uint8_t x_lo[kAvx512Gf16Strip / 2u];
    alignas(64) uint8_t x_hi[kAvx512Gf16Strip / 2u];
    alignas(64) uint8_t x_01[kAvx512Gf16Strip / 2u];

    for (std::size_t off = 0u; off < n; off += kAvx512Gf16Strip) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < kAvx512Gf16Strip) ? rem : kAvx512Gf16Strip;
        const std::size_t vec_end = len & ~std::size_t(127u);
        const std::size_t lane_b  = vec_end / 2u;

        std::size_t r = 0u;
        while (r < rows) {
            const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
            if (lane_b > 0u) {
                for (std::size_t j = 0u; j < rb; ++j) {
                    std::memset(acc_lo[j], 0, lane_b);
                    std::memset(acc_hi[j], 0, lane_b);
                }
                for (std::size_t c = 0u; c < cols; ++c) {
                    uint16_t cf[4];
                    uint16_t mask_nz = 0u;
                    for (std::size_t j = 0u; j < rb; ++j) {
                        cf[j]   = matrix[(r + j) * cols + c];
                        mask_nz = static_cast<uint16_t>(mask_nz | cf[j]);
                    }
                    if (mask_nz == 0u) continue;
                    const __m512i deint = avx512_deint_mask512();
                    const uint8_t* const inp = inputs[c] + off;
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                        const __m512i s0  = _mm512_shuffle_epi8(_mm512_loadu_si512(inp + i), deint);
                        const __m512i s1  = _mm512_shuffle_epi8(_mm512_loadu_si512(inp + i + 64u), deint);
                        const __m512i vx0 = _mm512_unpacklo_epi64(s0, s1);
                        const __m512i vx1 = _mm512_unpackhi_epi64(s0, s1);
                        _mm512_store_si512(x_lo + li, vx0);
                        _mm512_store_si512(x_hi + li, vx1);
                        _mm512_store_si512(x_01 + li, _mm512_xor_si512(vx0, vx1));
                    }
                    for (std::size_t j = 0u; j < rb; ++j) {
                        if (cf[j] != 0u) avx512_gf16_lane_mac(acc_lo[j], acc_hi[j], x_lo, x_hi, x_01, cf[j], lane_b);
                    }
                }
                for (std::size_t j = 0u; j < rb; ++j) {
                    uint8_t* const out = outputs[r + j] + off;
                    if (accumulate) {
                        for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                            const __m512i lo = _mm512_load_si512(acc_lo[j] + li);
                            const __m512i hi = _mm512_load_si512(acc_hi[j] + li);
                            _mm512_storeu_si512(out + i, _mm512_xor_si512(_mm512_loadu_si512(out + i), _mm512_unpacklo_epi8(lo, hi)));
                            _mm512_storeu_si512(out + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(out + i + 64u), _mm512_unpackhi_epi8(lo, hi)));
                        }
                    } else {
                        for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                            const __m512i lo = _mm512_load_si512(acc_lo[j] + li);
                            const __m512i hi = _mm512_load_si512(acc_hi[j] + li);
                            _mm512_storeu_si512(out + i, _mm512_unpacklo_epi8(lo, hi));
                            _mm512_storeu_si512(out + i + 64u, _mm512_unpackhi_epi8(lo, hi));
                        }
                    }
                }
            }
            if (vec_end < len) {
                avx512_gf16_matvec_tail(matrix, r, rb, cols, inputs, outputs, off + vec_end, len - vec_end, accumulate);
            }
            r += rb;
        }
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

LYNX_NOINLINE void gf16_lincomb_avx512(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint16_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_mul_add_batch_avx512(coeffs, 1u, src_count, srcs, &dst, bytes, accumulate);
}

LYNX_NOINLINE void gf32_mul_add_batch_avx512(
    const uint32_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const std::size_t n = bytes & ~std::size_t(3u);
    if (rows == 0u || n == 0u) return;
    if (cols == 0u) {
        if (!accumulate) {
            for (std::size_t r = 0u; r < rows; ++r) std::memset(outputs[r], 0, n);
        }
        return;
    }
    if (n < 256u) {
        gf32_mul_add_batch_scalar(matrix, rows, cols, inputs, outputs, n, accumulate);
        return;
    }

    constexpr std::size_t kStripBytes = kAvx512Gf32LaneStrip * 4u;
    alignas(64) uint8_t acc[4][4][kAvx512Gf32LaneStrip];
    alignas(64) uint8_t xl[4][kAvx512Gf32LaneStrip];

    for (std::size_t off = 0u; off < n; off += kStripBytes) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < kStripBytes) ? rem : kStripBytes;
        const std::size_t vec_end = len & ~std::size_t(255u);
        const std::size_t lane_b  = vec_end / 4u;

        std::size_t r = 0u;
        while (r < rows) {
            const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
            if (lane_b > 0u) {
                for (std::size_t j = 0u; j < rb; ++j) {
                    std::memset(acc[j][0], 0, lane_b);
                    std::memset(acc[j][1], 0, lane_b);
                    std::memset(acc[j][2], 0, lane_b);
                    std::memset(acc[j][3], 0, lane_b);
                }
                for (std::size_t c = 0u; c < cols; ++c) {
                    uint32_t cf[4];
                    uint32_t mask_nz = 0u;
                    for (std::size_t j = 0u; j < rb; ++j) {
                        cf[j]   = matrix[(r + j) * cols + c];
                        mask_nz |= cf[j];
                    }
                    if (mask_nz == 0u) continue;
                    const __m512i deint4 = avx512_deint4_mask512();
                    const uint8_t* const inp = inputs[c] + off;
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 256u, li += 64u) {
                        const __m512i v0 = _mm512_shuffle_epi8(_mm512_loadu_si512(inp + i), deint4);
                        const __m512i v1 = _mm512_shuffle_epi8(_mm512_loadu_si512(inp + i + 64u), deint4);
                        const __m512i v2 = _mm512_shuffle_epi8(_mm512_loadu_si512(inp + i + 128u), deint4);
                        const __m512i v3 = _mm512_shuffle_epi8(_mm512_loadu_si512(inp + i + 192u), deint4);
                        const __m512i u0 = _mm512_unpacklo_epi32(v0, v1);
                        const __m512i u1 = _mm512_unpackhi_epi32(v0, v1);
                        const __m512i u2 = _mm512_unpacklo_epi32(v2, v3);
                        const __m512i u3 = _mm512_unpackhi_epi32(v2, v3);
                        _mm512_store_si512(xl[0] + li, _mm512_unpacklo_epi64(u0, u2));
                        _mm512_store_si512(xl[1] + li, _mm512_unpackhi_epi64(u0, u2));
                        _mm512_store_si512(xl[2] + li, _mm512_unpacklo_epi64(u1, u3));
                        _mm512_store_si512(xl[3] + li, _mm512_unpackhi_epi64(u1, u3));
                    }
                    for (std::size_t j = 0u; j < rb; ++j) {
                        if (cf[j] != 0u) {
                            avx512_gf32_lane_mac(
                                acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                xl[0], xl[1], xl[2], xl[3], cf[j], lane_b);
                        }
                    }
                }
                for (std::size_t j = 0u; j < rb; ++j) {
                    uint8_t* const out = outputs[r + j] + off;
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 256u, li += 64u) {
                        const __m512i y0 = _mm512_load_si512(acc[j][0] + li);
                        const __m512i y1 = _mm512_load_si512(acc[j][1] + li);
                        const __m512i y2 = _mm512_load_si512(acc[j][2] + li);
                        const __m512i y3 = _mm512_load_si512(acc[j][3] + li);
                        const __m512i p0 = _mm512_unpacklo_epi8(y0, y1);
                        const __m512i p1 = _mm512_unpackhi_epi8(y0, y1);
                        const __m512i p2 = _mm512_unpacklo_epi8(y2, y3);
                        const __m512i p3 = _mm512_unpackhi_epi8(y2, y3);
                        __m512i w0 = _mm512_unpacklo_epi16(p0, p2);
                        __m512i w1 = _mm512_unpackhi_epi16(p0, p2);
                        __m512i w2 = _mm512_unpacklo_epi16(p1, p3);
                        __m512i w3 = _mm512_unpackhi_epi16(p1, p3);
                        if (accumulate) {
                            w0 = _mm512_xor_si512(w0, _mm512_loadu_si512(out + i));
                            w1 = _mm512_xor_si512(w1, _mm512_loadu_si512(out + i + 64u));
                            w2 = _mm512_xor_si512(w2, _mm512_loadu_si512(out + i + 128u));
                            w3 = _mm512_xor_si512(w3, _mm512_loadu_si512(out + i + 192u));
                        }
                        _mm512_storeu_si512(out + i, w0);
                        _mm512_storeu_si512(out + i + 64u, w1);
                        _mm512_storeu_si512(out + i + 128u, w2);
                        _mm512_storeu_si512(out + i + 192u, w3);
                    }
                }
            }
            if (vec_end < len) {
                const std::size_t toff = off + vec_end;
                const std::size_t tlen = len - vec_end;
                for (std::size_t j = 0u; j < rb; ++j) {
                    const uint32_t* const row = matrix + (r + j) * cols;
                    uint8_t* const out = outputs[r + j] + toff;
                    bool init = accumulate;
                    for (std::size_t c = 0u; c < cols; ++c) {
                        const uint32_t cf = row[c];
                        if (cf == 0u) continue;
                        const uint8_t* const inp = inputs[c] + toff;
                        const uint16_t k0  = static_cast<uint16_t>(cf & 0xFFFFu);
                        const uint16_t k1  = static_cast<uint16_t>((cf >> 16u) & 0xFFFFu);
                        const uint16_t k1x = avx512_gf16_x2000(k1);
                        const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
                        for (std::size_t i = 0u; i < tlen; i += 4u) {
                            const uint16_t x0 = avx512_load_u16(inp + i);
                            const uint16_t x1 = avx512_load_u16(inp + i + 2u);
                            const uint16_t t0 = avx512_gf16_mul_u16(k0, x0);
                            const uint16_t t1 = avx512_gf16_mul_u16(k1x, x1);
                            const uint16_t t2 = avx512_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
                            const uint16_t y0 = static_cast<uint16_t>(t0 ^ t1);
                            const uint16_t y1 = static_cast<uint16_t>(t2 ^ t0);
                            if (init) {
                                avx512_store_u16(out + i, static_cast<uint16_t>(avx512_load_u16(out + i) ^ y0));
                                avx512_store_u16(out + i + 2u, static_cast<uint16_t>(avx512_load_u16(out + i + 2u) ^ y1));
                            } else {
                                avx512_store_u16(out + i, y0);
                                avx512_store_u16(out + i + 2u, y1);
                            }
                        }
                        init = true;
                    }
                    if (!init) std::memset(out, 0, tlen);
                }
            }
            r += rb;
        }
    }
}

LYNX_NOINLINE void gf32_lincomb_avx512(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint32_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf32_mul_add_batch_avx512(coeffs, 1u, src_count, srcs, &dst, bytes, accumulate);
}

LYNX_NOINLINE void gf32_split_matvec_avx512(
    const uint32_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           plane_bytes,
    std::size_t           num_blocks,
    bool                  accumulate) noexcept {
    const std::size_t half_n = plane_bytes & ~std::size_t(1u);
    if (rows == 0u || num_blocks == 0u || half_n == 0u) return;
    const std::size_t block_stride = plane_bytes * 2u;
    if (cols == 0u) {
        if (!accumulate) {
            for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
                const std::size_t boff = blk * block_stride;
                for (std::size_t r = 0u; r < rows; ++r) {
                    std::memset(outputs[r] + boff, 0, half_n);
                    std::memset(outputs[r] + boff + plane_bytes, 0, half_n);
                }
            }
        }
        return;
    }
    if (half_n < 128u) {
        gf32_split_matvec_scalar(matrix, rows, cols, inputs, outputs, plane_bytes, num_blocks, accumulate);
        return;
    }

    constexpr std::size_t kHalfStrip = kAvx512Gf32LaneStrip * 2u;
    alignas(64) uint8_t acc[4][4][kAvx512Gf32LaneStrip];
    alignas(64) uint8_t xl[4][kAvx512Gf32LaneStrip];

    const bool can_batch_blocks = (half_n == plane_bytes) && ((half_n & 127u) == 0u) && (half_n <= kHalfStrip);
    if (can_batch_blocks) {
        const std::size_t max_b = kHalfStrip / half_n;
        const std::size_t lane_per_blk = half_n / 2u;
        for (std::size_t blk0 = 0u; blk0 < num_blocks; blk0 += max_b) {
            const std::size_t nb     = (num_blocks - blk0 < max_b) ? (num_blocks - blk0) : max_b;
            const std::size_t lane_b = nb * lane_per_blk;
            std::size_t r = 0u;
            while (r < rows) {
                const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
                for (std::size_t j = 0u; j < rb; ++j) {
                    std::memset(acc[j][0], 0, lane_b);
                    std::memset(acc[j][1], 0, lane_b);
                    std::memset(acc[j][2], 0, lane_b);
                    std::memset(acc[j][3], 0, lane_b);
                }
                for (std::size_t c = 0u; c < cols; ++c) {
                    uint32_t cf[4];
                    uint32_t mask_nz = 0u;
                    for (std::size_t j = 0u; j < rb; ++j) {
                        cf[j]   = matrix[(r + j) * cols + c];
                        mask_nz |= cf[j];
                    }
                    if (mask_nz == 0u) continue;
                    avx512_deint_split_blocks(
                        xl[0], xl[1], xl[2], xl[3],
                        inputs[c] + blk0 * block_stride,
                        plane_bytes, block_stride, half_n, nb);
                    for (std::size_t j = 0u; j < rb; ++j) {
                        if (cf[j] != 0u) {
                            avx512_gf32_lane_mac(
                                acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                xl[0], xl[1], xl[2], xl[3], cf[j], lane_b);
                        }
                    }
                }
                for (std::size_t j = 0u; j < rb; ++j) {
                    std::size_t li = 0u;
                    for (std::size_t b = 0u; b < nb; ++b) {
                        uint8_t* const d0 = outputs[r + j] + (blk0 + b) * block_stride;
                        uint8_t* const d1 = d0 + plane_bytes;
                        if (accumulate) {
                            for (std::size_t i = 0u; i < half_n; i += 128u, li += 64u) {
                                const __m512i y0 = _mm512_load_si512(acc[j][0] + li);
                                const __m512i y1 = _mm512_load_si512(acc[j][1] + li);
                                const __m512i y2 = _mm512_load_si512(acc[j][2] + li);
                                const __m512i y3 = _mm512_load_si512(acc[j][3] + li);
                                _mm512_storeu_si512(d0 + i, _mm512_xor_si512(_mm512_loadu_si512(d0 + i), _mm512_unpacklo_epi8(y0, y1)));
                                _mm512_storeu_si512(d0 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(d0 + i + 64u), _mm512_unpackhi_epi8(y0, y1)));
                                _mm512_storeu_si512(d1 + i, _mm512_xor_si512(_mm512_loadu_si512(d1 + i), _mm512_unpacklo_epi8(y2, y3)));
                                _mm512_storeu_si512(d1 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(d1 + i + 64u), _mm512_unpackhi_epi8(y2, y3)));
                            }
                        } else {
                            for (std::size_t i = 0u; i < half_n; i += 128u, li += 64u) {
                                const __m512i y0 = _mm512_load_si512(acc[j][0] + li);
                                const __m512i y1 = _mm512_load_si512(acc[j][1] + li);
                                const __m512i y2 = _mm512_load_si512(acc[j][2] + li);
                                const __m512i y3 = _mm512_load_si512(acc[j][3] + li);
                                _mm512_storeu_si512(d0 + i, _mm512_unpacklo_epi8(y0, y1));
                                _mm512_storeu_si512(d0 + i + 64u, _mm512_unpackhi_epi8(y0, y1));
                                _mm512_storeu_si512(d1 + i, _mm512_unpacklo_epi8(y2, y3));
                                _mm512_storeu_si512(d1 + i + 64u, _mm512_unpackhi_epi8(y2, y3));
                            }
                        }
                    }
                }
                r += rb;
            }
        }
        return;
    }

    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        const std::size_t boff = blk * block_stride;
        for (std::size_t off = 0u; off < half_n; off += kHalfStrip) {
            const std::size_t rem     = half_n - off;
            const std::size_t len     = (rem < kHalfStrip) ? rem : kHalfStrip;
            const std::size_t vec_end = len & ~std::size_t(127u);
            const std::size_t lane_b  = vec_end / 2u;

            std::size_t r = 0u;
            while (r < rows) {
                const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
                if (lane_b > 0u) {
                    for (std::size_t j = 0u; j < rb; ++j) {
                        std::memset(acc[j][0], 0, lane_b);
                        std::memset(acc[j][1], 0, lane_b);
                        std::memset(acc[j][2], 0, lane_b);
                        std::memset(acc[j][3], 0, lane_b);
                    }
                    for (std::size_t c = 0u; c < cols; ++c) {
                        uint32_t cf[4];
                        uint32_t mask_nz = 0u;
                        for (std::size_t j = 0u; j < rb; ++j) {
                            cf[j]   = matrix[(r + j) * cols + c];
                            mask_nz |= cf[j];
                        }
                        if (mask_nz == 0u) continue;
                        avx512_deint_split_blocks(
                            xl[0], xl[1], xl[2], xl[3],
                            inputs[c] + boff + off,
                            plane_bytes, block_stride, vec_end, 1u);
                        for (std::size_t j = 0u; j < rb; ++j) {
                            if (cf[j] != 0u) {
                                avx512_gf32_lane_mac(
                                    acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                    xl[0], xl[1], xl[2], xl[3], cf[j], lane_b);
                            }
                        }
                    }
                    for (std::size_t j = 0u; j < rb; ++j) {
                        uint8_t* const d0 = outputs[r + j] + boff + off;
                        uint8_t* const d1 = outputs[r + j] + boff + plane_bytes + off;
                        if (accumulate) {
                            for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                                const __m512i y0 = _mm512_load_si512(acc[j][0] + li);
                                const __m512i y1 = _mm512_load_si512(acc[j][1] + li);
                                const __m512i y2 = _mm512_load_si512(acc[j][2] + li);
                                const __m512i y3 = _mm512_load_si512(acc[j][3] + li);
                                _mm512_storeu_si512(d0 + i, _mm512_xor_si512(_mm512_loadu_si512(d0 + i), _mm512_unpacklo_epi8(y0, y1)));
                                _mm512_storeu_si512(d0 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(d0 + i + 64u), _mm512_unpackhi_epi8(y0, y1)));
                                _mm512_storeu_si512(d1 + i, _mm512_xor_si512(_mm512_loadu_si512(d1 + i), _mm512_unpacklo_epi8(y2, y3)));
                                _mm512_storeu_si512(d1 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(d1 + i + 64u), _mm512_unpackhi_epi8(y2, y3)));
                            }
                        } else {
                            for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                                const __m512i y0 = _mm512_load_si512(acc[j][0] + li);
                                const __m512i y1 = _mm512_load_si512(acc[j][1] + li);
                                const __m512i y2 = _mm512_load_si512(acc[j][2] + li);
                                const __m512i y3 = _mm512_load_si512(acc[j][3] + li);
                                _mm512_storeu_si512(d0 + i, _mm512_unpacklo_epi8(y0, y1));
                                _mm512_storeu_si512(d0 + i + 64u, _mm512_unpackhi_epi8(y0, y1));
                                _mm512_storeu_si512(d1 + i, _mm512_unpacklo_epi8(y2, y3));
                                _mm512_storeu_si512(d1 + i + 64u, _mm512_unpackhi_epi8(y2, y3));
                            }
                        }
                    }
                }
                if (vec_end < len) {
                    const std::size_t toff = off + vec_end;
                    const std::size_t tlen = len - vec_end;
                    for (std::size_t j = 0u; j < rb; ++j) {
                        const uint32_t* const row = matrix + (r + j) * cols;
                        uint8_t* const d0 = outputs[r + j] + boff + toff;
                        uint8_t* const d1 = outputs[r + j] + boff + plane_bytes + toff;
                        bool init = accumulate;
                        for (std::size_t c = 0u; c < cols; ++c) {
                            const uint32_t cf = row[c];
                            if (cf == 0u) continue;
                            const uint8_t* const s0 = inputs[c] + boff + toff;
                            const uint8_t* const s1 = inputs[c] + boff + plane_bytes + toff;
                            const uint16_t k0  = static_cast<uint16_t>(cf & 0xFFFFu);
                            const uint16_t k1  = static_cast<uint16_t>((cf >> 16u) & 0xFFFFu);
                            const uint16_t k1x = avx512_gf16_x2000(k1);
                            const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
                            for (std::size_t i = 0u; i < tlen; i += 2u) {
                                const uint16_t x0 = avx512_load_u16(s0 + i);
                                const uint16_t x1 = avx512_load_u16(s1 + i);
                                const uint16_t t0 = avx512_gf16_mul_u16(k0, x0);
                                const uint16_t t1 = avx512_gf16_mul_u16(k1x, x1);
                                const uint16_t t2 = avx512_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
                                const uint16_t y0 = static_cast<uint16_t>(t0 ^ t1);
                                const uint16_t y1 = static_cast<uint16_t>(t2 ^ t0);
                                if (init) {
                                    avx512_store_u16(d0 + i, static_cast<uint16_t>(avx512_load_u16(d0 + i) ^ y0));
                                    avx512_store_u16(d1 + i, static_cast<uint16_t>(avx512_load_u16(d1 + i) ^ y1));
                                } else {
                                    avx512_store_u16(d0 + i, y0);
                                    avx512_store_u16(d1 + i, y1);
                                }
                            }
                            init = true;
                        }
                        if (!init) { std::memset(d0, 0, tlen); std::memset(d1, 0, tlen); }
                    }
                }
                r += rb;
            }
        }
    }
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

} // namespace lynx_internal
