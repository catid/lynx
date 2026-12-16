/*
 * kernels_avx512_gfni.cpp — Isolated x86-64 AVX-512 (F+BW+VL+DQ) + GFNI Kernel Leaf.
 * Uses strictly AVX-512F/BW/VL/DQ + EVEX GFNI (vgf2p8affineqb, GF(2^8) 0x11D) + vpternlogd;
 * 0 VBMI/VBMI2/CD/FMA/F16C/VAES, 0 ZMM spills (GCC 13 + Clang 20), 0 COMDATs, 0 .init_array.
 */

#include "core/lynx_internal.hpp"

#include <cstring>
#include <immintrin.h>

namespace lynx_internal {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_AVX512G_FORCEINLINE __attribute__((always_inline)) inline
#else
#define LYNX_AVX512G_FORCEINLINE inline
#endif

inline uint8_t avx512_gfni_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

inline uint16_t avx512_gfni_gf16_mul_u16(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
    const uint8_t p0 = avx512_gfni_gf8_scalar_byte(a0, b0);
    const uint8_t p1 = avx512_gfni_gf8_scalar_byte(a1, b1);
    const uint8_t pm = avx512_gfni_gf8_scalar_byte(
        static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ kGf8Tables.x20[p1]);
    const uint8_t hi = static_cast<uint8_t>(pm ^ p0);
    return static_cast<uint16_t>(
        static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

inline uint16_t avx512_gfni_gf16_x2000(uint16_t a) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t lo = kGf8Tables.x20[kGf8Tables.x20[a1]];
    const uint8_t hi = kGf8Tables.x20[static_cast<uint8_t>(a0 ^ a1)];
    return static_cast<uint16_t>(
        static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

inline uint16_t avx512_gfni_load_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline void avx512_gfni_store_u16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline __mmask64 avx512_gfni_tail_mask(std::size_t rem) noexcept {
    return static_cast<__mmask64>((UINT64_C(1) << rem) - UINT64_C(1));
}

LYNX_AVX512G_FORCEINLINE __m512i avx512_gfni_bcast512(uint8_t c) noexcept {
    return _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[c]));
}

inline __m256i avx512_gfni_bcast256(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<int64_t>(kGf8Tables.mul_mat_11d[c]));
}

inline __m128i avx512_gfni_bcast128(uint8_t c) noexcept {
    return _mm_set1_epi64x(static_cast<int64_t>(kGf8Tables.mul_mat_11d[c]));
}

LYNX_AVX512G_FORCEINLINE __m512i avx512_gfni_deint_mask512() noexcept {
    return _mm512_set_epi8(
        15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0,
        15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0,
        15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0,
        15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0);
}

inline __m256i avx512_gfni_deint_mask256() noexcept {
    return _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
}

inline __m128i avx512_gfni_deint_mask128() noexcept {
    return _mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
}

constexpr std::size_t kAvx512GfniStripBytes = 4096u;

/* Fast SIMD + scalar tail for GF(2^16) lengths < 128 B (64 B YMM -> 32 B XMM -> 16 B XMM -> scalar). */
inline void avx512_gfni_gf16_tail(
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
        const __m256i deint = avx512_gfni_deint_mask256();
        const __m256i vk0   = avx512_gfni_bcast256(k0);
        const __m256i vk1b  = avx512_gfni_bcast256(k1b);
        const __m256i vk01  = avx512_gfni_bcast256(k01);
        for (; i + 64u <= end; i += 64u) {
            const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), deint);
            const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), deint);
            const __m256i x0 = _mm256_unpacklo_epi64(a0, a1);
            const __m256i x1 = _mm256_unpackhi_epi64(a0, a1);
            const __m256i t0 = _mm256_gf2p8affine_epi64_epi8(x0, vk0, 0);
            const __m256i t1 = _mm256_gf2p8affine_epi64_epi8(x1, vk1b, 0);
            const __m256i t2 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(x0, x1), vk01, 0);
            const __m256i y0 = _mm256_xor_si256(t0, t1);
            const __m256i y1 = _mm256_xor_si256(t2, t0);
            __m256i r0 = _mm256_unpacklo_epi8(y0, y1);
            __m256i r1 = _mm256_unpackhi_epi8(y0, y1);
            if (add_to_dst) {
                r0 = _mm256_xor_si256(r0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)));
                r1 = _mm256_xor_si256(r1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), r1);
        }
    }
    if (i + 32u <= end) {
        const __m128i deint = avx512_gfni_deint_mask128();
        const __m128i a0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), deint);
        const __m128i a1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u)), deint);
        const __m128i x0 = _mm_unpacklo_epi64(a0, a1);
        const __m128i x1 = _mm_unpackhi_epi64(a0, a1);
        const __m128i t0 = _mm_gf2p8affine_epi64_epi8(x0, avx512_gfni_bcast128(k0), 0);
        const __m128i t1 = _mm_gf2p8affine_epi64_epi8(x1, avx512_gfni_bcast128(k1b), 0);
        const __m128i t2 = _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(x0, x1), avx512_gfni_bcast128(k01), 0);
        const __m128i y0 = _mm_xor_si128(t0, t1);
        const __m128i y1 = _mm_xor_si128(t2, t0);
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
        const __m128i deint = avx512_gfni_deint_mask128();
        const __m128i a  = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), deint);
        const __m128i x0 = a;
        const __m128i x1 = _mm_srli_si128(a, 8);
        const __m128i t0 = _mm_gf2p8affine_epi64_epi8(x0, avx512_gfni_bcast128(k0), 0);
        const __m128i t1 = _mm_gf2p8affine_epi64_epi8(x1, avx512_gfni_bcast128(k1b), 0);
        const __m128i t2 = _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(x0, x1), avx512_gfni_bcast128(k01), 0);
        const __m128i y0 = _mm_xor_si128(t0, t1);
        const __m128i y1 = _mm_xor_si128(t2, t0);
        __m128i r = _mm_unpacklo_epi8(y0, y1);
        if (add_to_dst) {
            r = _mm_xor_si128(r, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), r);
        i += 16u;
    }
    for (; i < end; i += 2u) {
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

/* Compile-time specialized N-way XOR (CNT in 2..8, 2x64 B unrolled vpternlogd 0x96, 0 spills). */
template <std::size_t CNT, bool Acc>
LYNX_AVX512G_FORCEINLINE void avx512_gfni_xor_step64(
    uint8_t*       dst,
    const uint8_t* s0,
    const uint8_t* s1,
    const uint8_t* s2,
    const uint8_t* s3,
    const uint8_t* s4,
    const uint8_t* s5,
    const uint8_t* s6,
    const uint8_t* s7,
    std::size_t    idx) noexcept {
    __m512i v;
    if constexpr (Acc) {
        v = _mm512_ternarylogic_epi32(_mm512_loadu_si512(dst + idx), _mm512_loadu_si512(s0 + idx), _mm512_loadu_si512(s1 + idx), 0x96);
        if constexpr (CNT >= 4u) v = _mm512_ternarylogic_epi32(v, _mm512_loadu_si512(s2 + idx), _mm512_loadu_si512(s3 + idx), 0x96);
        else if constexpr (CNT == 3u) v = _mm512_xor_si512(v, _mm512_loadu_si512(s2 + idx));
        if constexpr (CNT >= 6u) v = _mm512_ternarylogic_epi32(v, _mm512_loadu_si512(s4 + idx), _mm512_loadu_si512(s5 + idx), 0x96);
        else if constexpr (CNT == 5u) v = _mm512_xor_si512(v, _mm512_loadu_si512(s4 + idx));
        if constexpr (CNT == 8u) v = _mm512_ternarylogic_epi32(v, _mm512_loadu_si512(s6 + idx), _mm512_loadu_si512(s7 + idx), 0x96);
        else if constexpr (CNT == 7u) v = _mm512_xor_si512(v, _mm512_loadu_si512(s6 + idx));
    } else {
        if constexpr (CNT == 2u) {
            v = _mm512_xor_si512(_mm512_loadu_si512(s0 + idx), _mm512_loadu_si512(s1 + idx));
        } else {
            v = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s0 + idx), _mm512_loadu_si512(s1 + idx), _mm512_loadu_si512(s2 + idx), 0x96);
            if constexpr (CNT >= 5u) v = _mm512_ternarylogic_epi32(v, _mm512_loadu_si512(s3 + idx), _mm512_loadu_si512(s4 + idx), 0x96);
            else if constexpr (CNT == 4u) v = _mm512_xor_si512(v, _mm512_loadu_si512(s3 + idx));
            if constexpr (CNT >= 7u) v = _mm512_ternarylogic_epi32(v, _mm512_loadu_si512(s5 + idx), _mm512_loadu_si512(s6 + idx), 0x96);
            else if constexpr (CNT == 6u) v = _mm512_xor_si512(v, _mm512_loadu_si512(s5 + idx));
            if constexpr (CNT == 8u) v = _mm512_xor_si512(v, _mm512_loadu_si512(s7 + idx));
        }
    }
    _mm512_storeu_si512(dst + idx, v);
}

template <std::size_t CNT, bool Acc>
LYNX_NOINLINE void avx512_gfni_xor_nway_impl(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           src_off,
    std::size_t           len) noexcept {
    const uint8_t* const s0 = srcs[0] + src_off;
    const uint8_t* const s1 = srcs[1] + src_off;
    const uint8_t* const s2 = (CNT > 2u) ? (srcs[2] + src_off) : s0;
    const uint8_t* const s3 = (CNT > 3u) ? (srcs[3] + src_off) : s0;
    const uint8_t* const s4 = (CNT > 4u) ? (srcs[4] + src_off) : s0;
    const uint8_t* const s5 = (CNT > 5u) ? (srcs[5] + src_off) : s0;
    const uint8_t* const s6 = (CNT > 6u) ? (srcs[6] + src_off) : s0;
    const uint8_t* const s7 = (CNT > 7u) ? (srcs[7] + src_off) : s0;

    const std::size_t vec_end = len & ~std::size_t(63u);
    std::size_t i = 0u;
    for (; i + 128u <= vec_end; i += 128u) {
        avx512_gfni_xor_step64<CNT, Acc>(dst, s0, s1, s2, s3, s4, s5, s6, s7, i);
        avx512_gfni_xor_step64<CNT, Acc>(dst, s0, s1, s2, s3, s4, s5, s6, s7, i + 64u);
    }
    if (i < vec_end) {
        avx512_gfni_xor_step64<CNT, Acc>(dst, s0, s1, s2, s3, s4, s5, s6, s7, i);
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_gfni_tail_mask(len - vec_end);
        __m512i v;
        if constexpr (Acc) {
            v = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, dst + vec_end), _mm512_maskz_loadu_epi8(m, s0 + vec_end), _mm512_maskz_loadu_epi8(m, s1 + vec_end), 0x96);
            if constexpr (CNT >= 4u) v = _mm512_ternarylogic_epi32(v, _mm512_maskz_loadu_epi8(m, s2 + vec_end), _mm512_maskz_loadu_epi8(m, s3 + vec_end), 0x96);
            else if constexpr (CNT == 3u) v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(m, s2 + vec_end));
            if constexpr (CNT >= 6u) v = _mm512_ternarylogic_epi32(v, _mm512_maskz_loadu_epi8(m, s4 + vec_end), _mm512_maskz_loadu_epi8(m, s5 + vec_end), 0x96);
            else if constexpr (CNT == 5u) v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(m, s4 + vec_end));
            if constexpr (CNT == 8u) v = _mm512_ternarylogic_epi32(v, _mm512_maskz_loadu_epi8(m, s6 + vec_end), _mm512_maskz_loadu_epi8(m, s7 + vec_end), 0x96);
            else if constexpr (CNT == 7u) v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(m, s6 + vec_end));
        } else {
            if constexpr (CNT == 2u) {
                v = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, s0 + vec_end), _mm512_maskz_loadu_epi8(m, s1 + vec_end));
            } else {
                v = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, s0 + vec_end), _mm512_maskz_loadu_epi8(m, s1 + vec_end), _mm512_maskz_loadu_epi8(m, s2 + vec_end), 0x96);
                if constexpr (CNT >= 5u) v = _mm512_ternarylogic_epi32(v, _mm512_maskz_loadu_epi8(m, s3 + vec_end), _mm512_maskz_loadu_epi8(m, s4 + vec_end), 0x96);
                else if constexpr (CNT == 4u) v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(m, s3 + vec_end));
                if constexpr (CNT >= 7u) v = _mm512_ternarylogic_epi32(v, _mm512_maskz_loadu_epi8(m, s5 + vec_end), _mm512_maskz_loadu_epi8(m, s6 + vec_end), 0x96);
                else if constexpr (CNT == 6u) v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(m, s5 + vec_end));
                if constexpr (CNT == 8u) v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(m, s7 + vec_end));
            }
        }
        _mm512_mask_storeu_epi8(dst + vec_end, m, v);
    }
}

/* Fused up-to-8-way XOR chunk using compile-time specialized vpternlogd 0x96. */
inline void avx512_gfni_xor_multi_chunk(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           src_off,
    std::size_t           cnt,
    std::size_t           len,
    bool                  acc) noexcept {
    switch (cnt) {
        case 1u:
            if (acc) xor_avx512_gfni(dst, srcs[0] + src_off, len);
            else if (dst != srcs[0] + src_off) std::memmove(dst, srcs[0] + src_off, len);
            return;
        case 2u:
            if (acc) avx512_gfni_xor_nway_impl<2u, true>(dst, srcs, src_off, len);
            else     avx512_gfni_xor_nway_impl<2u, false>(dst, srcs, src_off, len);
            return;
        case 3u:
            if (acc) avx512_gfni_xor_nway_impl<3u, true>(dst, srcs, src_off, len);
            else     avx512_gfni_xor_nway_impl<3u, false>(dst, srcs, src_off, len);
            return;
        case 4u:
            if (acc) avx512_gfni_xor_nway_impl<4u, true>(dst, srcs, src_off, len);
            else     avx512_gfni_xor_nway_impl<4u, false>(dst, srcs, src_off, len);
            return;
        case 5u:
            if (acc) avx512_gfni_xor_nway_impl<5u, true>(dst, srcs, src_off, len);
            else     avx512_gfni_xor_nway_impl<5u, false>(dst, srcs, src_off, len);
            return;
        case 6u:
            if (acc) avx512_gfni_xor_nway_impl<6u, true>(dst, srcs, src_off, len);
            else     avx512_gfni_xor_nway_impl<6u, false>(dst, srcs, src_off, len);
            return;
        case 7u:
            if (acc) avx512_gfni_xor_nway_impl<7u, true>(dst, srcs, src_off, len);
            else     avx512_gfni_xor_nway_impl<7u, false>(dst, srcs, src_off, len);
            return;
        case 8u:
            if (acc) avx512_gfni_xor_nway_impl<8u, true>(dst, srcs, src_off, len);
            else     avx512_gfni_xor_nway_impl<8u, false>(dst, srcs, src_off, len);
            return;
        default:
            return;
    }
}

/* ========================================================================== */
/* Compile-Time Specialized GF(2^8) Micro-Tiles (RB in {2, 3, 4}, 0 spills)   */
/* ========================================================================== */

template <std::size_t RB, bool Acc>
LYNX_NOINLINE void avx512_gfni_gf8_tile_rx4_impl(
    uint8_t* const       outs[4],
    const uint8_t* const srcs[4],
    const uint8_t        cm[4][4],
    std::size_t          len) noexcept {
    const __m512i k00 = avx512_gfni_bcast512(cm[0][0]);
    const __m512i k01 = avx512_gfni_bcast512(cm[0][1]);
    const __m512i k02 = avx512_gfni_bcast512(cm[0][2]);
    const __m512i k03 = avx512_gfni_bcast512(cm[0][3]);

    const __m512i k10 = avx512_gfni_bcast512(cm[1][0]);
    const __m512i k11 = avx512_gfni_bcast512(cm[1][1]);
    const __m512i k12 = avx512_gfni_bcast512(cm[1][2]);
    const __m512i k13 = avx512_gfni_bcast512(cm[1][3]);

    const __m512i k20 = (RB >= 3u) ? avx512_gfni_bcast512(cm[2][0]) : k00;
    const __m512i k21 = (RB >= 3u) ? avx512_gfni_bcast512(cm[2][1]) : k01;
    const __m512i k22 = (RB >= 3u) ? avx512_gfni_bcast512(cm[2][2]) : k02;
    const __m512i k23 = (RB >= 3u) ? avx512_gfni_bcast512(cm[2][3]) : k03;

    const __m512i k30 = (RB >= 4u) ? avx512_gfni_bcast512(cm[3][0]) : k00;
    const __m512i k31 = (RB >= 4u) ? avx512_gfni_bcast512(cm[3][1]) : k01;
    const __m512i k32 = (RB >= 4u) ? avx512_gfni_bcast512(cm[3][2]) : k02;
    const __m512i k33 = (RB >= 4u) ? avx512_gfni_bcast512(cm[3][3]) : k03;

    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = srcs[1];
    const uint8_t* const s2 = srcs[2];
    const uint8_t* const s3 = srcs[3];
    uint8_t* const o0 = outs[0];
    uint8_t* const o1 = outs[1];
    uint8_t* const o2 = (RB >= 3u) ? outs[2] : nullptr;
    uint8_t* const o3 = (RB >= 4u) ? outs[3] : nullptr;

    const std::size_t vec_end = len & ~std::size_t(63u);
    std::size_t i = 0u;
    if constexpr (RB <= 3u) {
        for (; i + 128u <= vec_end; i += 128u) {
            {
                const __m512i x0 = _mm512_loadu_si512(s0 + i);
                const __m512i x1 = _mm512_loadu_si512(s1 + i);
                const __m512i x2 = _mm512_loadu_si512(s2 + i);
                const __m512i x3 = _mm512_loadu_si512(s3 + i);

                __m512i a0 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0), _mm512_loadu_si512(o0 + i), 0x96)
                                 : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0));
                a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x2, k02, 0), _mm512_gf2p8affine_epi64_epi8(x3, k03, 0), 0x96);
                _mm512_storeu_si512(o0 + i, a0);

                __m512i a1 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0), _mm512_loadu_si512(o1 + i), 0x96)
                                 : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0));
                a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x2, k12, 0), _mm512_gf2p8affine_epi64_epi8(x3, k13, 0), 0x96);
                _mm512_storeu_si512(o1 + i, a1);

                if constexpr (RB >= 3u) {
                    __m512i a2 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k20, 0), _mm512_gf2p8affine_epi64_epi8(x1, k21, 0), _mm512_loadu_si512(o2 + i), 0x96)
                                     : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k20, 0), _mm512_gf2p8affine_epi64_epi8(x1, k21, 0));
                    a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8affine_epi64_epi8(x2, k22, 0), _mm512_gf2p8affine_epi64_epi8(x3, k23, 0), 0x96);
                    _mm512_storeu_si512(o2 + i, a2);
                }
            }
            {
                const __m512i x0 = _mm512_loadu_si512(s0 + i + 64u);
                const __m512i x1 = _mm512_loadu_si512(s1 + i + 64u);
                const __m512i x2 = _mm512_loadu_si512(s2 + i + 64u);
                const __m512i x3 = _mm512_loadu_si512(s3 + i + 64u);

                __m512i a0 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0), _mm512_loadu_si512(o0 + i + 64u), 0x96)
                                 : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0));
                a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x2, k02, 0), _mm512_gf2p8affine_epi64_epi8(x3, k03, 0), 0x96);
                _mm512_storeu_si512(o0 + i + 64u, a0);

                __m512i a1 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0), _mm512_loadu_si512(o1 + i + 64u), 0x96)
                                 : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0));
                a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x2, k12, 0), _mm512_gf2p8affine_epi64_epi8(x3, k13, 0), 0x96);
                _mm512_storeu_si512(o1 + i + 64u, a1);

                if constexpr (RB >= 3u) {
                    __m512i a2 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k20, 0), _mm512_gf2p8affine_epi64_epi8(x1, k21, 0), _mm512_loadu_si512(o2 + i + 64u), 0x96)
                                     : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k20, 0), _mm512_gf2p8affine_epi64_epi8(x1, k21, 0));
                    a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8affine_epi64_epi8(x2, k22, 0), _mm512_gf2p8affine_epi64_epi8(x3, k23, 0), 0x96);
                    _mm512_storeu_si512(o2 + i + 64u, a2);
                }
            }
        }
    }
    for (; i < vec_end; i += 64u) {
        const __m512i x0 = _mm512_loadu_si512(s0 + i);
        const __m512i x1 = _mm512_loadu_si512(s1 + i);
        const __m512i x2 = _mm512_loadu_si512(s2 + i);
        const __m512i x3 = _mm512_loadu_si512(s3 + i);

        __m512i a0 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0), _mm512_loadu_si512(o0 + i), 0x96)
                         : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0));
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x2, k02, 0), _mm512_gf2p8affine_epi64_epi8(x3, k03, 0), 0x96);
        _mm512_storeu_si512(o0 + i, a0);

        __m512i a1 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0), _mm512_loadu_si512(o1 + i), 0x96)
                         : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0));
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x2, k12, 0), _mm512_gf2p8affine_epi64_epi8(x3, k13, 0), 0x96);
        _mm512_storeu_si512(o1 + i, a1);

        if constexpr (RB >= 3u) {
            __m512i a2 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k20, 0), _mm512_gf2p8affine_epi64_epi8(x1, k21, 0), _mm512_loadu_si512(o2 + i), 0x96)
                             : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k20, 0), _mm512_gf2p8affine_epi64_epi8(x1, k21, 0));
            a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8affine_epi64_epi8(x2, k22, 0), _mm512_gf2p8affine_epi64_epi8(x3, k23, 0), 0x96);
            _mm512_storeu_si512(o2 + i, a2);
        }
        if constexpr (RB >= 4u) {
            __m512i a3 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k30, 0), _mm512_gf2p8affine_epi64_epi8(x1, k31, 0), _mm512_loadu_si512(o3 + i), 0x96)
                             : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k30, 0), _mm512_gf2p8affine_epi64_epi8(x1, k31, 0));
            a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8affine_epi64_epi8(x2, k32, 0), _mm512_gf2p8affine_epi64_epi8(x3, k33, 0), 0x96);
            _mm512_storeu_si512(o3 + i, a3);
        }
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_gfni_tail_mask(len - vec_end);
        const __m512i x0 = _mm512_maskz_loadu_epi8(m, s0 + vec_end);
        const __m512i x1 = _mm512_maskz_loadu_epi8(m, s1 + vec_end);
        const __m512i x2 = _mm512_maskz_loadu_epi8(m, s2 + vec_end);
        const __m512i x3 = _mm512_maskz_loadu_epi8(m, s3 + vec_end);

        __m512i a0 = Acc ? _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, o0 + vec_end), _mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0), 0x96)
                         : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0));
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x2, k02, 0), _mm512_gf2p8affine_epi64_epi8(x3, k03, 0), 0x96);
        _mm512_mask_storeu_epi8(o0 + vec_end, m, a0);

        __m512i a1 = Acc ? _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, o1 + vec_end), _mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0), 0x96)
                         : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0));
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x2, k12, 0), _mm512_gf2p8affine_epi64_epi8(x3, k13, 0), 0x96);
        _mm512_mask_storeu_epi8(o1 + vec_end, m, a1);

        if constexpr (RB >= 3u) {
            __m512i a2 = Acc ? _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, o2 + vec_end), _mm512_gf2p8affine_epi64_epi8(x0, k20, 0), _mm512_gf2p8affine_epi64_epi8(x1, k21, 0), 0x96)
                             : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k20, 0), _mm512_gf2p8affine_epi64_epi8(x1, k21, 0));
            a2 = _mm512_ternarylogic_epi32(a2, _mm512_gf2p8affine_epi64_epi8(x2, k22, 0), _mm512_gf2p8affine_epi64_epi8(x3, k23, 0), 0x96);
            _mm512_mask_storeu_epi8(o2 + vec_end, m, a2);
        }
        if constexpr (RB >= 4u) {
            __m512i a3 = Acc ? _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, o3 + vec_end), _mm512_gf2p8affine_epi64_epi8(x0, k30, 0), _mm512_gf2p8affine_epi64_epi8(x1, k31, 0), 0x96)
                             : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k30, 0), _mm512_gf2p8affine_epi64_epi8(x1, k31, 0));
            a3 = _mm512_ternarylogic_epi32(a3, _mm512_gf2p8affine_epi64_epi8(x2, k32, 0), _mm512_gf2p8affine_epi64_epi8(x3, k33, 0), 0x96);
            _mm512_mask_storeu_epi8(o3 + vec_end, m, a3);
        }
    }
}

/* 2-row x 8-col hoisted-broadcast GFNI tile (16 coeff + 2 data + 2 acc + 2 tmp = 22 ZMMs, 0 spills). */
template <bool Acc>
LYNX_NOINLINE void avx512_gfni_gf8_tile_2x8_impl(
    uint8_t* const       outs[2],
    const uint8_t* const srcs[8],
    const uint8_t        cm[2][8],
    std::size_t          len) noexcept {
    const __m512i k00 = avx512_gfni_bcast512(cm[0][0]), k01 = avx512_gfni_bcast512(cm[0][1]);
    const __m512i k02 = avx512_gfni_bcast512(cm[0][2]), k03 = avx512_gfni_bcast512(cm[0][3]);
    const __m512i k04 = avx512_gfni_bcast512(cm[0][4]), k05 = avx512_gfni_bcast512(cm[0][5]);
    const __m512i k06 = avx512_gfni_bcast512(cm[0][6]), k07 = avx512_gfni_bcast512(cm[0][7]);

    const __m512i k10 = avx512_gfni_bcast512(cm[1][0]), k11 = avx512_gfni_bcast512(cm[1][1]);
    const __m512i k12 = avx512_gfni_bcast512(cm[1][2]), k13 = avx512_gfni_bcast512(cm[1][3]);
    const __m512i k14 = avx512_gfni_bcast512(cm[1][4]), k15 = avx512_gfni_bcast512(cm[1][5]);
    const __m512i k16 = avx512_gfni_bcast512(cm[1][6]), k17 = avx512_gfni_bcast512(cm[1][7]);

    const uint8_t* const s0 = srcs[0], * const s1 = srcs[1], * const s2 = srcs[2], * const s3 = srcs[3];
    const uint8_t* const s4 = srcs[4], * const s5 = srcs[5], * const s6 = srcs[6], * const s7 = srcs[7];
    uint8_t* const o0 = outs[0], * const o1 = outs[1];

    const std::size_t vec_end = len & ~std::size_t(63u);
    for (std::size_t i = 0u; i < vec_end; i += 64u) {
        __m512i x0 = _mm512_loadu_si512(s0 + i);
        __m512i x1 = _mm512_loadu_si512(s1 + i);
        __m512i a0 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0), _mm512_loadu_si512(o0 + i), 0x96)
                         : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0));
        __m512i a1 = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0), _mm512_loadu_si512(o1 + i), 0x96)
                         : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0));
        x0 = _mm512_loadu_si512(s2 + i);
        x1 = _mm512_loadu_si512(s3 + i);
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x0, k02, 0), _mm512_gf2p8affine_epi64_epi8(x1, k03, 0), 0x96);
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x0, k12, 0), _mm512_gf2p8affine_epi64_epi8(x1, k13, 0), 0x96);
        x0 = _mm512_loadu_si512(s4 + i);
        x1 = _mm512_loadu_si512(s5 + i);
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x0, k04, 0), _mm512_gf2p8affine_epi64_epi8(x1, k05, 0), 0x96);
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x0, k14, 0), _mm512_gf2p8affine_epi64_epi8(x1, k15, 0), 0x96);
        x0 = _mm512_loadu_si512(s6 + i);
        x1 = _mm512_loadu_si512(s7 + i);
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x0, k06, 0), _mm512_gf2p8affine_epi64_epi8(x1, k07, 0), 0x96);
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x0, k16, 0), _mm512_gf2p8affine_epi64_epi8(x1, k17, 0), 0x96);
        _mm512_storeu_si512(o0 + i, a0);
        _mm512_storeu_si512(o1 + i, a1);
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_gfni_tail_mask(len - vec_end);
        __m512i x0 = _mm512_maskz_loadu_epi8(m, s0 + vec_end);
        __m512i x1 = _mm512_maskz_loadu_epi8(m, s1 + vec_end);
        __m512i a0 = Acc ? _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, o0 + vec_end), _mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0), 0x96)
                         : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k00, 0), _mm512_gf2p8affine_epi64_epi8(x1, k01, 0));
        __m512i a1 = Acc ? _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, o1 + vec_end), _mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0), 0x96)
                         : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, k10, 0), _mm512_gf2p8affine_epi64_epi8(x1, k11, 0));
        x0 = _mm512_maskz_loadu_epi8(m, s2 + vec_end);
        x1 = _mm512_maskz_loadu_epi8(m, s3 + vec_end);
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x0, k02, 0), _mm512_gf2p8affine_epi64_epi8(x1, k03, 0), 0x96);
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x0, k12, 0), _mm512_gf2p8affine_epi64_epi8(x1, k13, 0), 0x96);
        x0 = _mm512_maskz_loadu_epi8(m, s4 + vec_end);
        x1 = _mm512_maskz_loadu_epi8(m, s5 + vec_end);
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x0, k04, 0), _mm512_gf2p8affine_epi64_epi8(x1, k05, 0), 0x96);
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x0, k14, 0), _mm512_gf2p8affine_epi64_epi8(x1, k15, 0), 0x96);
        x0 = _mm512_maskz_loadu_epi8(m, s6 + vec_end);
        x1 = _mm512_maskz_loadu_epi8(m, s7 + vec_end);
        a0 = _mm512_ternarylogic_epi32(a0, _mm512_gf2p8affine_epi64_epi8(x0, k06, 0), _mm512_gf2p8affine_epi64_epi8(x1, k07, 0), 0x96);
        a1 = _mm512_ternarylogic_epi32(a1, _mm512_gf2p8affine_epi64_epi8(x0, k16, 0), _mm512_gf2p8affine_epi64_epi8(x1, k17, 0), 0x96);
        _mm512_mask_storeu_epi8(o0 + vec_end, m, a0);
        _mm512_mask_storeu_epi8(o1 + vec_end, m, a1);
    }
}

/* Compile-time specialized tail tile (RB in {2,3,4}, CB in {1,2,3}, 0 runtime branches, 0 spills). */
template <std::size_t RB, std::size_t CB, bool Acc>
LYNX_NOINLINE void avx512_gfni_gf8_tile_rc_impl(
    uint8_t* const       outs[4],
    const uint8_t* const srcs[4],
    const uint8_t        cm[4][4],
    std::size_t          len) noexcept {
    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = (CB > 1u) ? srcs[1] : s0;
    const uint8_t* const s2 = (CB > 2u) ? srcs[2] : s0;
    uint8_t* const o0 = outs[0];
    uint8_t* const o1 = outs[1];
    uint8_t* const o2 = (RB >= 3u) ? outs[2] : o0;
    uint8_t* const o3 = (RB >= 4u) ? outs[3] : o0;

    const __m512i k00 = avx512_gfni_bcast512(cm[0][0]);
    const __m512i k01 = (CB > 1u) ? avx512_gfni_bcast512(cm[0][1]) : k00;
    const __m512i k02 = (CB > 2u) ? avx512_gfni_bcast512(cm[0][2]) : k00;
    const __m512i k10 = avx512_gfni_bcast512(cm[1][0]);
    const __m512i k11 = (CB > 1u) ? avx512_gfni_bcast512(cm[1][1]) : k10;
    const __m512i k12 = (CB > 2u) ? avx512_gfni_bcast512(cm[1][2]) : k10;
    const __m512i k20 = (RB >= 3u) ? avx512_gfni_bcast512(cm[2][0]) : k00;
    const __m512i k21 = (RB >= 3u && CB > 1u) ? avx512_gfni_bcast512(cm[2][1]) : k00;
    const __m512i k22 = (RB >= 3u && CB > 2u) ? avx512_gfni_bcast512(cm[2][2]) : k00;
    const __m512i k30 = (RB >= 4u) ? avx512_gfni_bcast512(cm[3][0]) : k00;
    const __m512i k31 = (RB >= 4u && CB > 1u) ? avx512_gfni_bcast512(cm[3][1]) : k00;
    const __m512i k32 = (RB >= 4u && CB > 2u) ? avx512_gfni_bcast512(cm[3][2]) : k00;

    auto apply_row = [&](uint8_t* dst_r, std::size_t idx, __m512i x0, __m512i x1, __m512i x2, __m512i c0, __m512i c1, __m512i c2) noexcept {
        __m512i a;
        if constexpr (CB == 1u) {
            a = _mm512_gf2p8affine_epi64_epi8(x0, c0, 0);
            if constexpr (Acc) a = _mm512_xor_si512(a, _mm512_loadu_si512(dst_r + idx));
        } else if constexpr (CB == 2u) {
            a = Acc ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0), _mm512_loadu_si512(dst_r + idx), 0x96)
                    : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0));
        } else {
            a = _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0), _mm512_gf2p8affine_epi64_epi8(x2, c2, 0), 0x96);
            if constexpr (Acc) a = _mm512_xor_si512(a, _mm512_loadu_si512(dst_r + idx));
        }
        _mm512_storeu_si512(dst_r + idx, a);
    };

    const std::size_t vec_end = len & ~std::size_t(63u);
    for (std::size_t i = 0u; i < vec_end; i += 64u) {
        const __m512i x0 = _mm512_loadu_si512(s0 + i);
        const __m512i x1 = (CB > 1u) ? _mm512_loadu_si512(s1 + i) : x0;
        const __m512i x2 = (CB > 2u) ? _mm512_loadu_si512(s2 + i) : x0;
        apply_row(o0, i, x0, x1, x2, k00, k01, k02);
        apply_row(o1, i, x0, x1, x2, k10, k11, k12);
        if constexpr (RB >= 3u) apply_row(o2, i, x0, x1, x2, k20, k21, k22);
        if constexpr (RB >= 4u) apply_row(o3, i, x0, x1, x2, k30, k31, k32);
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_gfni_tail_mask(len - vec_end);
        const __m512i x0 = _mm512_maskz_loadu_epi8(m, s0 + vec_end);
        const __m512i x1 = (CB > 1u) ? _mm512_maskz_loadu_epi8(m, s1 + vec_end) : x0;
        const __m512i x2 = (CB > 2u) ? _mm512_maskz_loadu_epi8(m, s2 + vec_end) : x0;
        auto apply_row_m = [&](uint8_t* dst_r, __m512i c0, __m512i c1, __m512i c2) noexcept {
            __m512i a;
            if constexpr (CB == 1u) {
                a = _mm512_gf2p8affine_epi64_epi8(x0, c0, 0);
                if constexpr (Acc) a = _mm512_xor_si512(a, _mm512_maskz_loadu_epi8(m, dst_r + vec_end));
            } else if constexpr (CB == 2u) {
                a = Acc ? _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, dst_r + vec_end), _mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0), 0x96)
                        : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0));
            } else {
                a = _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0), _mm512_gf2p8affine_epi64_epi8(x2, c2, 0), 0x96);
                if constexpr (Acc) a = _mm512_xor_si512(a, _mm512_maskz_loadu_epi8(m, dst_r + vec_end));
            }
            _mm512_mask_storeu_epi8(dst_r + vec_end, m, a);
        };
        apply_row_m(o0, k00, k01, k02);
        apply_row_m(o1, k10, k11, k12);
        if constexpr (RB >= 3u) apply_row_m(o2, k20, k21, k22);
        if constexpr (RB >= 4u) apply_row_m(o3, k30, k31, k32);
    }
}

/* Dispatch tail column block cb in {1, 2, 3, 4}, rb in {2, 3, 4}, 0 spills. */
inline void avx512_gfni_gf8_tile_rem(
    uint8_t* const       outs[4],
    std::size_t          rb,
    const uint8_t* const srcs[4],
    std::size_t          cb,
    const uint8_t        cm[4][4],
    std::size_t          len,
    bool                 acc) noexcept {
    if (rb == 0u || cb == 0u || len == 0u) return;
    if (cb == 4u) {
        if (rb == 4u) { if (acc) avx512_gfni_gf8_tile_rx4_impl<4u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rx4_impl<4u, false>(outs, srcs, cm, len); return; }
        if (rb == 3u) { if (acc) avx512_gfni_gf8_tile_rx4_impl<3u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rx4_impl<3u, false>(outs, srcs, cm, len); return; }
        if (rb == 2u) { if (acc) avx512_gfni_gf8_tile_rx4_impl<2u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rx4_impl<2u, false>(outs, srcs, cm, len); return; }
    }
    if (rb == 4u) {
        if (cb == 3u) { if (acc) avx512_gfni_gf8_tile_rc_impl<4u, 3u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rc_impl<4u, 3u, false>(outs, srcs, cm, len); }
        else if (cb == 2u) { if (acc) avx512_gfni_gf8_tile_rc_impl<4u, 2u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rc_impl<4u, 2u, false>(outs, srcs, cm, len); }
        else { if (acc) avx512_gfni_gf8_tile_rc_impl<4u, 1u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rc_impl<4u, 1u, false>(outs, srcs, cm, len); }
    } else if (rb == 3u) {
        if (cb == 3u) { if (acc) avx512_gfni_gf8_tile_rc_impl<3u, 3u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rc_impl<3u, 3u, false>(outs, srcs, cm, len); }
        else if (cb == 2u) { if (acc) avx512_gfni_gf8_tile_rc_impl<3u, 2u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rc_impl<3u, 2u, false>(outs, srcs, cm, len); }
        else { if (acc) avx512_gfni_gf8_tile_rc_impl<3u, 1u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rc_impl<3u, 1u, false>(outs, srcs, cm, len); }
    } else if (rb == 2u) {
        if (cb == 3u) { if (acc) avx512_gfni_gf8_tile_rc_impl<2u, 3u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rc_impl<2u, 3u, false>(outs, srcs, cm, len); }
        else if (cb == 2u) { if (acc) avx512_gfni_gf8_tile_rc_impl<2u, 2u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rc_impl<2u, 2u, false>(outs, srcs, cm, len); }
        else { if (acc) avx512_gfni_gf8_tile_rc_impl<2u, 1u, true>(outs, srcs, cm, len); else avx512_gfni_gf8_tile_rc_impl<2u, 1u, false>(outs, srcs, cm, len); }
    }
}

template <std::size_t CNT, bool Acc>
LYNX_AVX512G_FORCEINLINE void avx512_gfni_lincomb_step64(
    uint8_t*       dst,
    const uint8_t* s0,
    const uint8_t* s1,
    const uint8_t* s2,
    const uint8_t* s3,
    const uint8_t* s4,
    const uint8_t* s5,
    const uint8_t* s6,
    const uint8_t* s7,
    __m512i        k0,
    __m512i        k1,
    __m512i        k2,
    __m512i        k3,
    __m512i        k4,
    __m512i        k5,
    __m512i        k6,
    __m512i        k7,
    std::size_t    idx) noexcept {
    __m512i v;
    if constexpr (CNT == 1u) {
        v = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s0 + idx), k0, 0);
        if constexpr (Acc) v = _mm512_xor_si512(v, _mm512_loadu_si512(dst + idx));
    } else {
        v = Acc ? _mm512_ternarylogic_epi32(_mm512_loadu_si512(dst + idx), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s0 + idx), k0, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s1 + idx), k1, 0), 0x96)
                : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s0 + idx), k0, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s1 + idx), k1, 0));
        if constexpr (CNT >= 4u) v = _mm512_ternarylogic_epi32(v, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s2 + idx), k2, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s3 + idx), k3, 0), 0x96);
        else if constexpr (CNT == 3u) v = _mm512_xor_si512(v, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s2 + idx), k2, 0));
        if constexpr (CNT >= 6u) v = _mm512_ternarylogic_epi32(v, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s4 + idx), k4, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s5 + idx), k5, 0), 0x96);
        else if constexpr (CNT == 5u) v = _mm512_xor_si512(v, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s4 + idx), k4, 0));
        if constexpr (CNT == 8u) v = _mm512_ternarylogic_epi32(v, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s6 + idx), k6, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s7 + idx), k7, 0), 0x96);
        else if constexpr (CNT == 7u) v = _mm512_xor_si512(v, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s6 + idx), k6, 0));
    }
    _mm512_storeu_si512(dst + idx, v);
}

/* Compile-time specialized N-way GF(2^8) lincomb (CNT in 1..8, 2x64B unrolled vpternlogd, <= 16 ZMMs, 0 spills). */
template <std::size_t CNT, bool Acc>
LYNX_NOINLINE void avx512_gfni_gf8_lincomb_nway_impl(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        cf,
    std::size_t           len) noexcept {
    const __m512i k0 = avx512_gfni_bcast512(cf[0]);
    const __m512i k1 = (CNT > 1u) ? avx512_gfni_bcast512(cf[1]) : k0;
    const __m512i k2 = (CNT > 2u) ? avx512_gfni_bcast512(cf[2]) : k0;
    const __m512i k3 = (CNT > 3u) ? avx512_gfni_bcast512(cf[3]) : k0;
    const __m512i k4 = (CNT > 4u) ? avx512_gfni_bcast512(cf[4]) : k0;
    const __m512i k5 = (CNT > 5u) ? avx512_gfni_bcast512(cf[5]) : k0;
    const __m512i k6 = (CNT > 6u) ? avx512_gfni_bcast512(cf[6]) : k0;
    const __m512i k7 = (CNT > 7u) ? avx512_gfni_bcast512(cf[7]) : k0;

    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = (CNT > 1u) ? srcs[1] : s0;
    const uint8_t* const s2 = (CNT > 2u) ? srcs[2] : s0;
    const uint8_t* const s3 = (CNT > 3u) ? srcs[3] : s0;
    const uint8_t* const s4 = (CNT > 4u) ? srcs[4] : s0;
    const uint8_t* const s5 = (CNT > 5u) ? srcs[5] : s0;
    const uint8_t* const s6 = (CNT > 6u) ? srcs[6] : s0;
    const uint8_t* const s7 = (CNT > 7u) ? srcs[7] : s0;

    const std::size_t vec_end = len & ~std::size_t(63u);
    std::size_t i = 0u;
    for (; i + 128u <= vec_end; i += 128u) {
        avx512_gfni_lincomb_step64<CNT, Acc>(dst, s0, s1, s2, s3, s4, s5, s6, s7, k0, k1, k2, k3, k4, k5, k6, k7, i);
        avx512_gfni_lincomb_step64<CNT, Acc>(dst, s0, s1, s2, s3, s4, s5, s6, s7, k0, k1, k2, k3, k4, k5, k6, k7, i + 64u);
    }
    if (i < vec_end) {
        avx512_gfni_lincomb_step64<CNT, Acc>(dst, s0, s1, s2, s3, s4, s5, s6, s7, k0, k1, k2, k3, k4, k5, k6, k7, i);
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_gfni_tail_mask(len - vec_end);
        __m512i v;
        if constexpr (CNT == 1u) {
            v = _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s0 + vec_end), k0, 0);
            if constexpr (Acc) v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(m, dst + vec_end));
        } else {
            v = Acc ? _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, dst + vec_end), _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s0 + vec_end), k0, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s1 + vec_end), k1, 0), 0x96)
                    : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s0 + vec_end), k0, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s1 + vec_end), k1, 0));
            if constexpr (CNT >= 4u) v = _mm512_ternarylogic_epi32(v, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s2 + vec_end), k2, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s3 + vec_end), k3, 0), 0x96);
            else if constexpr (CNT == 3u) v = _mm512_xor_si512(v, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s2 + vec_end), k2, 0));
            if constexpr (CNT >= 6u) v = _mm512_ternarylogic_epi32(v, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s4 + vec_end), k4, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s5 + vec_end), k5, 0), 0x96);
            else if constexpr (CNT == 5u) v = _mm512_xor_si512(v, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s4 + vec_end), k4, 0));
            if constexpr (CNT == 8u) v = _mm512_ternarylogic_epi32(v, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s6 + vec_end), k6, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s7 + vec_end), k7, 0), 0x96);
            else if constexpr (CNT == 7u) v = _mm512_xor_si512(v, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, s6 + vec_end), k6, 0));
        }
        _mm512_mask_storeu_epi8(dst + vec_end, m, v);
    }
}

inline void avx512_gfni_gf8_lincomb_chunk(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        cf,
    std::size_t           cnt,
    std::size_t           len,
    bool                  acc) noexcept {
    switch (cnt) {
        case 1u:
            if (acc) avx512_gfni_gf8_lincomb_nway_impl<1u, true>(dst, srcs, cf, len);
            else     avx512_gfni_gf8_lincomb_nway_impl<1u, false>(dst, srcs, cf, len);
            return;
        case 2u:
            if (acc) avx512_gfni_gf8_lincomb_nway_impl<2u, true>(dst, srcs, cf, len);
            else     avx512_gfni_gf8_lincomb_nway_impl<2u, false>(dst, srcs, cf, len);
            return;
        case 3u:
            if (acc) avx512_gfni_gf8_lincomb_nway_impl<3u, true>(dst, srcs, cf, len);
            else     avx512_gfni_gf8_lincomb_nway_impl<3u, false>(dst, srcs, cf, len);
            return;
        case 4u:
            if (acc) avx512_gfni_gf8_lincomb_nway_impl<4u, true>(dst, srcs, cf, len);
            else     avx512_gfni_gf8_lincomb_nway_impl<4u, false>(dst, srcs, cf, len);
            return;
        case 5u:
            if (acc) avx512_gfni_gf8_lincomb_nway_impl<5u, true>(dst, srcs, cf, len);
            else     avx512_gfni_gf8_lincomb_nway_impl<5u, false>(dst, srcs, cf, len);
            return;
        case 6u:
            if (acc) avx512_gfni_gf8_lincomb_nway_impl<6u, true>(dst, srcs, cf, len);
            else     avx512_gfni_gf8_lincomb_nway_impl<6u, false>(dst, srcs, cf, len);
            return;
        case 7u:
            if (acc) avx512_gfni_gf8_lincomb_nway_impl<7u, true>(dst, srcs, cf, len);
            else     avx512_gfni_gf8_lincomb_nway_impl<7u, false>(dst, srcs, cf, len);
            return;
        case 8u:
            if (acc) avx512_gfni_gf8_lincomb_nway_impl<8u, true>(dst, srcs, cf, len);
            else     avx512_gfni_gf8_lincomb_nway_impl<8u, false>(dst, srcs, cf, len);
            return;
        default:
            return;
    }
}

/* ========================================================================== */
/* Hoisted-Broadcast & In-Register GF(2^16) Micro-Kernels (0 ZMM spills)      */
/* ========================================================================== */

constexpr std::size_t kAvx512GfniGf16Row1Lane = 8192u; /* 16 KiB strip for rb==1 */
constexpr std::size_t kAvx512GfniGf16Row1Pad  = 8256u; /* 129*64B -> 0 4K aliasing */
constexpr std::size_t kAvx512GfniGf16RxLane   = 1024u; /* 2 KiB strip for rb in {2,3} */
constexpr std::size_t kAvx512GfniGf16RxPad    = 1088u; /* 17*64B  -> 0 4K aliasing */
constexpr std::size_t kAvx512GfniGf16ColTile  = 64u;   /* <= 64 active cols per chunk for rb==4 */

constexpr std::size_t kAvx512GfniGf32Row1Lane = 4096u; /* 16 KiB strip for rb==1 */
constexpr std::size_t kAvx512GfniGf32Row1Pad  = 4160u; /* 65*64B  -> 0 4K aliasing */
constexpr std::size_t kAvx512GfniGf32Lane     = 1024u; /* 4 KiB strip for rb>=2 */

/* 1-row x 4-col hoisted-broadcast fused GF(2^16) kernel (19 ZMMs -> 0 spills). */
template <bool Init>
LYNX_NOINLINE void avx512_gfni_gf16_row1_4col(
    uint8_t*       alo,
    uint8_t*       ahi,
    const uint8_t* s0, uint8_t k0_0, uint8_t k1b_0, uint8_t k01_0,
    const uint8_t* s1, uint8_t k0_1, uint8_t k1b_1, uint8_t k01_1,
    const uint8_t* s2, uint8_t k0_2, uint8_t k1b_2, uint8_t k01_2,
    const uint8_t* s3, uint8_t k0_3, uint8_t k1b_3, uint8_t k01_3,
    std::size_t    vec_end) noexcept {
    const __m512i deint = avx512_gfni_deint_mask512();
    const __m512i v0_0 = avx512_gfni_bcast512(k0_0), v1_0 = avx512_gfni_bcast512(k1b_0), vm_0 = avx512_gfni_bcast512(k01_0);
    const __m512i v0_1 = avx512_gfni_bcast512(k0_1), v1_1 = avx512_gfni_bcast512(k1b_1), vm_1 = avx512_gfni_bcast512(k01_1);
    const __m512i v0_2 = avx512_gfni_bcast512(k0_2), v1_2 = avx512_gfni_bcast512(k1b_2), vm_2 = avx512_gfni_bcast512(k01_2);
    const __m512i v0_3 = avx512_gfni_bcast512(k0_3), v1_3 = avx512_gfni_bcast512(k1b_3), vm_3 = avx512_gfni_bcast512(k01_3);
    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
        __m512i rl = Init ? _mm512_load_si512(alo + li) : _mm512_setzero_si512();
        __m512i rh = Init ? _mm512_load_si512(ahi + li) : _mm512_setzero_si512();
        {
            const __m512i a0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s0 + i),       deint);
            const __m512i a1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s0 + i + 64u), deint);
            const __m512i x0 = _mm512_unpacklo_epi64(a0, a1);
            const __m512i x1 = _mm512_unpackhi_epi64(a0, a1);
            const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, v0_0, 0);
            rl = _mm512_ternarylogic_epi32(rl, t0, _mm512_gf2p8affine_epi64_epi8(x1, v1_0, 0), 0x96);
            rh = _mm512_ternarylogic_epi32(rh, t0, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x0, x1), vm_0, 0), 0x96);
        }
        {
            const __m512i a0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s1 + i),       deint);
            const __m512i a1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s1 + i + 64u), deint);
            const __m512i x0 = _mm512_unpacklo_epi64(a0, a1);
            const __m512i x1 = _mm512_unpackhi_epi64(a0, a1);
            const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, v0_1, 0);
            rl = _mm512_ternarylogic_epi32(rl, t0, _mm512_gf2p8affine_epi64_epi8(x1, v1_1, 0), 0x96);
            rh = _mm512_ternarylogic_epi32(rh, t0, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x0, x1), vm_1, 0), 0x96);
        }
        {
            const __m512i a0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s2 + i),       deint);
            const __m512i a1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s2 + i + 64u), deint);
            const __m512i x0 = _mm512_unpacklo_epi64(a0, a1);
            const __m512i x1 = _mm512_unpackhi_epi64(a0, a1);
            const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, v0_2, 0);
            rl = _mm512_ternarylogic_epi32(rl, t0, _mm512_gf2p8affine_epi64_epi8(x1, v1_2, 0), 0x96);
            rh = _mm512_ternarylogic_epi32(rh, t0, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x0, x1), vm_2, 0), 0x96);
        }
        {
            const __m512i a0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s3 + i),       deint);
            const __m512i a1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s3 + i + 64u), deint);
            const __m512i x0 = _mm512_unpacklo_epi64(a0, a1);
            const __m512i x1 = _mm512_unpackhi_epi64(a0, a1);
            const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, v0_3, 0);
            rl = _mm512_ternarylogic_epi32(rl, t0, _mm512_gf2p8affine_epi64_epi8(x1, v1_3, 0), 0x96);
            rh = _mm512_ternarylogic_epi32(rh, t0, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x0, x1), vm_3, 0), 0x96);
        }
        _mm512_store_si512(alo + li, rl);
        _mm512_store_si512(ahi + li, rh);
    }
}

/* 1-row x 1-col hoisted-broadcast GF(2^16) kernel (9 ZMMs -> 0 spills). */
template <bool Init>
LYNX_NOINLINE void avx512_gfni_gf16_row1_1col(
    uint8_t*       alo,
    uint8_t*       ahi,
    const uint8_t* src,
    uint8_t        k0,
    uint8_t        k1b,
    uint8_t        k01,
    std::size_t    vec_end) noexcept {
    const __m512i deint = avx512_gfni_deint_mask512();
    const __m512i v0 = avx512_gfni_bcast512(k0);
    const __m512i v1 = avx512_gfni_bcast512(k1b);
    const __m512i vm = avx512_gfni_bcast512(k01);
    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
        const __m512i a0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i),       deint);
        const __m512i a1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), deint);
        const __m512i x0 = _mm512_unpacklo_epi64(a0, a1);
        const __m512i x1 = _mm512_unpackhi_epi64(a0, a1);
        const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, v0, 0);
        const __m512i t1 = _mm512_gf2p8affine_epi64_epi8(x1, v1, 0);
        const __m512i t2 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x0, x1), vm, 0);
        _mm512_store_si512(alo + li, Init ? _mm512_ternarylogic_epi32(_mm512_load_si512(alo + li), t0, t1, 0x96) : _mm512_xor_si512(t0, t1));
        _mm512_store_si512(ahi + li, Init ? _mm512_ternarylogic_epi32(_mm512_load_si512(ahi + li), t0, t2, 0x96) : _mm512_xor_si512(t0, t2));
    }
}

/* RB in {2, 3} x 1-col hoisted-broadcast L1D-hot GF(2^16) kernel (<= 16 ZMMs -> 0 spills, 0 4K aliasing). */
template <std::size_t RB, bool Init>
LYNX_NOINLINE void avx512_gfni_gf16_rx1_col(
    uint8_t*       l0, uint8_t* h0,
    uint8_t*       l1, uint8_t* h1,
    uint8_t*       l2, uint8_t* h2,
    const uint8_t* src,
    const uint8_t  k0[3],
    const uint8_t  k1b[3],
    const uint8_t  k01[3],
    std::size_t    vec_end) noexcept {
    const __m512i deint = avx512_gfni_deint_mask512();
    const __m512i v0_0 = avx512_gfni_bcast512(k0[0]), v1_0 = avx512_gfni_bcast512(k1b[0]), vm_0 = avx512_gfni_bcast512(k01[0]);
    const __m512i v0_1 = avx512_gfni_bcast512(k0[1]), v1_1 = avx512_gfni_bcast512(k1b[1]), vm_1 = avx512_gfni_bcast512(k01[1]);
    const __m512i v0_2 = (RB >= 3u) ? avx512_gfni_bcast512(k0[2])  : v0_0;
    const __m512i v1_2 = (RB >= 3u) ? avx512_gfni_bcast512(k1b[2]) : v1_0;
    const __m512i vm_2 = (RB >= 3u) ? avx512_gfni_bcast512(k01[2]) : vm_0;

    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
        const __m512i a0  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i),       deint);
        const __m512i a1  = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), deint);
        const __m512i x0  = _mm512_unpacklo_epi64(a0, a1);
        const __m512i x1  = _mm512_unpackhi_epi64(a0, a1);
        const __m512i x01 = _mm512_xor_si512(x0, x1);
        {
            const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, v0_0, 0);
            const __m512i t1 = _mm512_gf2p8affine_epi64_epi8(x1, v1_0, 0);
            const __m512i t2 = _mm512_gf2p8affine_epi64_epi8(x01, vm_0, 0);
            _mm512_store_si512(l0 + li, Init ? _mm512_ternarylogic_epi32(_mm512_load_si512(l0 + li), t0, t1, 0x96) : _mm512_xor_si512(t0, t1));
            _mm512_store_si512(h0 + li, Init ? _mm512_ternarylogic_epi32(_mm512_load_si512(h0 + li), t0, t2, 0x96) : _mm512_xor_si512(t0, t2));
        }
        {
            const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, v0_1, 0);
            const __m512i t1 = _mm512_gf2p8affine_epi64_epi8(x1, v1_1, 0);
            const __m512i t2 = _mm512_gf2p8affine_epi64_epi8(x01, vm_1, 0);
            _mm512_store_si512(l1 + li, Init ? _mm512_ternarylogic_epi32(_mm512_load_si512(l1 + li), t0, t1, 0x96) : _mm512_xor_si512(t0, t1));
            _mm512_store_si512(h1 + li, Init ? _mm512_ternarylogic_epi32(_mm512_load_si512(h1 + li), t0, t2, 0x96) : _mm512_xor_si512(t0, t2));
        }
        if constexpr (RB >= 3u) {
            const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, v0_2, 0);
            const __m512i t1 = _mm512_gf2p8affine_epi64_epi8(x1, v1_2, 0);
            const __m512i t2 = _mm512_gf2p8affine_epi64_epi8(x01, vm_2, 0);
            _mm512_store_si512(l2 + li, Init ? _mm512_ternarylogic_epi32(_mm512_load_si512(l2 + li), t0, t1, 0x96) : _mm512_xor_si512(t0, t1));
            _mm512_store_si512(h2 + li, Init ? _mm512_ternarylogic_epi32(_mm512_load_si512(h2 + li), t0, t2, 0x96) : _mm512_xor_si512(t0, t2));
        }
    }
}

/* 4-row x 128 B strip IN-REGISTER accumulator GF(2^16) kernel (17 ZMMs -> 0 spills on GCC & Clang, 0 stack acc RMWs!). */
inline __m512i avx512_gfni_mul_mat64(__m512i x, const uint64_t* m64) noexcept {
    return _mm512_gf2p8affine_epi64_epi8(x, _mm512_set1_epi64(static_cast<long long>(*m64)), 0);
}

template <bool Acc>
LYNX_NOINLINE void avx512_gfni_gf16_reg4x1(
    uint8_t* const       outs[4],
    const uint8_t* const srcs[kAvx512GfniGf16ColTile],
    const uint64_t       ck[kAvx512GfniGf16ColTile][12],
    std::size_t          cnt,
    std::size_t          vec128) noexcept {
    const __m512i deint = avx512_gfni_deint_mask512();
    uint8_t* const o0 = outs[0];
    uint8_t* const o1 = outs[1];
    uint8_t* const o2 = outs[2];
    uint8_t* const o3 = outs[3];

    for (std::size_t i = 0u; i < vec128; i += 128u) {
        __m512i rl0 = _mm512_setzero_si512(), rh0 = _mm512_setzero_si512();
        __m512i rl1 = _mm512_setzero_si512(), rh1 = _mm512_setzero_si512();
        __m512i rl2 = _mm512_setzero_si512(), rh2 = _mm512_setzero_si512();
        __m512i rl3 = _mm512_setzero_si512(), rh3 = _mm512_setzero_si512();

        for (std::size_t c = 0u; c < cnt; ++c) {
            const uint8_t* const s = srcs[c] + i;
            const __m512i a0  = _mm512_shuffle_epi8(_mm512_loadu_si512(s),       deint);
            const __m512i a1  = _mm512_shuffle_epi8(_mm512_loadu_si512(s + 64u), deint);
            const __m512i x0  = _mm512_unpacklo_epi64(a0, a1);
            const __m512i x1  = _mm512_unpackhi_epi64(a0, a1);
            const __m512i x01 = _mm512_xor_si512(x0, x1);
            const uint64_t* const kc = ck[c];
            {
                const __m512i t0 = avx512_gfni_mul_mat64(x0, &kc[0]);
                rl0 = _mm512_ternarylogic_epi32(rl0, t0, avx512_gfni_mul_mat64(x1, &kc[1]), 0x96);
                rh0 = _mm512_ternarylogic_epi32(rh0, t0, avx512_gfni_mul_mat64(x01, &kc[2]), 0x96);
            }
            {
                const __m512i t0 = avx512_gfni_mul_mat64(x0, &kc[3]);
                rl1 = _mm512_ternarylogic_epi32(rl1, t0, avx512_gfni_mul_mat64(x1, &kc[4]), 0x96);
                rh1 = _mm512_ternarylogic_epi32(rh1, t0, avx512_gfni_mul_mat64(x01, &kc[5]), 0x96);
            }
            {
                const __m512i t0 = avx512_gfni_mul_mat64(x0, &kc[6]);
                rl2 = _mm512_ternarylogic_epi32(rl2, t0, avx512_gfni_mul_mat64(x1, &kc[7]), 0x96);
                rh2 = _mm512_ternarylogic_epi32(rh2, t0, avx512_gfni_mul_mat64(x01, &kc[8]), 0x96);
            }
            {
                const __m512i t0 = avx512_gfni_mul_mat64(x0, &kc[9]);
                rl3 = _mm512_ternarylogic_epi32(rl3, t0, avx512_gfni_mul_mat64(x1, &kc[10]), 0x96);
                rh3 = _mm512_ternarylogic_epi32(rh3, t0, avx512_gfni_mul_mat64(x01, &kc[11]), 0x96);
            }
        }

        if constexpr (Acc) {
            _mm512_storeu_si512(o0 + i,       _mm512_xor_si512(_mm512_loadu_si512(o0 + i),       _mm512_unpacklo_epi8(rl0, rh0)));
            _mm512_storeu_si512(o0 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(o0 + i + 64u), _mm512_unpackhi_epi8(rl0, rh0)));
            _mm512_storeu_si512(o1 + i,       _mm512_xor_si512(_mm512_loadu_si512(o1 + i),       _mm512_unpacklo_epi8(rl1, rh1)));
            _mm512_storeu_si512(o1 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(o1 + i + 64u), _mm512_unpackhi_epi8(rl1, rh1)));
            _mm512_storeu_si512(o2 + i,       _mm512_xor_si512(_mm512_loadu_si512(o2 + i),       _mm512_unpacklo_epi8(rl2, rh2)));
            _mm512_storeu_si512(o2 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(o2 + i + 64u), _mm512_unpackhi_epi8(rl2, rh2)));
            _mm512_storeu_si512(o3 + i,       _mm512_xor_si512(_mm512_loadu_si512(o3 + i),       _mm512_unpacklo_epi8(rl3, rh3)));
            _mm512_storeu_si512(o3 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(o3 + i + 64u), _mm512_unpackhi_epi8(rl3, rh3)));
        } else {
            _mm512_storeu_si512(o0 + i,       _mm512_unpacklo_epi8(rl0, rh0));
            _mm512_storeu_si512(o0 + i + 64u, _mm512_unpackhi_epi8(rl0, rh0));
            _mm512_storeu_si512(o1 + i,       _mm512_unpacklo_epi8(rl1, rh1));
            _mm512_storeu_si512(o1 + i + 64u, _mm512_unpackhi_epi8(rl1, rh1));
            _mm512_storeu_si512(o2 + i,       _mm512_unpacklo_epi8(rl2, rh2));
            _mm512_storeu_si512(o2 + i + 64u, _mm512_unpackhi_epi8(rl2, rh2));
            _mm512_storeu_si512(o3 + i,       _mm512_unpacklo_epi8(rl3, rh3));
            _mm512_storeu_si512(o3 + i + 64u, _mm512_unpackhi_epi8(rl3, rh3));
        }
    }
}

LYNX_NOINLINE void avx512_gfni_gf16_matvec_tail(
    const uint16_t*       matrix,
    std::size_t           r_start,
    std::size_t           rb,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           byte_off,
    std::size_t           rem_len,
    bool                  accumulate) noexcept {
    if (rem_len == 0u) return;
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
                else { xor_avx512_gfni(out, inp, rem_len); }
            } else if ((cf >> 8u) == 0u) {
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                if (!init) { gf8_mul_avx512_gfni(out, inp, k0, rem_len); init = true; }
                else { gf8_muladd_avx512_gfni(out, inp, k0, rem_len); }
            } else {
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                const uint8_t k1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                avx512_gfni_gf16_tail(out, inp, k0, kGf8Tables.x20[k1], static_cast<uint8_t>(k0 ^ k1), 0u, rem_len, init);
                init = true;
            }
        }
        if (!init) std::memset(out, 0, rem_len);
    }
}

/* 2- or 3-row GF(2^16) padded hoisted-broadcast L1D-hot batch helper (0 4K aliasing, 6.4 KiB stack). */
template <std::size_t RB>
LYNX_NOINLINE void avx512_gfni_gf16_batch_r23(
    const uint16_t*       matrix,
    std::size_t           r_start,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           n,
    bool                  accumulate) noexcept {
    constexpr std::size_t kStripBytes = kAvx512GfniGf16RxLane * 2u; /* 2048 B */
    alignas(64) uint8_t acc[RB * 2u][kAvx512GfniGf16RxPad];

    for (std::size_t off = 0u; off < n; off += kStripBytes) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < kStripBytes) ? rem : kStripBytes;
        const std::size_t vec_end = len & ~std::size_t(127u);
        if (vec_end > 0u) {
            bool init = false;
            for (std::size_t c = 0u; c < cols; ++c) {
                uint8_t k0[3] = {0u, 0u, 0u};
                uint8_t k1b[3] = {0u, 0u, 0u};
                uint8_t k01[3] = {0u, 0u, 0u};
                uint16_t mask_nz = 0u;
                for (std::size_t j = 0u; j < RB; ++j) {
                    const uint16_t cf = matrix[(r_start + j) * cols + c];
                    mask_nz = static_cast<uint16_t>(mask_nz | cf);
                    if (cf != 0u) {
                        const uint8_t a0 = static_cast<uint8_t>(cf & 0xFFu);
                        const uint8_t a1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                        k0[j]  = a0;
                        k1b[j] = kGf8Tables.x20[a1];
                        k01[j] = static_cast<uint8_t>(a0 ^ a1);
                    }
                }
                if (mask_nz == 0u) continue;
                uint8_t* const l2 = (RB >= 3u) ? acc[4] : nullptr;
                uint8_t* const h2 = (RB >= 3u) ? acc[5] : nullptr;
                if (init) avx512_gfni_gf16_rx1_col<RB, true>(acc[0], acc[1], acc[2], acc[3], l2, h2, inputs[c] + off, k0, k1b, k01, vec_end);
                else      avx512_gfni_gf16_rx1_col<RB, false>(acc[0], acc[1], acc[2], acc[3], l2, h2, inputs[c] + off, k0, k1b, k01, vec_end);
                init = true;
            }
            if (!init) {
                if (!accumulate) {
                    for (std::size_t j = 0u; j < RB; ++j) std::memset(outputs[r_start + j] + off, 0, vec_end);
                }
            } else {
                for (std::size_t j = 0u; j < RB; ++j) {
                    uint8_t* const out = outputs[r_start + j] + off;
                    const uint8_t* const al = acc[2u * j];
                    const uint8_t* const ah = acc[2u * j + 1u];
                    if (accumulate) {
                        for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                            const __m512i y0 = _mm512_load_si512(al + li);
                            const __m512i y1 = _mm512_load_si512(ah + li);
                            _mm512_storeu_si512(out + i,       _mm512_xor_si512(_mm512_loadu_si512(out + i),       _mm512_unpacklo_epi8(y0, y1)));
                            _mm512_storeu_si512(out + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(out + i + 64u), _mm512_unpackhi_epi8(y0, y1)));
                        }
                    } else {
                        for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                            const __m512i y0 = _mm512_load_si512(al + li);
                            const __m512i y1 = _mm512_load_si512(ah + li);
                            _mm512_storeu_si512(out + i,       _mm512_unpacklo_epi8(y0, y1));
                            _mm512_storeu_si512(out + i + 64u, _mm512_unpackhi_epi8(y0, y1));
                        }
                    }
                }
            }
        }
        if (vec_end < len) {
            avx512_gfni_gf16_matvec_tail(matrix, r_start, RB, cols, inputs, outputs, off + vec_end, len - vec_end, accumulate);
        }
    }
}

/* 1-row GF(2^16) 16 KiB strip-tiled hoisted-broadcast 4-col kernel (0 4K aliasing, 16.1 KiB stack). */
LYNX_NOINLINE void avx512_gfni_gf16_batch_row1(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           n,
    bool                  accumulate) noexcept {
    if (cols <= 64u) {
        uint8_t c8[64];
        bool pure_gf8 = true;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint16_t cf = row[c];
            if ((cf >> 8u) != 0u) { pure_gf8 = false; break; }
            c8[c] = static_cast<uint8_t>(cf & 0xFFu);
        }
        if (pure_gf8) {
            gf8_lincomb_avx512_gfni(out_row, inputs, c8, cols, n, accumulate);
            return;
        }
    }
    constexpr std::size_t kStripBytes = kAvx512GfniGf16Row1Lane * 2u; /* 16384 B */
    alignas(64) uint8_t acc[2][kAvx512GfniGf16Row1Pad];

    for (std::size_t off = 0u; off < n; off += kStripBytes) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < kStripBytes) ? rem : kStripBytes;
        const std::size_t vec_end = len & ~std::size_t(127u);

        if (vec_end > 0u) {
            bool init = false;
            const uint8_t* sp[4];
            uint8_t ck0[4], ck1b[4], ck01[4];
            std::size_t cb = 0u;
            for (std::size_t c = 0u; c < cols; ++c) {
                const uint16_t cf = row[c];
                if (cf == 0u) continue;
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                const uint8_t k1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                sp[cb]   = inputs[c] + off;
                ck0[cb]  = k0;
                ck1b[cb] = kGf8Tables.x20[k1];
                ck01[cb] = static_cast<uint8_t>(k0 ^ k1);
                ++cb;
                if (cb == 4u) {
                    if (init) avx512_gfni_gf16_row1_4col<true>(acc[0], acc[1], sp[0], ck0[0], ck1b[0], ck01[0], sp[1], ck0[1], ck1b[1], ck01[1], sp[2], ck0[2], ck1b[2], ck01[2], sp[3], ck0[3], ck1b[3], ck01[3], vec_end);
                    else      avx512_gfni_gf16_row1_4col<false>(acc[0], acc[1], sp[0], ck0[0], ck1b[0], ck01[0], sp[1], ck0[1], ck1b[1], ck01[1], sp[2], ck0[2], ck1b[2], ck01[2], sp[3], ck0[3], ck1b[3], ck01[3], vec_end);
                    init = true;
                    cb = 0u;
                }
            }
            for (std::size_t q = 0u; q < cb; ++q) {
                if (init) avx512_gfni_gf16_row1_1col<true>(acc[0], acc[1], sp[q], ck0[q], ck1b[q], ck01[q], vec_end);
                else      avx512_gfni_gf16_row1_1col<false>(acc[0], acc[1], sp[q], ck0[q], ck1b[q], ck01[q], vec_end);
                init = true;
            }
            uint8_t* const out = out_row + off;
            if (!init) {
                if (!accumulate) std::memset(out, 0, vec_end);
            } else if (accumulate) {
                for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                    const __m512i y0 = _mm512_load_si512(acc[0] + li);
                    const __m512i y1 = _mm512_load_si512(acc[1] + li);
                    _mm512_storeu_si512(out + i,       _mm512_xor_si512(_mm512_loadu_si512(out + i),       _mm512_unpacklo_epi8(y0, y1)));
                    _mm512_storeu_si512(out + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(out + i + 64u), _mm512_unpackhi_epi8(y0, y1)));
                }
            } else {
                for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                    const __m512i y0 = _mm512_load_si512(acc[0] + li);
                    const __m512i y1 = _mm512_load_si512(acc[1] + li);
                    _mm512_storeu_si512(out + i,       _mm512_unpacklo_epi8(y0, y1));
                    _mm512_storeu_si512(out + i + 64u, _mm512_unpackhi_epi8(y0, y1));
                }
            }
        }
        if (vec_end < len) {
            uint8_t* oarr[1] = {out_row};
            avx512_gfni_gf16_matvec_tail(row, 0u, 1u, cols, inputs, oarr, off + vec_end, len - vec_end, accumulate);
        }
    }
}

/* ========================================================================== */
/* Hoisted-Broadcast Fused L1D-Hot GF(2^32) Karatsuba Kernels (0 ZMM spills)  */
/* ========================================================================== */

struct Avx512GfniGf32Coeff {
    uint8_t k0_0, k0_1b, k0_01;
    uint8_t k1x_0, k1x_1b, k1x_01;
    uint8_t k01_0, k01_1b, k01_01;
};

inline Avx512GfniGf32Coeff avx512_gfni_pack_gf32_coeff(uint32_t cf) noexcept {
    Avx512GfniGf32Coeff c{};
    if (cf == 0u) return c;
    const uint16_t k0  = static_cast<uint16_t>(cf & 0xFFFFu);
    const uint16_t k1  = static_cast<uint16_t>((cf >> 16u) & 0xFFFFu);
    const uint16_t k1x = avx512_gfni_gf16_x2000(k1);
    const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
    const uint8_t a0 = static_cast<uint8_t>(k0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((k0 >> 8u) & 0xFFu);
    c.k0_0 = a0; c.k0_1b = kGf8Tables.x20[a1]; c.k0_01 = static_cast<uint8_t>(a0 ^ a1);
    const uint8_t b0 = static_cast<uint8_t>(k1x & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((k1x >> 8u) & 0xFFu);
    c.k1x_0 = b0; c.k1x_1b = kGf8Tables.x20[b1]; c.k1x_01 = static_cast<uint8_t>(b0 ^ b1);
    const uint8_t d0 = static_cast<uint8_t>(k01 & 0xFFu);
    const uint8_t d1 = static_cast<uint8_t>((k01 >> 8u) & 0xFFu);
    c.k01_0 = d0; c.k01_1b = kGf8Tables.x20[d1]; c.k01_01 = static_cast<uint8_t>(d0 ^ d1);
    return c;
}


LYNX_AVX512G_FORCEINLINE void avx512_gfni_gf32_deint_split(
    const uint8_t* s0,
    const uint8_t* s1,
    __m512i        deint,
    __m512i&       x0,
    __m512i&       x1,
    __m512i&       x2,
    __m512i&       x3) noexcept {
    const __m512i a0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s0 + 0u),  deint);
    const __m512i a1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s0 + 64u), deint);
    const __m512i b0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s1 + 0u),  deint);
    const __m512i b1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s1 + 64u), deint);
    x0 = _mm512_unpacklo_epi64(a0, a1);
    x1 = _mm512_unpackhi_epi64(a0, a1);
    x2 = _mm512_unpacklo_epi64(b0, b1);
    x3 = _mm512_unpackhi_epi64(b0, b1);
}

template <bool Init>
LYNX_AVX512G_FORCEINLINE void avx512_gfni_gf32_apply_hoisted(
    uint8_t* a0, uint8_t* a1, uint8_t* a2, uint8_t* a3,
    std::size_t li,
    __m512i x0, __m512i x1, __m512i x2, __m512i x3,
    __m512i k0_0,  __m512i k0_1b,  __m512i k0_01,
    __m512i k1x_0, __m512i k1x_1b, __m512i k1x_01,
    __m512i k01_0, __m512i k01_1b, __m512i k01_01) noexcept {
    const __m512i p0 = _mm512_gf2p8affine_epi64_epi8(x0, k0_0, 0);
    const __m512i y0 = _mm512_xor_si512(p0, _mm512_gf2p8affine_epi64_epi8(x1, k0_1b, 0));
    const __m512i y1 = _mm512_xor_si512(p0, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x0, x1), k0_01, 0));

    const __m512i p1 = _mm512_gf2p8affine_epi64_epi8(x2, k1x_0, 0);
    const __m512i r0 = _mm512_ternarylogic_epi32(y0, p1, _mm512_gf2p8affine_epi64_epi8(x3, k1x_1b, 0), 0x96);
    const __m512i r1 = _mm512_ternarylogic_epi32(y1, p1, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x2, x3), k1x_01, 0), 0x96);
    _mm512_store_si512(a0 + li, Init ? _mm512_xor_si512(_mm512_load_si512(a0 + li), r0) : r0);
    _mm512_store_si512(a1 + li, Init ? _mm512_xor_si512(_mm512_load_si512(a1 + li), r1) : r1);

    const __m512i sx0 = _mm512_xor_si512(x0, x2);
    const __m512i sx1 = _mm512_xor_si512(x1, x3);
    const __m512i p2  = _mm512_gf2p8affine_epi64_epi8(sx0, k01_0, 0);
    const __m512i r2  = _mm512_ternarylogic_epi32(y0, p2, _mm512_gf2p8affine_epi64_epi8(sx1, k01_1b, 0), 0x96);
    const __m512i r3  = _mm512_ternarylogic_epi32(y1, p2, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(sx0, sx1), k01_01, 0), 0x96);
    _mm512_store_si512(a2 + li, Init ? _mm512_xor_si512(_mm512_load_si512(a2 + li), r2) : r2);
    _mm512_store_si512(a3 + li, Init ? _mm512_xor_si512(_mm512_load_si512(a3 + li), r3) : r3);
}

/* Accumulate one GF32 lane-set into register accumulators (used by 1x2 kernels, 0 spills). */
LYNX_AVX512G_FORCEINLINE void avx512_gfni_gf32_acc_reg(
    __m512i& r0, __m512i& r1, __m512i& r2, __m512i& r3,
    __m512i x0, __m512i x1, __m512i x2, __m512i x3,
    __m512i k0_0,  __m512i k0_1b,  __m512i k0_01,
    __m512i k1x_0, __m512i k1x_1b, __m512i k1x_01,
    __m512i k01_0, __m512i k01_1b, uint8_t k01_01_b) noexcept {
    const __m512i p0 = _mm512_gf2p8affine_epi64_epi8(x0, k0_0, 0);
    const __m512i y0 = _mm512_xor_si512(p0, _mm512_gf2p8affine_epi64_epi8(x1, k0_1b, 0));
    const __m512i y1 = _mm512_xor_si512(p0, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x0, x1), k0_01, 0));

    const __m512i p1 = _mm512_gf2p8affine_epi64_epi8(x2, k1x_0, 0);
    r0 = _mm512_xor_si512(r0, _mm512_ternarylogic_epi32(y0, p1, _mm512_gf2p8affine_epi64_epi8(x3, k1x_1b, 0), 0x96));
    r1 = _mm512_xor_si512(r1, _mm512_ternarylogic_epi32(y1, p1, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x2, x3), k1x_01, 0), 0x96));

    const __m512i sx0 = _mm512_xor_si512(x0, x2);
    const __m512i sx1 = _mm512_xor_si512(x1, x3);
    const __m512i p2  = _mm512_gf2p8affine_epi64_epi8(sx0, k01_0, 0);
    r2 = _mm512_xor_si512(r2, _mm512_ternarylogic_epi32(y0, p2, _mm512_gf2p8affine_epi64_epi8(sx1, k01_1b, 0), 0x96));
    r3 = _mm512_xor_si512(r3, _mm512_ternarylogic_epi32(y1, p2, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(sx0, sx1), avx512_gfni_bcast512(k01_01_b), 0), 0x96));
}

/* 1-row x 1-col hoisted-broadcast packed GF(2^32) kernel (18 ZMMs, 0 spills). */

/* 1-row x 2-col fused packed GF(2^32) kernel (29 ZMMs, 2x fewer L1D acc RMWs, 2 DRAM streams, 0 spills). */

/* 2-row x 1-col hoisted-broadcast packed GF(2^32) kernel (28 ZMMs, 0 spills). */

/* 1-row x 1-col hoisted-broadcast split GF(2^32) kernel (multi-block coalesced, 18 ZMMs, 0 spills). */
template <bool Init>
LYNX_NOINLINE void avx512_gfni_gf32_split_1x1_blocks(
    uint8_t*                   a0,
    uint8_t*                   a1,
    uint8_t*                   a2,
    uint8_t*                   a3,
    const uint8_t*             inp_base,
    std::size_t                plane_bytes,
    std::size_t                block_stride,
    std::size_t                vec_half,
    std::size_t                nb,
    const Avx512GfniGf32Coeff& c) noexcept {
    const __m512i deint  = avx512_gfni_deint_mask512();
    const __m512i k0_0   = avx512_gfni_bcast512(c.k0_0),   k0_1b  = avx512_gfni_bcast512(c.k0_1b),  k0_01  = avx512_gfni_bcast512(c.k0_01);
    const __m512i k1x_0  = avx512_gfni_bcast512(c.k1x_0),  k1x_1b = avx512_gfni_bcast512(c.k1x_1b), k1x_01 = avx512_gfni_bcast512(c.k1x_01);
    const __m512i k01_0  = avx512_gfni_bcast512(c.k01_0),  k01_1b = avx512_gfni_bcast512(c.k01_1b), k01_01 = avx512_gfni_bcast512(c.k01_01);
    std::size_t li = 0u;
    for (std::size_t b = 0u; b < nb; ++b) {
        const uint8_t* const s0 = inp_base + b * block_stride;
        const uint8_t* const s1 = s0 + plane_bytes;
        for (std::size_t i = 0u; i < vec_half; i += 128u, li += 64u) {
            __m512i x0, x1, x2, x3;
            avx512_gfni_gf32_deint_split(s0 + i, s1 + i, deint, x0, x1, x2, x3);
            avx512_gfni_gf32_apply_hoisted<Init>(a0, a1, a2, a3, li, x0, x1, x2, x3, k0_0, k0_1b, k0_01, k1x_0, k1x_1b, k1x_01, k01_0, k01_1b, k01_01);
        }
    }
}

/* 1-row x 2-col fused split GF(2^32) kernel (multi-block coalesced, 29 ZMMs, 0 spills). */
template <bool Init>
LYNX_NOINLINE void avx512_gfni_gf32_split_1x2_blocks(
    uint8_t*                   a0,
    uint8_t*                   a1,
    uint8_t*                   a2,
    uint8_t*                   a3,
    const uint8_t*             inp0_base,
    const uint8_t*             inp1_base,
    std::size_t                plane_bytes,
    std::size_t                block_stride,
    std::size_t                vec_half,
    std::size_t                nb,
    const Avx512GfniGf32Coeff& c0,
    const Avx512GfniGf32Coeff& c1) noexcept {
    const __m512i deint    = avx512_gfni_deint_mask512();
    const __m512i c0_k0_0  = avx512_gfni_bcast512(c0.k0_0),  c0_k0_1b  = avx512_gfni_bcast512(c0.k0_1b),  c0_k0_01  = avx512_gfni_bcast512(c0.k0_01);
    const __m512i c0_k1x_0 = avx512_gfni_bcast512(c0.k1x_0), c0_k1x_1b = avx512_gfni_bcast512(c0.k1x_1b), c0_k1x_01 = avx512_gfni_bcast512(c0.k1x_01);
    const __m512i c0_k01_0 = avx512_gfni_bcast512(c0.k01_0), c0_k01_1b = avx512_gfni_bcast512(c0.k01_1b);
    const __m512i c1_k0_0  = avx512_gfni_bcast512(c1.k0_0),  c1_k0_1b  = avx512_gfni_bcast512(c1.k0_1b),  c1_k0_01  = avx512_gfni_bcast512(c1.k0_01);
    const __m512i c1_k1x_0 = avx512_gfni_bcast512(c1.k1x_0), c1_k1x_1b = avx512_gfni_bcast512(c1.k1x_1b), c1_k1x_01 = avx512_gfni_bcast512(c1.k1x_01);
    const __m512i c1_k01_0 = avx512_gfni_bcast512(c1.k01_0), c1_k01_1b = avx512_gfni_bcast512(c1.k01_1b);
    std::size_t li = 0u;
    for (std::size_t b = 0u; b < nb; ++b) {
        const uint8_t* const s0_a = inp0_base + b * block_stride;
        const uint8_t* const s1_a = s0_a + plane_bytes;
        const uint8_t* const s0_b = inp1_base + b * block_stride;
        const uint8_t* const s1_b = s0_b + plane_bytes;
        for (std::size_t i = 0u; i < vec_half; i += 128u, li += 64u) {
            __m512i r0 = Init ? _mm512_load_si512(a0 + li) : _mm512_setzero_si512();
            __m512i r1 = Init ? _mm512_load_si512(a1 + li) : _mm512_setzero_si512();
            __m512i r2 = Init ? _mm512_load_si512(a2 + li) : _mm512_setzero_si512();
            __m512i r3 = Init ? _mm512_load_si512(a3 + li) : _mm512_setzero_si512();
            __m512i x0, x1, x2, x3;
            avx512_gfni_gf32_deint_split(s0_a + i, s1_a + i, deint, x0, x1, x2, x3);
            avx512_gfni_gf32_acc_reg(r0, r1, r2, r3, x0, x1, x2, x3, c0_k0_0, c0_k0_1b, c0_k0_01, c0_k1x_0, c0_k1x_1b, c0_k1x_01, c0_k01_0, c0_k01_1b, c0.k01_01);
            avx512_gfni_gf32_deint_split(s0_b + i, s1_b + i, deint, x0, x1, x2, x3);
            avx512_gfni_gf32_acc_reg(r0, r1, r2, r3, x0, x1, x2, x3, c1_k0_0, c1_k0_1b, c1_k0_01, c1_k1x_0, c1_k1x_1b, c1_k1x_01, c1_k01_0, c1_k01_1b, c1.k01_01);
            _mm512_store_si512(a0 + li, r0);
            _mm512_store_si512(a1 + li, r1);
            _mm512_store_si512(a2 + li, r2);
            _mm512_store_si512(a3 + li, r3);
        }
    }
}

/* 2-row x 1-col hoisted-broadcast split GF(2^32) kernel (multi-block coalesced, 28 ZMMs, 0 spills). */
template <bool Init>
LYNX_NOINLINE void avx512_gfni_gf32_split_2x1_blocks(
    uint8_t*                   a0_0, uint8_t* a0_1, uint8_t* a0_2, uint8_t* a0_3,
    uint8_t*                   a1_0, uint8_t* a1_1, uint8_t* a1_2, uint8_t* a1_3,
    const uint8_t*             inp_base,
    std::size_t                plane_bytes,
    std::size_t                block_stride,
    std::size_t                vec_half,
    std::size_t                nb,
    const Avx512GfniGf32Coeff& c0,
    const Avx512GfniGf32Coeff& c1) noexcept {
    const __m512i deint    = avx512_gfni_deint_mask512();
    const __m512i r0_k0_0  = avx512_gfni_bcast512(c0.k0_0),  r0_k0_1b  = avx512_gfni_bcast512(c0.k0_1b),  r0_k0_01  = avx512_gfni_bcast512(c0.k0_01);
    const __m512i r0_k1x_0 = avx512_gfni_bcast512(c0.k1x_0), r0_k1x_1b = avx512_gfni_bcast512(c0.k1x_1b), r0_k1x_01 = avx512_gfni_bcast512(c0.k1x_01);
    const __m512i r0_k01_0 = avx512_gfni_bcast512(c0.k01_0), r0_k01_1b = avx512_gfni_bcast512(c0.k01_1b), r0_k01_01 = avx512_gfni_bcast512(c0.k01_01);
    const __m512i r1_k0_0  = avx512_gfni_bcast512(c1.k0_0),  r1_k0_1b  = avx512_gfni_bcast512(c1.k0_1b),  r1_k0_01  = avx512_gfni_bcast512(c1.k0_01);
    const __m512i r1_k1x_0 = avx512_gfni_bcast512(c1.k1x_0), r1_k1x_1b = avx512_gfni_bcast512(c1.k1x_1b), r1_k1x_01 = avx512_gfni_bcast512(c1.k1x_01);
    const __m512i r1_k01_0 = avx512_gfni_bcast512(c1.k01_0), r1_k01_1b = avx512_gfni_bcast512(c1.k01_1b), r1_k01_01 = avx512_gfni_bcast512(c1.k01_01);
    std::size_t li = 0u;
    for (std::size_t b = 0u; b < nb; ++b) {
        const uint8_t* const s0 = inp_base + b * block_stride;
        const uint8_t* const s1 = s0 + plane_bytes;
        for (std::size_t i = 0u; i < vec_half; i += 128u, li += 64u) {
            __m512i x0, x1, x2, x3;
            avx512_gfni_gf32_deint_split(s0 + i, s1 + i, deint, x0, x1, x2, x3);
            avx512_gfni_gf32_apply_hoisted<Init>(a0_0, a0_1, a0_2, a0_3, li, x0, x1, x2, x3, r0_k0_0, r0_k0_1b, r0_k0_01, r0_k1x_0, r0_k1x_1b, r0_k1x_01, r0_k01_0, r0_k01_1b, r0_k01_01);
            avx512_gfni_gf32_apply_hoisted<Init>(a1_0, a1_1, a1_2, a1_3, li, x0, x1, x2, x3, r1_k0_0, r1_k0_1b, r1_k0_01, r1_k1x_0, r1_k1x_1b, r1_k1x_01, r1_k01_0, r1_k01_1b, r1_k01_01);
        }
    }
}

/* Deinterleave packed GF(2^32) strip ONCE into L1D xb[4][lane] for reuse across 3..8 rows. */

/* Deinterleave split GF(2^32) blocks ONCE into L1D xb[4][lane] for reuse across 3..8 rows. */
LYNX_NOINLINE void avx512_gfni_gf32_deint_split_to_xb(
    uint8_t*       xb0,
    uint8_t*       xb1,
    uint8_t*       xb2,
    uint8_t*       xb3,
    const uint8_t* inp_base,
    std::size_t    plane_bytes,
    std::size_t    block_stride,
    std::size_t    vec_half,
    std::size_t    nb) noexcept {
    const __m512i deint = avx512_gfni_deint_mask512();
    std::size_t li = 0u;
    for (std::size_t b = 0u; b < nb; ++b) {
        const uint8_t* const s0 = inp_base + b * block_stride;
        const uint8_t* const s1 = s0 + plane_bytes;
        for (std::size_t i = 0u; i < vec_half; i += 128u, li += 64u) {
            __m512i x0, x1, x2, x3;
            avx512_gfni_gf32_deint_split(s0 + i, s1 + i, deint, x0, x1, x2, x3);
            _mm512_store_si512(xb0 + li, x0);
            _mm512_store_si512(xb1 + li, x1);
            _mm512_store_si512(xb2 + li, x2);
            _mm512_store_si512(xb3 + li, x3);
        }
    }
}

/* Apply pre-deinterleaved L1D xb[4] to 1 row (17 ZMMs, 0 spills). */
template <bool Init>
LYNX_NOINLINE void avx512_gfni_gf32_apply_xb_1x1(
    uint8_t*                   a0, uint8_t* a1, uint8_t* a2, uint8_t* a3,
    const uint8_t*             xb0, const uint8_t* xb1, const uint8_t* xb2, const uint8_t* xb3,
    std::size_t                lbytes,
    const Avx512GfniGf32Coeff& c) noexcept {
    const __m512i k0_0   = avx512_gfni_bcast512(c.k0_0),   k0_1b  = avx512_gfni_bcast512(c.k0_1b),  k0_01  = avx512_gfni_bcast512(c.k0_01);
    const __m512i k1x_0  = avx512_gfni_bcast512(c.k1x_0),  k1x_1b = avx512_gfni_bcast512(c.k1x_1b), k1x_01 = avx512_gfni_bcast512(c.k1x_01);
    const __m512i k01_0  = avx512_gfni_bcast512(c.k01_0),  k01_1b = avx512_gfni_bcast512(c.k01_1b), k01_01 = avx512_gfni_bcast512(c.k01_01);
    for (std::size_t li = 0u; li < lbytes; li += 64u) {
        const __m512i x0 = _mm512_load_si512(xb0 + li);
        const __m512i x1 = _mm512_load_si512(xb1 + li);
        const __m512i x2 = _mm512_load_si512(xb2 + li);
        const __m512i x3 = _mm512_load_si512(xb3 + li);
        avx512_gfni_gf32_apply_hoisted<Init>(a0, a1, a2, a3, li, x0, x1, x2, x3, k0_0, k0_1b, k0_01, k1x_0, k1x_1b, k1x_01, k01_0, k01_1b, k01_01);
    }
}

/* Apply pre-deinterleaved L1D xb[4] to 2 rows (28 ZMMs, shares x0..x3 & Karatsuba XORs, 0 spills). */
template <bool Init>
LYNX_NOINLINE void avx512_gfni_gf32_apply_xb_2x1(
    uint8_t*                   a0_0, uint8_t* a0_1, uint8_t* a0_2, uint8_t* a0_3,
    uint8_t*                   a1_0, uint8_t* a1_1, uint8_t* a1_2, uint8_t* a1_3,
    const uint8_t*             xb0, const uint8_t* xb1, const uint8_t* xb2, const uint8_t* xb3,
    std::size_t                lbytes,
    const Avx512GfniGf32Coeff& c0,
    const Avx512GfniGf32Coeff& c1) noexcept {
    const __m512i r0_k0_0  = avx512_gfni_bcast512(c0.k0_0),  r0_k0_1b  = avx512_gfni_bcast512(c0.k0_1b),  r0_k0_01  = avx512_gfni_bcast512(c0.k0_01);
    const __m512i r0_k1x_0 = avx512_gfni_bcast512(c0.k1x_0), r0_k1x_1b = avx512_gfni_bcast512(c0.k1x_1b), r0_k1x_01 = avx512_gfni_bcast512(c0.k1x_01);
    const __m512i r0_k01_0 = avx512_gfni_bcast512(c0.k01_0), r0_k01_1b = avx512_gfni_bcast512(c0.k01_1b), r0_k01_01 = avx512_gfni_bcast512(c0.k01_01);
    const __m512i r1_k0_0  = avx512_gfni_bcast512(c1.k0_0),  r1_k0_1b  = avx512_gfni_bcast512(c1.k0_1b),  r1_k0_01  = avx512_gfni_bcast512(c1.k0_01);
    const __m512i r1_k1x_0 = avx512_gfni_bcast512(c1.k1x_0), r1_k1x_1b = avx512_gfni_bcast512(c1.k1x_1b), r1_k1x_01 = avx512_gfni_bcast512(c1.k1x_01);
    const __m512i r1_k01_0 = avx512_gfni_bcast512(c1.k01_0), r1_k01_1b = avx512_gfni_bcast512(c1.k01_1b), r1_k01_01 = avx512_gfni_bcast512(c1.k01_01);
    for (std::size_t li = 0u; li < lbytes; li += 64u) {
        const __m512i x0 = _mm512_load_si512(xb0 + li);
        const __m512i x1 = _mm512_load_si512(xb1 + li);
        const __m512i x2 = _mm512_load_si512(xb2 + li);
        const __m512i x3 = _mm512_load_si512(xb3 + li);
        avx512_gfni_gf32_apply_hoisted<Init>(a0_0, a0_1, a0_2, a0_3, li, x0, x1, x2, x3, r0_k0_0, r0_k0_1b, r0_k0_01, r0_k1x_0, r0_k1x_1b, r0_k1x_01, r0_k01_0, r0_k01_1b, r0_k01_01);
        avx512_gfni_gf32_apply_hoisted<Init>(a1_0, a1_1, a1_2, a1_3, li, x0, x1, x2, x3, r1_k0_0, r1_k0_1b, r1_k0_01, r1_k1x_0, r1_k1x_1b, r1_k1x_01, r1_k01_0, r1_k01_1b, r1_k01_01);
    }
}


LYNX_NOINLINE void avx512_gfni_gf32_store_split_blocks(
    uint8_t*       out_base,
    std::size_t    plane_bytes,
    std::size_t    block_stride,
    std::size_t    vec_half,
    std::size_t    nb,
    const uint8_t* a0,
    const uint8_t* a1,
    const uint8_t* a2,
    const uint8_t* a3,
    bool           acc) noexcept {
    std::size_t li = 0u;
    if (acc) {
        for (std::size_t b = 0u; b < nb; ++b) {
            uint8_t* const d0 = out_base + b * block_stride;
            uint8_t* const d1 = d0 + plane_bytes;
            for (std::size_t i = 0u; i < vec_half; i += 128u, li += 64u) {
                const __m512i y0 = _mm512_load_si512(a0 + li);
                const __m512i y1 = _mm512_load_si512(a1 + li);
                const __m512i y2 = _mm512_load_si512(a2 + li);
                const __m512i y3 = _mm512_load_si512(a3 + li);
                _mm512_storeu_si512(d0 + i + 0u,  _mm512_xor_si512(_mm512_loadu_si512(d0 + i + 0u),  _mm512_unpacklo_epi8(y0, y1)));
                _mm512_storeu_si512(d0 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(d0 + i + 64u), _mm512_unpackhi_epi8(y0, y1)));
                _mm512_storeu_si512(d1 + i + 0u,  _mm512_xor_si512(_mm512_loadu_si512(d1 + i + 0u),  _mm512_unpacklo_epi8(y2, y3)));
                _mm512_storeu_si512(d1 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(d1 + i + 64u), _mm512_unpackhi_epi8(y2, y3)));
            }
        }
    } else {
        for (std::size_t b = 0u; b < nb; ++b) {
            uint8_t* const d0 = out_base + b * block_stride;
            uint8_t* const d1 = d0 + plane_bytes;
            for (std::size_t i = 0u; i < vec_half; i += 128u, li += 64u) {
                const __m512i y0 = _mm512_load_si512(a0 + li);
                const __m512i y1 = _mm512_load_si512(a1 + li);
                const __m512i y2 = _mm512_load_si512(a2 + li);
                const __m512i y3 = _mm512_load_si512(a3 + li);
                _mm512_storeu_si512(d0 + i + 0u,  _mm512_unpacklo_epi8(y0, y1));
                _mm512_storeu_si512(d0 + i + 64u, _mm512_unpackhi_epi8(y0, y1));
                _mm512_storeu_si512(d1 + i + 0u,  _mm512_unpacklo_epi8(y2, y3));
                _mm512_storeu_si512(d1 + i + 64u, _mm512_unpackhi_epi8(y2, y3));
            }
        }
    }
}


LYNX_NOINLINE void avx512_gfni_gf32_split_tail(
    const uint32_t*       matrix,
    std::size_t           r_start,
    std::size_t           rb,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           plane_bytes,
    std::size_t           boff,
    std::size_t           toff,
    std::size_t           tlen,
    bool                  accumulate) noexcept {
    for (std::size_t j = 0u; j < rb; ++j) {
        uint8_t* const d0 = outputs[r_start + j] + boff + toff;
        uint8_t* const d1 = d0 + plane_bytes;
        const uint32_t* const row = matrix + (r_start + j) * cols;
        bool init = accumulate;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint32_t cv = row[c];
            if (cv == 0u) continue;
            const uint8_t* const s0 = inputs[c] + boff + toff;
            const uint8_t* const s1 = s0 + plane_bytes;
            const uint16_t k0  = static_cast<uint16_t>(cv & 0xFFFFu);
            const uint16_t k1  = static_cast<uint16_t>((cv >> 16u) & 0xFFFFu);
            const uint16_t k1x = avx512_gfni_gf16_x2000(k1);
            const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
            for (std::size_t i = 0u; i < tlen; i += 2u) {
                const uint16_t x0 = avx512_gfni_load_u16(s0 + i);
                const uint16_t x1 = avx512_gfni_load_u16(s1 + i);
                const uint16_t t0 = avx512_gfni_gf16_mul_u16(k0, x0);
                const uint16_t t1 = avx512_gfni_gf16_mul_u16(k1x, x1);
                const uint16_t t2 = avx512_gfni_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
                const uint16_t y0 = static_cast<uint16_t>(t0 ^ t1);
                const uint16_t y1 = static_cast<uint16_t>(t2 ^ t0);
                if (init) {
                    avx512_gfni_store_u16(d0 + i, static_cast<uint16_t>(avx512_gfni_load_u16(d0 + i) ^ y0));
                    avx512_gfni_store_u16(d1 + i, static_cast<uint16_t>(avx512_gfni_load_u16(d1 + i) ^ y1));
                } else {
                    avx512_gfni_store_u16(d0 + i, y0);
                    avx512_gfni_store_u16(d1 + i, y1);
                }
            }
            init = true;
        }
        if (!init) {
            std::memset(d0, 0, tlen);
            std::memset(d1, 0, tlen);
        }
    }
}

/* 1-row GF(2^32) packed 16 KiB strip-tiled 2-col kernel (0 4K aliasing, 16.25 KiB stack). */

/* 1-row GF(2^32) split 16 KiB coalesced 2-col kernel (0 4K aliasing, 16.25 KiB stack). */
LYNX_NOINLINE void avx512_gfni_gf32_split_row1(
    const uint32_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           plane_bytes,
    std::size_t           num_blocks,
    bool                  accumulate) noexcept {
    const std::size_t half_n       = plane_bytes & ~std::size_t(1u);
    const std::size_t block_stride = plane_bytes * 2u;
    constexpr std::size_t kHalfStrip = kAvx512GfniGf32Row1Lane * 2u; /* 8192 B per half-plane -> 16 KiB total */
    alignas(64) uint8_t acc[4][kAvx512GfniGf32Row1Pad];

    const bool can_batch = (half_n == plane_bytes) && ((half_n & 127u) == 0u) && (half_n <= kHalfStrip);
    if (can_batch) {
        const std::size_t max_b = kHalfStrip / half_n;
        for (std::size_t blk0 = 0u; blk0 < num_blocks; blk0 += max_b) {
            const std::size_t nb   = (num_blocks - blk0 < max_b) ? (num_blocks - blk0) : max_b;
            const std::size_t boff = blk0 * block_stride;
            bool init = false;
            const uint8_t* sp[2];
            Avx512GfniGf32Coeff cp[2];
            std::size_t cb = 0u;
            for (std::size_t c = 0u; c < cols; ++c) {
                const uint32_t cf = row[c];
                if (cf == 0u) continue;
                sp[cb] = inputs[c] + boff;
                cp[cb] = avx512_gfni_pack_gf32_coeff(cf);
                ++cb;
                if (cb == 2u) {
                    if (init) avx512_gfni_gf32_split_1x2_blocks<true>(acc[0], acc[1], acc[2], acc[3], sp[0], sp[1], plane_bytes, block_stride, half_n, nb, cp[0], cp[1]);
                    else      avx512_gfni_gf32_split_1x2_blocks<false>(acc[0], acc[1], acc[2], acc[3], sp[0], sp[1], plane_bytes, block_stride, half_n, nb, cp[0], cp[1]);
                    init = true;
                    cb = 0u;
                }
            }
            if (cb == 1u) {
                if (init) avx512_gfni_gf32_split_1x1_blocks<true>(acc[0], acc[1], acc[2], acc[3], sp[0], plane_bytes, block_stride, half_n, nb, cp[0]);
                else      avx512_gfni_gf32_split_1x1_blocks<false>(acc[0], acc[1], acc[2], acc[3], sp[0], plane_bytes, block_stride, half_n, nb, cp[0]);
                init = true;
            }
            if (!init) {
                if (!accumulate) {
                    for (std::size_t b = 0u; b < nb; ++b) {
                        std::memset(out_row + boff + b * block_stride, 0, block_stride);
                    }
                }
            } else {
                avx512_gfni_gf32_store_split_blocks(out_row + boff, plane_bytes, block_stride, half_n, nb, acc[0], acc[1], acc[2], acc[3], accumulate);
            }
        }
        return;
    }

    uint8_t* oarr[1] = {out_row};
    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        const std::size_t boff = blk * block_stride;
        for (std::size_t off = 0u; off < half_n; off += kHalfStrip) {
            const std::size_t rem     = half_n - off;
            const std::size_t len     = (rem < kHalfStrip) ? rem : kHalfStrip;
            const std::size_t vec_end = len & ~std::size_t(127u);
            if (vec_end > 0u) {
                bool init = false;
                const uint8_t* sp[2];
                Avx512GfniGf32Coeff cp[2];
                std::size_t cb = 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint32_t cf = row[c];
                    if (cf == 0u) continue;
                    sp[cb] = inputs[c] + boff + off;
                    cp[cb] = avx512_gfni_pack_gf32_coeff(cf);
                    ++cb;
                    if (cb == 2u) {
                        if (init) avx512_gfni_gf32_split_1x2_blocks<true>(acc[0], acc[1], acc[2], acc[3], sp[0], sp[1], plane_bytes, block_stride, vec_end, 1u, cp[0], cp[1]);
                        else      avx512_gfni_gf32_split_1x2_blocks<false>(acc[0], acc[1], acc[2], acc[3], sp[0], sp[1], plane_bytes, block_stride, vec_end, 1u, cp[0], cp[1]);
                        init = true;
                        cb = 0u;
                    }
                }
                if (cb == 1u) {
                    if (init) avx512_gfni_gf32_split_1x1_blocks<true>(acc[0], acc[1], acc[2], acc[3], sp[0], plane_bytes, block_stride, vec_end, 1u, cp[0]);
                    else      avx512_gfni_gf32_split_1x1_blocks<false>(acc[0], acc[1], acc[2], acc[3], sp[0], plane_bytes, block_stride, vec_end, 1u, cp[0]);
                    init = true;
                }
                if (!init) {
                    if (!accumulate) {
                        std::memset(out_row + boff + off, 0, vec_end);
                        std::memset(out_row + boff + plane_bytes + off, 0, vec_end);
                    }
                } else {
                    avx512_gfni_gf32_store_split_blocks(out_row + boff + off, plane_bytes, block_stride, vec_end, 1u, acc[0], acc[1], acc[2], acc[3], accumulate);
                }
            }
            if (vec_end < len) {
                avx512_gfni_gf32_split_tail(row, 0u, 1u, cols, inputs, oarr, plane_bytes, boff, off + vec_end, len - vec_end, accumulate);
            }
        }
    }
}

struct alignas(64) Avx512GfniGf32AccRow {
    uint8_t lane[4][kAvx512GfniGf32Lane];
    uint8_t pad[64]; /* 4160 B stride (65 * 64 B) -> zero 4 KiB store-load false-aliasing */
};

/* 2-row GF(2^32) packed 4 KiB direct helper (~9 KiB stack, 0 xb copy, 0 4K aliasing). */

/* 3..8-row GF(2^32) packed 4 KiB single-input-read fused helper (0 4K aliasing, 0 spills). */

/* 2-row GF(2^32) split 4 KiB direct helper (~9 KiB stack, 0 xb copy, 0 4K aliasing). */
LYNX_NOINLINE void avx512_gfni_gf32_split_row2(
    const uint32_t*       matrix,
    std::size_t           r_start,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           plane_bytes,
    std::size_t           num_blocks,
    bool                  accumulate) noexcept {
    const std::size_t half_n       = plane_bytes & ~std::size_t(1u);
    const std::size_t block_stride = plane_bytes * 2u;
    constexpr std::size_t kHalfStrip = kAvx512GfniGf32Lane * 2u; /* 2048 B */
    Avx512GfniGf32AccRow acc[2];
    const uint32_t* const row0 = matrix + (r_start + 0u) * cols;
    const uint32_t* const row1 = matrix + (r_start + 1u) * cols;

    const bool can_batch = (half_n == plane_bytes) && ((half_n & 127u) == 0u) && (half_n <= kHalfStrip);
    if (can_batch) {
        const std::size_t max_b = kHalfStrip / half_n;
        for (std::size_t blk0 = 0u; blk0 < num_blocks; blk0 += max_b) {
            const std::size_t nb   = (num_blocks - blk0 < max_b) ? (num_blocks - blk0) : max_b;
            const std::size_t boff = blk0 * block_stride;
            bool init = false;
            for (std::size_t c = 0u; c < cols; ++c) {
                const uint32_t cf0 = row0[c], cf1 = row1[c];
                if ((cf0 | cf1) == 0u) continue;
                const Avx512GfniGf32Coeff p0 = avx512_gfni_pack_gf32_coeff(cf0);
                const Avx512GfniGf32Coeff p1 = avx512_gfni_pack_gf32_coeff(cf1);
                if (init) {
                    avx512_gfni_gf32_split_2x1_blocks<true>(
                        acc[0].lane[0], acc[0].lane[1], acc[0].lane[2], acc[0].lane[3],
                        acc[1].lane[0], acc[1].lane[1], acc[1].lane[2], acc[1].lane[3],
                        inputs[c] + boff, plane_bytes, block_stride, half_n, nb, p0, p1);
                } else {
                    avx512_gfni_gf32_split_2x1_blocks<false>(
                        acc[0].lane[0], acc[0].lane[1], acc[0].lane[2], acc[0].lane[3],
                        acc[1].lane[0], acc[1].lane[1], acc[1].lane[2], acc[1].lane[3],
                        inputs[c] + boff, plane_bytes, block_stride, half_n, nb, p0, p1);
                    init = true;
                }
            }
            if (!init) {
                if (!accumulate) {
                    for (std::size_t b = 0u; b < nb; ++b) {
                        std::memset(outputs[r_start + 0u] + boff + b * block_stride, 0, block_stride);
                        std::memset(outputs[r_start + 1u] + boff + b * block_stride, 0, block_stride);
                    }
                }
            } else {
                avx512_gfni_gf32_store_split_blocks(outputs[r_start + 0u] + boff, plane_bytes, block_stride, half_n, nb, acc[0].lane[0], acc[0].lane[1], acc[0].lane[2], acc[0].lane[3], accumulate);
                avx512_gfni_gf32_store_split_blocks(outputs[r_start + 1u] + boff, plane_bytes, block_stride, half_n, nb, acc[1].lane[0], acc[1].lane[1], acc[1].lane[2], acc[1].lane[3], accumulate);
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
            if (vec_end > 0u) {
                bool init = false;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint32_t cf0 = row0[c], cf1 = row1[c];
                    if ((cf0 | cf1) == 0u) continue;
                    const Avx512GfniGf32Coeff p0 = avx512_gfni_pack_gf32_coeff(cf0);
                    const Avx512GfniGf32Coeff p1 = avx512_gfni_pack_gf32_coeff(cf1);
                    if (init) {
                        avx512_gfni_gf32_split_2x1_blocks<true>(
                            acc[0].lane[0], acc[0].lane[1], acc[0].lane[2], acc[0].lane[3],
                            acc[1].lane[0], acc[1].lane[1], acc[1].lane[2], acc[1].lane[3],
                            inputs[c] + boff + off, plane_bytes, block_stride, vec_end, 1u, p0, p1);
                    } else {
                        avx512_gfni_gf32_split_2x1_blocks<false>(
                            acc[0].lane[0], acc[0].lane[1], acc[0].lane[2], acc[0].lane[3],
                            acc[1].lane[0], acc[1].lane[1], acc[1].lane[2], acc[1].lane[3],
                            inputs[c] + boff + off, plane_bytes, block_stride, vec_end, 1u, p0, p1);
                        init = true;
                    }
                }
                if (!init) {
                    if (!accumulate) {
                        std::memset(outputs[r_start + 0u] + boff + off, 0, vec_end);
                        std::memset(outputs[r_start + 0u] + boff + plane_bytes + off, 0, vec_end);
                        std::memset(outputs[r_start + 1u] + boff + off, 0, vec_end);
                        std::memset(outputs[r_start + 1u] + boff + plane_bytes + off, 0, vec_end);
                    }
                } else {
                    avx512_gfni_gf32_store_split_blocks(outputs[r_start + 0u] + boff + off, plane_bytes, block_stride, vec_end, 1u, acc[0].lane[0], acc[0].lane[1], acc[0].lane[2], acc[0].lane[3], accumulate);
                    avx512_gfni_gf32_store_split_blocks(outputs[r_start + 1u] + boff + off, plane_bytes, block_stride, vec_end, 1u, acc[1].lane[0], acc[1].lane[1], acc[1].lane[2], acc[1].lane[3], accumulate);
                }
            }
            if (vec_end < len) {
                avx512_gfni_gf32_split_tail(matrix, r_start, 2u, cols, inputs, outputs, plane_bytes, boff, off + vec_end, len - vec_end, accumulate);
            }
        }
    }
}

/* 3..8-row GF(2^32) split 4 KiB single-input-read fused helper (0 4K aliasing, 0 spills). */
LYNX_NOINLINE void avx512_gfni_gf32_split_block(
    const uint32_t*       matrix,
    std::size_t           r_start,
    std::size_t           rb,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           plane_bytes,
    std::size_t           num_blocks,
    bool                  accumulate) noexcept {
    const std::size_t half_n       = plane_bytes & ~std::size_t(1u);
    const std::size_t block_stride = plane_bytes * 2u;
    constexpr std::size_t kHalfStrip = kAvx512GfniGf32Lane * 2u; /* 2048 B -> 8 blocks @256B */
    Avx512GfniGf32AccRow acc[8];
    alignas(64) uint8_t xb[4][kAvx512GfniGf32Lane];
    const std::size_t npairs = rb >> 1u;
    const bool has_odd       = (rb & 1u) != 0u;

    const bool can_batch = (half_n == plane_bytes) && ((half_n & 127u) == 0u) && (half_n <= kHalfStrip);
    if (can_batch) {
        const std::size_t max_b = kHalfStrip / half_n;
        for (std::size_t blk0 = 0u; blk0 < num_blocks; blk0 += max_b) {
            const std::size_t nb     = (num_blocks - blk0 < max_b) ? (num_blocks - blk0) : max_b;
            const std::size_t boff   = blk0 * block_stride;
            const std::size_t lbytes = (nb * half_n) >> 1u;
            bool pair_init[4]        = {false, false, false, false};
            bool odd_init            = false;
            for (std::size_t c = 0u; c < cols; ++c) {
                uint32_t any = 0u;
                for (std::size_t j = 0u; j < rb; ++j) any |= matrix[(r_start + j) * cols + c];
                if (any == 0u) continue;
                avx512_gfni_gf32_deint_split_to_xb(xb[0], xb[1], xb[2], xb[3], inputs[c] + boff, plane_bytes, block_stride, half_n, nb);
                for (std::size_t p = 0u; p < npairs; ++p) {
                    const std::size_t j0 = p * 2u;
                    const uint32_t cf0 = matrix[(r_start + j0 + 0u) * cols + c];
                    const uint32_t cf1 = matrix[(r_start + j0 + 1u) * cols + c];
                    if ((cf0 | cf1) == 0u) continue;
                    const Avx512GfniGf32Coeff p0 = avx512_gfni_pack_gf32_coeff(cf0);
                    const Avx512GfniGf32Coeff p1 = avx512_gfni_pack_gf32_coeff(cf1);
                    if (pair_init[p]) {
                        avx512_gfni_gf32_apply_xb_2x1<true>(
                            acc[j0].lane[0], acc[j0].lane[1], acc[j0].lane[2], acc[j0].lane[3],
                            acc[j0 + 1u].lane[0], acc[j0 + 1u].lane[1], acc[j0 + 1u].lane[2], acc[j0 + 1u].lane[3],
                            xb[0], xb[1], xb[2], xb[3], lbytes, p0, p1);
                    } else {
                        avx512_gfni_gf32_apply_xb_2x1<false>(
                            acc[j0].lane[0], acc[j0].lane[1], acc[j0].lane[2], acc[j0].lane[3],
                            acc[j0 + 1u].lane[0], acc[j0 + 1u].lane[1], acc[j0 + 1u].lane[2], acc[j0 + 1u].lane[3],
                            xb[0], xb[1], xb[2], xb[3], lbytes, p0, p1);
                        pair_init[p] = true;
                    }
                }
                if (has_odd) {
                    const std::size_t jo = rb - 1u;
                    const uint32_t cfo = matrix[(r_start + jo) * cols + c];
                    if (cfo != 0u) {
                        const Avx512GfniGf32Coeff po = avx512_gfni_pack_gf32_coeff(cfo);
                        if (odd_init) {
                            avx512_gfni_gf32_apply_xb_1x1<true>(acc[jo].lane[0], acc[jo].lane[1], acc[jo].lane[2], acc[jo].lane[3], xb[0], xb[1], xb[2], xb[3], lbytes, po);
                        } else {
                            avx512_gfni_gf32_apply_xb_1x1<false>(acc[jo].lane[0], acc[jo].lane[1], acc[jo].lane[2], acc[jo].lane[3], xb[0], xb[1], xb[2], xb[3], lbytes, po);
                            odd_init = true;
                        }
                    }
                }
            }
            for (std::size_t p = 0u; p < npairs; ++p) {
                const std::size_t j0 = p * 2u;
                if (pair_init[p]) {
                    avx512_gfni_gf32_store_split_blocks(outputs[r_start + j0 + 0u] + boff, plane_bytes, block_stride, half_n, nb, acc[j0].lane[0], acc[j0].lane[1], acc[j0].lane[2], acc[j0].lane[3], accumulate);
                    avx512_gfni_gf32_store_split_blocks(outputs[r_start + j0 + 1u] + boff, plane_bytes, block_stride, half_n, nb, acc[j0 + 1u].lane[0], acc[j0 + 1u].lane[1], acc[j0 + 1u].lane[2], acc[j0 + 1u].lane[3], accumulate);
                } else if (!accumulate) {
                    for (std::size_t b = 0u; b < nb; ++b) {
                        std::memset(outputs[r_start + j0 + 0u] + boff + b * block_stride, 0, block_stride);
                        std::memset(outputs[r_start + j0 + 1u] + boff + b * block_stride, 0, block_stride);
                    }
                }
            }
            if (has_odd) {
                const std::size_t jo = rb - 1u;
                if (odd_init) {
                    avx512_gfni_gf32_store_split_blocks(outputs[r_start + jo] + boff, plane_bytes, block_stride, half_n, nb, acc[jo].lane[0], acc[jo].lane[1], acc[jo].lane[2], acc[jo].lane[3], accumulate);
                } else if (!accumulate) {
                    for (std::size_t b = 0u; b < nb; ++b) {
                        std::memset(outputs[r_start + jo] + boff + b * block_stride, 0, block_stride);
                    }
                }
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
            if (vec_end > 0u) {
                const std::size_t lbytes = vec_end >> 1u;
                bool pair_init[4]        = {false, false, false, false};
                bool odd_init            = false;
                for (std::size_t c = 0u; c < cols; ++c) {
                    uint32_t any = 0u;
                    for (std::size_t j = 0u; j < rb; ++j) any |= matrix[(r_start + j) * cols + c];
                    if (any == 0u) continue;
                    avx512_gfni_gf32_deint_split_to_xb(xb[0], xb[1], xb[2], xb[3], inputs[c] + boff + off, plane_bytes, block_stride, vec_end, 1u);
                    for (std::size_t p = 0u; p < npairs; ++p) {
                        const std::size_t j0 = p * 2u;
                        const uint32_t cf0 = matrix[(r_start + j0 + 0u) * cols + c];
                        const uint32_t cf1 = matrix[(r_start + j0 + 1u) * cols + c];
                        if ((cf0 | cf1) == 0u) continue;
                        const Avx512GfniGf32Coeff p0 = avx512_gfni_pack_gf32_coeff(cf0);
                        const Avx512GfniGf32Coeff p1 = avx512_gfni_pack_gf32_coeff(cf1);
                        if (pair_init[p]) {
                            avx512_gfni_gf32_apply_xb_2x1<true>(
                                acc[j0].lane[0], acc[j0].lane[1], acc[j0].lane[2], acc[j0].lane[3],
                                acc[j0 + 1u].lane[0], acc[j0 + 1u].lane[1], acc[j0 + 1u].lane[2], acc[j0 + 1u].lane[3],
                                xb[0], xb[1], xb[2], xb[3], lbytes, p0, p1);
                        } else {
                            avx512_gfni_gf32_apply_xb_2x1<false>(
                                acc[j0].lane[0], acc[j0].lane[1], acc[j0].lane[2], acc[j0].lane[3],
                                acc[j0 + 1u].lane[0], acc[j0 + 1u].lane[1], acc[j0 + 1u].lane[2], acc[j0 + 1u].lane[3],
                                xb[0], xb[1], xb[2], xb[3], lbytes, p0, p1);
                            pair_init[p] = true;
                        }
                    }
                    if (has_odd) {
                        const std::size_t jo = rb - 1u;
                        const uint32_t cfo = matrix[(r_start + jo) * cols + c];
                        if (cfo != 0u) {
                            const Avx512GfniGf32Coeff po = avx512_gfni_pack_gf32_coeff(cfo);
                            if (odd_init) {
                                avx512_gfni_gf32_apply_xb_1x1<true>(acc[jo].lane[0], acc[jo].lane[1], acc[jo].lane[2], acc[jo].lane[3], xb[0], xb[1], xb[2], xb[3], lbytes, po);
                            } else {
                                avx512_gfni_gf32_apply_xb_1x1<false>(acc[jo].lane[0], acc[jo].lane[1], acc[jo].lane[2], acc[jo].lane[3], xb[0], xb[1], xb[2], xb[3], lbytes, po);
                                odd_init = true;
                            }
                        }
                    }
                }
                for (std::size_t p = 0u; p < npairs; ++p) {
                    const std::size_t j0 = p * 2u;
                    if (pair_init[p]) {
                        avx512_gfni_gf32_store_split_blocks(outputs[r_start + j0 + 0u] + boff + off, plane_bytes, block_stride, vec_end, 1u, acc[j0].lane[0], acc[j0].lane[1], acc[j0].lane[2], acc[j0].lane[3], accumulate);
                        avx512_gfni_gf32_store_split_blocks(outputs[r_start + j0 + 1u] + boff + off, plane_bytes, block_stride, vec_end, 1u, acc[j0 + 1u].lane[0], acc[j0 + 1u].lane[1], acc[j0 + 1u].lane[2], acc[j0 + 1u].lane[3], accumulate);
                    } else if (!accumulate) {
                        std::memset(outputs[r_start + j0 + 0u] + boff + off, 0, vec_end);
                        std::memset(outputs[r_start + j0 + 0u] + boff + plane_bytes + off, 0, vec_end);
                        std::memset(outputs[r_start + j0 + 1u] + boff + off, 0, vec_end);
                        std::memset(outputs[r_start + j0 + 1u] + boff + plane_bytes + off, 0, vec_end);
                    }
                }
                if (has_odd) {
                    const std::size_t jo = rb - 1u;
                    if (odd_init) {
                        avx512_gfni_gf32_store_split_blocks(outputs[r_start + jo] + boff + off, plane_bytes, block_stride, vec_end, 1u, acc[jo].lane[0], acc[jo].lane[1], acc[jo].lane[2], acc[jo].lane[3], accumulate);
                    } else if (!accumulate) {
                        std::memset(outputs[r_start + jo] + boff + off, 0, vec_end);
                        std::memset(outputs[r_start + jo] + boff + plane_bytes + off, 0, vec_end);
                    }
                }
            }
            if (vec_end < len) {
                avx512_gfni_gf32_split_tail(matrix, r_start, rb, cols, inputs, outputs, plane_bytes, boff, off + vec_end, len - vec_end, accumulate);
            }
        }
    }
}

/* Small-plane GF(2^32) split matvec (half_n in {16,32,48,64,80,96,112} B, coalesced into 512-bit ZMM GFNI, 0 spills). */
LYNX_NOINLINE void avx512_gfni_gf32_split_small_plane(
    const uint32_t*       matrix,
    std::size_t           r_start,
    std::size_t           rb,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           plane_bytes,
    std::size_t           num_blocks,
    bool                  accumulate) noexcept {
    const std::size_t block_stride = plane_bytes * 2u;
    constexpr std::size_t kHalfStrip = kAvx512GfniGf32Lane * 2u; /* 2048 B -> lane <= 1024 B */
    Avx512GfniGf32AccRow acc[8];
    alignas(64) uint8_t xb[4][kAvx512GfniGf32Lane];
    const std::size_t npairs = rb >> 1u;
    const bool has_odd       = (rb & 1u) != 0u;
    const std::size_t max_b  = kHalfStrip / plane_bytes;

    for (std::size_t blk0 = 0u; blk0 < num_blocks; blk0 += max_b) {
        const std::size_t nb         = (num_blocks - blk0 < max_b) ? (num_blocks - blk0) : max_b;
        const std::size_t boff       = blk0 * block_stride;
        const std::size_t lbytes     = (nb * plane_bytes) >> 1u;
        const std::size_t lbytes_zmm = (lbytes + 63u) & ~std::size_t(63u);
        bool pair_init[4]            = {false, false, false, false};
        bool odd_init                = false;

        for (std::size_t c = 0u; c < cols; ++c) {
            uint32_t any = 0u;
            for (std::size_t j = 0u; j < rb; ++j) any |= matrix[(r_start + j) * cols + c];
            if (any == 0u) continue;

            std::size_t li = 0u;
            const uint8_t* const inp_base = inputs[c] + boff;
            if ((plane_bytes & 63u) == 0u) {
                const __m256i deint256 = avx512_gfni_deint_mask256();
                for (std::size_t b = 0u; b < nb; ++b) {
                    const uint8_t* const s0 = inp_base + b * block_stride;
                    const uint8_t* const s1 = s0 + plane_bytes;
                    for (std::size_t i = 0u; i < plane_bytes; i += 64u, li += 32u) {
                        const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)), deint256);
                        const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i + 32u)), deint256);
                        const __m256i b0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)), deint256);
                        const __m256i b1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i + 32u)), deint256);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(xb[0] + li), _mm256_unpacklo_epi64(a0, a1));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(xb[1] + li), _mm256_unpackhi_epi64(a0, a1));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(xb[2] + li), _mm256_unpacklo_epi64(b0, b1));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(xb[3] + li), _mm256_unpackhi_epi64(b0, b1));
                    }
                }
            } else if ((plane_bytes & 31u) == 0u) {
                const __m128i deint128 = avx512_gfni_deint_mask128();
                for (std::size_t b = 0u; b < nb; ++b) {
                    const uint8_t* const s0 = inp_base + b * block_stride;
                    const uint8_t* const s1 = s0 + plane_bytes;
                    for (std::size_t i = 0u; i < plane_bytes; i += 32u, li += 16u) {
                        const __m128i a0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i)), deint128);
                        const __m128i a1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i + 16u)), deint128);
                        const __m128i b0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i)), deint128);
                        const __m128i b1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i + 16u)), deint128);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(xb[0] + li), _mm_unpacklo_epi64(a0, a1));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(xb[1] + li), _mm_unpackhi_epi64(a0, a1));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(xb[2] + li), _mm_unpacklo_epi64(b0, b1));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(xb[3] + li), _mm_unpackhi_epi64(b0, b1));
                    }
                }
            } else {
                const __m128i deint128 = avx512_gfni_deint_mask128();
                for (std::size_t b = 0u; b < nb; ++b) {
                    const uint8_t* const s0 = inp_base + b * block_stride;
                    const uint8_t* const s1 = s0 + plane_bytes;
                    for (std::size_t i = 0u; i < plane_bytes; i += 16u, li += 8u) {
                        const __m128i a0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i)), deint128);
                        const __m128i b0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i)), deint128);
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(xb[0] + li), a0);
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(xb[1] + li), _mm_srli_si128(a0, 8));
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(xb[2] + li), b0);
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(xb[3] + li), _mm_srli_si128(b0, 8));
                    }
                }
            }
            if (lbytes < lbytes_zmm) {
                const std::size_t pad_b = lbytes_zmm - lbytes;
                std::memset(xb[0] + lbytes, 0, pad_b);
                std::memset(xb[1] + lbytes, 0, pad_b);
                std::memset(xb[2] + lbytes, 0, pad_b);
                std::memset(xb[3] + lbytes, 0, pad_b);
            }

            for (std::size_t p = 0u; p < npairs; ++p) {
                const std::size_t j0 = p * 2u;
                const uint32_t cf0 = matrix[(r_start + j0 + 0u) * cols + c];
                const uint32_t cf1 = matrix[(r_start + j0 + 1u) * cols + c];
                if ((cf0 | cf1) == 0u) continue;
                const Avx512GfniGf32Coeff p0 = avx512_gfni_pack_gf32_coeff(cf0);
                const Avx512GfniGf32Coeff p1 = avx512_gfni_pack_gf32_coeff(cf1);
                if (pair_init[p]) {
                    avx512_gfni_gf32_apply_xb_2x1<true>(
                        acc[j0].lane[0], acc[j0].lane[1], acc[j0].lane[2], acc[j0].lane[3],
                        acc[j0 + 1u].lane[0], acc[j0 + 1u].lane[1], acc[j0 + 1u].lane[2], acc[j0 + 1u].lane[3],
                        xb[0], xb[1], xb[2], xb[3], lbytes_zmm, p0, p1);
                } else {
                    avx512_gfni_gf32_apply_xb_2x1<false>(
                        acc[j0].lane[0], acc[j0].lane[1], acc[j0].lane[2], acc[j0].lane[3],
                        acc[j0 + 1u].lane[0], acc[j0 + 1u].lane[1], acc[j0 + 1u].lane[2], acc[j0 + 1u].lane[3],
                        xb[0], xb[1], xb[2], xb[3], lbytes_zmm, p0, p1);
                    pair_init[p] = true;
                }
            }
            if (has_odd) {
                const std::size_t jo = rb - 1u;
                const uint32_t cfo = matrix[(r_start + jo) * cols + c];
                if (cfo != 0u) {
                    const Avx512GfniGf32Coeff po = avx512_gfni_pack_gf32_coeff(cfo);
                    if (odd_init) {
                        avx512_gfni_gf32_apply_xb_1x1<true>(acc[jo].lane[0], acc[jo].lane[1], acc[jo].lane[2], acc[jo].lane[3], xb[0], xb[1], xb[2], xb[3], lbytes_zmm, po);
                    } else {
                        avx512_gfni_gf32_apply_xb_1x1<false>(acc[jo].lane[0], acc[jo].lane[1], acc[jo].lane[2], acc[jo].lane[3], xb[0], xb[1], xb[2], xb[3], lbytes_zmm, po);
                        odd_init = true;
                    }
                }
            }
        }

        auto store_row = [&](std::size_t j, bool initialized) noexcept {
            if (!initialized) {
                if (!accumulate) {
                    for (std::size_t b = 0u; b < nb; ++b) {
                        std::memset(outputs[r_start + j] + boff + b * block_stride, 0, block_stride);
                    }
                }
                return;
            }
            std::size_t li = 0u;
            uint8_t* const out_base = outputs[r_start + j] + boff;
            if ((plane_bytes & 63u) == 0u) {
                for (std::size_t b = 0u; b < nb; ++b) {
                    uint8_t* const d0 = out_base + b * block_stride;
                    uint8_t* const d1 = d0 + plane_bytes;
                    for (std::size_t i = 0u; i < plane_bytes; i += 64u, li += 32u) {
                        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc[j].lane[0] + li));
                        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc[j].lane[1] + li));
                        const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc[j].lane[2] + li));
                        const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc[j].lane[3] + li));
                        __m256i o0a = _mm256_unpacklo_epi8(y0, y1), o0b = _mm256_unpackhi_epi8(y0, y1);
                        __m256i o1a = _mm256_unpacklo_epi8(y2, y3), o1b = _mm256_unpackhi_epi8(y2, y3);
                        if (accumulate) {
                            o0a = _mm256_xor_si256(o0a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)));
                            o0b = _mm256_xor_si256(o0b, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i + 32u)));
                            o1a = _mm256_xor_si256(o1a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)));
                            o1b = _mm256_xor_si256(o1b, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i + 32u)));
                        }
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), o0a);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i + 32u), o0b);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), o1a);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i + 32u), o1b);
                    }
                }
            } else if ((plane_bytes & 31u) == 0u) {
                for (std::size_t b = 0u; b < nb; ++b) {
                    uint8_t* const d0 = out_base + b * block_stride;
                    uint8_t* const d1 = d0 + plane_bytes;
                    for (std::size_t i = 0u; i < plane_bytes; i += 32u, li += 16u) {
                        const __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc[j].lane[0] + li));
                        const __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc[j].lane[1] + li));
                        const __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc[j].lane[2] + li));
                        const __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc[j].lane[3] + li));
                        __m128i o0a = _mm_unpacklo_epi8(y0, y1), o0b = _mm_unpackhi_epi8(y0, y1);
                        __m128i o1a = _mm_unpacklo_epi8(y2, y3), o1b = _mm_unpackhi_epi8(y2, y3);
                        if (accumulate) {
                            o0a = _mm_xor_si128(o0a, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + i)));
                            o0b = _mm_xor_si128(o0b, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + i + 16u)));
                            o1a = _mm_xor_si128(o1a, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + i)));
                            o1b = _mm_xor_si128(o1b, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + i + 16u)));
                        }
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i), o0a);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i + 16u), o0b);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i), o1a);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i + 16u), o1b);
                    }
                }
            } else {
                for (std::size_t b = 0u; b < nb; ++b) {
                    uint8_t* const d0 = out_base + b * block_stride;
                    uint8_t* const d1 = d0 + plane_bytes;
                    for (std::size_t i = 0u; i < plane_bytes; i += 16u, li += 8u) {
                        const __m128i y0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(acc[j].lane[0] + li));
                        const __m128i y1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(acc[j].lane[1] + li));
                        const __m128i y2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(acc[j].lane[2] + li));
                        const __m128i y3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(acc[j].lane[3] + li));
                        __m128i o0 = _mm_unpacklo_epi8(y0, y1);
                        __m128i o1 = _mm_unpacklo_epi8(y2, y3);
                        if (accumulate) {
                            o0 = _mm_xor_si128(o0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + i)));
                            o1 = _mm_xor_si128(o1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + i)));
                        }
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i), o0);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i), o1);
                    }
                }
            }
        };

        for (std::size_t p = 0u; p < npairs; ++p) {
            const std::size_t j0 = p * 2u;
            store_row(j0 + 0u, pair_init[p]);
            store_row(j0 + 1u, pair_init[p]);
        }
        if (has_odd) {
            store_row(rb - 1u, odd_init);
        }
    }
}

/* ========================================================================== */
/* Register-Only 16x16 Byte Transpose Helpers (0 ZMM spills)                  */
/* ========================================================================== */

LYNX_AVX512G_FORCEINLINE void avx512_gfni_transpose16x16_x4_s123(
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
    r0  = u; r1  = v; r2  = w; r3  = z;
    u = _mm512_unpacklo_epi16(r4,  r6);  v = _mm512_unpackhi_epi16(r4,  r6);
    w = _mm512_unpacklo_epi16(r5,  r7);  z = _mm512_unpackhi_epi16(r5,  r7);
    r4  = u; r5  = v; r6  = w; r7  = z;
    u = _mm512_unpacklo_epi16(r8,  r10); v = _mm512_unpackhi_epi16(r8,  r10);
    w = _mm512_unpacklo_epi16(r9,  r11); z = _mm512_unpackhi_epi16(r9,  r11);
    r8  = u; r9  = v; r10 = w; r11 = z;
    u = _mm512_unpacklo_epi16(r12, r14); v = _mm512_unpackhi_epi16(r12, r14);
    w = _mm512_unpacklo_epi16(r13, r15); z = _mm512_unpackhi_epi16(r13, r15);
    r12 = u; r13 = v; r14 = w; r15 = z;

    u = _mm512_unpacklo_epi32(r0,  r4);  v = _mm512_unpackhi_epi32(r0,  r4);
    w = _mm512_unpacklo_epi32(r1,  r5);  z = _mm512_unpackhi_epi32(r1,  r5);
    r0  = u; r1  = v; r4  = w; r5  = z;
    u = _mm512_unpacklo_epi32(r2,  r6);  v = _mm512_unpackhi_epi32(r2,  r6);
    w = _mm512_unpacklo_epi32(r3,  r7);  z = _mm512_unpackhi_epi32(r3,  r7);
    r2  = r4; r3  = r5; r4  = u; r5  = v; r6  = w; r7  = z;

    u = _mm512_unpacklo_epi32(r8,  r12); v = _mm512_unpackhi_epi32(r8,  r12);
    w = _mm512_unpacklo_epi32(r9,  r13); z = _mm512_unpackhi_epi32(r9,  r13);
    r8  = u; r9  = v; r12 = w; r13 = z;
    u = _mm512_unpacklo_epi32(r10, r14); v = _mm512_unpackhi_epi32(r10, r14);
    w = _mm512_unpacklo_epi32(r11, r15); z = _mm512_unpackhi_epi32(r11, r15);
    r10 = r12; r11 = r13; r12 = u; r13 = v; r14 = w; r15 = z;
}

LYNX_AVX512G_FORCEINLINE __m512i avx512_gfni_load_4lanes16(
    const uint8_t* src,
    std::size_t    s,
    std::size_t    row) noexcept {
    const __m128i l0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 0u  + row) * 16u));
    const __m128i l1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 16u + row) * 16u));
    const __m128i l2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 32u + row) * 16u));
    const __m128i l3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 48u + row) * 16u));
    __m512i z = _mm512_castsi128_si512(l0);
    z = _mm512_inserti32x4(z, l1, 1);
    z = _mm512_inserti32x4(z, l2, 2);
    z = _mm512_inserti32x4(z, l3, 3);
    return z;
}

LYNX_AVX512G_FORCEINLINE void avx512_gfni_store_4lanes16(
    uint8_t*    dst,
    std::size_t s,
    std::size_t row,
    __m512i     v) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 0u  + row) * 16u), _mm512_castsi512_si128(v));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 16u + row) * 16u), _mm512_extracti32x4_epi32(v, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 32u + row) * 16u), _mm512_extracti32x4_epi32(v, 2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 48u + row) * 16u), _mm512_extracti32x4_epi32(v, 3));
}

LYNX_AVX512G_FORCEINLINE void avx512_gfni_transpose16x16_x1(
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
/* Exported AVX-512+GFNI Leaf Kernels                                         */
/* ========================================================================== */

LYNX_NOINLINE void xor_avx512_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 256u <= bytes; i += 256u) {
        const __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(dst + i),        _mm512_loadu_si512(src + i));
        const __m512i d1 = _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u),  _mm512_loadu_si512(src + i + 64u));
        const __m512i d2 = _mm512_xor_si512(_mm512_loadu_si512(dst + i + 128u), _mm512_loadu_si512(src + i + 128u));
        const __m512i d3 = _mm512_xor_si512(_mm512_loadu_si512(dst + i + 192u), _mm512_loadu_si512(src + i + 192u));
        _mm512_storeu_si512(dst + i,        d0);
        _mm512_storeu_si512(dst + i + 64u,  d1);
        _mm512_storeu_si512(dst + i + 128u, d2);
        _mm512_storeu_si512(dst + i + 192u, d3);
    }
    for (; i + 64u <= bytes; i += 64u) {
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_loadu_si512(src + i)));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, dst + i), _mm512_maskz_loadu_epi8(m, src + i)));
    }
}

LYNX_NOINLINE void xor_diff_avx512_gfni(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 256u <= bytes; i += 256u) {
        const __m512i c0 = _mm512_xor_si512(_mm512_loadu_si512(a + i),        _mm512_loadu_si512(b + i));
        const __m512i c1 = _mm512_xor_si512(_mm512_loadu_si512(a + i + 64u),  _mm512_loadu_si512(b + i + 64u));
        const __m512i c2 = _mm512_xor_si512(_mm512_loadu_si512(a + i + 128u), _mm512_loadu_si512(b + i + 128u));
        const __m512i c3 = _mm512_xor_si512(_mm512_loadu_si512(a + i + 192u), _mm512_loadu_si512(b + i + 192u));
        _mm512_storeu_si512(dst + i,        c0);
        _mm512_storeu_si512(dst + i + 64u,  c1);
        _mm512_storeu_si512(dst + i + 128u, c2);
        _mm512_storeu_si512(dst + i + 192u, c3);
    }
    for (; i + 64u <= bytes; i += 64u) {
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, a + i), _mm512_maskz_loadu_epi8(m, b + i)));
    }
}

LYNX_NOINLINE void gf8_mul_avx512_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, bytes); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, bytes); return; }
    const __m512i vc = avx512_gfni_bcast512(coeff);
    std::size_t i = 0u;
    for (; i + 256u <= bytes; i += 256u) {
        const __m512i p0 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i),        vc, 0);
        const __m512i p1 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i + 64u),  vc, 0);
        const __m512i p2 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i + 128u), vc, 0);
        const __m512i p3 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i + 192u), vc, 0);
        _mm512_storeu_si512(dst + i,        p0);
        _mm512_storeu_si512(dst + i + 64u,  p1);
        _mm512_storeu_si512(dst + i + 128u, p2);
        _mm512_storeu_si512(dst + i + 192u, p3);
    }
    for (; i + 64u <= bytes; i += 64u) {
        _mm512_storeu_si512(dst + i, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i), vc, 0));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, src + i), vc, 0));
    }
}

LYNX_NOINLINE void gf8_muladd_avx512_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_avx512_gfni(dst, src, bytes); return; }
    const __m512i vc = avx512_gfni_bcast512(coeff);
    std::size_t i = 0u;
    for (; i + 256u <= bytes; i += 256u) {
        const __m512i p0 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i),        vc, 0);
        const __m512i p1 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i + 64u),  vc, 0);
        const __m512i p2 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i + 128u), vc, 0);
        const __m512i p3 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i + 192u), vc, 0);
        _mm512_storeu_si512(dst + i,        _mm512_xor_si512(_mm512_loadu_si512(dst + i),        p0));
        _mm512_storeu_si512(dst + i + 64u,  _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u),  p1));
        _mm512_storeu_si512(dst + i + 128u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 128u), p2));
        _mm512_storeu_si512(dst + i + 192u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 192u), p3));
    }
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i p = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i), vc, 0);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), p));
    }
    if (i < bytes) {
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        const __m512i p = _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, src + i), vc, 0);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, dst + i), p));
    }
}

LYNX_NOINLINE void gf8_muladd_2way_avx512_gfni(
    uint8_t*       dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c0 == 0u && c1 == 0u) return;
    if (c0 == 0u) { gf8_muladd_avx512_gfni(dst, src1, c1, bytes); return; }
    if (c1 == 0u) { gf8_muladd_avx512_gfni(dst, src0, c0, bytes); return; }
    const __m512i v0 = avx512_gfni_bcast512(c0);
    const __m512i v1 = avx512_gfni_bcast512(c1);
    std::size_t i = 0u;
    for (; i + 128u <= bytes; i += 128u) {
        const __m512i r0 = _mm512_ternarylogic_epi32(
            _mm512_loadu_si512(dst + i),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src0 + i), v0, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src1 + i), v1, 0), 0x96);
        const __m512i r1 = _mm512_ternarylogic_epi32(
            _mm512_loadu_si512(dst + i + 64u),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src0 + i + 64u), v0, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src1 + i + 64u), v1, 0), 0x96);
        _mm512_storeu_si512(dst + i, r0);
        _mm512_storeu_si512(dst + i + 64u, r1);
    }
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i r = _mm512_ternarylogic_epi32(
            _mm512_loadu_si512(dst + i),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src0 + i), v0, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src1 + i), v1, 0), 0x96);
        _mm512_storeu_si512(dst + i, r);
    }
    if (i < bytes) {
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        const __m512i r = _mm512_ternarylogic_epi32(
            _mm512_maskz_loadu_epi8(m, dst + i),
            _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, src0 + i), v0, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, src1 + i), v1, 0), 0x96);
        _mm512_mask_storeu_epi8(dst + i, m, r);
    }
}

LYNX_NOINLINE void gf8_muladd_4way_avx512_gfni(
    uint8_t*       dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    const uint8_t* src2, uint8_t c2,
    const uint8_t* src3, uint8_t c3,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c0 == 0u && c1 == 0u && c2 == 0u && c3 == 0u) return;
    const __m512i v0 = avx512_gfni_bcast512(c0);
    const __m512i v1 = avx512_gfni_bcast512(c1);
    const __m512i v2 = avx512_gfni_bcast512(c2);
    const __m512i v3 = avx512_gfni_bcast512(c3);
    std::size_t i = 0u;
    for (; i + 128u <= bytes; i += 128u) {
        __m512i d0 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(dst + i), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src0 + i), v0, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src1 + i), v1, 0), 0x96);
        d0 = _mm512_ternarylogic_epi32(d0, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src2 + i), v2, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src3 + i), v3, 0), 0x96);
        __m512i d1 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(dst + i + 64u), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src0 + i + 64u), v0, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src1 + i + 64u), v1, 0), 0x96);
        d1 = _mm512_ternarylogic_epi32(d1, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src2 + i + 64u), v2, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src3 + i + 64u), v3, 0), 0x96);
        _mm512_storeu_si512(dst + i, d0);
        _mm512_storeu_si512(dst + i + 64u, d1);
    }
    for (; i + 64u <= bytes; i += 64u) {
        __m512i d = _mm512_ternarylogic_epi32(_mm512_loadu_si512(dst + i), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src0 + i), v0, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src1 + i), v1, 0), 0x96);
        d = _mm512_ternarylogic_epi32(d, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src2 + i), v2, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src3 + i), v3, 0), 0x96);
        _mm512_storeu_si512(dst + i, d);
    }
    if (i < bytes) {
        const __mmask64 m = avx512_gfni_tail_mask(bytes - i);
        __m512i d = _mm512_ternarylogic_epi32(_mm512_maskz_loadu_epi8(m, dst + i), _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, src0 + i), v0, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, src1 + i), v1, 0), 0x96);
        d = _mm512_ternarylogic_epi32(d, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, src2 + i), v2, 0), _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(m, src3 + i), v3, 0), 0x96);
        _mm512_mask_storeu_epi8(dst + i, m, d);
    }
}

LYNX_NOINLINE void xor_multi_region_avx512_gfni(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (bytes == 0u) return;
    if (src_count == 0u) {
        if (!accumulate) std::memset(dst, 0, bytes);
        return;
    }
    if (src_count == 1u) {
        if (accumulate) xor_avx512_gfni(dst, srcs[0], bytes);
        else if (dst != srcs[0]) std::memmove(dst, srcs[0], bytes);
        return;
    }
    if (src_count == 2u && !accumulate) {
        xor_diff_avx512_gfni(srcs[0], srcs[1], dst, bytes);
        return;
    }
    constexpr std::size_t kXorStrip = 4096u;
    if (src_count <= 8u && bytes <= kXorStrip) {
        avx512_gfni_xor_multi_chunk(dst, srcs, 0u, src_count, bytes, accumulate);
        return;
    }
    std::size_t self_cnt = 0u;
    for (std::size_t k = 0u; k < src_count; ++k) {
        if (srcs[k] == dst) ++self_cnt;
    }
    const bool eff_acc = accumulate ^ ((self_cnt & 1u) != 0u);
    if (self_cnt == src_count) {
        if (!eff_acc) std::memset(dst, 0, bytes);
        return;
    }
    for (std::size_t off = 0u; off < bytes; off += kXorStrip) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kXorStrip) ? rem : kXorStrip;
        bool acc = eff_acc;
        std::size_t k = 0u;
        while (k < src_count) {
            if (self_cnt == 0u) {
                const std::size_t cnt = (src_count - k >= 8u) ? 8u : (src_count - k);
                avx512_gfni_xor_multi_chunk(dst + off, srcs + k, off, cnt, len, acc);
                acc = true;
                k += cnt;
            } else {
                const uint8_t* batch[8];
                std::size_t cnt = 0u;
                while (k < src_count && cnt < 8u) {
                    if (srcs[k] != dst) batch[cnt++] = srcs[k];
                    ++k;
                }
                if (cnt == 0u) break;
                avx512_gfni_xor_multi_chunk(dst + off, batch, off, cnt, len, acc);
                acc = true;
            }
        }
    }
}

template <std::size_t CNT, bool Acc>
static LYNX_NOINLINE void avx512_gfni_gf8_lincomb_wide_impl(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        cf,
    std::size_t           offset,
    std::size_t           len) noexcept {
    const __m512i m0  = avx512_gfni_bcast512(cf[0]);
    const __m512i m1  = avx512_gfni_bcast512(cf[1]);
    const __m512i m2  = avx512_gfni_bcast512(cf[2]);
    const __m512i m3  = avx512_gfni_bcast512(cf[3]);
    const __m512i m4  = avx512_gfni_bcast512(cf[4]);
    const __m512i m5  = avx512_gfni_bcast512(cf[5]);
    const __m512i m6  = avx512_gfni_bcast512(cf[6]);
    const __m512i m7  = avx512_gfni_bcast512(cf[7]);
    const __m512i m8  = avx512_gfni_bcast512(cf[8]);
    const __m512i m9  = (CNT >  9u) ? avx512_gfni_bcast512(cf[9])  : m0;
    const __m512i m10 = (CNT > 10u) ? avx512_gfni_bcast512(cf[10]) : m0;
    const __m512i m11 = (CNT > 11u) ? avx512_gfni_bcast512(cf[11]) : m0;
    const __m512i m12 = (CNT > 12u) ? avx512_gfni_bcast512(cf[12]) : m0;
    const __m512i m13 = (CNT > 13u) ? avx512_gfni_bcast512(cf[13]) : m0;
    const __m512i m14 = (CNT > 14u) ? avx512_gfni_bcast512(cf[14]) : m0;
    const __m512i m15 = (CNT > 15u) ? avx512_gfni_bcast512(cf[15]) : m0;

    const uint8_t* const s0 = srcs[0] + offset;
    const uint8_t* const s1 = srcs[1] + offset;
    const uint8_t* const s2 = srcs[2] + offset;
    const uint8_t* const s3 = srcs[3] + offset;
    const uint8_t* const s4 = srcs[4] + offset;
    const uint8_t* const s5 = srcs[5] + offset;
    const uint8_t* const s6 = srcs[6] + offset;
    const uint8_t* const s7 = srcs[7] + offset;
    const uint8_t* const s8 = srcs[8] + offset;

    std::size_t i = 0u;
    for (; i + 64u <= len; i += 64u) {
        __m512i a0 = _mm512_ternarylogic_epi32(
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s0 + i), m0, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s1 + i), m1, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s2 + i), m2, 0), 0x96);
        __m512i a1 = _mm512_ternarylogic_epi32(
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s3 + i), m3, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s4 + i), m4, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s5 + i), m5, 0), 0x96);
        __m512i a2 = _mm512_ternarylogic_epi32(
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s6 + i), m6, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s7 + i), m7, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(s8 + i), m8, 0), 0x96);
        __m512i acc = _mm512_ternarylogic_epi32(a0, a1, a2, 0x96);
        if constexpr (Acc) {
            acc = _mm512_xor_si512(acc, _mm512_loadu_si512(dst + i));
        }
        if constexpr (CNT == 10u) {
            acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(srcs[9] + offset + i), m9, 0));
        } else if constexpr (CNT >= 11u) {
            acc = _mm512_ternarylogic_epi32(
                acc,
                _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(srcs[9]  + offset + i), m9,  0),
                _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(srcs[10] + offset + i), m10, 0), 0x96);
        }
        if constexpr (CNT == 12u) {
            acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(srcs[11] + offset + i), m11, 0));
        } else if constexpr (CNT >= 13u) {
            acc = _mm512_ternarylogic_epi32(
                acc,
                _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(srcs[11] + offset + i), m11, 0),
                _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(srcs[12] + offset + i), m12, 0), 0x96);
        }
        if constexpr (CNT == 14u) {
            acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(srcs[13] + offset + i), m13, 0));
        } else if constexpr (CNT >= 15u) {
            acc = _mm512_ternarylogic_epi32(
                acc,
                _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(srcs[13] + offset + i), m13, 0),
                _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(srcs[14] + offset + i), m14, 0), 0x96);
        }
        if constexpr (CNT >= 16u) {
            acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(srcs[15] + offset + i), m15, 0));
        }
        _mm512_storeu_si512(dst + i, acc);
    }
    if (i < len) {
        const __mmask64 mk = avx512_gfni_tail_mask(len - i);
        __m512i acc = Acc ? _mm512_maskz_loadu_epi8(mk, dst + i) : _mm512_setzero_si512();
        acc = _mm512_ternarylogic_epi32(
            acc,
            _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, s0 + i), m0, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, s1 + i), m1, 0), 0x96);
        acc = _mm512_ternarylogic_epi32(
            acc,
            _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, s2 + i), m2, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, s3 + i), m3, 0), 0x96);
        acc = _mm512_ternarylogic_epi32(
            acc,
            _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, s4 + i), m4, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, s5 + i), m5, 0), 0x96);
        acc = _mm512_ternarylogic_epi32(
            acc,
            _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, s6 + i), m6, 0),
            _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, s7 + i), m7, 0), 0x96);
        acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, s8 + i), m8, 0));
        if constexpr (CNT >  9u) acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, srcs[9]  + offset + i), m9,  0));
        if constexpr (CNT > 10u) acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, srcs[10] + offset + i), m10, 0));
        if constexpr (CNT > 11u) acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, srcs[11] + offset + i), m11, 0));
        if constexpr (CNT > 12u) acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, srcs[12] + offset + i), m12, 0));
        if constexpr (CNT > 13u) acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, srcs[13] + offset + i), m13, 0));
        if constexpr (CNT > 14u) acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, srcs[14] + offset + i), m14, 0));
        if constexpr (CNT > 15u) acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(mk, srcs[15] + offset + i), m15, 0));
        _mm512_mask_storeu_epi8(dst + i, mk, acc);
    }
}

LYNX_NOINLINE void gf8_lincomb_avx512_gfni(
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
    for (std::size_t k = 0u; k < src_count; ++k) {
        const uint8_t c = coeffs[k];
        if (c == 0u) continue;
        if (srcs[k] == dst) { c_self = static_cast<uint8_t>(c_self ^ c); has_self = true; continue; }
        if (c == 1u) ++ones_n;
        else ++mul_n;
    }
    if (has_self) {
        if (c_self > 1u) gf8_mul_avx512_gfni(dst, dst, c_self, bytes);
        accumulate = (c_self != 0u);
    }
    if ((ones_n | mul_n) == 0u) {
        if (!accumulate) std::memset(dst, 0, bytes);
        return;
    }
    const std::size_t active_n = ones_n + mul_n;
    if (active_n > 8u && active_n <= 16u && mul_n > 0u) {
        const uint8_t* act_s[16] = {};
        uint8_t act_c[16] = {};
        std::size_t cnt = 0u;
        for (std::size_t k = 0u; k < src_count; ++k) {
            const uint8_t c = coeffs[k];
            if (c == 0u || (has_self && srcs[k] == dst)) continue;
            act_s[cnt] = srcs[k];
            act_c[cnt] = c;
            ++cnt;
        }
        constexpr std::size_t kLcWideStrip = 32768u;
        for (std::size_t off = 0u; off < bytes; off += kLcWideStrip) {
            const std::size_t len = (bytes - off < kLcWideStrip) ? (bytes - off) : kLcWideStrip;
            uint8_t* const d_strip = dst + off;
            switch (cnt) {
                case  9u: if (accumulate) avx512_gfni_gf8_lincomb_wide_impl< 9u, true>(d_strip, act_s, act_c, off, len); else avx512_gfni_gf8_lincomb_wide_impl< 9u, false>(d_strip, act_s, act_c, off, len); break;
                case 10u: if (accumulate) avx512_gfni_gf8_lincomb_wide_impl<10u, true>(d_strip, act_s, act_c, off, len); else avx512_gfni_gf8_lincomb_wide_impl<10u, false>(d_strip, act_s, act_c, off, len); break;
                case 11u: if (accumulate) avx512_gfni_gf8_lincomb_wide_impl<11u, true>(d_strip, act_s, act_c, off, len); else avx512_gfni_gf8_lincomb_wide_impl<11u, false>(d_strip, act_s, act_c, off, len); break;
                case 12u: if (accumulate) avx512_gfni_gf8_lincomb_wide_impl<12u, true>(d_strip, act_s, act_c, off, len); else avx512_gfni_gf8_lincomb_wide_impl<12u, false>(d_strip, act_s, act_c, off, len); break;
                case 13u: if (accumulate) avx512_gfni_gf8_lincomb_wide_impl<13u, true>(d_strip, act_s, act_c, off, len); else avx512_gfni_gf8_lincomb_wide_impl<13u, false>(d_strip, act_s, act_c, off, len); break;
                case 14u: if (accumulate) avx512_gfni_gf8_lincomb_wide_impl<14u, true>(d_strip, act_s, act_c, off, len); else avx512_gfni_gf8_lincomb_wide_impl<14u, false>(d_strip, act_s, act_c, off, len); break;
                case 15u: if (accumulate) avx512_gfni_gf8_lincomb_wide_impl<15u, true>(d_strip, act_s, act_c, off, len); else avx512_gfni_gf8_lincomb_wide_impl<15u, false>(d_strip, act_s, act_c, off, len); break;
                default:  if (accumulate) avx512_gfni_gf8_lincomb_wide_impl<16u, true>(d_strip, act_s, act_c, off, len); else avx512_gfni_gf8_lincomb_wide_impl<16u, false>(d_strip, act_s, act_c, off, len); break;
            }
        }
        return;
    }
    constexpr std::size_t strip_b = 4096u;
    if (mul_n > 0u && active_n <= 128u) {
        const uint8_t* act_s[128];
        uint8_t act_c[128];
        std::size_t cnt = 0u;
        for (std::size_t k = 0u; k < src_count; ++k) {
            const uint8_t c = coeffs[k];
            if (c == 0u || (has_self && srcs[k] == dst)) continue;
            act_s[cnt] = srcs[k];
            act_c[cnt] = c;
            ++cnt;
        }
        for (std::size_t off = 0u; off < bytes; off += strip_b) {
            const std::size_t len = (bytes - off < strip_b) ? (bytes - off) : strip_b;
            uint8_t* const d = dst + off;
            bool acc = accumulate;
            for (std::size_t k = 0u; k < cnt; k += 8u) {
                const std::size_t sub = (cnt - k >= 8u) ? 8u : (cnt - k);
                const uint8_t* ptrs[8];
                for (std::size_t j = 0u; j < sub; ++j) ptrs[j] = act_s[k + j] + off;
                avx512_gfni_gf8_lincomb_chunk(d, ptrs, act_c + k, sub, len, acc);
                acc = true;
            }
        }
        return;
    }
    for (std::size_t off = 0u; off < bytes; off += strip_b) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;
        uint8_t* const d = dst + off;
        bool acc = accumulate;
        if (mul_n == 0u) {
            std::size_t k = 0u;
            while (k < src_count) {
                const uint8_t* ones[8];
                std::size_t oc = 0u;
                while (k < src_count && oc < 8u) {
                    if (coeffs[k] == 1u && (!has_self || srcs[k] != dst)) ones[oc++] = srcs[k];
                    ++k;
                }
                if (oc > 0u) {
                    avx512_gfni_xor_multi_chunk(d, ones, off, oc, len, acc);
                    acc = true;
                }
            }
        } else {
            const uint8_t* ptrs[8];
            uint8_t cf[8];
            std::size_t cnt = 0u;
            for (std::size_t k = 0u; k < src_count; ++k) {
                const uint8_t c = coeffs[k];
                if (c == 0u || (has_self && srcs[k] == dst)) continue;
                ptrs[cnt] = srcs[k] + off;
                cf[cnt]   = c;
                ++cnt;
                if (cnt == 8u) {
                    avx512_gfni_gf8_lincomb_chunk(d, ptrs, cf, 8u, len, acc);
                    acc = true;
                    cnt = 0u;
                }
            }
            if (cnt > 0u) {
                avx512_gfni_gf8_lincomb_chunk(d, ptrs, cf, cnt, len, acc);
                acc = true;
            }
        }
        if (!acc) std::memset(d, 0, len);
    }
}

LYNX_NOINLINE void gf8_mul_add_batch_avx512_gfni(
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
        gf8_lincomb_avx512_gfni(outputs[0], inputs, matrix, cols, bytes, accumulate);
        return;
    }
    const std::size_t strip_bytes = (rows <= 2u && cols < 32u) ? 8192u : kAvx512GfniStripBytes;
    for (std::size_t off = 0u; off < bytes; off += strip_bytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < strip_bytes) ? rem : strip_bytes;
        std::size_t r = 0u;
        while (r < rows) {
            const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
            if (rb == 1u) {
                const uint8_t* const row_m = matrix + r * cols;
                uint8_t* const d = outputs[r] + off;
                bool acc = accumulate;
                const uint8_t* ptrs[8];
                uint8_t cf[8];
                std::size_t cnt = 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t v = row_m[c];
                    if (v == 0u) continue;
                    ptrs[cnt] = inputs[c] + off;
                    cf[cnt]   = v;
                    ++cnt;
                    if (cnt == 8u) {
                        avx512_gfni_gf8_lincomb_chunk(d, ptrs, cf, 8u, len, acc);
                        acc = true;
                        cnt = 0u;
                    }
                }
                if (cnt > 0u) {
                    avx512_gfni_gf8_lincomb_chunk(d, ptrs, cf, cnt, len, acc);
                    acc = true;
                }
                if (!acc) std::memset(d, 0, len);
                r += 1u;
                continue;
            }
            if (rb == 2u) {
                uint8_t* outs2[2] = {outputs[r] + off, outputs[r + 1u] + off};
                const uint8_t* const r0 = matrix + r * cols;
                const uint8_t* const r1 = matrix + (r + 1u) * cols;
                bool acc = accumulate;
                const uint8_t* srcs8[8];
                uint8_t cm8[2][8];
                std::size_t cb = 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t v0 = r0[c], v1 = r1[c];
                    if ((v0 | v1) == 0u) continue;
                    srcs8[cb] = inputs[c] + off;
                    cm8[0][cb] = v0;
                    cm8[1][cb] = v1;
                    ++cb;
                    if (cb == 8u) {
                        if (acc) avx512_gfni_gf8_tile_2x8_impl<true>(outs2, srcs8, cm8, len);
                        else     avx512_gfni_gf8_tile_2x8_impl<false>(outs2, srcs8, cm8, len);
                        acc = true;
                        cb = 0u;
                    }
                }
                if (cb > 0u) {
                    uint8_t* outs4[4] = {outs2[0], outs2[1], nullptr, nullptr};
                    std::size_t k = 0u;
                    while (k < cb) {
                        const std::size_t sub = (cb - k >= 4u) ? 4u : (cb - k);
                        uint8_t cm4[4][4] = {{0u}};
                        for (std::size_t j = 0u; j < sub; ++j) {
                            cm4[0][j] = cm8[0][k + j];
                            cm4[1][j] = cm8[1][k + j];
                        }
                        avx512_gfni_gf8_tile_rem(outs4, 2u, srcs8 + k, sub, cm4, len, acc);
                        acc = true;
                        k += sub;
                    }
                }
                if (!acc) {
                    std::memset(outs2[0], 0, len);
                    std::memset(outs2[1], 0, len);
                }
                r += 2u;
                continue;
            }
            uint8_t* outs[4] = {nullptr, nullptr, nullptr, nullptr};
            for (std::size_t j = 0u; j < rb; ++j) outs[j] = outputs[r + j] + off;

            bool acc = accumulate;
            const uint8_t* srcs[4];
            uint8_t cm[4][4];
            std::size_t cb = 0u;

            for (std::size_t c = 0u; c < cols; ++c) {
                uint8_t any = 0u;
                for (std::size_t j = 0u; j < rb; ++j) {
                    const uint8_t cf = matrix[(r + j) * cols + c];
                    cm[j][cb] = cf;
                    any = static_cast<uint8_t>(any | cf);
                }
                if (any == 0u) continue;
                srcs[cb] = inputs[c] + off;
                ++cb;
                if (cb == 4u) {
                    if (rb == 4u) {
                        if (acc) avx512_gfni_gf8_tile_rx4_impl<4u, true>(outs, srcs, cm, len);
                        else     avx512_gfni_gf8_tile_rx4_impl<4u, false>(outs, srcs, cm, len);
                    } else {
                        if (acc) avx512_gfni_gf8_tile_rx4_impl<3u, true>(outs, srcs, cm, len);
                        else     avx512_gfni_gf8_tile_rx4_impl<3u, false>(outs, srcs, cm, len);
                    }
                    acc = true;
                    cb = 0u;
                }
            }
            if (cb > 0u) {
                avx512_gfni_gf8_tile_rem(outs, rb, srcs, cb, cm, len, acc);
                acc = true;
            }
            if (!acc) {
                for (std::size_t j = 0u; j < rb; ++j) std::memset(outs[j], 0, len);
            }
            r += rb;
        }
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
    gf8_mul_add_batch_avx512_gfni(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf16_mul_avx512_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, n); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) {
        gf8_mul_avx512_gfni(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    std::size_t i = 0u;
    if (n >= 128u) {
        const __m512i deint = avx512_gfni_deint_mask512();
        const __m512i vk0   = avx512_gfni_bcast512(k0);
        const __m512i vk1b  = avx512_gfni_bcast512(k1b);
        const __m512i vk01  = avx512_gfni_bcast512(k01);
        for (; i + 128u <= n; i += 128u) {
            const __m512i a0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), deint);
            const __m512i a1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), deint);
            const __m512i x0 = _mm512_unpacklo_epi64(a0, a1);
            const __m512i x1 = _mm512_unpackhi_epi64(a0, a1);
            const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, vk0, 0);
            const __m512i t1 = _mm512_gf2p8affine_epi64_epi8(x1, vk1b, 0);
            const __m512i t2 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x0, x1), vk01, 0);
            const __m512i y0 = _mm512_xor_si512(t0, t1);
            const __m512i y1 = _mm512_xor_si512(t2, t0);
            _mm512_storeu_si512(dst + i,       _mm512_unpacklo_epi8(y0, y1));
            _mm512_storeu_si512(dst + i + 64u, _mm512_unpackhi_epi8(y0, y1));
        }
    }
    avx512_gfni_gf16_tail(dst, src, k0, k1b, k01, i, n, false);
}

LYNX_NOINLINE void gf16_muladd_avx512_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_avx512_gfni(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) {
        gf8_muladd_avx512_gfni(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    std::size_t i = 0u;
    if (n >= 128u) {
        const __m512i deint = avx512_gfni_deint_mask512();
        const __m512i vk0   = avx512_gfni_bcast512(k0);
        const __m512i vk1b  = avx512_gfni_bcast512(k1b);
        const __m512i vk01  = avx512_gfni_bcast512(k01);
        for (; i + 128u <= n; i += 128u) {
            const __m512i a0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), deint);
            const __m512i a1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), deint);
            const __m512i x0 = _mm512_unpacklo_epi64(a0, a1);
            const __m512i x1 = _mm512_unpackhi_epi64(a0, a1);
            const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, vk0, 0);
            const __m512i t1 = _mm512_gf2p8affine_epi64_epi8(x1, vk1b, 0);
            const __m512i t2 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x0, x1), vk01, 0);
            const __m512i y0 = _mm512_xor_si512(t0, t1);
            const __m512i y1 = _mm512_xor_si512(t2, t0);
            _mm512_storeu_si512(dst + i,       _mm512_xor_si512(_mm512_loadu_si512(dst + i),       _mm512_unpacklo_epi8(y0, y1)));
            _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u), _mm512_unpackhi_epi8(y0, y1)));
        }
    }
    avx512_gfni_gf16_tail(dst, src, k0, k1b, k01, i, n, true);
}

LYNX_NOINLINE void gf16_mul_add_batch_avx512_gfni(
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
        avx512_gfni_gf16_matvec_tail(matrix, 0u, rows, cols, inputs, outputs, 0u, n, accumulate);
        return;
    }
    if (rows == 1u) {
        avx512_gfni_gf16_batch_row1(matrix, cols, inputs, outputs[0], n, accumulate);
        return;
    }

    constexpr std::size_t kStripBytes = 4096u;
    std::size_t r = 0u;
    while (r < rows) {
        const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
        if (rb == 1u) {
            avx512_gfni_gf16_batch_row1(matrix + r * cols, cols, inputs, outputs[r], n, accumulate);
            break;
        }
        if (rb == 2u) {
            avx512_gfni_gf16_batch_r23<2u>(matrix, r, cols, inputs, outputs, n, accumulate);
            break;
        }
        if (rb == 3u) {
            avx512_gfni_gf16_batch_r23<3u>(matrix, r, cols, inputs, outputs, n, accumulate);
            break;
        }
        /* rb == 4: 4-row in-register accumulator over 4 KiB strips (0 stack acc RMWs, 0 ZMM spills!). */
        for (std::size_t off = 0u; off < n; off += kStripBytes) {
            const std::size_t rem    = n - off;
            const std::size_t len    = (rem < kStripBytes) ? rem : kStripBytes;
            const std::size_t vec128 = len & ~std::size_t(127u);
            uint8_t* outs[4] = {outputs[r] + off, outputs[r + 1u] + off,
                                outputs[r + 2u] + off, outputs[r + 3u] + off};

            if (vec128 > 0u) {
                bool acc_chunk   = accumulate;
                bool any_written = false;
                const uint8_t* active_srcs[kAvx512GfniGf16ColTile];
                uint64_t ck[kAvx512GfniGf16ColTile][12];
                std::size_t cnt = 0u;

                for (std::size_t c = 0u; c < cols; ++c) {
                    uint16_t mask_nz = 0u;
                    for (std::size_t j = 0u; j < 4u; ++j) {
                        const uint16_t cf = matrix[(r + j) * cols + c];
                        mask_nz = static_cast<uint16_t>(mask_nz | cf);
                        const uint8_t a0 = static_cast<uint8_t>(cf & 0xFFu);
                        const uint8_t a1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                        ck[cnt][3u * j + 0u] = kGf8Tables.mul_mat_11d[a0];
                        ck[cnt][3u * j + 1u] = kGf8Tables.mul_mat_11d[kGf8Tables.x20[a1]];
                        ck[cnt][3u * j + 2u] = kGf8Tables.mul_mat_11d[static_cast<uint8_t>(a0 ^ a1)];
                    }
                    if (mask_nz == 0u) continue;
                    active_srcs[cnt] = inputs[c] + off;
                    ++cnt;
                    if (cnt == kAvx512GfniGf16ColTile) {
                        if (acc_chunk) avx512_gfni_gf16_reg4x1<true>(outs, active_srcs, ck, cnt, vec128);
                        else           avx512_gfni_gf16_reg4x1<false>(outs, active_srcs, ck, cnt, vec128);
                        acc_chunk   = true;
                        any_written = true;
                        cnt         = 0u;
                    }
                }
                if (cnt > 0u) {
                    if (acc_chunk) avx512_gfni_gf16_reg4x1<true>(outs, active_srcs, ck, cnt, vec128);
                    else           avx512_gfni_gf16_reg4x1<false>(outs, active_srcs, ck, cnt, vec128);
                    any_written = true;
                }
                if (!any_written && !accumulate) {
                    for (std::size_t j = 0u; j < 4u; ++j) std::memset(outs[j], 0, vec128);
                }
            }
            if (vec128 < len) {
                avx512_gfni_gf16_matvec_tail(matrix, r, 4u, cols, inputs, outputs, off + vec128, len - vec128, accumulate);
            }
        }
        r += 4u;
    }
}

LYNX_NOINLINE void gf16_matvec_avx512_gfni(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_mul_add_batch_avx512_gfni(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf16_lincomb_avx512_gfni(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint16_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_mul_add_batch_avx512_gfni(coeffs, 1u, src_count, srcs, &dst, bytes, accumulate);
}



LYNX_NOINLINE void gf32_split_matvec_avx512_gfni(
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
        if (half_n == plane_bytes && (half_n & 15u) == 0u) {
            std::size_t r = 0u;
            while (r < rows) {
                const std::size_t rb = (rows - r >= 8u) ? 8u : (rows - r);
                avx512_gfni_gf32_split_small_plane(matrix, r, rb, cols, inputs, outputs, plane_bytes, num_blocks, accumulate);
                r += rb;
            }
            return;
        }
        gf32_split_matvec_scalar(matrix, rows, cols, inputs, outputs, plane_bytes, num_blocks, accumulate);
        return;
    }
    std::size_t r = 0u;
    while (r < rows) {
        const std::size_t rb = (rows - r >= 8u) ? 8u : (rows - r);
        if (rb == 1u) {
            avx512_gfni_gf32_split_row1(matrix + r * cols, cols, inputs, outputs[r], plane_bytes, num_blocks, accumulate);
        } else if (rb == 2u) {
            avx512_gfni_gf32_split_row2(matrix, r, cols, inputs, outputs, plane_bytes, num_blocks, accumulate);
        } else {
            avx512_gfni_gf32_split_block(matrix, r, rb, cols, inputs, outputs, plane_bytes, num_blocks, accumulate);
        }
        r += rb;
    }
}

LYNX_NOINLINE void aos16_to_soa16_avx512_gfni(
    const uint8_t*  src,
    uint8_t* const* dst_lanes,
    std::size_t     n_stripes) noexcept {
    std::size_t s = 0u;
    for (; s + 64u <= n_stripes; s += 64u) {
        __m512i r0  = avx512_gfni_load_4lanes16(src, s, 0u);
        __m512i r1  = avx512_gfni_load_4lanes16(src, s, 1u);
        __m512i r2  = avx512_gfni_load_4lanes16(src, s, 2u);
        __m512i r3  = avx512_gfni_load_4lanes16(src, s, 3u);
        __m512i r4  = avx512_gfni_load_4lanes16(src, s, 4u);
        __m512i r5  = avx512_gfni_load_4lanes16(src, s, 5u);
        __m512i r6  = avx512_gfni_load_4lanes16(src, s, 6u);
        __m512i r7  = avx512_gfni_load_4lanes16(src, s, 7u);
        __m512i r8  = avx512_gfni_load_4lanes16(src, s, 8u);
        __m512i r9  = avx512_gfni_load_4lanes16(src, s, 9u);
        __m512i r10 = avx512_gfni_load_4lanes16(src, s, 10u);
        __m512i r11 = avx512_gfni_load_4lanes16(src, s, 11u);
        __m512i r12 = avx512_gfni_load_4lanes16(src, s, 12u);
        __m512i r13 = avx512_gfni_load_4lanes16(src, s, 13u);
        __m512i r14 = avx512_gfni_load_4lanes16(src, s, 14u);
        __m512i r15 = avx512_gfni_load_4lanes16(src, s, 15u);
        avx512_gfni_transpose16x16_x4_s123(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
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
        avx512_gfni_transpose16x16_x1(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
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

LYNX_NOINLINE void soa16_to_aos16_avx512_gfni(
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
        avx512_gfni_transpose16x16_x4_s123(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
        avx512_gfni_store_4lanes16(dst, s, 0u,  _mm512_unpacklo_epi64(r0, r8));
        avx512_gfni_store_4lanes16(dst, s, 1u,  _mm512_unpackhi_epi64(r0, r8));
        avx512_gfni_store_4lanes16(dst, s, 2u,  _mm512_unpacklo_epi64(r1, r9));
        avx512_gfni_store_4lanes16(dst, s, 3u,  _mm512_unpackhi_epi64(r1, r9));
        avx512_gfni_store_4lanes16(dst, s, 4u,  _mm512_unpacklo_epi64(r2, r10));
        avx512_gfni_store_4lanes16(dst, s, 5u,  _mm512_unpackhi_epi64(r2, r10));
        avx512_gfni_store_4lanes16(dst, s, 6u,  _mm512_unpacklo_epi64(r3, r11));
        avx512_gfni_store_4lanes16(dst, s, 7u,  _mm512_unpackhi_epi64(r3, r11));
        avx512_gfni_store_4lanes16(dst, s, 8u,  _mm512_unpacklo_epi64(r4, r12));
        avx512_gfni_store_4lanes16(dst, s, 9u,  _mm512_unpackhi_epi64(r4, r12));
        avx512_gfni_store_4lanes16(dst, s, 10u, _mm512_unpacklo_epi64(r5, r13));
        avx512_gfni_store_4lanes16(dst, s, 11u, _mm512_unpackhi_epi64(r5, r13));
        avx512_gfni_store_4lanes16(dst, s, 12u, _mm512_unpacklo_epi64(r6, r14));
        avx512_gfni_store_4lanes16(dst, s, 13u, _mm512_unpackhi_epi64(r6, r14));
        avx512_gfni_store_4lanes16(dst, s, 14u, _mm512_unpacklo_epi64(r7, r15));
        avx512_gfni_store_4lanes16(dst, s, 15u, _mm512_unpackhi_epi64(r7, r15));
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
        avx512_gfni_transpose16x16_x1(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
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

struct alignas(64) T16Vec64 {
    uint64_t m[8];
};

consteval uint64_t t16_make_mul_mat_11d(uint8_t c) noexcept {
    uint8_t cols[8] = {};
    for (unsigned b = 0u; b < 8u; ++b) {
        cols[b] = e16_gf8_mul_ce(c, static_cast<uint8_t>(1u << b));
    }
    uint64_t mat = 0u;
    for (unsigned out_bit = 0u; out_bit < 8u; ++out_bit) {
        uint64_t row = 0u;
        for (unsigned in_bit = 0u; in_bit < 8u; ++in_bit) {
            if (((cols[in_bit] >> out_bit) & 1u) != 0u) {
                row |= (UINT64_C(1) << in_bit);
            }
        }
        mat |= row << (8u * (7u - out_bit));
    }
    return mat;
}

consteval T16Vec64 t16_fill64(uint8_t c) noexcept {
    const uint64_t mat = t16_make_mul_mat_11d(c);
    T16Vec64 r{};
    for (std::size_t i = 0u; i < 8u; ++i) r.m[i] = mat;
    return r;
}

struct T16AffTwiddlesVec64 {
    T16Vec64 s0[8];
    T16Vec64 s1[4];
    T16Vec64 s2[2];
    T16Vec64 s3;
};

alignas(64) constexpr T16AffTwiddlesVec64 kT16DataTwVec[4] = {
    {
        {t16_fill64(0x10u), t16_fill64(0x12u), t16_fill64(0x14u), t16_fill64(0x16u),
         t16_fill64(0x18u), t16_fill64(0x1au), t16_fill64(0x1cu), t16_fill64(0x1eu)},
        {t16_fill64(0x78u), t16_fill64(0x7eu), t16_fill64(0x64u), t16_fill64(0x62u)},
        {t16_fill64(0x61u), t16_fill64(0x77u)},
        t16_fill64(0x0bu)
    },
    {
        {t16_fill64(0x20u), t16_fill64(0x22u), t16_fill64(0x24u), t16_fill64(0x26u),
         t16_fill64(0x28u), t16_fill64(0x2au), t16_fill64(0x2cu), t16_fill64(0x2eu)},
        {t16_fill64(0xedu), t16_fill64(0xebu), t16_fill64(0xf1u), t16_fill64(0xf7u)},
        {t16_fill64(0x26u), t16_fill64(0x30u)},
        t16_fill64(0xaeu)
    },
    {
        {t16_fill64(0x30u), t16_fill64(0x32u), t16_fill64(0x34u), t16_fill64(0x36u),
         t16_fill64(0x38u), t16_fill64(0x3au), t16_fill64(0x3cu), t16_fill64(0x3eu)},
        {t16_fill64(0x95u), t16_fill64(0x93u), t16_fill64(0x89u), t16_fill64(0x8fu)},
        {t16_fill64(0x47u), t16_fill64(0x51u)},
        t16_fill64(0xa5u)
    },
    {
        {t16_fill64(0x40u), t16_fill64(0x42u), t16_fill64(0x44u), t16_fill64(0x46u),
         t16_fill64(0x48u), t16_fill64(0x4au), t16_fill64(0x4cu), t16_fill64(0x4eu)},
        {t16_fill64(0xb3u), t16_fill64(0xb5u), t16_fill64(0xafu), t16_fill64(0xa9u)},
        {t16_fill64(0xb7u), t16_fill64(0xa1u)},
        t16_fill64(0x21u)
    },
};

struct T16FwdTwiddlesVec64 {
    T16Vec64 s2_16, s1_06, s1_1c, s1_1a, s0_02, s0_04, s0_08, s0_0a, s0_0c, s0_0e;
};

alignas(64) constexpr T16FwdTwiddlesVec64 kT16FwdTwVec = {
    t16_fill64(0x16u), t16_fill64(0x06u), t16_fill64(0x1cu), t16_fill64(0x1au),
    t16_fill64(0x02u), t16_fill64(0x04u), t16_fill64(0x08u), t16_fill64(0x0au),
    t16_fill64(0x0cu), t16_fill64(0x0eu),
};

LYNX_AVX512G_FORCEINLINE __m512i avx512_gfni_mul_mat64(__m512i b, const T16Vec64& tw_mem) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __asm__("{vgf2p8affineqb $0, %1, %0, %0|vgf2p8affineqb %0, %0, %1, 0}" : "+v"(b) : "m"(tw_mem));
    return b;
#else
    return _mm512_gf2p8affine_epi64_epi8(b, _mm512_load_si512(tw_mem.m), 0);
#endif
}

template <bool kFull, bool kFirstGroup>
LYNX_AVX512G_FORCEINLINE void avx512_gfni_t16_inv_group_step(
    const uint8_t* const*    LYNX_RESTRICT dm,
    uint8_t* const*          LYNX_RESTRICT acc,
    uint8_t* const*          LYNX_RESTRICT dx_acc,
    const T16AffTwiddlesVec64&             tw,
    std::size_t                            off,
    __mmask64                              mask) noexcept {
    (void)mask;
    #define LYNX_T16_LDX(PTR) (((PTR) == nullptr) ? _mm512_setzero_si512() : (kFull ? _mm512_loadu_si512((PTR) + off) : _mm512_maskz_loadu_epi8(mask, (PTR) + off)))
    #define LYNX_T16_LDU_NN(PTR) (kFull ? _mm512_loadu_si512((PTR) + off) : _mm512_maskz_loadu_epi8(mask, (PTR) + off))
    #define LYNX_T16_STU(PTR, V) do { if constexpr (kFull) _mm512_storeu_si512((PTR) + off, (V)); else _mm512_mask_storeu_epi8((PTR) + off, mask, (V)); } while (0)
    #define LYNX_AFF_INV_BFM(A, B, TWMEM) do { \
        (B) = _mm512_xor_si512((A), (B)); \
        (A) = _mm512_xor_si512((A), avx512_gfni_mul_mat64((B), (TWMEM))); \
        LYNX_FORCE_VEC_REG(A); \
        LYNX_FORCE_VEC_REG(B); \
    } while (0)

    __m512i x0  = LYNX_T16_LDX(dm[0]);  __m512i x1  = LYNX_T16_LDX(dm[1]);
    __m512i x2  = LYNX_T16_LDX(dm[2]);  __m512i x3  = LYNX_T16_LDX(dm[3]);
    __m512i x4  = LYNX_T16_LDX(dm[4]);  __m512i x5  = LYNX_T16_LDX(dm[5]);
    __m512i x6  = LYNX_T16_LDX(dm[6]);  __m512i x7  = LYNX_T16_LDX(dm[7]);
    __m512i x8  = LYNX_T16_LDX(dm[8]);  __m512i x9  = LYNX_T16_LDX(dm[9]);
    __m512i x10 = LYNX_T16_LDX(dm[10]); __m512i x11 = LYNX_T16_LDX(dm[11]);
    __m512i x12 = LYNX_T16_LDX(dm[12]); __m512i x13 = LYNX_T16_LDX(dm[13]);
    __m512i x14 = LYNX_T16_LDX(dm[14]); __m512i x15 = LYNX_T16_LDX(dm[15]);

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
    LYNX_AFF_INV_BFM(x0,  x1,  tw.s0[0]); LYNX_AFF_INV_BFM(x2,  x3,  tw.s0[1]);
    LYNX_AFF_INV_BFM(x4,  x5,  tw.s0[2]); LYNX_AFF_INV_BFM(x6,  x7,  tw.s0[3]);
    LYNX_COMPILER_BARRIER();
    LYNX_AFF_INV_BFM(x8,  x9,  tw.s0[4]); LYNX_AFF_INV_BFM(x10, x11, tw.s0[5]);
    LYNX_AFF_INV_BFM(x12, x13, tw.s0[6]); LYNX_AFF_INV_BFM(x14, x15, tw.s0[7]);
    LYNX_COMPILER_BARRIER();

    LYNX_AFF_INV_BFM(x0,  x2,  tw.s1[0]); LYNX_AFF_INV_BFM(x1,  x3,  tw.s1[0]);
    LYNX_AFF_INV_BFM(x4,  x6,  tw.s1[1]); LYNX_AFF_INV_BFM(x5,  x7,  tw.s1[1]);
    LYNX_COMPILER_BARRIER();
    LYNX_AFF_INV_BFM(x8,  x10, tw.s1[2]); LYNX_AFF_INV_BFM(x9,  x11, tw.s1[2]);
    LYNX_AFF_INV_BFM(x12, x14, tw.s1[3]); LYNX_AFF_INV_BFM(x13, x15, tw.s1[3]);
    LYNX_COMPILER_BARRIER();

    LYNX_AFF_INV_BFM(x0,  x4,  tw.s2[0]); LYNX_AFF_INV_BFM(x1,  x5,  tw.s2[0]);
    LYNX_AFF_INV_BFM(x2,  x6,  tw.s2[0]); LYNX_AFF_INV_BFM(x3,  x7,  tw.s2[0]);
    LYNX_COMPILER_BARRIER();
    LYNX_AFF_INV_BFM(x8,  x12, tw.s2[1]); LYNX_AFF_INV_BFM(x9,  x13, tw.s2[1]);
    LYNX_AFF_INV_BFM(x10, x14, tw.s2[1]); LYNX_AFF_INV_BFM(x11, x15, tw.s2[1]);
    LYNX_COMPILER_BARRIER();

    LYNX_AFF_INV_BFM(x0,  x8,  tw.s3); LYNX_AFF_INV_BFM(x1,  x9,  tw.s3);
    LYNX_AFF_INV_BFM(x2,  x10, tw.s3); LYNX_AFF_INV_BFM(x3,  x11, tw.s3);
    LYNX_AFF_INV_BFM(x4,  x12, tw.s3); LYNX_AFF_INV_BFM(x5,  x13, tw.s3);
    LYNX_AFF_INV_BFM(x6,  x14, tw.s3); LYNX_AFF_INV_BFM(x7,  x15, tw.s3);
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
    #undef LYNX_AFF_INV_BFM
    #undef LYNX_T16_STU
    #undef LYNX_T16_LDU_NN
    #undef LYNX_T16_LDX
}

template <bool kFull, bool kFirstGroup>
LYNX_NOINLINE void avx512_gfni_t16_inv_group_strip(
    const uint8_t* const*    LYNX_RESTRICT dm,
    uint8_t* const*          LYNX_RESTRICT acc,
    uint8_t* const*          LYNX_RESTRICT dx_acc,
    const T16AffTwiddlesVec64&             tw,
    std::size_t                            base_off,
    std::size_t                            strip_len,
    __mmask64                              tail_m) noexcept {
    if constexpr (kFull) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (std::size_t s = 0u; s < strip_len; s += 64u) {
            LYNX_COMPILER_BARRIER();
            avx512_gfni_t16_inv_group_step<true, kFirstGroup>(dm, acc, dx_acc, tw, base_off + s, tail_m);
        }
    } else {
        (void)strip_len;
        avx512_gfni_t16_inv_group_step<false, kFirstGroup>(dm, acc, dx_acc, tw, base_off, tail_m);
    }
}

template <bool kFull>
LYNX_AVX512G_FORCEINLINE void avx512_gfni_t16_fwd_step(
    uint8_t* const*       LYNX_RESTRICT y_out,
    const uint8_t* const* LYNX_RESTRICT dx_acc,
    bool                               xor_diag_into_y,
    std::size_t                        off,
    __mmask64                          mask) noexcept {
    (void)mask;
    #define LYNX_T16_LDU_NN(PTR) (kFull ? _mm512_loadu_si512((PTR) + off) : _mm512_maskz_loadu_epi8(mask, (PTR) + off))
    #define LYNX_T16_STU(PTR, V) do { if constexpr (kFull) _mm512_storeu_si512((PTR) + off, (V)); else _mm512_mask_storeu_epi8((PTR) + off, mask, (V)); } while (0)
    #define LYNX_AFF_FWD_BFM(A, B, TWMEM) do { \
        (A) = _mm512_xor_si512((A), avx512_gfni_mul_mat64((B), (TWMEM))); \
        (B) = _mm512_xor_si512((A), (B)); \
        LYNX_FORCE_VEC_REG(A); \
        LYNX_FORCE_VEC_REG(B); \
    } while (0)
    #define LYNX_AFF_FWD_BF0R(A, B) do { \
        (B) = _mm512_xor_si512((A), (B)); \
    } while (0)

    __m512i x0  = LYNX_T16_LDU_NN(y_out[0]);  __m512i x1  = LYNX_T16_LDU_NN(y_out[1]);
    __m512i x2  = LYNX_T16_LDU_NN(y_out[2]);  __m512i x3  = LYNX_T16_LDU_NN(y_out[3]);
    __m512i x4  = LYNX_T16_LDU_NN(y_out[4]);  __m512i x5  = LYNX_T16_LDU_NN(y_out[5]);
    __m512i x6  = LYNX_T16_LDU_NN(y_out[6]);  __m512i x7  = LYNX_T16_LDU_NN(y_out[7]);
    __m512i x8  = LYNX_T16_LDU_NN(y_out[8]);  __m512i x9  = LYNX_T16_LDU_NN(y_out[9]);
    __m512i x10 = LYNX_T16_LDU_NN(y_out[10]); __m512i x11 = LYNX_T16_LDU_NN(y_out[11]);
    __m512i x12 = LYNX_T16_LDU_NN(y_out[12]); __m512i x13 = LYNX_T16_LDU_NN(y_out[13]);
    __m512i x14 = LYNX_T16_LDU_NN(y_out[14]); __m512i x15 = LYNX_T16_LDU_NN(y_out[15]);

    LYNX_AFF_FWD_BF0R(x0, x8);  LYNX_AFF_FWD_BF0R(x1, x9);
    LYNX_AFF_FWD_BF0R(x2, x10); LYNX_AFF_FWD_BF0R(x3, x11);
    LYNX_AFF_FWD_BF0R(x4, x12); LYNX_AFF_FWD_BF0R(x5, x13);
    LYNX_AFF_FWD_BF0R(x6, x14); LYNX_AFF_FWD_BF0R(x7, x15);

    LYNX_AFF_FWD_BF0R(x0, x4);  LYNX_AFF_FWD_BF0R(x1, x5);
    LYNX_AFF_FWD_BF0R(x2, x6);  LYNX_AFF_FWD_BF0R(x3, x7);
    LYNX_AFF_FWD_BFM(x8,  x12, kT16FwdTwVec.s2_16); LYNX_AFF_FWD_BFM(x9,  x13, kT16FwdTwVec.s2_16);
    LYNX_AFF_FWD_BFM(x10, x14, kT16FwdTwVec.s2_16); LYNX_AFF_FWD_BFM(x11, x15, kT16FwdTwVec.s2_16);

    LYNX_AFF_FWD_BF0R(x0, x2);  LYNX_AFF_FWD_BF0R(x1, x3);
    LYNX_AFF_FWD_BFM(x4,  x6,  kT16FwdTwVec.s1_06); LYNX_AFF_FWD_BFM(x5,  x7,  kT16FwdTwVec.s1_06);
    LYNX_AFF_FWD_BFM(x8,  x10, kT16FwdTwVec.s1_1c); LYNX_AFF_FWD_BFM(x9,  x11, kT16FwdTwVec.s1_1c);
    LYNX_AFF_FWD_BFM(x12, x14, kT16FwdTwVec.s1_1a); LYNX_AFF_FWD_BFM(x13, x15, kT16FwdTwVec.s1_1a);

    LYNX_AFF_FWD_BF0R(x0, x1);
    LYNX_AFF_FWD_BFM(x2,  x3,  kT16FwdTwVec.s0_02); LYNX_AFF_FWD_BFM(x4,  x5,  kT16FwdTwVec.s0_04);
    LYNX_AFF_FWD_BFM(x6,  x7,  kT16FwdTwVec.s1_06); LYNX_AFF_FWD_BFM(x8,  x9,  kT16FwdTwVec.s0_08);
    LYNX_AFF_FWD_BFM(x10, x11, kT16FwdTwVec.s0_0a); LYNX_AFF_FWD_BFM(x12, x13, kT16FwdTwVec.s0_0c);
    LYNX_AFF_FWD_BFM(x14, x15, kT16FwdTwVec.s0_0e);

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
    #undef LYNX_AFF_FWD_BF0R
    #undef LYNX_AFF_FWD_BFM
    #undef LYNX_T16_STU
    #undef LYNX_T16_LDU_NN
}

template <bool kFull>
LYNX_NOINLINE void avx512_gfni_t16_fwd_strip(
    uint8_t* const*       LYNX_RESTRICT y_out,
    const uint8_t* const* LYNX_RESTRICT dx_acc,
    bool                               xor_diag_into_y,
    std::size_t                        base_off,
    std::size_t                        strip_len,
    __mmask64                          tail_m) noexcept {
    if constexpr (kFull) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (std::size_t s = 0u; s < strip_len; s += 64u) {
            LYNX_COMPILER_BARRIER();
            avx512_gfni_t16_fwd_step<true>(y_out, dx_acc, xor_diag_into_y, base_off + s, tail_m);
        }
    } else {
        (void)strip_len;
        avx512_gfni_t16_fwd_step<false>(y_out, dx_acc, xor_diag_into_y, base_off, tail_m);
    }
}

template <bool kFull, bool kInverse>
inline void avx512_gfni_dft15_pfa_step(
    const uint8_t* const* LYNX_RESTRICT in_p,
    uint8_t* const*       LYNX_RESTRICT out_p,
    std::size_t                        off,
    __mmask64                          mask) noexcept {
    const __m512i vw1  = avx512_gfni_bcast512(0xd6u);
    const __m512i vw2  = avx512_gfni_bcast512(0x4fu);
    const __m512i vw3  = avx512_gfni_bcast512(0x92u);
    const __m512i vw12 = avx512_gfni_bcast512(0x99u);
    #define LYNX_PFA_LD(IDX) (kFull ? _mm512_loadu_si512((in_p[IDX]) + off) : _mm512_maskz_loadu_epi8(mask, (in_p[IDX]) + off))
    #define LYNX_PFA_ST(IDX, V) do { if constexpr (kFull) _mm512_storeu_si512((out_p[IDX]) + off, (V)); else _mm512_mask_storeu_epi8((out_p[IDX]) + off, mask, (V)); } while (0)

    __m512i m00, m10, m20, m01, m11, m21, m02, m12, m22, m03, m13, m23, m04, m14, m24;
    #define LYNX_PFA3(I0, I1, I2, M0, M1, M2) do { \
        const __m512i a = LYNX_PFA_LD(I0), b = LYNX_PFA_LD(I1), c = LYNX_PFA_LD(I2); \
        const __m512i s_bc = _mm512_xor_si512(b, c); \
        (M0) = _mm512_xor_si512(a, s_bc); \
        (M1) = _mm512_ternarylogic_epi32(a, c, _mm512_gf2p8affine_epi64_epi8((s_bc), vw1, 0), 0x96); \
        (M2) = _mm512_xor_si512((M1), s_bc); \
    } while (0)
    LYNX_PFA3(0u,  5u, 10u, m00, m10, m20);
    LYNX_PFA3(3u,  8u, 13u, m01, m11, m21);
    LYNX_PFA3(6u, 11u,  1u, m02, m12, m22);
    LYNX_PFA3(9u, 14u,  4u, m03, m13, m23);
    LYNX_PFA3(12u, 2u,  7u, m04, m14, m24);
    #undef LYNX_PFA3

    #define LYNX_PFA5(O0, O1, O2, O3, O4, IO0, IO1, IO2, IO3, IO4, X0, M1, M2, M3, M4) do { \
        const __m512i A1 = _mm512_xor_si512((M3), (M2)); \
        const __m512i A2 = _mm512_xor_si512((M4), (M2)); \
        const __m512i A0 = _mm512_ternarylogic_epi32((M1), (M4), A1, 0x96); \
        const __m512i y0 = _mm512_xor_si512((X0), A0); \
        const __m512i p0 = _mm512_gf2p8affine_epi64_epi8((A0), vw1, 0); \
        const __m512i p1 = _mm512_gf2p8affine_epi64_epi8((A1), vw2, 0); \
        const __m512i p2 = _mm512_gf2p8affine_epi64_epi8((_mm512_xor_si512(A0, A1)), vw12, 0); \
        const __m512i p3 = _mm512_gf2p8affine_epi64_epi8((A0), vw3, 0); \
        const __m512i p4 = _mm512_gf2p8affine_epi64_epi8((A2), vw1, 0); \
        const __m512i C1 = _mm512_xor_si512(A1, p0); \
        const __m512i C2 = _mm512_xor_si512(_mm512_xor_si512(A2, p2), _mm512_xor_si512(p0, p1)); \
        const __m512i z3 = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32((M2), p3, p1, 0x96), p4, (X0), 0x96); \
        const __m512i z1 = _mm512_xor_si512(C1, z3); \
        const __m512i z2 = _mm512_xor_si512(C2, z3); \
        const __m512i z0 = _mm512_xor_si512(A0, _mm512_ternarylogic_epi32(z1, z2, z3, 0x96)); \
        if constexpr (kInverse) { \
            LYNX_PFA_ST(IO0, y0); LYNX_PFA_ST(IO1, z0); LYNX_PFA_ST(IO2, z1); LYNX_PFA_ST(IO3, z3); LYNX_PFA_ST(IO4, z2); \
        } else { \
            LYNX_PFA_ST(O0,  y0); LYNX_PFA_ST(O1,  z0); LYNX_PFA_ST(O2,  z1); LYNX_PFA_ST(O3,  z3); LYNX_PFA_ST(O4,  z2); \
        } \
    } while (0)
    LYNX_PFA5(0u,  6u, 12u, 3u,  9u,  0u,  9u,  3u, 12u,  6u, m00, m01, m02, m03, m04);
    LYNX_PFA5(10u, 1u,  7u, 13u, 4u,  5u, 14u,  8u,  2u, 11u, m10, m11, m12, m13, m14);
    LYNX_PFA5(5u, 11u,  2u,  8u, 14u, 10u, 4u, 13u,  7u,  1u, m20, m21, m22, m23, m24);
    #undef LYNX_PFA5
    #undef LYNX_PFA_ST
    #undef LYNX_PFA_LD
}

template <bool kInverse>
LYNX_NOINLINE void avx512_gfni_dft15_pfa_tail(
    const uint8_t* const in_p[15],
    uint8_t* const       out_p[15],
    std::size_t          off,
    std::size_t          rem) noexcept {
    avx512_gfni_dft15_pfa_step<false, kInverse>(in_p, out_p, off, avx512_gfni_tail_mask(rem));
}

template <bool kInverse>
LYNX_NOINLINE void avx512_gfni_dft15_pfa_loop(
    const uint8_t* const in_p[15],
    uint8_t* const       out_p[15],
    std::size_t          bytes) noexcept {
    std::size_t off = 0u;
    for (; off + 64u <= bytes; off += 64u) {
        avx512_gfni_dft15_pfa_step<true, kInverse>(in_p, out_p, off, static_cast<__mmask64>(~0ULL));
    }
    if (off < bytes) {
        avx512_gfni_dft15_pfa_tail<kInverse>(in_p, out_p, off, bytes - off);
    }
}

} // namespace

namespace {
LYNX_NOINLINE void avx512_gfni_t16_cauchy145_diag_nodx(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    std::size_t          bytes) noexcept {
    alignas(64) uint8_t dx_local[16][256];
    uint8_t* dx_p[16];
    for (std::size_t u = 0u; u < 16u; ++u) dx_p[u] = dx_local[u];
    const uint8_t* dm_sub[64];
    uint8_t* y_sub[16];
    for (std::size_t off = 0u; off < bytes; off += 256u) {
        const std::size_t chunk = (bytes - off < 256u) ? (bytes - off) : 256u;
        for (std::size_t d = 0u; d < 64u; ++d) dm_sub[d] = (data_in[d] != nullptr) ? (data_in[d] + off) : nullptr;
        for (std::size_t u = 0u; u < 16u; ++u) y_sub[u] = y_out[u] + off;
        t16_cauchy145_avx512_gfni(dm_sub, y_sub, dx_p, true, chunk);
    }
}
} // namespace

LYNX_NOINLINE void t16_cauchy145_avx512_gfni(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept {
    if (xor_diag_into_y && dxor_out == nullptr) {
        avx512_gfni_t16_cauchy145_diag_nodx(data_in, y_out, bytes);
        return;
    }
    const uint8_t* const* dx_ro = dxor_out;
    static constexpr std::size_t kGroupTile = 2048u;
    std::size_t off = 0u;
    for (; off < bytes; off += kGroupTile) {
        const std::size_t tile_len = (bytes - off < kGroupTile) ? (bytes - off) : kGroupTile;
        const std::size_t full_len = (tile_len / 64u) * 64u;
        if (full_len > 0u) {
            avx512_gfni_t16_inv_group_strip<true, true>(data_in + 0u,  y_out, dxor_out, kT16DataTwVec[0], off, full_len, static_cast<__mmask64>(~0ULL));
            avx512_gfni_t16_inv_group_strip<true, false>(data_in + 16u, y_out, dxor_out, kT16DataTwVec[1], off, full_len, static_cast<__mmask64>(~0ULL));
            avx512_gfni_t16_inv_group_strip<true, false>(data_in + 32u, y_out, dxor_out, kT16DataTwVec[2], off, full_len, static_cast<__mmask64>(~0ULL));
            avx512_gfni_t16_inv_group_strip<true, false>(data_in + 48u, y_out, dxor_out, kT16DataTwVec[3], off, full_len, static_cast<__mmask64>(~0ULL));
            avx512_gfni_t16_fwd_strip<true>(y_out, dx_ro, xor_diag_into_y, off, full_len, static_cast<__mmask64>(~0ULL));
        }
        if (full_len < tile_len) {
            const std::size_t rem = tile_len - full_len;
            const std::size_t toff = off + full_len;
            const __mmask64 m = avx512_gfni_tail_mask(rem);
            avx512_gfni_t16_inv_group_strip<false, true>(data_in + 0u,  y_out, dxor_out, kT16DataTwVec[0], toff, 64u, m);
            avx512_gfni_t16_inv_group_strip<false, false>(data_in + 16u, y_out, dxor_out, kT16DataTwVec[1], toff, 64u, m);
            avx512_gfni_t16_inv_group_strip<false, false>(data_in + 32u, y_out, dxor_out, kT16DataTwVec[2], toff, 64u, m);
            avx512_gfni_t16_inv_group_strip<false, false>(data_in + 48u, y_out, dxor_out, kT16DataTwVec[3], toff, 64u, m);
            avx512_gfni_t16_fwd_strip<false>(y_out, dx_ro, xor_diag_into_y, toff, 64u, m);
        }
    }
}

LYNX_NOINLINE void dft15_pfa_avx512_gfni(
    bool                 inverse,
    const uint8_t* const in_p[15],
    uint8_t* const       out_p[15],
    std::size_t          bytes) noexcept {
    if (inverse) {
        avx512_gfni_dft15_pfa_loop<true>(in_p, out_p, bytes);
    } else {
        avx512_gfni_dft15_pfa_loop<false>(in_p, out_p, bytes);
    }
}

LYNX_NOINLINE void e16_mul_gamma_aos_avx512_gfni(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m128i sh0_128  = _mm_setr_epi8(
        15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i sh13_128 = _mm_setr_epi8(
        -1, 15, -1, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i c0_128   = avx512_gfni_bcast128(kE16PolyC0);
    const __m512i sh0_512  = _mm512_broadcast_i32x4(sh0_128);
    const __m512i sh13_512 = _mm512_broadcast_i32x4(sh13_128);
    const __m512i c0_512   = avx512_gfni_bcast512(kE16PolyC0);
    std::size_t off = 0u;
    for (; off + 64u <= bytes; off += 64u) {
        const __m512i a  = _mm512_loadu_si512(src + off);
        const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(_mm512_shuffle_epi8(a, sh0_512), c0_512, 0);
        const __m512i t  = _mm512_xor_si512(t0, _mm512_shuffle_epi8(a, sh13_512));
        const __m512i s  = _mm512_bslli_epi128(a, 1);
        const __m512i o  = _mm512_ternarylogic_epi32(a, s, t, 0x96);
        _mm512_storeu_si512(dst + off, o);
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        const __m128i t0 = _mm_gf2p8affine_epi64_epi8(_mm_shuffle_epi8(a, sh0_128), c0_128, 0);
        const __m128i t  = _mm_xor_si128(t0, _mm_shuffle_epi8(a, sh13_128));
        const __m128i s  = _mm_bslli_si128(a, 1);
        const __m128i o  = _mm_ternarylogic_epi32(a, s, t, 0x96);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), o);
    }
}

LYNX_NOINLINE void e16_mul_gamma_inv_aos_avx512_gfni(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m128i sh128  = _mm_setr_epi8(0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i inv128 = avx512_gfni_bcast128(kE16Inv07);
    const __m512i sh512  = _mm512_broadcast_i32x4(sh128);
    const __m512i inv512 = avx512_gfni_bcast512(kE16Inv07);
    std::size_t off = 0u;
    for (; off + 64u <= bytes; off += 64u) {
        const __m512i a  = _mm512_loadu_si512(src + off);
        const __m512i x1 = _mm512_xor_si512(a,  _mm512_bsrli_epi128(a,  8));
        const __m512i x2 = _mm512_xor_si512(x1, _mm512_bsrli_epi128(x1, 4));
        const __m512i x3 = _mm512_xor_si512(x2, _mm512_bsrli_epi128(x2, 2));
        const __m512i x4 = _mm512_xor_si512(x3, _mm512_bsrli_epi128(x3, 1));
        const __m512i S  = _mm512_bsrli_epi128(x4, 1);
        const __m512i bv = _mm512_gf2p8affine_epi64_epi8(_mm512_shuffle_epi8(x4, sh512), inv512, 0);
        _mm512_storeu_si512(dst + off, _mm512_xor_si512(S, bv));
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        const __m128i x1 = _mm_xor_si128(a,  _mm_bsrli_si128(a,  8));
        const __m128i x2 = _mm_xor_si128(x1, _mm_bsrli_si128(x1, 4));
        const __m128i x3 = _mm_xor_si128(x2, _mm_bsrli_si128(x2, 2));
        const __m128i x4 = _mm_xor_si128(x3, _mm_bsrli_si128(x3, 1));
        const __m128i S  = _mm_bsrli_si128(x4, 1);
        const __m128i bv = _mm_gf2p8affine_epi64_epi8(_mm_shuffle_epi8(x4, sh128), inv128, 0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(S, bv));
    }
}

LYNX_NOINLINE void e16_mul_z_inv_aos_avx512_gfni(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m128i sh128  = _mm_setr_epi8(0, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0);
    const __m128i inv128 = avx512_gfni_bcast128(kE16Inv06);
    const __m512i sh512  = _mm512_broadcast_i32x4(sh128);
    const __m512i inv512 = avx512_gfni_bcast512(kE16Inv06);
    std::size_t off = 0u;
    for (; off + 64u <= bytes; off += 64u) {
        const __m512i a  = _mm512_loadu_si512(src + off);
        const __m512i bv = _mm512_gf2p8affine_epi64_epi8(_mm512_shuffle_epi8(a, sh512), inv512, 0);
        const __m512i s  = _mm512_bsrli_epi128(a, 1);
        _mm512_storeu_si512(dst + off, _mm512_xor_si512(s, bv));
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        const __m128i bv = _mm_gf2p8affine_epi64_epi8(_mm_shuffle_epi8(a, sh128), inv128, 0);
        const __m128i s  = _mm_bsrli_si128(a, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(s, bv));
    }
}


LYNX_NOINLINE void moore64_ag_sub_avx512_gfni(
    bool                 use_15_scale,
    const uint8_t* const in_ev[8],
    const uint8_t* const in_od[8],
    uint8_t* const       out8[8],
    std::size_t          bytes) noexcept {
    moore64_ag_sub_avx512(use_15_scale, in_ev, in_od, out8, bytes);
}

LYNX_NOINLINE void frob16_conj136_prep_avx512_gfni(
    const uint8_t* const in32[32],
    const uint8_t        pair_x[16],
    const uint8_t        pair_y[16],
    uint8_t* const       local_parities[4],
    std::size_t          loc_off,
    uint8_t* const       uv_buf[32],
    std::size_t          bytes) noexcept {
    const __m512i v_20   = avx512_gfni_bcast512(0x20u);
    const __m512i m_hi16 = _mm512_set1_epi16(static_cast<short>(0xFF00));

    std::size_t off = 0u;
    for (; off + 64u <= bytes; off += 64u) {
        for (uint32_t g = 0u; g < 4u; ++g) {
            __m512i loc_g = _mm512_setzero_si512();
            for (uint32_t c = 0u; c < 2u; ++c) {
                const uint32_t p0 = 4u * g + 2u * c;
                const uint32_t p1 = p0 + 1u;
                const __m512i xa = _mm512_loadu_si512(in32[pair_x[p0]] + off);
                const __m512i ya = _mm512_loadu_si512(in32[pair_y[p0]] + off);
                const __m512i xb = _mm512_loadu_si512(in32[pair_x[p1]] + off);
                const __m512i yb = _mm512_loadu_si512(in32[pair_y[p1]] + off);

                const __m512i ua = _mm512_xor_si512(xa, ya);
                const __m512i ub = _mm512_xor_si512(xb, yb);
                _mm512_storeu_si512(uv_buf[p0] + off, ua);
                _mm512_storeu_si512(uv_buf[p1] + off, ub);
                loc_g = _mm512_ternarylogic_epi64(loc_g, ua, ub, 0x96);

                const __m512i s1_ab = _mm512_ternarylogic_epi64(_mm512_srli_epi16(ua, 8), ub, m_hi16, 0xD8);
                const __m512i t1_ab = _mm512_gf2p8affine_epi64_epi8(s1_ab, v_20, 0);

                const __m512i va = _mm512_ternarylogic_epi64(
                    _mm512_xor_si512(ya, t1_ab),
                    _mm512_xor_si512(xa, _mm512_slli_epi16(ua, 8)),
                    m_hi16, 0xD8);
                const __m512i vb = _mm512_ternarylogic_epi64(
                    _mm512_xor_si512(yb, _mm512_srli_epi16(t1_ab, 8)),
                    _mm512_xor_si512(xb, _mm512_slli_epi16(ub, 8)),
                    m_hi16, 0xD8);

                _mm512_storeu_si512(uv_buf[16u + p0] + off, va);
                _mm512_storeu_si512(uv_buf[16u + p1] + off, vb);
            }
            _mm512_storeu_si512(local_parities[g] + loc_off + off, loc_g);
        }
    }
    if (off < bytes) {
        const uint8_t* ti[32];
        uint8_t* tuv[32];
        for (uint32_t d = 0u; d < 32u; ++d) {
            ti[d]  = in32[d] + off;
            tuv[d] = uv_buf[d] + off;
        }
        frob16_conj136_prep_avx2_gfni(ti, pair_x, pair_y, local_parities, loc_off + off, tuv, bytes - off);
    }
}


namespace {

template <std::size_t RB, std::size_t CB, bool AccGlob, bool AccLoc>
LYNX_NOINLINE void avx512_gfni_lrc_tile_rc_impl(
    uint8_t* const       outs[4],
    uint8_t*             loc_dst,
    const uint8_t* const srcs[4],
    const uint8_t        cm[4][4],
    std::size_t          len) noexcept {
    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = (CB > 1u) ? srcs[1] : s0;
    const uint8_t* const s2 = (CB > 2u) ? srcs[2] : s0;
    const uint8_t* const s3 = (CB > 3u) ? srcs[3] : s0;
    uint8_t* const o0 = outs[0];
    uint8_t* const o1 = (RB >= 2u) ? outs[1] : o0;
    uint8_t* const o2 = (RB >= 3u) ? outs[2] : o0;
    uint8_t* const o3 = (RB >= 4u) ? outs[3] : o0;

    const __m512i k00 = avx512_gfni_bcast512(cm[0][0]);
    const __m512i k01 = (CB > 1u) ? avx512_gfni_bcast512(cm[0][1]) : k00;
    const __m512i k02 = (CB > 2u) ? avx512_gfni_bcast512(cm[0][2]) : k00;
    const __m512i k03 = (CB > 3u) ? avx512_gfni_bcast512(cm[0][3]) : k00;

    const __m512i k10 = (RB >= 2u) ? avx512_gfni_bcast512(cm[1][0]) : k00;
    const __m512i k11 = (RB >= 2u && CB > 1u) ? avx512_gfni_bcast512(cm[1][1]) : k00;
    const __m512i k12 = (RB >= 2u && CB > 2u) ? avx512_gfni_bcast512(cm[1][2]) : k00;
    const __m512i k13 = (RB >= 2u && CB > 3u) ? avx512_gfni_bcast512(cm[1][3]) : k00;

    const __m512i k20 = (RB >= 3u) ? avx512_gfni_bcast512(cm[2][0]) : k00;
    const __m512i k21 = (RB >= 3u && CB > 1u) ? avx512_gfni_bcast512(cm[2][1]) : k00;
    const __m512i k22 = (RB >= 3u && CB > 2u) ? avx512_gfni_bcast512(cm[2][2]) : k00;
    const __m512i k23 = (RB >= 3u && CB > 3u) ? avx512_gfni_bcast512(cm[2][3]) : k00;

    const __m512i k30 = (RB >= 4u) ? avx512_gfni_bcast512(cm[3][0]) : k00;
    const __m512i k31 = (RB >= 4u && CB > 1u) ? avx512_gfni_bcast512(cm[3][1]) : k00;
    const __m512i k32 = (RB >= 4u && CB > 2u) ? avx512_gfni_bcast512(cm[3][2]) : k00;
    const __m512i k33 = (RB >= 4u && CB > 3u) ? avx512_gfni_bcast512(cm[3][3]) : k00;

    auto apply_row = [&](uint8_t* dst_r, std::size_t idx, __m512i x0, __m512i x1, __m512i x2, __m512i x3,
                         __m512i c0, __m512i c1, __m512i c2, __m512i c3) noexcept {
        __m512i a;
        if constexpr (CB == 1u) {
            a = _mm512_gf2p8affine_epi64_epi8(x0, c0, 0);
            if constexpr (AccGlob) a = _mm512_xor_si512(a, _mm512_loadu_si512(dst_r + idx));
        } else if constexpr (CB == 2u) {
            a = AccGlob ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0), _mm512_loadu_si512(dst_r + idx), 0x96)
                        : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0));
        } else if constexpr (CB == 3u) {
            a = _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0), _mm512_gf2p8affine_epi64_epi8(x2, c2, 0), 0x96);
            if constexpr (AccGlob) a = _mm512_xor_si512(a, _mm512_loadu_si512(dst_r + idx));
        } else {
            a = AccGlob ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0), _mm512_loadu_si512(dst_r + idx), 0x96)
                        : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0));
            a = _mm512_ternarylogic_epi32(a, _mm512_gf2p8affine_epi64_epi8(x2, c2, 0), _mm512_gf2p8affine_epi64_epi8(x3, c3, 0), 0x96);
        }
        _mm512_storeu_si512(dst_r + idx, a);
    };

    const std::size_t vec_end = len & ~std::size_t(63u);
    for (std::size_t i = 0u; i < vec_end; i += 64u) {
        const __m512i x0 = _mm512_loadu_si512(s0 + i);
        const __m512i x1 = (CB > 1u) ? _mm512_loadu_si512(s1 + i) : x0;
        const __m512i x2 = (CB > 2u) ? _mm512_loadu_si512(s2 + i) : x0;
        const __m512i x3 = (CB > 3u) ? _mm512_loadu_si512(s3 + i) : x0;

        __m512i loc;
        if constexpr (CB == 1u) {
            loc = AccLoc ? _mm512_xor_si512(x0, _mm512_loadu_si512(loc_dst + i)) : x0;
        } else if constexpr (CB == 2u) {
            loc = AccLoc ? _mm512_ternarylogic_epi32(x0, x1, _mm512_loadu_si512(loc_dst + i), 0x96) : _mm512_xor_si512(x0, x1);
        } else if constexpr (CB == 3u) {
            loc = _mm512_ternarylogic_epi32(x0, x1, x2, 0x96);
            if constexpr (AccLoc) loc = _mm512_xor_si512(loc, _mm512_loadu_si512(loc_dst + i));
        } else {
            loc = _mm512_ternarylogic_epi32(x0, x1, x2, 0x96);
            loc = AccLoc ? _mm512_ternarylogic_epi32(loc, x3, _mm512_loadu_si512(loc_dst + i), 0x96) : _mm512_xor_si512(loc, x3);
        }
        _mm512_storeu_si512(loc_dst + i, loc);

        apply_row(o0, i, x0, x1, x2, x3, k00, k01, k02, k03);
        if constexpr (RB >= 2u) apply_row(o1, i, x0, x1, x2, x3, k10, k11, k12, k13);
        if constexpr (RB >= 3u) apply_row(o2, i, x0, x1, x2, x3, k20, k21, k22, k23);
        if constexpr (RB >= 4u) apply_row(o3, i, x0, x1, x2, x3, k30, k31, k32, k33);
    }
    if (vec_end < len) {
        const __mmask64 m = avx512_gfni_tail_mask(len - vec_end);
        const __m512i x0 = _mm512_maskz_loadu_epi8(m, s0 + vec_end);
        const __m512i x1 = (CB > 1u) ? _mm512_maskz_loadu_epi8(m, s1 + vec_end) : x0;
        const __m512i x2 = (CB > 2u) ? _mm512_maskz_loadu_epi8(m, s2 + vec_end) : x0;
        const __m512i x3 = (CB > 3u) ? _mm512_maskz_loadu_epi8(m, s3 + vec_end) : x0;

        __m512i loc;
        if constexpr (CB == 1u) {
            loc = AccLoc ? _mm512_xor_si512(x0, _mm512_maskz_loadu_epi8(m, loc_dst + vec_end)) : x0;
        } else if constexpr (CB == 2u) {
            loc = AccLoc ? _mm512_ternarylogic_epi32(x0, x1, _mm512_maskz_loadu_epi8(m, loc_dst + vec_end), 0x96) : _mm512_xor_si512(x0, x1);
        } else if constexpr (CB == 3u) {
            loc = _mm512_ternarylogic_epi32(x0, x1, x2, 0x96);
            if constexpr (AccLoc) loc = _mm512_xor_si512(loc, _mm512_maskz_loadu_epi8(m, loc_dst + vec_end));
        } else {
            loc = _mm512_ternarylogic_epi32(x0, x1, x2, 0x96);
            loc = AccLoc ? _mm512_ternarylogic_epi32(loc, x3, _mm512_maskz_loadu_epi8(m, loc_dst + vec_end), 0x96) : _mm512_xor_si512(loc, x3);
        }
        _mm512_mask_storeu_epi8(loc_dst + vec_end, m, loc);

        auto apply_tail = [&](uint8_t* dst_r, __m512i c0, __m512i c1, __m512i c2, __m512i c3) noexcept {
            __m512i a;
            if constexpr (CB == 1u) {
                a = _mm512_gf2p8affine_epi64_epi8(x0, c0, 0);
                if constexpr (AccGlob) a = _mm512_xor_si512(a, _mm512_maskz_loadu_epi8(m, dst_r + vec_end));
            } else if constexpr (CB == 2u) {
                a = AccGlob ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0), _mm512_maskz_loadu_epi8(m, dst_r + vec_end), 0x96)
                            : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0));
            } else if constexpr (CB == 3u) {
                a = _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0), _mm512_gf2p8affine_epi64_epi8(x2, c2, 0), 0x96);
                if constexpr (AccGlob) a = _mm512_xor_si512(a, _mm512_maskz_loadu_epi8(m, dst_r + vec_end));
            } else {
                a = AccGlob ? _mm512_ternarylogic_epi32(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0), _mm512_maskz_loadu_epi8(m, dst_r + vec_end), 0x96)
                            : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(x0, c0, 0), _mm512_gf2p8affine_epi64_epi8(x1, c1, 0));
                a = _mm512_ternarylogic_epi32(a, _mm512_gf2p8affine_epi64_epi8(x2, c2, 0), _mm512_gf2p8affine_epi64_epi8(x3, c3, 0), 0x96);
            }
            _mm512_mask_storeu_epi8(dst_r + vec_end, m, a);
        };
        apply_tail(o0, k00, k01, k02, k03);
        if constexpr (RB >= 2u) apply_tail(o1, k10, k11, k12, k13);
        if constexpr (RB >= 3u) apply_tail(o2, k20, k21, k22, k23);
        if constexpr (RB >= 4u) apply_tail(o3, k30, k31, k32, k33);
    }
}

template <std::size_t RB>
inline void avx512_gfni_lrc_dispatch_cb(
    std::size_t          cb,
    bool                 acc_glob,
    bool                 acc_loc,
    uint8_t* const       outs[4],
    uint8_t*             loc_dst,
    const uint8_t* const srcs[4],
    const uint8_t        cm[4][4],
    std::size_t          len) noexcept {
    switch (cb) {
        case 4u:
            if (acc_glob) {
                if (acc_loc) avx512_gfni_lrc_tile_rc_impl<RB, 4u, true, true>(outs, loc_dst, srcs, cm, len);
                else         avx512_gfni_lrc_tile_rc_impl<RB, 4u, true, false>(outs, loc_dst, srcs, cm, len);
            } else {
                if (acc_loc) avx512_gfni_lrc_tile_rc_impl<RB, 4u, false, true>(outs, loc_dst, srcs, cm, len);
                else         avx512_gfni_lrc_tile_rc_impl<RB, 4u, false, false>(outs, loc_dst, srcs, cm, len);
            }
            return;
        case 3u:
            if (acc_glob) {
                if (acc_loc) avx512_gfni_lrc_tile_rc_impl<RB, 3u, true, true>(outs, loc_dst, srcs, cm, len);
                else         avx512_gfni_lrc_tile_rc_impl<RB, 3u, true, false>(outs, loc_dst, srcs, cm, len);
            } else {
                if (acc_loc) avx512_gfni_lrc_tile_rc_impl<RB, 3u, false, true>(outs, loc_dst, srcs, cm, len);
                else         avx512_gfni_lrc_tile_rc_impl<RB, 3u, false, false>(outs, loc_dst, srcs, cm, len);
            }
            return;
        case 2u:
            if (acc_glob) {
                if (acc_loc) avx512_gfni_lrc_tile_rc_impl<RB, 2u, true, true>(outs, loc_dst, srcs, cm, len);
                else         avx512_gfni_lrc_tile_rc_impl<RB, 2u, true, false>(outs, loc_dst, srcs, cm, len);
            } else {
                if (acc_loc) avx512_gfni_lrc_tile_rc_impl<RB, 2u, false, true>(outs, loc_dst, srcs, cm, len);
                else         avx512_gfni_lrc_tile_rc_impl<RB, 2u, false, false>(outs, loc_dst, srcs, cm, len);
            }
            return;
        default:
            if (acc_glob) {
                if (acc_loc) avx512_gfni_lrc_tile_rc_impl<RB, 1u, true, true>(outs, loc_dst, srcs, cm, len);
                else         avx512_gfni_lrc_tile_rc_impl<RB, 1u, true, false>(outs, loc_dst, srcs, cm, len);
            } else {
                if (acc_loc) avx512_gfni_lrc_tile_rc_impl<RB, 1u, false, true>(outs, loc_dst, srcs, cm, len);
                else         avx512_gfni_lrc_tile_rc_impl<RB, 1u, false, false>(outs, loc_dst, srcs, cm, len);
            }
            return;
    }
}

} // namespace

namespace {

/* 1-pass zero-RMW hoisted-ZMM (12,2,2) LRC encoder (24 matrix ZMMs + 5 working ZMMs = 29 ZMMs, 0 spills!). */
template <bool AccGlob>
LYNX_NOINLINE void avx512_gfni_lrc_12_2_2_1pass(
    const uint8_t*        mat,
    const uint8_t* const* din,
    uint8_t* const*       lout,
    uint8_t* const*       gout,
    std::size_t           vec_end) noexcept {
    const __m512i m00 = avx512_gfni_bcast512(mat[0]),  m01 = avx512_gfni_bcast512(mat[1]),  m02 = avx512_gfni_bcast512(mat[2]);
    const __m512i m03 = avx512_gfni_bcast512(mat[3]),  m04 = avx512_gfni_bcast512(mat[4]),  m05 = avx512_gfni_bcast512(mat[5]);
    const __m512i m06 = avx512_gfni_bcast512(mat[6]),  m07 = avx512_gfni_bcast512(mat[7]),  m08 = avx512_gfni_bcast512(mat[8]);
    const __m512i m09 = avx512_gfni_bcast512(mat[9]),  m0a = avx512_gfni_bcast512(mat[10]), m0b = avx512_gfni_bcast512(mat[11]);
    const __m512i m10 = avx512_gfni_bcast512(mat[12]), m11 = avx512_gfni_bcast512(mat[13]), m12 = avx512_gfni_bcast512(mat[14]);
    const __m512i m13 = avx512_gfni_bcast512(mat[15]), m14 = avx512_gfni_bcast512(mat[16]), m15 = avx512_gfni_bcast512(mat[17]);
    const __m512i m16 = avx512_gfni_bcast512(mat[18]), m17 = avx512_gfni_bcast512(mat[19]), m18 = avx512_gfni_bcast512(mat[20]);
    const __m512i m19 = avx512_gfni_bcast512(mat[21]), m1a = avx512_gfni_bcast512(mat[22]), m1b = avx512_gfni_bcast512(mat[23]);

    const uint8_t *d0 = din[0], *d1 = din[1], *d2 = din[2], *d3 = din[3], *d4 = din[4],  *d5 = din[5];
    const uint8_t *d6 = din[6], *d7 = din[7], *d8 = din[8], *d9 = din[9], *da = din[10], *db = din[11];
    uint8_t *l0 = lout[0], *l1 = lout[1], *g0 = gout[0], *g1 = gout[1];

    for (std::size_t i = 0u; i < vec_end; i += 64u) {
        __m512i a = _mm512_loadu_si512(d0 + i), b = _mm512_loadu_si512(d1 + i);
        __m512i lv = _mm512_xor_si512(a, b);
        __m512i r0 = AccGlob
            ? _mm512_ternarylogic_epi32(_mm512_loadu_si512(g0 + i), _mm512_gf2p8affine_epi64_epi8(a, m00, 0), _mm512_gf2p8affine_epi64_epi8(b, m01, 0), 0x96)
            : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(a, m00, 0), _mm512_gf2p8affine_epi64_epi8(b, m01, 0));
        __m512i r1 = AccGlob
            ? _mm512_ternarylogic_epi32(_mm512_loadu_si512(g1 + i), _mm512_gf2p8affine_epi64_epi8(a, m10, 0), _mm512_gf2p8affine_epi64_epi8(b, m11, 0), 0x96)
            : _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(a, m10, 0), _mm512_gf2p8affine_epi64_epi8(b, m11, 0));

        a = _mm512_loadu_si512(d2 + i); b = _mm512_loadu_si512(d3 + i);
        lv = _mm512_ternarylogic_epi32(lv, a, b, 0x96);
        r0 = _mm512_ternarylogic_epi32(r0, _mm512_gf2p8affine_epi64_epi8(a, m02, 0), _mm512_gf2p8affine_epi64_epi8(b, m03, 0), 0x96);
        r1 = _mm512_ternarylogic_epi32(r1, _mm512_gf2p8affine_epi64_epi8(a, m12, 0), _mm512_gf2p8affine_epi64_epi8(b, m13, 0), 0x96);

        a = _mm512_loadu_si512(d4 + i); b = _mm512_loadu_si512(d5 + i);
        lv = _mm512_ternarylogic_epi32(lv, a, b, 0x96);
        _mm512_storeu_si512(l0 + i, lv);
        r0 = _mm512_ternarylogic_epi32(r0, _mm512_gf2p8affine_epi64_epi8(a, m04, 0), _mm512_gf2p8affine_epi64_epi8(b, m05, 0), 0x96);
        r1 = _mm512_ternarylogic_epi32(r1, _mm512_gf2p8affine_epi64_epi8(a, m14, 0), _mm512_gf2p8affine_epi64_epi8(b, m15, 0), 0x96);

        a = _mm512_loadu_si512(d6 + i); b = _mm512_loadu_si512(d7 + i);
        lv = _mm512_xor_si512(a, b);
        r0 = _mm512_ternarylogic_epi32(r0, _mm512_gf2p8affine_epi64_epi8(a, m06, 0), _mm512_gf2p8affine_epi64_epi8(b, m07, 0), 0x96);
        r1 = _mm512_ternarylogic_epi32(r1, _mm512_gf2p8affine_epi64_epi8(a, m16, 0), _mm512_gf2p8affine_epi64_epi8(b, m17, 0), 0x96);

        a = _mm512_loadu_si512(d8 + i); b = _mm512_loadu_si512(d9 + i);
        lv = _mm512_ternarylogic_epi32(lv, a, b, 0x96);
        r0 = _mm512_ternarylogic_epi32(r0, _mm512_gf2p8affine_epi64_epi8(a, m08, 0), _mm512_gf2p8affine_epi64_epi8(b, m09, 0), 0x96);
        r1 = _mm512_ternarylogic_epi32(r1, _mm512_gf2p8affine_epi64_epi8(a, m18, 0), _mm512_gf2p8affine_epi64_epi8(b, m19, 0), 0x96);

        a = _mm512_loadu_si512(da + i); b = _mm512_loadu_si512(db + i);
        lv = _mm512_ternarylogic_epi32(lv, a, b, 0x96);
        _mm512_storeu_si512(l1 + i, lv);
        r0 = _mm512_ternarylogic_epi32(r0, _mm512_gf2p8affine_epi64_epi8(a, m0a, 0), _mm512_gf2p8affine_epi64_epi8(b, m0b, 0), 0x96);
        r1 = _mm512_ternarylogic_epi32(r1, _mm512_gf2p8affine_epi64_epi8(a, m1a, 0), _mm512_gf2p8affine_epi64_epi8(b, m1b, 0), 0x96);
        _mm512_storeu_si512(g0 + i, r0);
        _mm512_storeu_si512(g1 + i, r1);
    }
}

/* Straight-line 20-ZMM L1D-tiled (2 KiB x 16 = 32 KiB < 48 KiB L1D) zero-RMW encoder for (16, 2, r):
 *   - avx512_gfni_lrc_16_2_locals_and_row0: 16 hoisted ZMMs + 4 working = 20 ZMMs (0 spills, 0 RMW!)
 *   - avx512_gfni_lrc_16_single_row:        16 hoisted ZMMs + 3 working = 19 ZMMs (0 spills, 0 RMW, 128 B unrolled!) */
template <bool kDoLocals, bool kAccGlob>
LYNX_NOINLINE void avx512_gfni_lrc_16_2_rowpair_64b(
    const uint8_t*        r0_mat,
    const uint8_t*        r1_mat,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t*              g0_out,
    uint8_t*              g1_out,
    std::size_t           off_beg,
    std::size_t           off_end) noexcept {
    const __m512i m0_0 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[0]]));
    const __m512i m0_1 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[1]]));
    const __m512i m0_2 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[2]]));
    const __m512i m0_3 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[3]]));
    const __m512i m0_4 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[4]]));
    const __m512i m0_5 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[5]]));
    const __m512i m0_6 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[6]]));
    const __m512i m0_7 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[7]]));
    const __m512i m0_8 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[8]]));
    const __m512i m0_9 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[9]]));

    const __m512i m1_0 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[0]]));
    const __m512i m1_1 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[1]]));
    const __m512i m1_2 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[2]]));
    const __m512i m1_3 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[3]]));
    const __m512i m1_4 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[4]]));
    const __m512i m1_5 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[5]]));
    const __m512i m1_6 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[6]]));
    const __m512i m1_7 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[7]]));
    const __m512i m1_8 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[8]]));
    const __m512i m1_9 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[9]]));

    const int64_t c0_10 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[10]]);
    const int64_t c0_11 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[11]]);
    const int64_t c0_12 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[12]]);
    const int64_t c0_13 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[13]]);
    const int64_t c0_14 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[14]]);
    const int64_t c0_15 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r0_mat[15]]);

    const int64_t c1_10 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[10]]);
    const int64_t c1_11 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[11]]);
    const int64_t c1_12 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[12]]);
    const int64_t c1_13 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[13]]);
    const int64_t c1_14 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[14]]);
    const int64_t c1_15 = static_cast<int64_t>(kGf8Tables.mul_mat_11d[r1_mat[15]]);

    for (std::size_t off = off_beg; off < off_end; off += 64u) {
        __m512i a = _mm512_loadu_si512(data_in[0] + off);
        __m512i b = _mm512_loadu_si512(data_in[1] + off);
        __m512i loc = kDoLocals ? _mm512_xor_si512(a, b) : _mm512_setzero_si512();
        __m512i g0  = kAccGlob ? _mm512_loadu_si512(g0_out + off) : _mm512_setzero_si512();
        __m512i g1  = kAccGlob ? _mm512_loadu_si512(g1_out + off) : _mm512_setzero_si512();
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m0_0, 0), _mm512_gf2p8affine_epi64_epi8(b, m0_1, 0), 0x96);
        g1 = _mm512_ternarylogic_epi32(g1, _mm512_gf2p8affine_epi64_epi8(a, m1_0, 0), _mm512_gf2p8affine_epi64_epi8(b, m1_1, 0), 0x96);

        a = _mm512_loadu_si512(data_in[2] + off); b = _mm512_loadu_si512(data_in[3] + off);
        if constexpr (kDoLocals) loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m0_2, 0), _mm512_gf2p8affine_epi64_epi8(b, m0_3, 0), 0x96);
        g1 = _mm512_ternarylogic_epi32(g1, _mm512_gf2p8affine_epi64_epi8(a, m1_2, 0), _mm512_gf2p8affine_epi64_epi8(b, m1_3, 0), 0x96);

        a = _mm512_loadu_si512(data_in[4] + off); b = _mm512_loadu_si512(data_in[5] + off);
        if constexpr (kDoLocals) loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m0_4, 0), _mm512_gf2p8affine_epi64_epi8(b, m0_5, 0), 0x96);
        g1 = _mm512_ternarylogic_epi32(g1, _mm512_gf2p8affine_epi64_epi8(a, m1_4, 0), _mm512_gf2p8affine_epi64_epi8(b, m1_5, 0), 0x96);

        a = _mm512_loadu_si512(data_in[6] + off); b = _mm512_loadu_si512(data_in[7] + off);
        if constexpr (kDoLocals) {
            loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
            _mm512_storeu_si512(local_out[0] + off, loc);
        }
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m0_6, 0), _mm512_gf2p8affine_epi64_epi8(b, m0_7, 0), 0x96);
        g1 = _mm512_ternarylogic_epi32(g1, _mm512_gf2p8affine_epi64_epi8(a, m1_6, 0), _mm512_gf2p8affine_epi64_epi8(b, m1_7, 0), 0x96);

        a = _mm512_loadu_si512(data_in[8] + off); b = _mm512_loadu_si512(data_in[9] + off);
        if constexpr (kDoLocals) loc = _mm512_xor_si512(a, b);
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m0_8, 0), _mm512_gf2p8affine_epi64_epi8(b, m0_9, 0), 0x96);
        g1 = _mm512_ternarylogic_epi32(g1, _mm512_gf2p8affine_epi64_epi8(a, m1_8, 0), _mm512_gf2p8affine_epi64_epi8(b, m1_9, 0), 0x96);

        a = _mm512_loadu_si512(data_in[10] + off); b = _mm512_loadu_si512(data_in[11] + off);
        if constexpr (kDoLocals) loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, _mm512_set1_epi64(c0_10), 0), _mm512_gf2p8affine_epi64_epi8(b, _mm512_set1_epi64(c0_11), 0), 0x96);
        g1 = _mm512_ternarylogic_epi32(g1, _mm512_gf2p8affine_epi64_epi8(a, _mm512_set1_epi64(c1_10), 0), _mm512_gf2p8affine_epi64_epi8(b, _mm512_set1_epi64(c1_11), 0), 0x96);

        a = _mm512_loadu_si512(data_in[12] + off); b = _mm512_loadu_si512(data_in[13] + off);
        if constexpr (kDoLocals) loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, _mm512_set1_epi64(c0_12), 0), _mm512_gf2p8affine_epi64_epi8(b, _mm512_set1_epi64(c0_13), 0), 0x96);
        g1 = _mm512_ternarylogic_epi32(g1, _mm512_gf2p8affine_epi64_epi8(a, _mm512_set1_epi64(c1_12), 0), _mm512_gf2p8affine_epi64_epi8(b, _mm512_set1_epi64(c1_13), 0), 0x96);

        a = _mm512_loadu_si512(data_in[14] + off); b = _mm512_loadu_si512(data_in[15] + off);
        if constexpr (kDoLocals) {
            loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
            _mm512_storeu_si512(local_out[1] + off, loc);
        }
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, _mm512_set1_epi64(c0_14), 0), _mm512_gf2p8affine_epi64_epi8(b, _mm512_set1_epi64(c0_15), 0), 0x96);
        g1 = _mm512_ternarylogic_epi32(g1, _mm512_gf2p8affine_epi64_epi8(a, _mm512_set1_epi64(c1_14), 0), _mm512_gf2p8affine_epi64_epi8(b, _mm512_set1_epi64(c1_15), 0), 0x96);

        _mm512_storeu_si512(g0_out + off, g0);
        _mm512_storeu_si512(g1_out + off, g1);
    }
}

template <bool kDoLocals, bool kAccGlob>
LYNX_NOINLINE void avx512_gfni_lrc_16_single_row(
    const uint8_t*        r_mat,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t*              g_out,
    std::size_t           off_beg,
    std::size_t           off_end) noexcept {
    const __m512i m0  = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[0]]));
    const __m512i m1  = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[1]]));
    const __m512i m2  = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[2]]));
    const __m512i m3  = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[3]]));
    const __m512i m4  = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[4]]));
    const __m512i m5  = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[5]]));
    const __m512i m6  = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[6]]));
    const __m512i m7  = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[7]]));
    const __m512i m8  = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[8]]));
    const __m512i m9  = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[9]]));
    const __m512i m10 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[10]]));
    const __m512i m11 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[11]]));
    const __m512i m12 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[12]]));
    const __m512i m13 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[13]]));
    const __m512i m14 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[14]]));
    const __m512i m15 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Tables.mul_mat_11d[r_mat[15]]));

    for (std::size_t off = off_beg; off < off_end; off += 64u) {
        __m512i a = _mm512_loadu_si512(data_in[0] + off);
        __m512i b = _mm512_loadu_si512(data_in[1] + off);
        __m512i loc = kDoLocals ? _mm512_xor_si512(a, b) : _mm512_setzero_si512();
        __m512i g0  = kAccGlob ? _mm512_loadu_si512(g_out + off) : _mm512_setzero_si512();
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m0, 0), _mm512_gf2p8affine_epi64_epi8(b, m1, 0), 0x96);

        a = _mm512_loadu_si512(data_in[2] + off); b = _mm512_loadu_si512(data_in[3] + off);
        if constexpr (kDoLocals) loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m2, 0), _mm512_gf2p8affine_epi64_epi8(b, m3, 0), 0x96);

        a = _mm512_loadu_si512(data_in[4] + off); b = _mm512_loadu_si512(data_in[5] + off);
        if constexpr (kDoLocals) loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m4, 0), _mm512_gf2p8affine_epi64_epi8(b, m5, 0), 0x96);

        a = _mm512_loadu_si512(data_in[6] + off); b = _mm512_loadu_si512(data_in[7] + off);
        if constexpr (kDoLocals) {
            loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
            _mm512_storeu_si512(local_out[0] + off, loc);
        }
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m6, 0), _mm512_gf2p8affine_epi64_epi8(b, m7, 0), 0x96);

        a = _mm512_loadu_si512(data_in[8] + off); b = _mm512_loadu_si512(data_in[9] + off);
        if constexpr (kDoLocals) loc = _mm512_xor_si512(a, b);
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m8, 0), _mm512_gf2p8affine_epi64_epi8(b, m9, 0), 0x96);

        a = _mm512_loadu_si512(data_in[10] + off); b = _mm512_loadu_si512(data_in[11] + off);
        if constexpr (kDoLocals) loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m10, 0), _mm512_gf2p8affine_epi64_epi8(b, m11, 0), 0x96);

        a = _mm512_loadu_si512(data_in[12] + off); b = _mm512_loadu_si512(data_in[13] + off);
        if constexpr (kDoLocals) loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m12, 0), _mm512_gf2p8affine_epi64_epi8(b, m13, 0), 0x96);

        a = _mm512_loadu_si512(data_in[14] + off); b = _mm512_loadu_si512(data_in[15] + off);
        if constexpr (kDoLocals) {
            loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
            _mm512_storeu_si512(local_out[1] + off, loc);
        }
        g0 = _mm512_ternarylogic_epi32(g0, _mm512_gf2p8affine_epi64_epi8(a, m14, 0), _mm512_gf2p8affine_epi64_epi8(b, m15, 0), 0x96);
        _mm512_storeu_si512(g_out + off, g0);
    }
}

} // namespace

LYNX_NOINLINE void gf8_lrc_fused_encode_avx512_gfni(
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
    if (rows == 0u) {
        std::size_t col = 0u;
        for (std::size_t g = 0u; g < num_groups; ++g) {
            const std::size_t sz = group_sizes[g];
            if (sz == 0u) {
                std::memset(local_out[g], 0, bytes);
            } else {
                xor_multi_region_avx512_gfni(local_out[g], data_in + col, sz, bytes, false);
                col += sz;
            }
        }
        return;
    }
    std::size_t vec_end = 0u;
    if (rows == 2u && num_groups == 2u && group_sizes[0] == 6u && group_sizes[1] == 6u) {
        vec_end = bytes & ~std::size_t(63u);
        if (vec_end > 0u) {
            if (accumulate_globals) avx512_gfni_lrc_12_2_2_1pass<true>(matrix, data_in, local_out, global_out, vec_end);
            else                    avx512_gfni_lrc_12_2_2_1pass<false>(matrix, data_in, local_out, global_out, vec_end);
        }
    } else if (rows >= 1u && num_groups == 2u && group_sizes[0] == 8u && group_sizes[1] == 8u && bytes <= 16384u && (rows != 3u || bytes <= 4096u)) {
        vec_end = bytes & ~std::size_t(63u);
        constexpr std::size_t kL1Tile = 2048u; /* 16 * 2 KiB = 32 KiB < 48 KiB L1D! */
        for (std::size_t t0 = 0u; t0 < vec_end; t0 += kL1Tile) {
            const std::size_t t1 = (vec_end - t0 > kL1Tile) ? (t0 + kL1Tile) : vec_end;
            if (rows == 1u) {
                if (accumulate_globals) avx512_gfni_lrc_16_single_row<true, true>(matrix, data_in, local_out, global_out[0], t0, t1);
                else                    avx512_gfni_lrc_16_single_row<true, false>(matrix, data_in, local_out, global_out[0], t0, t1);
            } else {
                if (accumulate_globals) avx512_gfni_lrc_16_2_rowpair_64b<true, true>(matrix, matrix + 16u, data_in, local_out, global_out[0], global_out[1], t0, t1);
                else                    avx512_gfni_lrc_16_2_rowpair_64b<true, false>(matrix, matrix + 16u, data_in, local_out, global_out[0], global_out[1], t0, t1);
                if (rows == 3u) {
                    if (accumulate_globals) avx512_gfni_lrc_16_single_row<false, true>(matrix + 32u, data_in, local_out, global_out[2], t0, t1);
                    else                    avx512_gfni_lrc_16_single_row<false, false>(matrix + 32u, data_in, local_out, global_out[2], t0, t1);
                } else if (rows == 4u) {
                    if (accumulate_globals) avx512_gfni_lrc_16_2_rowpair_64b<false, true>(matrix + 32u, matrix + 48u, data_in, local_out, global_out[2], global_out[3], t0, t1);
                    else                    avx512_gfni_lrc_16_2_rowpair_64b<false, false>(matrix + 32u, matrix + 48u, data_in, local_out, global_out[2], global_out[3], t0, t1);
                }
            }
        }
    }
    constexpr std::size_t kStrip = 4096u;
    for (std::size_t strip_off = vec_end; strip_off < bytes; strip_off += kStrip) {
        const std::size_t len = (bytes - strip_off > kStrip) ? kStrip : (bytes - strip_off);
        uint8_t* outs[4] = {
            global_out[0] + strip_off,
            (rows >= 2u) ? (global_out[1] + strip_off) : (global_out[0] + strip_off),
            (rows >= 3u) ? (global_out[2] + strip_off) : (global_out[0] + strip_off),
            (rows >= 4u) ? (global_out[3] + strip_off) : (global_out[0] + strip_off),
        };
        std::size_t col = 0u;
        bool acc_glob = accumulate_globals;
        for (std::size_t g = 0u; g < num_groups; ++g) {
            const std::size_t sz = group_sizes[g];
            if (sz == 0u) {
                std::memset(local_out[g] + strip_off, 0, len);
                continue;
            }
            bool acc_loc = false;
            for (std::size_t s = 0u; s < sz; s += 4u) {
                const std::size_t cb = (sz - s >= 4u) ? 4u : (sz - s);
                const uint8_t* srcs[4] = {nullptr, nullptr, nullptr, nullptr};
                uint8_t cm[4][4] = {};
                for (std::size_t c = 0u; c < cb; ++c) {
                    srcs[c] = data_in[col + c] + strip_off;
                    for (std::size_t r = 0u; r < rows; ++r) {
                        cm[r][c] = matrix[r * total_k + col + c];
                    }
                }
                switch (rows) {
                    case 4u: avx512_gfni_lrc_dispatch_cb<4u>(cb, acc_glob, acc_loc, outs, local_out[g] + strip_off, srcs, cm, len); break;
                    case 3u: avx512_gfni_lrc_dispatch_cb<3u>(cb, acc_glob, acc_loc, outs, local_out[g] + strip_off, srcs, cm, len); break;
                    case 2u: avx512_gfni_lrc_dispatch_cb<2u>(cb, acc_glob, acc_loc, outs, local_out[g] + strip_off, srcs, cm, len); break;
                    default: avx512_gfni_lrc_dispatch_cb<1u>(cb, acc_glob, acc_loc, outs, local_out[g] + strip_off, srcs, cm, len); break;
                }
                col += cb;
                acc_glob = true;
                acc_loc  = true;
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

LYNX_NOINLINE void avx512g_wire64_transpose_in(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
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

LYNX_NOINLINE void avx512g_wire64_transpose_out(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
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

inline void avx512g_wire16_xmm_transpose_in(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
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

inline void avx512g_wire16_xmm_transpose_out(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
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

LYNX_NOINLINE void avx512g_wire64_step(
    uint32_t       dim,
    const uint8_t* B,
    const uint8_t* x,
    const uint8_t* rhs,
    uint8_t*       out,
    const uint8_t* extra) noexcept {
    const uint32_t dim_c4 = dim & ~3u;
    const uint32_t dim_r2 = dim & ~1u;
    for (uint32_t j = 0u; j < dim_c4; j += 4u) {
        for (uint32_t i = 0u; i < dim_r2; i += 2u) {
            const std::size_t r0 = static_cast<std::size_t>((i + 0u) * dim + j) * 64u;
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
                const __m512i x0 = _mm512_loadu_si512(x + static_cast<std::size_t>((j + 0u) * dim + k) * 64u);
                const __m512i x1 = _mm512_loadu_si512(x + static_cast<std::size_t>((j + 1u) * dim + k) * 64u);
                const __m512i x2 = _mm512_loadu_si512(x + static_cast<std::size_t>((j + 2u) * dim + k) * 64u);
                const __m512i x3 = _mm512_loadu_si512(x + static_cast<std::size_t>((j + 3u) * dim + k) * 64u);
                {
                    const __m512i m = avx512_gfni_bcast512(B[(i + 0u) * dim + k]);
                    y00 = _mm512_xor_si512(y00, _mm512_gf2p8affine_epi64_epi8(x0, m, 0));
                    y01 = _mm512_xor_si512(y01, _mm512_gf2p8affine_epi64_epi8(x1, m, 0));
                    y02 = _mm512_xor_si512(y02, _mm512_gf2p8affine_epi64_epi8(x2, m, 0));
                    y03 = _mm512_xor_si512(y03, _mm512_gf2p8affine_epi64_epi8(x3, m, 0));
                }
                {
                    const __m512i m = avx512_gfni_bcast512(B[(i + 1u) * dim + k]);
                    y10 = _mm512_xor_si512(y10, _mm512_gf2p8affine_epi64_epi8(x0, m, 0));
                    y11 = _mm512_xor_si512(y11, _mm512_gf2p8affine_epi64_epi8(x1, m, 0));
                    y12 = _mm512_xor_si512(y12, _mm512_gf2p8affine_epi64_epi8(x2, m, 0));
                    y13 = _mm512_xor_si512(y13, _mm512_gf2p8affine_epi64_epi8(x3, m, 0));
                }
            }
            _mm512_storeu_si512(out + r0 + 0 * 64, y00); _mm512_storeu_si512(out + r0 + 1 * 64, y01);
            _mm512_storeu_si512(out + r0 + 2 * 64, y02); _mm512_storeu_si512(out + r0 + 3 * 64, y03);
            _mm512_storeu_si512(out + r1 + 0 * 64, y10); _mm512_storeu_si512(out + r1 + 1 * 64, y11);
            _mm512_storeu_si512(out + r1 + 2 * 64, y12); _mm512_storeu_si512(out + r1 + 3 * 64, y13);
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
                    y = _mm512_xor_si512(y, _mm512_gf2p8affine_epi64_epi8(xk, avx512_gfni_bcast512(bik), 0));
                }
                _mm512_storeu_si512(out + off, y);
            }
        }
    }
}

LYNX_NOINLINE void avx512g_wire64_dense(
    uint32_t       dim2,
    const uint8_t* mat,
    const uint8_t* src,
    uint8_t*       out) noexcept {
    uint32_t r = 0u;
    for (; r + 8u <= dim2; r += 8u) {
        __m512i y0 = _mm512_setzero_si512(), y1 = _mm512_setzero_si512(), y2 = _mm512_setzero_si512(), y3 = _mm512_setzero_si512();
        __m512i y4 = _mm512_setzero_si512(), y5 = _mm512_setzero_si512(), y6 = _mm512_setzero_si512(), y7 = _mm512_setzero_si512();
        for (uint32_t c = 0u; c < dim2; ++c) {
            const __m512i xv = _mm512_loadu_si512(src + static_cast<std::size_t>(c) * 64u);
            y0 = _mm512_xor_si512(y0, _mm512_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast512(mat[static_cast<std::size_t>(r) * dim2 + c]), 0));
            y1 = _mm512_xor_si512(y1, _mm512_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast512(mat[static_cast<std::size_t>(r + 1u) * dim2 + c]), 0));
            y2 = _mm512_xor_si512(y2, _mm512_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast512(mat[static_cast<std::size_t>(r + 2u) * dim2 + c]), 0));
            y3 = _mm512_xor_si512(y3, _mm512_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast512(mat[static_cast<std::size_t>(r + 3u) * dim2 + c]), 0));
            y4 = _mm512_xor_si512(y4, _mm512_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast512(mat[static_cast<std::size_t>(r + 4u) * dim2 + c]), 0));
            y5 = _mm512_xor_si512(y5, _mm512_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast512(mat[static_cast<std::size_t>(r + 5u) * dim2 + c]), 0));
            y6 = _mm512_xor_si512(y6, _mm512_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast512(mat[static_cast<std::size_t>(r + 6u) * dim2 + c]), 0));
            y7 = _mm512_xor_si512(y7, _mm512_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast512(mat[static_cast<std::size_t>(r + 7u) * dim2 + c]), 0));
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
            const __m512i xv = _mm512_loadu_si512(src + static_cast<std::size_t>(c) * 64u);
            y0 = _mm512_xor_si512(y0, _mm512_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast512(mat[static_cast<std::size_t>(r) * dim2 + c]), 0));
        }
        _mm512_storeu_si512(out + static_cast<std::size_t>(r) * 64u, y0);
    }
}

LYNX_NOINLINE void avx512g_wire16_step(
    uint32_t       dim,
    const uint8_t* B,
    const uint8_t* x,
    const uint8_t* rhs,
    uint8_t*       out,
    const uint8_t* extra) noexcept {
    const uint32_t dim4 = dim & ~3u;
    for (uint32_t j = 0u; j < dim4; j += 4u) {
        for (uint32_t i = 0u; i < dim4; i += 4u) {
            const std::size_t r0 = static_cast<std::size_t>((i + 0u) * dim + j) * 16u;
            const std::size_t r1 = static_cast<std::size_t>((i + 1u) * dim + j) * 16u;
            const std::size_t r2 = static_cast<std::size_t>((i + 2u) * dim + j) * 16u;
            const std::size_t r3 = static_cast<std::size_t>((i + 3u) * dim + j) * 16u;
            __m128i y00 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r0 + 0 * 16)) : _mm_setzero_si128();
            __m128i y01 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r0 + 1 * 16)) : _mm_setzero_si128();
            __m128i y02 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r0 + 2 * 16)) : _mm_setzero_si128();
            __m128i y03 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r0 + 3 * 16)) : _mm_setzero_si128();
            __m128i y10 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r1 + 0 * 16)) : _mm_setzero_si128();
            __m128i y11 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r1 + 1 * 16)) : _mm_setzero_si128();
            __m128i y12 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r1 + 2 * 16)) : _mm_setzero_si128();
            __m128i y13 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r1 + 3 * 16)) : _mm_setzero_si128();
            __m128i y20 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r2 + 0 * 16)) : _mm_setzero_si128();
            __m128i y21 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r2 + 1 * 16)) : _mm_setzero_si128();
            __m128i y22 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r2 + 2 * 16)) : _mm_setzero_si128();
            __m128i y23 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r2 + 3 * 16)) : _mm_setzero_si128();
            __m128i y30 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r3 + 0 * 16)) : _mm_setzero_si128();
            __m128i y31 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r3 + 1 * 16)) : _mm_setzero_si128();
            __m128i y32 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r3 + 2 * 16)) : _mm_setzero_si128();
            __m128i y33 = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + r3 + 3 * 16)) : _mm_setzero_si128();
            if (extra != nullptr) {
                y00 = _mm_xor_si128(y00, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r0 + 0 * 16)));
                y01 = _mm_xor_si128(y01, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r0 + 1 * 16)));
                y02 = _mm_xor_si128(y02, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r0 + 2 * 16)));
                y03 = _mm_xor_si128(y03, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r0 + 3 * 16)));
                y10 = _mm_xor_si128(y10, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r1 + 0 * 16)));
                y11 = _mm_xor_si128(y11, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r1 + 1 * 16)));
                y12 = _mm_xor_si128(y12, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r1 + 2 * 16)));
                y13 = _mm_xor_si128(y13, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r1 + 3 * 16)));
                y20 = _mm_xor_si128(y20, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r2 + 0 * 16)));
                y21 = _mm_xor_si128(y21, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r2 + 1 * 16)));
                y22 = _mm_xor_si128(y22, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r2 + 2 * 16)));
                y23 = _mm_xor_si128(y23, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r2 + 3 * 16)));
                y30 = _mm_xor_si128(y30, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r3 + 0 * 16)));
                y31 = _mm_xor_si128(y31, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r3 + 1 * 16)));
                y32 = _mm_xor_si128(y32, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r3 + 2 * 16)));
                y33 = _mm_xor_si128(y33, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + r3 + 3 * 16)));
            }
            for (uint32_t k = 0u; k < dim; ++k) {
                const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + static_cast<std::size_t>((j + 0u) * dim + k) * 16u));
                const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + static_cast<std::size_t>((j + 1u) * dim + k) * 16u));
                const __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + static_cast<std::size_t>((j + 2u) * dim + k) * 16u));
                const __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + static_cast<std::size_t>((j + 3u) * dim + k) * 16u));
                {
                    const __m128i m = avx512_gfni_bcast128(B[(i + 0u) * dim + k]);
                    y00 = _mm_xor_si128(y00, _mm_gf2p8affine_epi64_epi8(x0, m, 0));
                    y01 = _mm_xor_si128(y01, _mm_gf2p8affine_epi64_epi8(x1, m, 0));
                    y02 = _mm_xor_si128(y02, _mm_gf2p8affine_epi64_epi8(x2, m, 0));
                    y03 = _mm_xor_si128(y03, _mm_gf2p8affine_epi64_epi8(x3, m, 0));
                }
                {
                    const __m128i m = avx512_gfni_bcast128(B[(i + 1u) * dim + k]);
                    y10 = _mm_xor_si128(y10, _mm_gf2p8affine_epi64_epi8(x0, m, 0));
                    y11 = _mm_xor_si128(y11, _mm_gf2p8affine_epi64_epi8(x1, m, 0));
                    y12 = _mm_xor_si128(y12, _mm_gf2p8affine_epi64_epi8(x2, m, 0));
                    y13 = _mm_xor_si128(y13, _mm_gf2p8affine_epi64_epi8(x3, m, 0));
                }
                {
                    const __m128i m = avx512_gfni_bcast128(B[(i + 2u) * dim + k]);
                    y20 = _mm_xor_si128(y20, _mm_gf2p8affine_epi64_epi8(x0, m, 0));
                    y21 = _mm_xor_si128(y21, _mm_gf2p8affine_epi64_epi8(x1, m, 0));
                    y22 = _mm_xor_si128(y22, _mm_gf2p8affine_epi64_epi8(x2, m, 0));
                    y23 = _mm_xor_si128(y23, _mm_gf2p8affine_epi64_epi8(x3, m, 0));
                }
                {
                    const __m128i m = avx512_gfni_bcast128(B[(i + 3u) * dim + k]);
                    y30 = _mm_xor_si128(y30, _mm_gf2p8affine_epi64_epi8(x0, m, 0));
                    y31 = _mm_xor_si128(y31, _mm_gf2p8affine_epi64_epi8(x1, m, 0));
                    y32 = _mm_xor_si128(y32, _mm_gf2p8affine_epi64_epi8(x2, m, 0));
                    y33 = _mm_xor_si128(y33, _mm_gf2p8affine_epi64_epi8(x3, m, 0));
                }
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r0 + 0 * 16), y00);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r0 + 1 * 16), y01);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r0 + 2 * 16), y02);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r0 + 3 * 16), y03);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r1 + 0 * 16), y10);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r1 + 1 * 16), y11);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r1 + 2 * 16), y12);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r1 + 3 * 16), y13);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r2 + 0 * 16), y20);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r2 + 1 * 16), y21);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r2 + 2 * 16), y22);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r2 + 3 * 16), y23);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r3 + 0 * 16), y30);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r3 + 1 * 16), y31);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r3 + 2 * 16), y32);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r3 + 3 * 16), y33);
        }
    }
    if (dim4 < dim) {
        for (uint32_t i = 0u; i < dim; ++i) {
            for (uint32_t j = 0u; j < dim; ++j) {
                if (i < dim4 && j < dim4) continue;
                const std::size_t off = static_cast<std::size_t>(i * dim + j) * 16u;
                __m128i y = rhs ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + off)) : _mm_setzero_si128();
                if (extra != nullptr) y = _mm_xor_si128(y, _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + off)));
                for (uint32_t k = 0u; k < dim; ++k) {
                    const uint8_t bik = B[i * dim + k];
                    if (!bik) continue;
                    const __m128i xk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + static_cast<std::size_t>(j * dim + k) * 16u));
                    y = _mm_xor_si128(y, _mm_gf2p8affine_epi64_epi8(xk, avx512_gfni_bcast128(bik), 0));
                }
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + off), y);
            }
        }
    }
}

LYNX_NOINLINE void avx512g_wire16_dense(
    uint32_t       dim2,
    const uint8_t* mat,
    const uint8_t* src,
    uint8_t*       out) noexcept {
    uint32_t r = 0u;
    for (; r + 8u <= dim2; r += 8u) {
        __m128i y0 = _mm_setzero_si128(), y1 = _mm_setzero_si128(), y2 = _mm_setzero_si128(), y3 = _mm_setzero_si128();
        __m128i y4 = _mm_setzero_si128(), y5 = _mm_setzero_si128(), y6 = _mm_setzero_si128(), y7 = _mm_setzero_si128();
        for (uint32_t c = 0u; c < dim2; ++c) {
            const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<std::size_t>(c) * 16u));
            y0 = _mm_xor_si128(y0, _mm_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast128(mat[static_cast<std::size_t>(r) * dim2 + c]), 0));
            y1 = _mm_xor_si128(y1, _mm_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast128(mat[static_cast<std::size_t>(r + 1u) * dim2 + c]), 0));
            y2 = _mm_xor_si128(y2, _mm_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast128(mat[static_cast<std::size_t>(r + 2u) * dim2 + c]), 0));
            y3 = _mm_xor_si128(y3, _mm_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast128(mat[static_cast<std::size_t>(r + 3u) * dim2 + c]), 0));
            y4 = _mm_xor_si128(y4, _mm_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast128(mat[static_cast<std::size_t>(r + 4u) * dim2 + c]), 0));
            y5 = _mm_xor_si128(y5, _mm_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast128(mat[static_cast<std::size_t>(r + 5u) * dim2 + c]), 0));
            y6 = _mm_xor_si128(y6, _mm_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast128(mat[static_cast<std::size_t>(r + 6u) * dim2 + c]), 0));
            y7 = _mm_xor_si128(y7, _mm_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast128(mat[static_cast<std::size_t>(r + 7u) * dim2 + c]), 0));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(r) * 16u), y0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(r + 1u) * 16u), y1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(r + 2u) * 16u), y2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(r + 3u) * 16u), y3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(r + 4u) * 16u), y4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(r + 5u) * 16u), y5);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(r + 6u) * 16u), y6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(r + 7u) * 16u), y7);
    }
    for (; r < dim2; ++r) {
        __m128i y0 = _mm_setzero_si128();
        for (uint32_t c = 0u; c < dim2; ++c) {
            const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<std::size_t>(c) * 16u));
            y0 = _mm_xor_si128(y0, _mm_gf2p8affine_epi64_epi8(xv, avx512_gfni_bcast128(mat[static_cast<std::size_t>(r) * dim2 + c]), 0));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(r) * 16u), y0);
    }
}

} // namespace

LYNX_NOINLINE void e16_xor_mul_gamma_pow_aos_avx512_gfni(
    uint32_t       exp_pow,
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m128i m06_128 = avx512_gfni_bcast128(0x06u), m07_128 = avx512_gfni_bcast128(0x07u);
    const __m512i m06 = avx512_gfni_bcast512(0x06u), m07 = avx512_gfni_bcast512(0x07u);
    std::size_t off = 0u;
    for (; off + 64u <= bytes; off += 64u) {
        const __m512i x = _mm512_loadu_si512(src + off);
        const __m512i d = _mm512_loadu_si512(dst + off);
        __m512i g;
        if (exp_pow == 2u) {
            const __m512i v = _mm512_bsrli_epi128(x, 14);
            const __m512i s1 = _mm512_ternarylogic_epi64(x, _mm512_bslli_epi128(x, 2), _mm512_bslli_epi128(v, 3), 0x96);
            g = _mm512_ternarylogic_epi64(s1, _mm512_bslli_epi128(v, 1), _mm512_gf2p8affine_epi64_epi8(v, m06, 0), 0x96);
        } else if (exp_pow == 4u) {
            const __m512i v = _mm512_bsrli_epi128(x, 12);
            const __m512i s1 = _mm512_ternarylogic_epi64(x, _mm512_bslli_epi128(x, 4), _mm512_bslli_epi128(v, 3), 0x96);
            g = _mm512_ternarylogic_epi64(s1, _mm512_bslli_epi128(v, 1), _mm512_gf2p8affine_epi64_epi8(v, m06, 0), 0x96);
        } else if (exp_pow == 8u) {
            const __m512i v = _mm512_bsrli_epi128(x, 8);
            const __m512i s1 = _mm512_ternarylogic_epi64(x, _mm512_bslli_epi128(x, 8), _mm512_bslli_epi128(v, 3), 0x96);
            g = _mm512_ternarylogic_epi64(s1, _mm512_bslli_epi128(v, 1), _mm512_gf2p8affine_epi64_epi8(v, m06, 0), 0x96);
        } else {
            const __m512i v31 = _mm512_xor_si512(_mm512_bsrli_epi128(x, 13), _mm512_bsrli_epi128(x, 15));
            const __m512i s1  = _mm512_ternarylogic_epi64(_mm512_bslli_epi128(x, 3), _mm512_bslli_epi128(x, 1), _mm512_bslli_epi128(v31, 3), 0x96);
            const __m512i s2  = _mm512_ternarylogic_epi64(s1, _mm512_bslli_epi128(v31, 1), _mm512_gf2p8affine_epi64_epi8(v31, m06, 0), 0x96);
            g = _mm512_xor_si512(s2, _mm512_gf2p8affine_epi64_epi8(x, m07, 0));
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
                                       _mm_bslli_si128(v, 1), _mm_gf2p8affine_epi64_epi8(v, m06_128, 0), 0x96);
        } else if (exp_pow == 4u) {
            const __m128i v = _mm_bsrli_si128(x, 12);
            g = _mm_ternarylogic_epi64(_mm_ternarylogic_epi64(x, _mm_bslli_si128(x, 4), _mm_bslli_si128(v, 3), 0x96),
                                       _mm_bslli_si128(v, 1), _mm_gf2p8affine_epi64_epi8(v, m06_128, 0), 0x96);
        } else if (exp_pow == 8u) {
            const __m128i v = _mm_bsrli_si128(x, 8);
            g = _mm_ternarylogic_epi64(_mm_ternarylogic_epi64(x, _mm_bslli_si128(x, 8), _mm_bslli_si128(v, 3), 0x96),
                                       _mm_bslli_si128(v, 1), _mm_gf2p8affine_epi64_epi8(v, m06_128, 0), 0x96);
        } else {
            const __m128i v31 = _mm_xor_si128(_mm_bsrli_si128(x, 13), _mm_bsrli_si128(x, 15));
            const __m128i s1  = _mm_ternarylogic_epi64(_mm_bslli_si128(x, 3), _mm_bslli_si128(x, 1), _mm_bslli_si128(v31, 3), 0x96);
            g = _mm_xor_si128(_mm_ternarylogic_epi64(s1, _mm_bslli_si128(v31, 1), _mm_gf2p8affine_epi64_epi8(v31, m06_128, 0), 0x96),
                              _mm_gf2p8affine_epi64_epi8(x, m07_128, 0));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(d, g));
    }
}

LYNX_NOINLINE void t16_wire_reciprocal_avx512_gfni(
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
                    avx512g_wire64_transpose_in(
                        D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off,
                        work + static_cast<std::size_t>(i * dim + j) * 64u, pitch64);
                }
            }
            for (uint32_t h = 1u; h <= 15u; ++h) {
                const uint8_t* x_in = (h == 1u) ? work : (p + ((h - 1u) & 1u) * pitch64);
                avx512g_wire64_step(dim, B, x_in, work + h * pitch64, p + (h & 1u) * pitch64, nullptr);
            }
            avx512g_wire64_dense(dim2, inv, p + pitch64, last);
            avx512g_wire64_step(dim, B, last, nullptr, p + pitch64, nullptr);
            gf8_muladd_avx512_gfni(work, p + pitch64, 0x07u, active64);
            for (uint32_t h = 1u; h < 15u; ++h) {
                const uint8_t* ext = (h == 2u || h == 3u) ? (p + pitch64) : nullptr;
                avx512g_wire64_step(dim, B, work + (h - 1u) * pitch64, work + h * pitch64, work + h * pitch64, ext);
            }
            std::memcpy(work + 15u * pitch64, last, active64);
            for (uint32_t i = 0u; i < dim; ++i) {
                for (uint32_t j = 0u; j < dim; ++j) {
                    avx512g_wire64_transpose_out(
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
                        avx512g_wire16_xmm_transpose_in(cell, wcell, pitch16);
                    } else {
                        alignas(64) uint8_t pad[256];
                        std::memcpy(pad, cell, rem * 16u);
                        std::memset(pad + rem * 16u, 0, (16u - rem) * 16u);
                        avx512g_wire16_xmm_transpose_in(pad, wcell, pitch16);
                    }
                }
            }
            for (uint32_t h = 1u; h <= 15u; ++h) {
                const uint8_t* x_in = (h == 1u) ? work : (p + ((h - 1u) & 1u) * pitch16);
                avx512g_wire16_step(dim, B, x_in, work + h * pitch16, p + (h & 1u) * pitch16, nullptr);
            }
            avx512g_wire16_dense(dim2, inv, p + pitch16, last);
            avx512g_wire16_step(dim, B, last, nullptr, p + pitch16, nullptr);
            gf8_muladd_avx512_gfni(work, p + pitch16, 0x07u, active16);
            for (uint32_t h = 1u; h < 15u; ++h) {
                const uint8_t* ext = (h == 2u || h == 3u) ? (p + pitch16) : nullptr;
                avx512g_wire16_step(dim, B, work + (h - 1u) * pitch16, work + h * pitch16, work + h * pitch16, ext);
            }
            std::memcpy(work + 15u * pitch16, last, active16);
            for (uint32_t i = 0u; i < dim; ++i) {
                for (uint32_t j = 0u; j < dim; ++j) {
                    uint8_t* cell = D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off;
                    const uint8_t* wcell = work + static_cast<std::size_t>(i * dim + j) * 16u;
                    if (rem == 16u) {
                        avx512g_wire16_xmm_transpose_out(wcell, cell, pitch16);
                    } else {
                        alignas(64) uint8_t pad[256];
                        avx512g_wire16_xmm_transpose_out(wcell, pad, pitch16);
                        std::memcpy(cell, pad, rem * 16u);
                    }
                }
            }
        }
    }
}

} // namespace lynx_internal
