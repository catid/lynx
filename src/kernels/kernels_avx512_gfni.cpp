#if defined(__x86_64__) || defined(_M_X64)
/*
 * kernels_avx512_gfni.cpp — Isolated x86-64 AVX-512 (F+BW+VL+DQ) + GFNI Kernel Leaf.
 * Uses strictly AVX-512F/BW/VL/DQ + EVEX GFNI (vgf2p8affineqb, GF(2^8) 0x11D) + vpternlogd;
 * 0 VBMI/VBMI2/CD/FMA/F16C/VAES, 0 ZMM spills (GCC 13 + Clang 20), 0 COMDATs, 0 .init_array.
 */

#include "core/lynx_internal.hpp"
#include "profiles/lrc/lrc_arena.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sse4.1,sse4.2,avx,avx2,avx512f,avx512bw,avx512vl,avx512dq,gfni,pclmul,vpclmulqdq"))), apply_to=function)
#endif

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





inline __mmask64 avx512_gfni_tail_mask(std::size_t rem) noexcept {
    return static_cast<__mmask64>((UINT64_C(1) << rem) - UINT64_C(1));
}

/* Prevent LLVM <= 18 from folding non-zero offsets into EVEX disp8 VGF2P8AFFINEQB {1to8}
 * (LLVM <= 18 MC encodes VGF2P8AFFINE* broadcast disp8 with CD8_Scale=1 instead of 8). */
LYNX_AVX512G_FORCEINLINE __m512i avx512_gfni_bcast_i64(int64_t v) noexcept {
#if defined(__clang__) && (__clang_major__ < 19)
    __asm__("" : "+r"(v));
#endif
    return _mm512_set1_epi64(v);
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

constexpr std::size_t kAvx512GfniGf16RxLane  = 1024u; /* 2 KiB strip for rb in {2,3} */
constexpr std::size_t kAvx512GfniGf16RxPad   = 1088u; /* 17*64B  -> 0 4K aliasing */
constexpr std::size_t kAvx512GfniGf16ColTile = 64u;   /* <= 64 active cols per chunk */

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
    return _mm512_gf2p8affine_epi64_epi8(x, avx512_gfni_bcast_i64(static_cast<int64_t>(*m64)), 0);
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
    constexpr std::size_t kRxLane     = (RB == 2u) ? 2048u : kAvx512GfniGf16RxLane;
    constexpr std::size_t kRxPad      = (RB == 2u) ? 2112u : kAvx512GfniGf16RxPad;
    constexpr std::size_t kStripBytes = kRxLane * 2u; /* 4096 B for RB==2 (8,448 B stack), 2048 B for RB==3 (6,528 B stack) */
    alignas(64) uint8_t acc[RB * 2u][kRxPad];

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

/* Pure embedded GF(2^8) sibling for 1-row GF(2^16) dispatch (tiny stack frame, never nests 8.3 KiB acc). */
static LYNX_NOINLINE void avx512_gfni_gf16_batch_row1_pure_gf8(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           n,
    bool                  accumulate) noexcept {
    uint8_t c8[64];
    for (std::size_t c = 0u; c < cols; ++c) {
        c8[c] = static_cast<uint8_t>(row[c] & 0xFFu);
    }
    gf8_lincomb_avx512_gfni(out_row, inputs, c8, cols, n, accumulate);
}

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
        __m512i rl = Init ? _mm512_loadu_si512(alo + li) : _mm512_setzero_si512();
        __m512i rh = Init ? _mm512_load_si512(ahi + li)  : _mm512_setzero_si512();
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
        _mm512_storeu_si512(alo + li, rl);
        _mm512_store_si512(ahi + li,  rh);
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
        if constexpr (Init) {
            _mm512_storeu_si512(alo + li, _mm512_ternarylogic_epi32(_mm512_loadu_si512(alo + li), t0, t1, 0x96));
            _mm512_store_si512(ahi + li,  _mm512_ternarylogic_epi32(_mm512_load_si512(ahi + li),  t0, t2, 0x96));
        } else {
            _mm512_storeu_si512(alo + li, _mm512_xor_si512(t0, t1));
            _mm512_store_si512(ahi + li,  _mm512_xor_si512(t0, t2));
        }
    }
}

/* 1-row x 6-col hoisted-broadcast fused GF(2^16) kernel (25 ZMMs -> 0 spills; optional direct unpack to out). */
template <bool Init, bool DirectOut, bool AccOut>
LYNX_NOINLINE void avx512_gfni_gf16_row1_6col(
    uint8_t*              alo,
    uint8_t*              ahi,
    uint8_t*              out,
    const uint8_t* const  sp[6],
    const uint8_t         ck0[6],
    const uint8_t         ck1b[6],
    const uint8_t         ck01[6],
    std::size_t           vec_end) noexcept {
    const __m512i deint = avx512_gfni_deint_mask512();
    const __m512i v0_0 = avx512_gfni_bcast512(ck0[0]), v1_0 = avx512_gfni_bcast512(ck1b[0]), vm_0 = avx512_gfni_bcast512(ck01[0]);
    const __m512i v0_1 = avx512_gfni_bcast512(ck0[1]), v1_1 = avx512_gfni_bcast512(ck1b[1]), vm_1 = avx512_gfni_bcast512(ck01[1]);
    const __m512i v0_2 = avx512_gfni_bcast512(ck0[2]), v1_2 = avx512_gfni_bcast512(ck1b[2]), vm_2 = avx512_gfni_bcast512(ck01[2]);
    const __m512i v0_3 = avx512_gfni_bcast512(ck0[3]), v1_3 = avx512_gfni_bcast512(ck1b[3]), vm_3 = avx512_gfni_bcast512(ck01[3]);
    const __m512i v0_4 = avx512_gfni_bcast512(ck0[4]), v1_4 = avx512_gfni_bcast512(ck1b[4]), vm_4 = avx512_gfni_bcast512(ck01[4]);
    const __m512i v0_5 = avx512_gfni_bcast512(ck0[5]), v1_5 = avx512_gfni_bcast512(ck1b[5]), vm_5 = avx512_gfni_bcast512(ck01[5]);
    const uint8_t* const s0 = sp[0];
    const uint8_t* const s1 = sp[1];
    const uint8_t* const s2 = sp[2];
    const uint8_t* const s3 = sp[3];
    const uint8_t* const s4 = sp[4];
    const uint8_t* const s5 = sp[5];
    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
        __m512i rl = Init ? _mm512_loadu_si512(alo + li) : _mm512_setzero_si512();
        __m512i rh = Init ? _mm512_load_si512(ahi + li)  : _mm512_setzero_si512();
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
        {
            const __m512i a0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s4 + i),       deint);
            const __m512i a1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s4 + i + 64u), deint);
            const __m512i x0 = _mm512_unpacklo_epi64(a0, a1);
            const __m512i x1 = _mm512_unpackhi_epi64(a0, a1);
            const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, v0_4, 0);
            rl = _mm512_ternarylogic_epi32(rl, t0, _mm512_gf2p8affine_epi64_epi8(x1, v1_4, 0), 0x96);
            rh = _mm512_ternarylogic_epi32(rh, t0, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x0, x1), vm_4, 0), 0x96);
        }
        {
            const __m512i a0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s5 + i),       deint);
            const __m512i a1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s5 + i + 64u), deint);
            const __m512i x0 = _mm512_unpacklo_epi64(a0, a1);
            const __m512i x1 = _mm512_unpackhi_epi64(a0, a1);
            const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(x0, v0_5, 0);
            rl = _mm512_ternarylogic_epi32(rl, t0, _mm512_gf2p8affine_epi64_epi8(x1, v1_5, 0), 0x96);
            rh = _mm512_ternarylogic_epi32(rh, t0, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(x0, x1), vm_5, 0), 0x96);
        }
        if constexpr (DirectOut) {
            if constexpr (AccOut) {
                _mm512_storeu_si512(out + i,       _mm512_xor_si512(_mm512_loadu_si512(out + i),       _mm512_unpacklo_epi8(rl, rh)));
                _mm512_storeu_si512(out + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(out + i + 64u), _mm512_unpackhi_epi8(rl, rh)));
            } else {
                _mm512_storeu_si512(out + i,       _mm512_unpacklo_epi8(rl, rh));
                _mm512_storeu_si512(out + i + 64u, _mm512_unpackhi_epi8(rl, rh));
            }
        } else {
            _mm512_storeu_si512(alo + li, rl);
            _mm512_store_si512(ahi + li,  rh);
        }
    }
}

static LYNX_NOINLINE void avx512_gfni_gf16_row1_fallback(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           n,
    bool                  accumulate,
    uint8_t*              alo,
    uint8_t*              ahi,
    std::size_t           strip_bytes) noexcept {
    for (std::size_t off = 0u; off < n; off += strip_bytes) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < strip_bytes) ? rem : strip_bytes;
        const std::size_t vec_end = len & ~std::size_t(127u);

        if (vec_end > 0u) {
            uint8_t* const out = out_row + off;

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
                    if (init) avx512_gfni_gf16_row1_4col<true>(alo, ahi, sp[0], ck0[0], ck1b[0], ck01[0], sp[1], ck0[1], ck1b[1], ck01[1], sp[2], ck0[2], ck1b[2], ck01[2], sp[3], ck0[3], ck1b[3], ck01[3], vec_end);
                    else      avx512_gfni_gf16_row1_4col<false>(alo, ahi, sp[0], ck0[0], ck1b[0], ck01[0], sp[1], ck0[1], ck1b[1], ck01[1], sp[2], ck0[2], ck1b[2], ck01[2], sp[3], ck0[3], ck1b[3], ck01[3], vec_end);
                    init = true;
                    cb = 0u;
                }
            }
            for (std::size_t q = 0u; q < cb; ++q) {
                if (init) avx512_gfni_gf16_row1_1col<true>(alo, ahi, sp[q], ck0[q], ck1b[q], ck01[q], vec_end);
                else      avx512_gfni_gf16_row1_1col<false>(alo, ahi, sp[q], ck0[q], ck1b[q], ck01[q], vec_end);
                init = true;
            }
            if (!init) {
                if (!accumulate) std::memset(out, 0, vec_end);
            } else if (accumulate) {
                for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                    const __m512i y0 = _mm512_load_si512(alo + li);
                    const __m512i y1 = _mm512_load_si512(ahi + li);
                    _mm512_storeu_si512(out + i,       _mm512_xor_si512(_mm512_loadu_si512(out + i),       _mm512_unpacklo_epi8(y0, y1)));
                    _mm512_storeu_si512(out + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(out + i + 64u), _mm512_unpackhi_epi8(y0, y1)));
                }
            } else {
                for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                    const __m512i y0 = _mm512_load_si512(alo + li);
                    const __m512i y1 = _mm512_load_si512(ahi + li);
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

static LYNX_NOINLINE void avx512_gfni_gf16_row1_core(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           n,
    bool                  accumulate,
    uint8_t*              alo,
    uint8_t*              ahi,
    std::size_t           strip_bytes) noexcept {
    bool has_self = false;
    for (std::size_t c = 0u; c < cols; ++c) {
        if (row[c] != 0u && inputs[c] == out_row) {
            has_self = true;
            break;
        }
    }
    if (has_self || cols > 64u) {
        avx512_gfni_gf16_row1_fallback(row, cols, inputs, out_row, n, accumulate, alo, ahi, strip_bytes);
        return;
    }
    /* Both callers divert pure-GF8 rows before entering when cols <= 64u, guaranteeing g16_cnt >= 1u.
     * Partition invariant: one_cnt + gf8_cnt + g16_cnt <= cols <= 64u, so (one, g16) share idx_og[64]
     * and (gf8_cf, g16_k0) share cf_k0[64] without collision. */
    uint8_t idx_og[64], gf8_idx[64], cf_k0[64], k1b_buf[64], k01_buf[64];
    std::size_t one_cnt = 0u, gf8_cnt = 0u, g16_base = 64u;
    for (std::size_t ci = cols; ci > 0u; --ci) {
        const std::size_t c = ci - 1u;
        const uint16_t v = row[c];
        if (v == 0u) continue;
        if (v == 1u) {
            idx_og[one_cnt++] = static_cast<uint8_t>(c);
        } else if ((v >> 8u) == 0u) {
            gf8_idx[gf8_cnt] = static_cast<uint8_t>(c);
            cf_k0[gf8_cnt]   = static_cast<uint8_t>(v & 0xFFu);
            ++gf8_cnt;
        } else {
            --g16_base;
            const uint8_t k0 = static_cast<uint8_t>(v & 0xFFu);
            const uint8_t k1 = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            idx_og[g16_base]  = static_cast<uint8_t>(c);
            cf_k0[g16_base]   = k0;
            k1b_buf[g16_base] = kGf8Tables.x20[k1];
            k01_buf[g16_base] = static_cast<uint8_t>(k0 ^ k1);
        }
    }
    const std::size_t g16_cnt = 64u - g16_base;
    const uint8_t* const g16_idx = idx_og + g16_base;
    const uint8_t* const g16_k0  = cf_k0 + g16_base;
    const uint8_t* const g16_k1b = k1b_buf + g16_base;
    const uint8_t* const g16_k01 = k01_buf + g16_base;
    const uint8_t* ptrs[8];

    for (std::size_t off = 0u; off < n; off += strip_bytes) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < strip_bytes) ? rem : strip_bytes;
        const std::size_t vec_end = len & ~std::size_t(127u);
        if (vec_end > 0u) {
            uint8_t* const out = out_row + off;
            bool out_init = accumulate;
            /* Pass 1: coeff == 1 -> 8-way vpternlogd XOR directly into out. */
            for (std::size_t p = 0u; p < one_cnt; p += 8u) {
                const std::size_t oc = (one_cnt - p < 8u) ? (one_cnt - p) : 8u;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
                for (std::size_t q = 0u; q < oc; ++q) {
                    std::size_t idx = idx_og[p + q];
#if defined(__clang__)
                    __asm__("" : "+r"(idx));
#endif
                    ptrs[q] = inputs[idx];
                }
                avx512_gfni_xor_multi_chunk(out, ptrs, off, oc, vec_end, out_init);
                out_init = true;
            }
            /* Pass 2: pure-GF8 (1 < coeff < 256) -> 8-way 1-mul GFNI directly into out. */
            for (std::size_t p = 0u; p < gf8_cnt; p += 8u) {
                const std::size_t cnt8 = (gf8_cnt - p < 8u) ? (gf8_cnt - p) : 8u;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
                for (std::size_t q = 0u; q < cnt8; ++q) {
                    std::size_t idx = gf8_idx[p + q];
#if defined(__clang__)
                    __asm__("" : "+r"(idx));
#endif
                    ptrs[q] = inputs[idx] + off;
                }
                avx512_gfni_gf8_lincomb_chunk(out, ptrs, cf_k0 + p, cnt8, vec_end, out_init);
                out_init = true;
            }
            /* Pass 3: true GF(2^16) columns (invariant g16_cnt >= 1u) -> 6-col hoisted-broadcast + direct-to-out final unpack. */
            bool acc_init = false;
            bool wrote_direct = false;
            std::size_t p = 0u;
            while (g16_cnt - p >= 6u) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
                for (std::size_t q = 0u; q < 6u; ++q) {
                    std::size_t idx = g16_idx[p + q];
#if defined(__clang__)
                    __asm__("" : "+r"(idx));
#endif
                    ptrs[q] = inputs[idx] + off;
                }
                const bool is_last = (p + 6u == g16_cnt);
                if (is_last) {
                    if (acc_init) {
                        if (out_init) avx512_gfni_gf16_row1_6col<true,  true, true>(alo, ahi, out, ptrs, g16_k0 + p, g16_k1b + p, g16_k01 + p, vec_end);
                        else          avx512_gfni_gf16_row1_6col<true,  true, false>(alo, ahi, out, ptrs, g16_k0 + p, g16_k1b + p, g16_k01 + p, vec_end);
                    } else {
                        if (out_init) avx512_gfni_gf16_row1_6col<false, true, true>(alo, ahi, out, ptrs, g16_k0 + p, g16_k1b + p, g16_k01 + p, vec_end);
                        else          avx512_gfni_gf16_row1_6col<false, true, false>(alo, ahi, out, ptrs, g16_k0 + p, g16_k1b + p, g16_k01 + p, vec_end);
                    }
                    wrote_direct = true;
                } else {
                    if (acc_init) avx512_gfni_gf16_row1_6col<true,  false, false>(alo, ahi, out, ptrs, g16_k0 + p, g16_k1b + p, g16_k01 + p, vec_end);
                    else          avx512_gfni_gf16_row1_6col<false, false, false>(alo, ahi, out, ptrs, g16_k0 + p, g16_k1b + p, g16_k01 + p, vec_end);
                    acc_init = true;
                }
                p += 6u;
            }
            if (!wrote_direct) {
                if (g16_cnt - p >= 4u) {
                    if (acc_init) avx512_gfni_gf16_row1_4col<true>(alo, ahi, inputs[g16_idx[p]] + off, g16_k0[p], g16_k1b[p], g16_k01[p], inputs[g16_idx[p + 1u]] + off, g16_k0[p + 1u], g16_k1b[p + 1u], g16_k01[p + 1u], inputs[g16_idx[p + 2u]] + off, g16_k0[p + 2u], g16_k1b[p + 2u], g16_k01[p + 2u], inputs[g16_idx[p + 3u]] + off, g16_k0[p + 3u], g16_k1b[p + 3u], g16_k01[p + 3u], vec_end);
                    else          avx512_gfni_gf16_row1_4col<false>(alo, ahi, inputs[g16_idx[p]] + off, g16_k0[p], g16_k1b[p], g16_k01[p], inputs[g16_idx[p + 1u]] + off, g16_k0[p + 1u], g16_k1b[p + 1u], g16_k01[p + 1u], inputs[g16_idx[p + 2u]] + off, g16_k0[p + 2u], g16_k1b[p + 2u], g16_k01[p + 2u], inputs[g16_idx[p + 3u]] + off, g16_k0[p + 3u], g16_k1b[p + 3u], g16_k01[p + 3u], vec_end);
                    acc_init = true;
                    p += 4u;
                }
                for (; p < g16_cnt; ++p) {
                    if (acc_init) avx512_gfni_gf16_row1_1col<true>(alo, ahi, inputs[g16_idx[p]] + off, g16_k0[p], g16_k1b[p], g16_k01[p], vec_end);
                    else          avx512_gfni_gf16_row1_1col<false>(alo, ahi, inputs[g16_idx[p]] + off, g16_k0[p], g16_k1b[p], g16_k01[p], vec_end);
                    acc_init = true;
                }
                if (out_init) {
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                        const __m512i y0 = _mm512_load_si512(alo + li);
                        const __m512i y1 = _mm512_load_si512(ahi + li);
                        _mm512_storeu_si512(out + i,       _mm512_xor_si512(_mm512_loadu_si512(out + i),       _mm512_unpacklo_epi8(y0, y1)));
                        _mm512_storeu_si512(out + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(out + i + 64u), _mm512_unpackhi_epi8(y0, y1)));
                    }
                } else {
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 64u) {
                        const __m512i y0 = _mm512_load_si512(alo + li);
                        const __m512i y1 = _mm512_load_si512(ahi + li);
                        _mm512_storeu_si512(out + i,       _mm512_unpacklo_epi8(y0, y1));
                        _mm512_storeu_si512(out + i + 64u, _mm512_unpackhi_epi8(y0, y1));
                    }
                }
            }
        }
        if (vec_end < len) {
            uint8_t* oarr[1] = {out_row};
            avx512_gfni_gf16_matvec_tail(row, 0u, 1u, cols, inputs, oarr, off + vec_end, len - vec_end, accumulate);
        }
    }
}

static LYNX_NOINLINE void avx512_gfni_gf16_batch_row1_stream(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           n,
    bool                  accumulate) noexcept {
    constexpr std::size_t kRow1Pad = 2112u; /* 33 * 64 B -> 0 4K aliasing */
    alignas(64) uint8_t acc_buf[2u * kRow1Pad]; /* 4,224 B total stack (-4,096 B vs 8,320 B) */
    avx512_gfni_gf16_row1_core(row, cols, inputs, out_row, n, accumulate, acc_buf, acc_buf + kRow1Pad, 4096u);
}

/* Zero-array wrapper: dispatches pure embedded GF(2^8) rows BEFORE allocating any GF(2^16) frame. */
LYNX_NOINLINE void avx512_gfni_gf16_batch_row1(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           n,
    bool                  accumulate) noexcept {
    if (cols <= 64u) {
        bool pure_gf8 = true;
        for (std::size_t c = 0u; c < cols; ++c) {
            if ((row[c] >> 8u) != 0u) {
                pure_gf8 = false;
                break;
            }
        }
        if (pure_gf8) {
            avx512_gfni_gf16_batch_row1_pure_gf8(row, cols, inputs, out_row, n, accumulate);
            return;
        }

    }
    avx512_gfni_gf16_batch_row1_stream(row, cols, inputs, out_row, n, accumulate);
}

/* ========================================================================== */
/* Hoisted-Broadcast Fused L1D-Hot GF(2^32) Karatsuba Kernels (0 ZMM spills)  */
/* ========================================================================== */






/* Accumulate one GF32 lane-set into register accumulators (used by 1x2 kernels, 0 spills). */

/* 1-row x 1-col hoisted-broadcast packed GF(2^32) kernel (18 ZMMs, 0 spills). */

/* 1-row x 2-col fused packed GF(2^32) kernel (29 ZMMs, 2x fewer L1D acc RMWs, 2 DRAM streams, 0 spills). */

/* 2-row x 1-col hoisted-broadcast packed GF(2^32) kernel (28 ZMMs, 0 spills). */

/* 1-row x 1-col hoisted-broadcast split GF(2^32) kernel (multi-block coalesced, 18 ZMMs, 0 spills). */

/* 1-row x 2-col fused split GF(2^32) kernel (multi-block coalesced, 29 ZMMs, 0 spills). */

/* 2-row x 1-col hoisted-broadcast split GF(2^32) kernel (multi-block coalesced, 28 ZMMs, 0 spills). */

/* Deinterleave packed GF(2^32) strip ONCE into L1D xb[4][lane] for reuse across 3..8 rows. */

/* Deinterleave split GF(2^32) blocks ONCE into L1D xb[4][lane] for reuse across 3..8 rows. */

/* Apply pre-deinterleaved L1D xb[4] to 1 row (17 ZMMs, 0 spills). */

/* Apply pre-deinterleaved L1D xb[4] to 2 rows (28 ZMMs, shares x0..x3 & Karatsuba XORs, 0 spills). */





/* 1-row GF(2^32) packed 16 KiB strip-tiled 2-col kernel (0 4K aliasing, 16.25 KiB stack). */

/* 1-row GF(2^32) split 16 KiB coalesced 2-col kernel (0 4K aliasing, 16.25 KiB stack). */


/* 2-row GF(2^32) packed 4 KiB direct helper (~9 KiB stack, 0 xb copy, 0 4K aliasing). */

/* 3..8-row GF(2^32) packed 4 KiB single-input-read fused helper (0 4K aliasing, 0 spills). */

/* 2-row GF(2^32) split 4 KiB direct helper (~9 KiB stack, 0 xb copy, 0 4K aliasing). */

/* 3..8-row GF(2^32) split 4 KiB single-input-read fused helper (0 4K aliasing, 0 spills). */

/* Small-plane GF(2^32) split matvec (half_n in {16,32,48,64,80,96,112} B, coalesced into 512-bit ZMM GFNI, 0 spills). */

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
    std::size_t self_cnt = 0u;
    for (std::size_t k = 0u; k < src_count; ++k) {
        self_cnt += (srcs[k] == dst) ? 1u : 0u;
    }
    if (self_cnt == 0u && src_count <= 8u) {
        avx512_gfni_xor_multi_chunk(dst, srcs, 0u, src_count, bytes, accumulate);
        return;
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

/* 4-row in-register accumulator over 4 KiB strips (ck[64][12] hoisted across strips for cols <= 64). */
LYNX_NOINLINE void avx512_gfni_gf16_batch_r4(
    const uint16_t*       matrix,
    std::size_t           r,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           n,
    bool                  accumulate) noexcept {
    constexpr std::size_t kStripBytes = 4096u;
    const uint8_t* active_srcs[kAvx512GfniGf16ColTile];
    uint64_t       ck[kAvx512GfniGf16ColTile][12];

    if (cols <= kAvx512GfniGf16ColTile) {
        std::size_t active_col[kAvx512GfniGf16ColTile];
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
            active_col[cnt++] = c;
        }
        if (cnt == 0u) {
            if (!accumulate) {
                for (std::size_t j = 0u; j < 4u; ++j) std::memset(outputs[r + j], 0, n);
            }
            return;
        }
        for (std::size_t off = 0u; off < n; off += kStripBytes) {
            const std::size_t rem    = n - off;
            const std::size_t len    = (rem < kStripBytes) ? rem : kStripBytes;
            const std::size_t vec128 = len & ~std::size_t(127u);
            uint8_t* outs[4] = {outputs[r] + off, outputs[r + 1u] + off,
                                outputs[r + 2u] + off, outputs[r + 3u] + off};
            if (vec128 > 0u) {
                for (std::size_t i = 0u; i < cnt; ++i) {
                    active_srcs[i] = inputs[active_col[i]] + off;
                }
                if (accumulate) avx512_gfni_gf16_reg4x1<true>(outs, active_srcs, ck, cnt, vec128);
                else            avx512_gfni_gf16_reg4x1<false>(outs, active_srcs, ck, cnt, vec128);
            }
            if (vec128 < len) {
                avx512_gfni_gf16_matvec_tail(matrix, r, 4u, cols, inputs, outputs, off + vec128, len - vec128, accumulate);
            }
        }
        return;
    }

    for (std::size_t off = 0u; off < n; off += kStripBytes) {
        const std::size_t rem    = n - off;
        const std::size_t len    = (rem < kStripBytes) ? rem : kStripBytes;
        const std::size_t vec128 = len & ~std::size_t(127u);
        uint8_t* outs[4] = {outputs[r] + off, outputs[r + 1u] + off,
                            outputs[r + 2u] + off, outputs[r + 3u] + off};

        if (vec128 > 0u) {
            bool acc_chunk   = accumulate;
            bool any_written = false;
            std::size_t cnt  = 0u;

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
        avx512_gfni_gf16_batch_r4(matrix, r, cols, inputs, outputs, n, accumulate);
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

namespace {

template <std::size_t Rows>
LYNX_NOINLINE void avx512_gfni_lrc_gf16_fused_256b_leaf(
    const uint64_t        ck[][12],
    std::size_t           num_groups,
    const uint32_t*       group_sizes,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t* const*       global_out,
    std::size_t           vec256) noexcept {
    static_assert(Rows >= 1u && Rows <= 4u, "Rows must be in 1..4");
    uint8_t* const g0 = global_out[0];
    uint8_t* const g1 = (Rows >= 2u) ? global_out[1] : nullptr;
    uint8_t* const g2 = (Rows >= 3u) ? global_out[2] : nullptr;
    uint8_t* const g3 = (Rows >= 4u) ? global_out[3] : nullptr;

    for (std::size_t i = 0u; i < vec256; i += 256u) {
        __m512i rl0_a = _mm512_setzero_si512(), rh0_a = _mm512_setzero_si512();
        __m512i rl0_b = _mm512_setzero_si512(), rh0_b = _mm512_setzero_si512();
        __m512i rl1_a = _mm512_setzero_si512(), rh1_a = _mm512_setzero_si512();
        __m512i rl1_b = _mm512_setzero_si512(), rh1_b = _mm512_setzero_si512();
        __m512i rl2_a = _mm512_setzero_si512(), rh2_a = _mm512_setzero_si512();
        __m512i rl2_b = _mm512_setzero_si512(), rh2_b = _mm512_setzero_si512();
        __m512i rl3_a = _mm512_setzero_si512(), rh3_a = _mm512_setzero_si512();
        __m512i rl3_b = _mm512_setzero_si512(), rh3_b = _mm512_setzero_si512();

        std::size_t col = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (std::size_t g = 0u; g < num_groups; ++g) {
            const uint32_t gsz = group_sizes[g];
            __m512i loc0_a = _mm512_setzero_si512(), loc1_a = _mm512_setzero_si512();
            __m512i loc0_b = _mm512_setzero_si512(), loc1_b = _mm512_setzero_si512();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t j = 0u; j < gsz; ++j, ++col) {
                const uint8_t* const src = data_in[col] + i;
                if (vec256 - i >= 1024u) {
                    _mm_prefetch(reinterpret_cast<const char*>(src + 768u), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char*>(src + 832u), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char*>(src + 896u), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char*>(src + 960u), _MM_HINT_T1);
                }
                const __m512i deint = avx512_gfni_deint_mask512();

                __m512i r0 = _mm512_loadu_si512(src);
                __m512i r1 = _mm512_loadu_si512(src + 64u);
                loc0_a = _mm512_xor_si512(loc0_a, r0);
                loc1_a = _mm512_xor_si512(loc1_a, r1);
                r0 = _mm512_shuffle_epi8(r0, deint);
                r1 = _mm512_shuffle_epi8(r1, deint);
                const __m512i x0_a  = _mm512_unpacklo_epi64(r0, r1);
                const __m512i x1_a  = _mm512_unpackhi_epi64(r0, r1);
                const __m512i x01_a = _mm512_xor_si512(x0_a, x1_a);

                __m512i r2 = _mm512_loadu_si512(src + 128u);
                __m512i r3 = _mm512_loadu_si512(src + 192u);
                loc0_b = _mm512_xor_si512(loc0_b, r2);
                loc1_b = _mm512_xor_si512(loc1_b, r3);
                r2 = _mm512_shuffle_epi8(r2, deint);
                r3 = _mm512_shuffle_epi8(r3, deint);
                const __m512i x0_b  = _mm512_unpacklo_epi64(r2, r3);
                const __m512i x1_b  = _mm512_unpackhi_epi64(r2, r3);
                const __m512i x01_b = _mm512_xor_si512(x0_b, x1_b);

                const uint64_t* const kc = ck[col];
                {
                    const __m512i m0  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[0]));
                    const __m512i t0a = _mm512_gf2p8affine_epi64_epi8(x0_a, m0, 0);
                    const __m512i t0b = _mm512_gf2p8affine_epi64_epi8(x0_b, m0, 0);
                    const __m512i m1  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[1]));
                    rl0_a = _mm512_ternarylogic_epi32(rl0_a, t0a, _mm512_gf2p8affine_epi64_epi8(x1_a, m1, 0), 0x96);
                    rl0_b = _mm512_ternarylogic_epi32(rl0_b, t0b, _mm512_gf2p8affine_epi64_epi8(x1_b, m1, 0), 0x96);
                    const __m512i m2  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[2]));
                    rh0_a = _mm512_ternarylogic_epi32(rh0_a, t0a, _mm512_gf2p8affine_epi64_epi8(x01_a, m2, 0), 0x96);
                    rh0_b = _mm512_ternarylogic_epi32(rh0_b, t0b, _mm512_gf2p8affine_epi64_epi8(x01_b, m2, 0), 0x96);
                }
                if constexpr (Rows >= 2u) {
                    const __m512i m0  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[3]));
                    const __m512i t0a = _mm512_gf2p8affine_epi64_epi8(x0_a, m0, 0);
                    const __m512i t0b = _mm512_gf2p8affine_epi64_epi8(x0_b, m0, 0);
                    const __m512i m1  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[4]));
                    rl1_a = _mm512_ternarylogic_epi32(rl1_a, t0a, _mm512_gf2p8affine_epi64_epi8(x1_a, m1, 0), 0x96);
                    rl1_b = _mm512_ternarylogic_epi32(rl1_b, t0b, _mm512_gf2p8affine_epi64_epi8(x1_b, m1, 0), 0x96);
                    const __m512i m2  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[5]));
                    rh1_a = _mm512_ternarylogic_epi32(rh1_a, t0a, _mm512_gf2p8affine_epi64_epi8(x01_a, m2, 0), 0x96);
                    rh1_b = _mm512_ternarylogic_epi32(rh1_b, t0b, _mm512_gf2p8affine_epi64_epi8(x01_b, m2, 0), 0x96);
                }
                if constexpr (Rows >= 3u) {
                    const __m512i m0  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[6]));
                    const __m512i t0a = _mm512_gf2p8affine_epi64_epi8(x0_a, m0, 0);
                    const __m512i t0b = _mm512_gf2p8affine_epi64_epi8(x0_b, m0, 0);
                    const __m512i m1  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[7]));
                    rl2_a = _mm512_ternarylogic_epi32(rl2_a, t0a, _mm512_gf2p8affine_epi64_epi8(x1_a, m1, 0), 0x96);
                    rl2_b = _mm512_ternarylogic_epi32(rl2_b, t0b, _mm512_gf2p8affine_epi64_epi8(x1_b, m1, 0), 0x96);
                    const __m512i m2  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[8]));
                    rh2_a = _mm512_ternarylogic_epi32(rh2_a, t0a, _mm512_gf2p8affine_epi64_epi8(x01_a, m2, 0), 0x96);
                    rh2_b = _mm512_ternarylogic_epi32(rh2_b, t0b, _mm512_gf2p8affine_epi64_epi8(x01_b, m2, 0), 0x96);
                }
                if constexpr (Rows >= 4u) {
                    const __m512i m0  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[9]));
                    const __m512i t0a = _mm512_gf2p8affine_epi64_epi8(x0_a, m0, 0);
                    const __m512i t0b = _mm512_gf2p8affine_epi64_epi8(x0_b, m0, 0);
                    const __m512i m1  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[10]));
                    rl3_a = _mm512_ternarylogic_epi32(rl3_a, t0a, _mm512_gf2p8affine_epi64_epi8(x1_a, m1, 0), 0x96);
                    rl3_b = _mm512_ternarylogic_epi32(rl3_b, t0b, _mm512_gf2p8affine_epi64_epi8(x1_b, m1, 0), 0x96);
                    const __m512i m2  = avx512_gfni_bcast_i64(static_cast<int64_t>(kc[11]));
                    rh3_a = _mm512_ternarylogic_epi32(rh3_a, t0a, _mm512_gf2p8affine_epi64_epi8(x01_a, m2, 0), 0x96);
                    rh3_b = _mm512_ternarylogic_epi32(rh3_b, t0b, _mm512_gf2p8affine_epi64_epi8(x01_b, m2, 0), 0x96);
                }
            }
            uint8_t* const lo = local_out[g] + i;
            _mm512_storeu_si512(lo,        loc0_a);
            _mm512_storeu_si512(lo +  64u, loc1_a);
            _mm512_storeu_si512(lo + 128u, loc0_b);
            _mm512_storeu_si512(lo + 192u, loc1_b);
        }

        _mm512_storeu_si512(g0 + i,        _mm512_unpacklo_epi8(rl0_a, rh0_a));
        _mm512_storeu_si512(g0 + i +  64u, _mm512_unpackhi_epi8(rl0_a, rh0_a));
        _mm512_storeu_si512(g0 + i + 128u, _mm512_unpacklo_epi8(rl0_b, rh0_b));
        _mm512_storeu_si512(g0 + i + 192u, _mm512_unpackhi_epi8(rl0_b, rh0_b));
        if constexpr (Rows >= 2u) {
            _mm512_storeu_si512(g1 + i,        _mm512_unpacklo_epi8(rl1_a, rh1_a));
            _mm512_storeu_si512(g1 + i +  64u, _mm512_unpackhi_epi8(rl1_a, rh1_a));
            _mm512_storeu_si512(g1 + i + 128u, _mm512_unpacklo_epi8(rl1_b, rh1_b));
            _mm512_storeu_si512(g1 + i + 192u, _mm512_unpackhi_epi8(rl1_b, rh1_b));
        }
        if constexpr (Rows >= 3u) {
            _mm512_storeu_si512(g2 + i,        _mm512_unpacklo_epi8(rl2_a, rh2_a));
            _mm512_storeu_si512(g2 + i +  64u, _mm512_unpackhi_epi8(rl2_a, rh2_a));
            _mm512_storeu_si512(g2 + i + 128u, _mm512_unpacklo_epi8(rl2_b, rh2_b));
            _mm512_storeu_si512(g2 + i + 192u, _mm512_unpackhi_epi8(rl2_b, rh2_b));
        }
        if constexpr (Rows >= 4u) {
            _mm512_storeu_si512(g3 + i,        _mm512_unpacklo_epi8(rl3_a, rh3_a));
            _mm512_storeu_si512(g3 + i +  64u, _mm512_unpackhi_epi8(rl3_a, rh3_a));
            _mm512_storeu_si512(g3 + i + 128u, _mm512_unpacklo_epi8(rl3_b, rh3_b));
            _mm512_storeu_si512(g3 + i + 192u, _mm512_unpackhi_epi8(rl3_b, rh3_b));
        }
    }
}

using Gf16CkRow = uint64_t[12];

LYNX_NOINLINE void avx512_gfni_lrc_gf16_dispatch_ck(
    Gf16CkRow*            ck,
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           total_k,
    std::size_t           num_groups,
    const uint32_t*       group_sizes,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t* const*       global_out,
    std::size_t           vec256) noexcept {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (std::size_t c = 0u; c < total_k; ++c) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (std::size_t j = 0u; j < rows; ++j) {
            const uint16_t cf = matrix[j * total_k + c];
            const uint8_t  a0 = static_cast<uint8_t>(cf & 0xFFu);
            const uint8_t  a1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
            ck[c][3u * j + 0u] = kGf8Tables.mul_mat_11d[a0];
            ck[c][3u * j + 1u] = kGf8Tables.mul_mat_11d[kGf8Tables.x20[a1]];
            ck[c][3u * j + 2u] = kGf8Tables.mul_mat_11d[static_cast<uint8_t>(a0 ^ a1)];
        }
    }
    if (rows == 4u) {
        avx512_gfni_lrc_gf16_fused_256b_leaf<4u>(ck, num_groups, group_sizes, data_in, local_out, global_out, vec256);
    } else {
        avx512_gfni_lrc_gf16_fused_256b_leaf<3u>(ck, num_groups, group_sizes, data_in, local_out, global_out, vec256);
    }
}

/* Non-inlined fallback when ws < 6.2 KiB (tiny shard unit tests); frame pops before any tail call! */
LYNX_NOINLINE void avx512_gfni_lrc_gf16_fused_vec256_stack(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           total_k,
    std::size_t           num_groups,
    const uint32_t*       group_sizes,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t* const*       global_out,
    std::size_t           vec256) noexcept {
    alignas(64) Gf16CkRow ck[64];
    avx512_gfni_lrc_gf16_dispatch_ck(
        ck, matrix, rows, total_k, num_groups, group_sizes, data_in, local_out, global_out, vec256);
}

#if defined(__GNUC__) && !defined(__clang__)
// These are short pointer tables. Keep them out of the vector register file.
__attribute__((optimize("no-tree-vectorize")))
#endif
LYNX_NOINLINE void avx512_gfni_lrc_gf16_tail(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           total_k,
    std::size_t           num_groups,
    const uint32_t*       group_sizes,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t* const*       global_out,
    std::size_t           vec256,
    std::size_t           tail) noexcept {
    const uint8_t* d_tail[64];
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (std::size_t c = 0u; c < total_k; ++c) {
        d_tail[c] = data_in[c] + vec256;
    }
    std::size_t col_off = 0u;
    for (std::size_t g = 0u; g < num_groups; ++g) {
        xor_multi_region_avx512_gfni(local_out[g] + vec256, d_tail + col_off, group_sizes[g], tail, false);
        col_off += group_sizes[g];
    }
    uint8_t* g_tail[4];
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (std::size_t j = 0u; j < rows; ++j) {
        g_tail[j] = global_out[j] + vec256;
    }
    gf16_mul_add_batch_avx512_gfni(matrix, rows, total_k, d_tail, g_tail, tail, false);
}

} // namespace

LYNX_NOINLINE void gf16_row1_ws_avx512_gfni(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           bytes,
    uint8_t*              ws64,
    bool                  wide_16k) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) return;
    if (cols == 0u) { std::memset(out_row, 0, n); return; }
    if (n < 128u) {
        uint8_t* oarr[1] = {out_row};
        avx512_gfni_gf16_matvec_tail(row, 0u, 1u, cols, inputs, oarr, 0u, n, false);
        return;
    }
    if (cols <= 64u) {
        bool pure_gf8 = true;
        for (std::size_t c = 0u; c < cols; ++c) {
            if ((row[c] >> 8u) != 0u) { pure_gf8 = false; break; }
        }
        if (pure_gf8) {
            avx512_gfni_gf16_batch_row1_pure_gf8(row, cols, inputs, out_row, n, false);
            return;
        }
    }
    if (wide_16k) {
        avx512_gfni_gf16_row1_core(row, cols, inputs, out_row, n, false, ws64, ws64 + 8256u, 16384u);
    } else {
        avx512_gfni_gf16_row1_core(row, cols, inputs, out_row, n, false, ws64, ws64 + 4160u, 8192u);
    }
}

LYNX_NOINLINE void gf16_lrc_fused_encode_avx512_gfni(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           num_groups,
    const uint32_t*       group_sizes,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t* const*       global_out,
    std::size_t           bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t{1u};
    if (n == 0u || (rows == 0u && num_groups == 0u)) {
        return;
    }
    std::size_t total_k = 0u;
    for (std::size_t g = 0u; g < num_groups; ++g) {
        total_k += group_sizes[g];
    }
    /* Defensive fallback for direct out-of-envelope calls; production caller
     * encode_active_gf16_strip_k64 routes strictly <= 18-stream contiguous GF(2^16)
     * LRC codes with rows in {3, 4} and 4 KiB <= n <= 1 MiB (e.g. LRC300(13,2,3),
     * LRC300(10,2,4)) here and handles all other cases on its strip-tiled path. */
    if (total_k == 0u || total_k > 64u || rows < 3u || rows > 4u || num_groups > 64u) {
        std::size_t col_off = 0u;
        for (std::size_t g = 0u; g < num_groups; ++g) {
            xor_multi_region_avx512_gfni(local_out[g], data_in + col_off, group_sizes[g], n, false);
            col_off += group_sizes[g];
        }
        if (rows > 0u) {
            gf16_mul_add_batch_avx512_gfni(matrix, rows, total_k, data_in, global_out, n, false);
        }
        return;
    }

    const std::size_t vec256 = n & ~std::size_t{255u};
    if (vec256 > 0u) {
        constexpr std::size_t kCkBytes = 64u * sizeof(Gf16CkRow);
        const uintptr_t uptr = reinterpret_cast<uintptr_t>(ws);
        const uintptr_t aptr = (uptr + 63u) & ~uintptr_t{63u};
        const std::size_t pad = (ws != nullptr && aptr >= uptr) ? static_cast<std::size_t>(aptr - uptr) : SIZE_MAX;
        if (ws != nullptr && pad < ws_bytes && (ws_bytes - pad) >= kCkBytes) {
            auto* ck_ws = static_cast<Gf16CkRow*>(std::memmove(
                reinterpret_cast<void*>(aptr), reinterpret_cast<void*>(aptr), kCkBytes));
            avx512_gfni_lrc_gf16_dispatch_ck(
                ck_ws, matrix, rows, total_k, num_groups, group_sizes, data_in, local_out, global_out, vec256);
        } else {
            avx512_gfni_lrc_gf16_fused_vec256_stack(
                matrix, rows, total_k, num_groups, group_sizes, data_in, local_out, global_out, vec256);
        }
    }
    if (vec256 < n) {
        avx512_gfni_lrc_gf16_tail(
            matrix, rows, total_k, num_groups, group_sizes, data_in, local_out, global_out, vec256, n - vec256);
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




} // namespace

namespace {
LYNX_NOINLINE void avx512_gfni_t16_cauchy145_diag_nodx(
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

LYNX_NOINLINE void e16_coupled_pair_inv_shift_aos_avx512_gfni(
    const uint8_t* a_src, const uint8_t* b_src,
    const uint8_t* dx_src, const uint8_t* dy_src,
    uint8_t* out_x, uint8_t* out_y, std::size_t bytes) noexcept {
    const __m128i sh128  = _mm_setr_epi8(0, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0);
    const __m128i inv128 = avx512_gfni_bcast128(kE16Inv06);
    const __m512i sh512  = _mm512_broadcast_i32x4(sh128);
    const __m512i inv512 = avx512_gfni_bcast512(kE16Inv06);
    const bool has_diag  = (dx_src != nullptr && dy_src != nullptr);
    std::size_t off = 0u;
    if (has_diag) {
        for (; off + 64u <= bytes; off += 64u) {
            const __m512i a  = _mm512_loadu_si512(a_src + off);
            const __m512i ab = _mm512_xor_si512(a, _mm512_loadu_si512(b_src + off));
            const __m512i s  = _mm512_xor_si512(_mm512_bsrli_epi128(ab, 1),
                                   _mm512_gf2p8affine_epi64_epi8(_mm512_shuffle_epi8(ab, sh512), inv512, 0));
            const __m512i as = _mm512_xor_si512(a, s);
            const __m512i x  = _mm512_xor_si512(_mm512_bsrli_epi128(as, 1),
                                   _mm512_gf2p8affine_epi64_epi8(_mm512_shuffle_epi8(as, sh512), inv512, 0));
            _mm512_storeu_si512(out_x + off, _mm512_xor_si512(_mm512_loadu_si512(dx_src + off), x));
            _mm512_storeu_si512(out_y + off, _mm512_ternarylogic_epi64(_mm512_loadu_si512(dy_src + off), x, s, 0x96));
        }
    } else {
        for (; off + 64u <= bytes; off += 64u) {
            const __m512i a  = _mm512_loadu_si512(a_src + off);
            const __m512i ab = _mm512_xor_si512(a, _mm512_loadu_si512(b_src + off));
            const __m512i s  = _mm512_xor_si512(_mm512_bsrli_epi128(ab, 1),
                                   _mm512_gf2p8affine_epi64_epi8(_mm512_shuffle_epi8(ab, sh512), inv512, 0));
            const __m512i as = _mm512_xor_si512(a, s);
            const __m512i x  = _mm512_xor_si512(_mm512_bsrli_epi128(as, 1),
                                   _mm512_gf2p8affine_epi64_epi8(_mm512_shuffle_epi8(as, sh512), inv512, 0));
            _mm512_storeu_si512(out_x + off, x);
            _mm512_storeu_si512(out_y + off, _mm512_xor_si512(x, s));
        }
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_src + off));
        const __m128i ab = _mm_xor_si128(a, _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_src + off)));
        const __m128i s  = _mm_xor_si128(_mm_bsrli_si128(ab, 1),
                               _mm_gf2p8affine_epi64_epi8(_mm_shuffle_epi8(ab, sh128), inv128, 0));
        const __m128i as = _mm_xor_si128(a, s);
        const __m128i x  = _mm_xor_si128(_mm_bsrli_si128(as, 1),
                               _mm_gf2p8affine_epi64_epi8(_mm_shuffle_epi8(as, sh128), inv128, 0));
        const __m128i ox = has_diag ? _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dx_src + off)), x) : x;
        const __m128i oy = has_diag ? _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dy_src + off)), _mm_xor_si128(x, s)) : _mm_xor_si128(x, s);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_x + off), ox);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_y + off), oy);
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
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
LYNX_NOINLINE void avx512_gfni_lrc_12_2_2_1pass(
    const uint8_t*        mat,
    const uint8_t* const* din,
    uint8_t* const*       lout,
    uint8_t* const*       gout,
    std::size_t           vec_end) noexcept {
#if defined(__clang__)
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
        __m512i r0 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(a, m00, 0), _mm512_gf2p8affine_epi64_epi8(b, m01, 0));
        __m512i r1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(a, m10, 0), _mm512_gf2p8affine_epi64_epi8(b, m11, 0));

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
#else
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

#if defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (std::size_t i = 0u; i < vec_end; i += 64u) {
        __m512i a = _mm512_loadu_si512(d0 + i), b = _mm512_loadu_si512(d1 + i);
#if defined(__GNUC__)
        __asm__("" : "+v"(a), "+v"(b));
#endif
        __m512i lv = _mm512_xor_si512(a, b);
        __m512i r0 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(a, m00, 0), _mm512_gf2p8affine_epi64_epi8(b, m01, 0));
        __m512i r1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(a, m10, 0), _mm512_gf2p8affine_epi64_epi8(b, m11, 0));

        a = _mm512_loadu_si512(d2 + i); b = _mm512_loadu_si512(d3 + i);
#if defined(__GNUC__)
        __asm__("" : "+v"(a), "+v"(b), "+v"(lv), "+v"(r0), "+v"(r1));
#endif
        lv = _mm512_ternarylogic_epi32(lv, a, b, 0x96);
        r0 = _mm512_ternarylogic_epi32(r0, _mm512_gf2p8affine_epi64_epi8(a, m02, 0), _mm512_gf2p8affine_epi64_epi8(b, m03, 0), 0x96);
        r1 = _mm512_ternarylogic_epi32(r1, _mm512_gf2p8affine_epi64_epi8(a, m12, 0), _mm512_gf2p8affine_epi64_epi8(b, m13, 0), 0x96);

        a = _mm512_loadu_si512(d4 + i); b = _mm512_loadu_si512(d5 + i);
#if defined(__GNUC__)
        __asm__("" : "+v"(a), "+v"(b), "+v"(lv), "+v"(r0), "+v"(r1));
#endif
        lv = _mm512_ternarylogic_epi32(lv, a, b, 0x96);
        _mm512_storeu_si512(l0 + i, lv);
        r0 = _mm512_ternarylogic_epi32(r0, _mm512_gf2p8affine_epi64_epi8(a, m04, 0), _mm512_gf2p8affine_epi64_epi8(b, m05, 0), 0x96);
        r1 = _mm512_ternarylogic_epi32(r1, _mm512_gf2p8affine_epi64_epi8(a, m14, 0), _mm512_gf2p8affine_epi64_epi8(b, m15, 0), 0x96);

        a = _mm512_loadu_si512(d6 + i); b = _mm512_loadu_si512(d7 + i);
#if defined(__GNUC__)
        __asm__("" : "+v"(a), "+v"(b), "+v"(r0), "+v"(r1));
#endif
        lv = _mm512_xor_si512(a, b);
        r0 = _mm512_ternarylogic_epi32(r0, _mm512_gf2p8affine_epi64_epi8(a, m06, 0), _mm512_gf2p8affine_epi64_epi8(b, m07, 0), 0x96);
        r1 = _mm512_ternarylogic_epi32(r1, _mm512_gf2p8affine_epi64_epi8(a, m16, 0), _mm512_gf2p8affine_epi64_epi8(b, m17, 0), 0x96);

        a = _mm512_loadu_si512(d8 + i); b = _mm512_loadu_si512(d9 + i);
#if defined(__GNUC__)
        __asm__("" : "+v"(a), "+v"(b), "+v"(lv), "+v"(r0), "+v"(r1));
#endif
        lv = _mm512_ternarylogic_epi32(lv, a, b, 0x96);
        r0 = _mm512_ternarylogic_epi32(r0, _mm512_gf2p8affine_epi64_epi8(a, m08, 0), _mm512_gf2p8affine_epi64_epi8(b, m09, 0), 0x96);
        r1 = _mm512_ternarylogic_epi32(r1, _mm512_gf2p8affine_epi64_epi8(a, m18, 0), _mm512_gf2p8affine_epi64_epi8(b, m19, 0), 0x96);

        a = _mm512_loadu_si512(da + i); b = _mm512_loadu_si512(db + i);
#if defined(__GNUC__)
        __asm__("" : "+v"(a), "+v"(b), "+v"(lv), "+v"(r0), "+v"(r1));
#endif
        lv = _mm512_ternarylogic_epi32(lv, a, b, 0x96);
        _mm512_storeu_si512(l1 + i, lv);
        r0 = _mm512_ternarylogic_epi32(r0, _mm512_gf2p8affine_epi64_epi8(a, m0a, 0), _mm512_gf2p8affine_epi64_epi8(b, m0b, 0), 0x96);
        r1 = _mm512_ternarylogic_epi32(r1, _mm512_gf2p8affine_epi64_epi8(a, m1a, 0), _mm512_gf2p8affine_epi64_epi8(b, m1b, 0), 0x96);
        _mm512_storeu_si512(g0 + i, r0);
        _mm512_storeu_si512(g1 + i, r1);
    }
#endif
}

/* 16-column, 2-group, 2-row fused LRC GF(2^8) kernel (64 B step): columns 0..11 in 24 hoisted ZMMs,
 * columns 12..15 via 64-bit memory broadcasts (up to 32 live ZMMs, 0 spills, 0 valignq shuffle bottleneck). */
template <bool kDoLocals, bool kAccGlob>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
LYNX_NOINLINE void avx512_gfni_lrc_16_2_rowpair_64b(
    const uint8_t*        r0_mat,
    const uint8_t*        r1_mat,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t*              g0_out,
    uint8_t*              g1_out,
    std::size_t           off_beg,
    std::size_t           off_end) noexcept {
    const uint64_t* const tbl = kGf8Tables.mul_mat_11d;
    const __m512i m0_0 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[0]]));
    const __m512i m0_1 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[1]]));
    const __m512i m0_2 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[2]]));
    const __m512i m0_3 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[3]]));
    const __m512i m0_4 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[4]]));
    const __m512i m0_5 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[5]]));
    const __m512i m0_6 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[6]]));
    const __m512i m0_7 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[7]]));
    const __m512i m0_8  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[8]]));
    const __m512i m0_9  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[9]]));
    const __m512i m0_10 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[10]]));
    const __m512i m0_11 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r0_mat[11]]));

    const __m512i m1_0  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[0]]));
    const __m512i m1_1  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[1]]));
    const __m512i m1_2  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[2]]));
    const __m512i m1_3  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[3]]));
    const __m512i m1_4  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[4]]));
    const __m512i m1_5  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[5]]));
    const __m512i m1_6  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[6]]));
    const __m512i m1_7  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[7]]));
    const __m512i m1_8  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[8]]));
    const __m512i m1_9  = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[9]]));
    const __m512i m1_10 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[10]]));
    const __m512i m1_11 = _mm512_set1_epi64(static_cast<int64_t>(tbl[r1_mat[11]]));

    alignas(64) const int64_t c_tail[8] = {
        static_cast<int64_t>(tbl[r0_mat[12]]), static_cast<int64_t>(tbl[r0_mat[13]]),
        static_cast<int64_t>(tbl[r1_mat[12]]), static_cast<int64_t>(tbl[r1_mat[13]]),
        static_cast<int64_t>(tbl[r0_mat[14]]), static_cast<int64_t>(tbl[r0_mat[15]]),
        static_cast<int64_t>(tbl[r1_mat[14]]), static_cast<int64_t>(tbl[r1_mat[15]]),
    };

    auto bcast_tail = [](const int64_t* ptr) noexcept -> __m512i {
        __m128i x = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+v"(x));
#endif
        return _mm512_broadcastq_epi64(x);
    };

    for (std::size_t off = off_beg; off < off_end; off += 64u) {
        const int64_t* cp = c_tail;
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+r"(cp) : : "memory");
#endif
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
        g0 = _mm512_ternarylogic_epi32(g0,
            _mm512_gf2p8affine_epi64_epi8(a, m0_10, 0),
            _mm512_gf2p8affine_epi64_epi8(b, m0_11, 0), 0x96);
        g1 = _mm512_ternarylogic_epi32(g1,
            _mm512_gf2p8affine_epi64_epi8(a, m1_10, 0),
            _mm512_gf2p8affine_epi64_epi8(b, m1_11, 0), 0x96);

        a = _mm512_loadu_si512(data_in[12] + off); b = _mm512_loadu_si512(data_in[13] + off);
        if constexpr (kDoLocals) loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
        g0 = _mm512_ternarylogic_epi32(g0,
            _mm512_gf2p8affine_epi64_epi8(a, bcast_tail(&cp[0]), 0),
            _mm512_gf2p8affine_epi64_epi8(b, bcast_tail(&cp[1]), 0), 0x96);
        g1 = _mm512_ternarylogic_epi32(g1,
            _mm512_gf2p8affine_epi64_epi8(a, bcast_tail(&cp[2]), 0),
            _mm512_gf2p8affine_epi64_epi8(b, bcast_tail(&cp[3]), 0), 0x96);

        a = _mm512_loadu_si512(data_in[14] + off); b = _mm512_loadu_si512(data_in[15] + off);
        if constexpr (kDoLocals) {
            loc = _mm512_ternarylogic_epi32(loc, a, b, 0x96);
            _mm512_storeu_si512(local_out[1] + off, loc);
        }
        g0 = _mm512_ternarylogic_epi32(g0,
            _mm512_gf2p8affine_epi64_epi8(a, bcast_tail(&cp[4]), 0),
            _mm512_gf2p8affine_epi64_epi8(b, bcast_tail(&cp[5]), 0), 0x96);
        g1 = _mm512_ternarylogic_epi32(g1,
            _mm512_gf2p8affine_epi64_epi8(a, bcast_tail(&cp[6]), 0),
            _mm512_gf2p8affine_epi64_epi8(b, bcast_tail(&cp[7]), 0), 0x96);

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

template <std::size_t Rows, bool kAccGlob, bool kDoLocals = true>
LYNX_NOINLINE void avx512_gfni_lrc_fused_1pass_k64_leaf(
    const int64_t*        mat64,
    std::size_t           num_groups,
    const uint32_t*       group_sizes,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t* const*       global_out,
    std::size_t           off_beg,
    std::size_t           bytes) noexcept {
    static_assert(Rows >= 1u && Rows <= 4u, "Rows must be in 1..4");
    std::size_t off = off_beg;

    for (; off + 128u <= bytes; off += 128u) {
        __m512i g0a = kAccGlob ? _mm512_loadu_si512(global_out[0] + off)       : _mm512_setzero_si512();
        __m512i g0b = kAccGlob ? _mm512_loadu_si512(global_out[0] + off + 64u) : _mm512_setzero_si512();
        __m512i g1a = _mm512_setzero_si512(), g1b = _mm512_setzero_si512();
        __m512i g2a = _mm512_setzero_si512(), g2b = _mm512_setzero_si512();
        __m512i g3a = _mm512_setzero_si512(), g3b = _mm512_setzero_si512();
        if constexpr (Rows >= 2u && kAccGlob) {
            g1a = _mm512_loadu_si512(global_out[1] + off);
            g1b = _mm512_loadu_si512(global_out[1] + off + 64u);
        }
        if constexpr (Rows >= 3u && kAccGlob) {
            g2a = _mm512_loadu_si512(global_out[2] + off);
            g2b = _mm512_loadu_si512(global_out[2] + off + 64u);
        }
        if constexpr (Rows >= 4u && kAccGlob) {
            g3a = _mm512_loadu_si512(global_out[3] + off);
            g3b = _mm512_loadu_si512(global_out[3] + off + 64u);
        }

        std::size_t col = 0u;
        for (std::size_t g = 0u; g < num_groups; ++g) {
            const std::size_t sz = group_sizes[g];
            __m512i loca = _mm512_setzero_si512();
            __m512i locb = _mm512_setzero_si512();
            std::size_t s = 0u;
            for (; s + 2u <= sz; s += 2u, col += 2u) {
                const uint8_t* const dptr = data_in[col] + off;
                if (bytes - off >= 640u) {
                    _mm_prefetch(reinterpret_cast<const char*>(dptr + 512u), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char*>(dptr + 576u), _MM_HINT_T1);
                }
                const __m512i a0 = _mm512_loadu_si512(dptr);
                const __m512i a1 = _mm512_loadu_si512(dptr + 64u);
                const __m512i b0 = _mm512_loadu_si512(data_in[col + 1u] + off);
                const __m512i b1 = _mm512_loadu_si512(data_in[col + 1u] + off + 64u);
                if constexpr (kDoLocals) {
                    loca = _mm512_ternarylogic_epi32(loca, a0, b0, 0x96);
                    locb = _mm512_ternarylogic_epi32(locb, a1, b1, 0x96);
                }
                {
                    const __m512i ma = avx512_gfni_bcast_i64(mat64[0u * 64u + col]);
                    const __m512i mb = avx512_gfni_bcast_i64(mat64[0u * 64u + col + 1u]);
                    g0a = _mm512_ternarylogic_epi32(g0a, _mm512_gf2p8affine_epi64_epi8(a0, ma, 0), _mm512_gf2p8affine_epi64_epi8(b0, mb, 0), 0x96);
                    g0b = _mm512_ternarylogic_epi32(g0b, _mm512_gf2p8affine_epi64_epi8(a1, ma, 0), _mm512_gf2p8affine_epi64_epi8(b1, mb, 0), 0x96);
                }
                if constexpr (Rows >= 2u) {
                    const __m512i ma = avx512_gfni_bcast_i64(mat64[1u * 64u + col]);
                    const __m512i mb = avx512_gfni_bcast_i64(mat64[1u * 64u + col + 1u]);
                    g1a = _mm512_ternarylogic_epi32(g1a, _mm512_gf2p8affine_epi64_epi8(a0, ma, 0), _mm512_gf2p8affine_epi64_epi8(b0, mb, 0), 0x96);
                    g1b = _mm512_ternarylogic_epi32(g1b, _mm512_gf2p8affine_epi64_epi8(a1, ma, 0), _mm512_gf2p8affine_epi64_epi8(b1, mb, 0), 0x96);
                }
                if constexpr (Rows >= 3u) {
                    const __m512i ma = avx512_gfni_bcast_i64(mat64[2u * 64u + col]);
                    const __m512i mb = avx512_gfni_bcast_i64(mat64[2u * 64u + col + 1u]);
                    g2a = _mm512_ternarylogic_epi32(g2a, _mm512_gf2p8affine_epi64_epi8(a0, ma, 0), _mm512_gf2p8affine_epi64_epi8(b0, mb, 0), 0x96);
                    g2b = _mm512_ternarylogic_epi32(g2b, _mm512_gf2p8affine_epi64_epi8(a1, ma, 0), _mm512_gf2p8affine_epi64_epi8(b1, mb, 0), 0x96);
                }
                if constexpr (Rows >= 4u) {
                    const __m512i ma = avx512_gfni_bcast_i64(mat64[3u * 64u + col]);
                    const __m512i mb = avx512_gfni_bcast_i64(mat64[3u * 64u + col + 1u]);
                    g3a = _mm512_ternarylogic_epi32(g3a, _mm512_gf2p8affine_epi64_epi8(a0, ma, 0), _mm512_gf2p8affine_epi64_epi8(b0, mb, 0), 0x96);
                    g3b = _mm512_ternarylogic_epi32(g3b, _mm512_gf2p8affine_epi64_epi8(a1, ma, 0), _mm512_gf2p8affine_epi64_epi8(b1, mb, 0), 0x96);
                }
            }
            if (s < sz) {
                const __m512i a0 = _mm512_loadu_si512(data_in[col] + off);
                const __m512i a1 = _mm512_loadu_si512(data_in[col] + off + 64u);
                if constexpr (kDoLocals) {
                    loca = _mm512_xor_si512(loca, a0);
                    locb = _mm512_xor_si512(locb, a1);
                }
                {
                    const __m512i ma = avx512_gfni_bcast_i64(mat64[0u * 64u + col]);
                    g0a = _mm512_xor_si512(g0a, _mm512_gf2p8affine_epi64_epi8(a0, ma, 0));
                    g0b = _mm512_xor_si512(g0b, _mm512_gf2p8affine_epi64_epi8(a1, ma, 0));
                }
                if constexpr (Rows >= 2u) {
                    const __m512i ma = avx512_gfni_bcast_i64(mat64[1u * 64u + col]);
                    g1a = _mm512_xor_si512(g1a, _mm512_gf2p8affine_epi64_epi8(a0, ma, 0));
                    g1b = _mm512_xor_si512(g1b, _mm512_gf2p8affine_epi64_epi8(a1, ma, 0));
                }
                if constexpr (Rows >= 3u) {
                    const __m512i ma = avx512_gfni_bcast_i64(mat64[2u * 64u + col]);
                    g2a = _mm512_xor_si512(g2a, _mm512_gf2p8affine_epi64_epi8(a0, ma, 0));
                    g2b = _mm512_xor_si512(g2b, _mm512_gf2p8affine_epi64_epi8(a1, ma, 0));
                }
                if constexpr (Rows >= 4u) {
                    const __m512i ma = avx512_gfni_bcast_i64(mat64[3u * 64u + col]);
                    g3a = _mm512_xor_si512(g3a, _mm512_gf2p8affine_epi64_epi8(a0, ma, 0));
                    g3b = _mm512_xor_si512(g3b, _mm512_gf2p8affine_epi64_epi8(a1, ma, 0));
                }
                ++col;
            }
            if constexpr (kDoLocals) {
                _mm512_storeu_si512(local_out[g] + off,       loca);
                _mm512_storeu_si512(local_out[g] + off + 64u, locb);
            }
        }

        _mm512_storeu_si512(global_out[0] + off,       g0a);
        _mm512_storeu_si512(global_out[0] + off + 64u, g0b);
        if constexpr (Rows >= 2u) {
            _mm512_storeu_si512(global_out[1] + off,       g1a);
            _mm512_storeu_si512(global_out[1] + off + 64u, g1b);
        }
        if constexpr (Rows >= 3u) {
            _mm512_storeu_si512(global_out[2] + off,       g2a);
            _mm512_storeu_si512(global_out[2] + off + 64u, g2b);
        }
        if constexpr (Rows >= 4u) {
            _mm512_storeu_si512(global_out[3] + off,       g3a);
            _mm512_storeu_si512(global_out[3] + off + 64u, g3b);
        }
    }

    for (; off < bytes; off += 64u) {
        const std::size_t rem = bytes - off;
        const __mmask64 m = (rem >= 64u) ? static_cast<__mmask64>(~0ULL)
                                         : static_cast<__mmask64>((UINT64_C(1) << rem) - UINT64_C(1));
        __m512i g0 = kAccGlob ? _mm512_maskz_loadu_epi8(m, global_out[0] + off) : _mm512_setzero_si512();
        __m512i g1 = _mm512_setzero_si512();
        __m512i g2 = _mm512_setzero_si512();
        __m512i g3 = _mm512_setzero_si512();
        if constexpr (Rows >= 2u && kAccGlob) g1 = _mm512_maskz_loadu_epi8(m, global_out[1] + off);
        if constexpr (Rows >= 3u && kAccGlob) g2 = _mm512_maskz_loadu_epi8(m, global_out[2] + off);
        if constexpr (Rows >= 4u && kAccGlob) g3 = _mm512_maskz_loadu_epi8(m, global_out[3] + off);

        std::size_t col = 0u;
        for (std::size_t g = 0u; g < num_groups; ++g) {
            const std::size_t sz = group_sizes[g];
            __m512i loc = _mm512_setzero_si512();
            for (std::size_t s = 0u; s < sz; ++s, ++col) {
                const __m512i a = _mm512_maskz_loadu_epi8(m, data_in[col] + off);
                if constexpr (kDoLocals) loc = (s == 0u) ? a : _mm512_xor_si512(loc, a);
                g0 = _mm512_xor_si512(g0, _mm512_gf2p8affine_epi64_epi8(a, avx512_gfni_bcast_i64(mat64[0u * 64u + col]), 0));
                if constexpr (Rows >= 2u) g1 = _mm512_xor_si512(g1, _mm512_gf2p8affine_epi64_epi8(a, avx512_gfni_bcast_i64(mat64[1u * 64u + col]), 0));
                if constexpr (Rows >= 3u) g2 = _mm512_xor_si512(g2, _mm512_gf2p8affine_epi64_epi8(a, avx512_gfni_bcast_i64(mat64[2u * 64u + col]), 0));
                if constexpr (Rows >= 4u) g3 = _mm512_xor_si512(g3, _mm512_gf2p8affine_epi64_epi8(a, avx512_gfni_bcast_i64(mat64[3u * 64u + col]), 0));
            }
            if constexpr (kDoLocals) _mm512_mask_storeu_epi8(local_out[g] + off, m, loc);
        }

        _mm512_mask_storeu_epi8(global_out[0] + off, m, g0);
        if constexpr (Rows >= 2u) _mm512_mask_storeu_epi8(global_out[1] + off, m, g1);
        if constexpr (Rows >= 3u) _mm512_mask_storeu_epi8(global_out[2] + off, m, g2);
        if constexpr (Rows >= 4u) _mm512_mask_storeu_epi8(global_out[3] + off, m, g3);
    }
}

// Four cache lines per column amortize the affine broadcasts. The local
// accumulator resets at each group boundary. Only the decoder needs to
// materialize residuals. Keep the row updates together to avoid spilling.
template <unsigned Rows, bool Encode>
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noipa, optimize("no-tree-pre,no-schedule-insns2")))
#endif
LYNX_NOINLINE bool fused_gf8(
    const uint8_t* matrix, unsigned cols, unsigned groups, const uint32_t* sizes,
    const uint8_t* const* data, uint8_t* const* locals,
    uint8_t* const* globals, std::size_t bytes, uint8_t* const* syn) noexcept {
#if defined(__clang__)
    // Keep Clang from speculatively hoisting repeated matrix broadcasts.
    __asm__ volatile("" : "+r"(cols), "+r"(groups));
#endif
    int64_t mat[16][Rows];
    for (unsigned c = 0; c < cols; ++c) {
        for (unsigned r = 0; r < Rows; ++r) {
            mat[c][r] = static_cast<int64_t>(kGf8Tables.mul_mat_11d[matrix[cols * r + c]]);
        }
    }
    constexpr std::size_t strip = 4096u;
    const auto zero = _mm512_setzero_si512();
    auto dirty = zero;
    for (std::size_t base = 0u; base < bytes; base += strip) {
        const std::size_t end = bytes - base < strip ? bytes : base + strip;
        for (std::size_t i = base; i < end; i += 256u) {
            const auto finish = [&](unsigned idx, __m512i u0, __m512i u1, __m512i u2, __m512i u3, uint8_t* dst) {
                const auto emit = [&](unsigned j, __m512i x) {
                    if constexpr (!Encode) {
                        x = _mm512_xor_si512(x, _mm512_loadu_si512(data[cols + idx] + i + j));
                        dirty = _mm512_or_si512(dirty, x);
                        if (syn) _mm512_storeu_si512(syn[idx] + i + j, x);
                    } else {
                        _mm512_storeu_si512(dst + i + j, x);
                    }
                };
                emit(0, u0);
                emit(64, u1);
                emit(128, u2);
                emit(192, u3);
            };
            __m512i v00 = zero, v01 = zero, v02 = zero, v03 = zero;
            __m512i v10 = zero, v11 = zero, v12 = zero, v13 = zero;
            __m512i v20 = zero, v21 = zero, v22 = zero, v23 = zero;
            __m512i v30 = zero, v31 = zero, v32 = zero, v33 = zero;
            unsigned c = 0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (unsigned g = 0; g < groups; ++g) {
                __m512i l0 = zero, l1 = zero, l2 = zero, l3 = zero;
                const unsigned last = c + sizes[g];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (; c < last; ++c) {
                    const auto* src = data[c] + i;
                    constexpr unsigned ahead = Encode ? 256u : 512u;
                    if (bytes - i >= ahead + 256u) {
                        const auto* next = reinterpret_cast<const char*>(src + ahead);
                        _mm_prefetch(next, _MM_HINT_T0);
                        _mm_prefetch(next + 64u, _MM_HINT_T0);
                        _mm_prefetch(next + 128u, _MM_HINT_T0);
                        _mm_prefetch(next + 192u, _MM_HINT_T0);
                    }
                    const auto x = _mm512_loadu_si512(src);
                    const auto y = _mm512_loadu_si512(src + 64u);
                    const auto z = _mm512_loadu_si512(src + 128u);
                    const auto w = _mm512_loadu_si512(src + 192u);
                    l0 = _mm512_xor_si512(l0, x);
                    l1 = _mm512_xor_si512(l1, y);
                    l2 = _mm512_xor_si512(l2, z);
                    l3 = _mm512_xor_si512(l3, w);
                    const auto row = [&](unsigned r, __m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3) {
                        const auto m = avx512_gfni_bcast_i64(mat[c][r]);
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(x, m, 0));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(y, m, 0));
                        a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(z, m, 0));
                        a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(w, m, 0));
#if defined(__GNUC__) || defined(__clang__)
                        __asm__ volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
#endif
                    };
                    row(0, v00, v01, v02, v03);
                    row(1, v10, v11, v12, v13);
                    if constexpr (Rows > 2) row(2, v20, v21, v22, v23);
                    if constexpr (Rows > 3) row(3, v30, v31, v32, v33);
                }
                finish(g, l0, l1, l2, l3, Encode ? locals[g] : nullptr);
            }
            finish(groups, v00, v01, v02, v03, Encode ? globals[0] : nullptr);
            finish(groups + 1, v10, v11, v12, v13, Encode ? globals[1] : nullptr);
            if constexpr (Rows > 2) finish(groups + 2, v20, v21, v22, v23, Encode ? globals[2] : nullptr);
            if constexpr (Rows > 3) finish(groups + 3, v30, v31, v32, v33, Encode ? globals[3] : nullptr);
        }
    }
    return _mm512_test_epi64_mask(dirty, dirty) == 0u;
}

// GF16 uses two cache lines to accumulate the low and high symbol halves.
template <unsigned Rows>
LYNX_NOINLINE bool gf16_syndromes(const lrc::LrcPlan& plan, const uint8_t* const* shards,
                                  std::size_t bytes, uint8_t* const* syn) noexcept {
    constexpr unsigned stride = 3u;
    int64_t coeff[16][Rows * stride];
#if defined(__clang__)
    // Scalar preparation avoids scattering vector lanes to the stack.
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (unsigned c = 0; c < plan.k; ++c) {
        for (unsigned r = 0; r < Rows; ++r) {
            const auto a = static_cast<uint8_t>(plan.c16[r][c]);
            const auto b = static_cast<uint8_t>(plan.c16[r][c] >> 8u);
            coeff[c][3u * r] = static_cast<int64_t>(kGf8Tables.mul_mat_11d[a]);
            coeff[c][3u * r + 1u] = static_cast<int64_t>(kGf8Tables.mul_mat_11d[kGf8Tables.x20[b]]);
            coeff[c][3u * r + 2u] = static_cast<int64_t>(kGf8Tables.mul_mat_11d[a ^ b]);
        }
    }
    const auto zero = _mm512_setzero_si512();
    auto dirty = zero;
    for (std::size_t off = 0u; off < bytes; off += 128u) {
        // Alternate even and odd columns to fetch four contiguous lines.
        const auto next = (off & ~std::size_t(255u)) + 256u;
        if (next + 256u <= bytes) {
            for (unsigned c = (off / 128u) & 1u; c < plan.n; c += 2u) {
                const auto* src = reinterpret_cast<const char*>(shards[c] + next);
                for (unsigned i = 0; i < 256u; i += 64u) _mm_prefetch(src + i, _MM_HINT_T0);
            }
        }
        auto finish = [&](unsigned row, __m512i a, __m512i b) noexcept {
            const auto* parity = shards[plan.k + row] + off;
            a = _mm512_xor_si512(a, _mm512_loadu_si512(parity));
            b = _mm512_xor_si512(b, _mm512_loadu_si512(parity + 64u));
            dirty = _mm512_ternarylogic_epi32(dirty, a, b, 0xfe);
            if (syn) {
                _mm512_storeu_si512(syn[row] + off, a);
                _mm512_storeu_si512(syn[row] + off + 64u, b);
            }
        };
        __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        __m512i b0 = zero, b1 = zero, b2 = zero, b3 = zero;
        unsigned c = 0;
        for (unsigned g = 0; g < plan.l; ++g) {
            auto local0 = zero, local1 = zero;
            const auto end = c + plan.group_sizes[g];
            for (; c < end; ++c) {
                const auto* src = shards[c] + off;
                const auto u = _mm512_loadu_si512(src);
                const auto v = _mm512_loadu_si512(src + 64u);
                local0 = _mm512_xor_si512(local0, u);
                local1 = _mm512_xor_si512(local1, v);
                const auto x = _mm512_shuffle_epi8(u, avx512_gfni_deint_mask512());
                const auto y = _mm512_shuffle_epi8(v, avx512_gfni_deint_mask512());
                const auto lo = _mm512_unpacklo_epi64(x, y);
                const auto hi = _mm512_unpackhi_epi64(x, y);
                auto add = [&](unsigned row, __m512i& a, __m512i& b) noexcept {
                    const auto* m = coeff[c] + row * stride;
                    const auto p = _mm512_gf2p8affine_epi64_epi8(lo, avx512_gfni_bcast_i64(m[0]), 0);
                    const auto q = _mm512_gf2p8affine_epi64_epi8(hi, avx512_gfni_bcast_i64(m[1]), 0);
                    const auto t = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(lo, hi), avx512_gfni_bcast_i64(m[2]), 0);
                    a = _mm512_ternarylogic_epi32(a, p, q, 0x96);
                    b = _mm512_ternarylogic_epi32(b, p, t, 0x96);
                };
                add(0, a0, b0);
                add(1, a1, b1);
                if constexpr (Rows >= 3) add(2, a2, b2);
                if constexpr (Rows == 4) add(3, a3, b3);
            }
            finish(g, local0, local1);
        }
        const auto global = [&](unsigned r, __m512i a, __m512i b) noexcept {
            finish(plan.l + r, _mm512_unpacklo_epi8(a, b), _mm512_unpackhi_epi8(a, b));
        };
        global(0, a0, b0);
        global(1, a1, b1);
        if constexpr (Rows >= 3) global(2, a2, b2);
        if constexpr (Rows == 4) global(3, a3, b3);
    }
    return _mm512_test_epi64_mask(dirty, dirty) == 0u;
}

} // namespace

LYNX_NOINLINE bool lrc::syndromes_avx512_gfni(
    const LrcPlan& plan, const uint8_t* const* shards, std::size_t bytes,
    uint8_t* const* syndromes) noexcept {
    if (plan.base_field_bits == 8u) {
        uint8_t mat[64];
        for (unsigned r = 0; r < plan.r; ++r) {
            std::memcpy(mat + plan.k * r, plan.c8[r], plan.k);
        }
        if (plan.r == 2u) return fused_gf8<2, false>(
            mat, plan.k, plan.l, plan.group_sizes, shards, nullptr, nullptr, bytes, syndromes);
        if (plan.r == 3u) return fused_gf8<3, false>(
            mat, plan.k, plan.l, plan.group_sizes, shards, nullptr, nullptr, bytes, syndromes);
        return fused_gf8<4, false>(
            mat, plan.k, plan.l, plan.group_sizes, shards, nullptr, nullptr, bytes, syndromes);
    }
    if (plan.r == 2u) return gf16_syndromes<2>(plan, shards, bytes, syndromes);
    if (plan.r == 3u) return gf16_syndromes<3>(plan, shards, bytes, syndromes);
    return gf16_syndromes<4>(plan, shards, bytes, syndromes);
}

LYNX_NOINLINE void lrc::gf8_lrc_fused_encode_avx512_gfni(
    const LrcPlan& plan, const uint8_t* const* data, uint8_t* const* locals,
    uint8_t* const* globals, std::size_t bytes) noexcept {
    uint8_t mat[64];
    for (unsigned r = 0; r < plan.r; ++r) {
        std::memcpy(mat + plan.k * r, plan.c8[r], plan.k);
    }
    if (plan.r == 2u) {
        fused_gf8<2, true>(mat, plan.k, plan.l, plan.group_sizes, data, locals, globals, bytes, nullptr);
        return;
    }
    if (plan.r == 3u) {
        fused_gf8<3, true>(mat, plan.k, plan.l, plan.group_sizes, data, locals, globals, bytes, nullptr);
        return;
    }
    fused_gf8<4, true>(mat, plan.k, plan.l, plan.group_sizes, data, locals, globals, bytes, nullptr);
}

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
    constexpr std::size_t kMaxRows = 4u;
    if (bytes == 0u || rows > kMaxRows) {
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
    if (!accumulate_globals && rows == 2u && num_groups == 2u && group_sizes[0] == 6u && group_sizes[1] == 6u) {
        vec_end = bytes & ~std::size_t(63u);
        if (vec_end > 0u) {
            avx512_gfni_lrc_12_2_2_1pass(matrix, data_in, local_out, global_out, vec_end);
        }
        if (vec_end == bytes) {
            return;
        }
    } else if (num_groups == 2u && group_sizes[0] == 8u && group_sizes[1] == 8u && bytes <= 32768u) {
        // For a single line the coefficient expansion costs more than the
        // products. Broadcast directly and write each output exactly once.
        if (rows == 4u && !accumulate_globals && bytes == 64u) {
            const auto zero = _mm512_setzero_si512();
            auto a = zero, b = zero, d = zero, e = zero;
            for (unsigned g = 0; g < 2; ++g) {
                auto local = zero;
                for (unsigned c = 8u * g; c < 8u * (g + 1u); ++c) {
                    const auto v = _mm512_loadu_si512(data_in[c]);
                    local = _mm512_xor_si512(local, v);
                    const auto add = [&](unsigned r, __m512i& acc) {
                        const auto m = kGf8Tables.mul_mat_11d[matrix[16u * r + c]];
                        const auto mm = avx512_gfni_bcast_i64(static_cast<int64_t>(m));
                        acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8(v, mm, 0));
                    };
                    add(0, a);
                    add(1, b);
                    add(2, d);
                    add(3, e);
                }
                _mm512_storeu_si512(local_out[g], local);
            }
            _mm512_storeu_si512(global_out[0], a);
            _mm512_storeu_si512(global_out[1], b);
            _mm512_storeu_si512(global_out[2], d);
            _mm512_storeu_si512(global_out[3], e);
            return;
        }
        vec_end = bytes & ~std::size_t(63u);
        constexpr std::size_t kL1Tile = 2048u;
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
        if (vec_end == bytes) {
            return;
        }
    } else if (total_k <= 64u && bytes <= 65536u) {
        std::size_t g_pos   = 0u;
        std::size_t col_pos = 0u;
        bool        acc_g   = accumulate_globals;
        while (g_pos < num_groups) {
            std::size_t g_cnt = 0u;
            std::size_t k_cnt = 0u;
            while (g_pos + g_cnt < num_groups &&
                   (k_cnt == 0u || k_cnt + group_sizes[g_pos + g_cnt] <= 8u)) {
                k_cnt += group_sizes[g_pos + g_cnt];
                ++g_cnt;
            }
            alignas(64) int64_t mat64[kMaxRows * 64u]{};
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (std::size_t r = 0u; r < rows; ++r) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
                for (std::size_t c = 0u; c < k_cnt; ++c) {
                    mat64[r * 64u + c] = static_cast<int64_t>(
                        kGf8Tables.mul_mat_11d[matrix[r * total_k + col_pos + c]]);
                }
            }
            const uint8_t* const* d_sub = data_in + col_pos;
            uint8_t* const*       l_sub = local_out + g_pos;
            const uint32_t*       gs_sub = group_sizes + g_pos;
            switch (rows) {
                case 4u:
                    if (acc_g) avx512_gfni_lrc_fused_1pass_k64_leaf<4u, true, true>(mat64, g_cnt, gs_sub, d_sub, l_sub, global_out, 0u, bytes);
                    else       avx512_gfni_lrc_fused_1pass_k64_leaf<4u, false, true>(mat64, g_cnt, gs_sub, d_sub, l_sub, global_out, 0u, bytes);
                    break;
                case 3u:
                    if (acc_g) avx512_gfni_lrc_fused_1pass_k64_leaf<3u, true, true>(mat64, g_cnt, gs_sub, d_sub, l_sub, global_out, 0u, bytes);
                    else       avx512_gfni_lrc_fused_1pass_k64_leaf<3u, false, true>(mat64, g_cnt, gs_sub, d_sub, l_sub, global_out, 0u, bytes);
                    break;
                case 2u:
                    if (acc_g) avx512_gfni_lrc_fused_1pass_k64_leaf<2u, true, true>(mat64, g_cnt, gs_sub, d_sub, l_sub, global_out, 0u, bytes);
                    else       avx512_gfni_lrc_fused_1pass_k64_leaf<2u, false, true>(mat64, g_cnt, gs_sub, d_sub, l_sub, global_out, 0u, bytes);
                    break;
                default:
                    if (acc_g) avx512_gfni_lrc_fused_1pass_k64_leaf<1u, true, true>(mat64, g_cnt, gs_sub, d_sub, l_sub, global_out, 0u, bytes);
                    else       avx512_gfni_lrc_fused_1pass_k64_leaf<1u, false, true>(mat64, g_cnt, gs_sub, d_sub, l_sub, global_out, 0u, bytes);
                    break;
            }
            acc_g    = true;
            g_pos   += g_cnt;
            col_pos += k_cnt;
        }
        return;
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

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
